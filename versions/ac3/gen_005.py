"""EVOLVABLE solver: step functions for the autocorrelation inequalities, on one GPU.

    run_search(problem, time_budget_sec, seed, device, warm_start=None) -> dict

Islands with an exact local solver. An island is a small population that descends from one ancestor.
Its members are changed again and again, by noise or by a window of another member, and brought back
to a local optimum by a batched interior point Newton method in float64. An island without progress
ends: its best member goes into the pool of its grid, and a new island starts in its place, either
from a short Adam search (coarse grids only) or from an ancestor, an optimum from the pool of the
grid before with every step split in two. Good ancestors are used first and more often.

Why: the optimum of a coarse grid survives all splits, so it decides the final score, and separate
islands find better ones on coarse grids than one large population in the same time.

Newton method: with the scale of x fixed by c = x*x <= 1, all three problems are smooth
problems with bounds, so max(c) needs no smoothing. A barrier MU keeps c < 1 (and x > 0 for
ac1 and ac2) and shrinks to nearly zero. A large first MU also acts as a perturbation. The
Hessian of size N x N is made of Toeplitz and Hankel parts and is assembled with FFTs.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

START_SHARE = 0.005         # share of the time for every Adam search
FRESH = {128: 1 / 3}        # share of new islands without an ancestor, per grid; the coarsest grid has no others
START_CHOICE = 4            # Adam results per member of a new island, of which the best are taken
SIZES = (64, 128, 256, 512, 1024, 2048, 4096)   # grids
SIZE_WEIGHTS = (1, 3, 4, 5, 5, 3, 2)        # share of the time for each
ISLAND_ROWS = (32, 32, 32, 16, 16, 8, 2)    # members of an island on each grid
QUIET_TRIES, PROGRESS = 384, 1e-6   # an island ends after so many tries without a relative gain of PROGRESS
POOL, SAME = 256, 1e-6      # optima kept per grid; closer scores count as the same optimum
REUSE = 4                   # every use of an ancestor puts it so many places further back
SOLVED = 6                  # leave a grid early once so many islands ended in its best optimum
CELLS_GPU, CELLS_CPU = 2**25, 2**17   # batch size times the squared grid size
MAX_BATCH = 4096
MU_START = (2e-6, 5e-4)     # range of the first barrier at N = 256, scaled by 256 / N
MU_END = 1e-9               # last barrier of a hop, scaled in the same way
MU_FINAL = 1e-13            # last barrier of the final polish
STAGES = 8                  # barrier values per hop
CONVERGED = 0.3             # squared Newton decrement, relative to the barrier, that ends a stage
DONE_SHARE = 0.8            # a batch ends when this share of its rows is done
# Efforts: at most so many Newton steps per stage. Quick tries find the many easy improvements of a new
# population, thorough ones the last improvements of a settled one, which quick tries cannot see. Every
# round uses the effort with the most wins per second so far (recent rounds count more), or now and then another.
EFFORTS, EXPLORE, MEMORY, REAL_GAIN = (4, 8, 12), 0.15, 0.8, 1e-7
NOISE = (0.01, 0.5)         # range of the relative perturbation of a hop
CROSSOVER = 0.2             # share of children that take a window from another member
REPLACE = 0.1               # share of an island replaced by copies of its better half per round
LINEAGE_SHARE = 1 / 8       # most of an island without an ancestor that descends from one start
POLISH_SHARE = 0.06


# --------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------
def convolve(x, y=None):
    m = 2 * x.shape[-1]
    fx = torch.fft.rfft(x, n=m)
    fy = fx if y is None else torch.fft.rfft(y, n=m)
    return torch.fft.irfft(fx * fy, n=m)[..., : m - 1]


def square(c):
    return 2 * (c * c).sum(-1) + (c[..., 1:] * c[..., :-1]).sum(-1)


def exact_score(x, problem):
    """The judge's score of every row."""
    c, mass = convolve(x), x.sum(-1)
    if problem != "ac2":
        return 2 * x.shape[-1] * c.amax(-1) / mass**2
    return square(c) / (3 * mass**2 * c.amax(-1))


def cost(x, problem):
    """Exact score turned so that smaller is better; broken rows count as infinitely bad."""
    s = exact_score(x, problem)
    s = -s if problem == "ac2" else s
    return torch.where(torch.isfinite(s) & (x.sum(-1) > 0), s, torch.full_like(s, math.inf))


# --------------------------------------------------------------------------
# Adam on a coarse grid, only for the starts
# --------------------------------------------------------------------------
def starts(problem, batch, n, seconds, rng):
    rand = lambda *shape: torch.rand(*shape, generator=rng, device=rng.device)
    a = rand(batch, n) * (rand(batch, n) < 0.1 + 0.9 * rand(batch, 1)) + 0.05 * rand(batch, n)
    u = a / a.mean(-1, keepdim=True) if problem == "ac3" else (a / a.mean(-1, keepdim=True)).sqrt()
    if problem == "ac3":
        u = u + 0.3 * torch.randn(u.shape, generator=rng, device=rng.device)
    heights = (lambda u: u) if problem == "ac3" else (lambda u: u * u)
    m, v = torch.zeros_like(u), torch.zeros_like(u)
    best_u, best_cost = u.clone(), cost(heights(u), problem)
    start, step, progress = time.time(), 0, 0.0
    while progress < 1:
        rate = 3e-4 + 0.1 * 0.5 * (1 + math.cos(math.pi * progress))
        beta = 30.0 * 1000**progress
        for _ in range(25):
            step += 1
            u = u.detach().requires_grad_(True)
            x = heights(u)
            c, mass = convolve(x), x.sum(-1)
            top = c.detach().amax(-1, keepdim=True)
            loss = top[..., 0].log() + torch.logsumexp(beta * (c / top - 1), -1) / beta - 2 * mass.abs().log()
            if problem == "ac2":
                loss = loss + 4 * mass.log() - square(c).log()
            (g,) = torch.autograd.grad(loss.sum(), u)
            with torch.no_grad():
                g = torch.nan_to_num(g)
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                u = u - rate * (m / (1 - 0.9**step)) / ((v / (1 - 0.999**step)).sqrt() + 1e-12)
        with torch.no_grad():
            u = u / u.square().mean(-1, keepdim=True).sqrt()
            now = cost(heights(u), problem)
            better = now < best_cost
            best_cost = torch.where(better, now, best_cost)
            best_u = torch.where(better[:, None], u, best_u)
            float(best_cost.min())  # waits for the GPU, so the clock is honest
        progress = (time.time() - start) / max(seconds, 1e-9)
    return heights(best_u)[best_cost.argsort()].double(), step


# --------------------------------------------------------------------------
# Batched interior point Newton method
# --------------------------------------------------------------------------
def pull(w, x):
    """2 sum_j w[i + j] x[j] for every row, the gradient of sum(w * (x*x))."""
    n = x.shape[-1]
    m = 4 * n
    return 2 * torch.fft.irfft(torch.fft.rfft(w, n=m) * torch.fft.rfft(x, n=m).conj(), n=m)[..., :n]


def curvature(x, d, index):
    """Lower triangle of J' diag(d) J for J = d(x*x)/dx. Entry (i + l, i) is 4 sum_m x[m] x[m - l] d[m + i]."""
    batch, n = x.shape
    shifted = torch.cat([x.new_zeros(batch, n - 1), x], -1).unfold(-1, n, 1).flip(1)  # row l holds x[m - l]
    spectrum = torch.fft.rfft(shifted * x[:, None], n=2 * n).conj_physical_()
    spectrum *= torch.fft.rfft(d, n=2 * n)[:, None]
    return 4 * torch.fft.irfft(spectrum, n=2 * n)[..., :n].gather(1, index.expand(batch, n, n)).tril()


def merit(x, mu, problem):
    """Barrier function of every row, infinite outside of the bounds."""
    c = convolve(x)
    slack = 1 - c
    inside = (slack > 0).all(-1)
    value = 2 * x.sum(-1).abs().log() * (1 if problem == "ac2" else -1) - mu * slack.clamp_min(1e-300).log().sum(-1)
    if problem == "ac2":
        value = value - square(c).log()
    if problem != "ac3":
        inside &= (x > 0).all(-1)
        value = value - mu * x.clamp_min(1e-300).log().sum(-1)
    return torch.where(inside & torch.isfinite(value), value, torch.full_like(value, math.inf)), c


def newton(x, problem, mu, mu_end, deadline, patient=EFFORTS[-1]):
    """Local optimum near every row; mu is the first barrier of each row. Returns (rows, costs, steps).

    Every row lowers its own barrier as soon as it has converged for the present one, so a result is
    a real local optimum. An unfinished row hides improvements smaller than its remaining error."""
    batch, n = x.shape
    signed, quadratic = problem == "ac3", problem == "ac2"
    sign = 1 if quadratic else -1
    r = torch.arange(n, device=x.device)
    lag = r[:, None] - r[None, :]
    index, distance = lag.clamp_min(0)[None], lag.abs()
    if not signed:
        x = torch.maximum(x, 1e-4 * x.mean(-1, keepdim=True))
    x = x * ((1 - (mu * n).clamp(max=0.05)) / convolve(x).amax(-1)).sqrt()[:, None]
    best_x, best_cost = x.clone(), cost(x, problem)
    c = convolve(x)
    slack = 1 - c
    lam = mu[:, None] / slack
    z = None if signed else mu[:, None] / x
    shift = torch.zeros_like(mu)
    ratio = (mu_end / mu) ** (1 / (STAGES - 1))
    waited = torch.zeros_like(mu)
    done = torch.zeros_like(mu, dtype=torch.bool)
    steps = 0
    while True:
        steps += 1
        m = mu[:, None]
        total = x.sum(-1, keepdim=True)
        w, h = m / slack, lam
        if quadratic:
            q = square(c)[:, None]
            gq = 4 * c
            gq[:, 1:] += c[:, :-1]
            gq[:, :-1] += c[:, 1:]
            gq = gq / q
            w, h = w - gq, h - gq
        g = pull(w, x) + 2 * sign / total
        if not signed:
            g = g - m / x
        H = curvature(x, lam / slack, index)
        H += 2 * h.unfold(-1, n, 1)
        H -= (2 * sign / total**2)[..., None]
        if quadratic:
            a = torch.fft.irfft(torch.fft.rfft(x, n=2 * n).abs() ** 2, n=2 * n)
            t = 4 * (4 * a[:, :n] + a[:, 1 : n + 1] + a[:, (r - 1) % (2 * n)]) / q
            H -= t[:, distance]
            v = pull(gq, x)
            H += v[:, :, None] * v[:, None, :]
        diagonal = H.diagonal(dim1=-2, dim2=-1)
        if not signed:
            diagonal += z / x
        keep = diagonal.clone()
        size = keep.abs().mean(-1)
        # Shift the diagonal of rows that are not positive definite until they are.
        diagonal.copy_(keep + shift[:, None])
        L, info = torch.linalg.cholesky_ex(H)
        for _ in range(20):
            bad = (info != 0).nonzero()[:, 0]
            if len(bad) == 0:
                break
            shift[bad] = torch.maximum(4 * shift[bad], 1e-7 * size[bad])
            diagonal.copy_(keep + shift[:, None])
            L[bad], info[bad] = torch.linalg.cholesky_ex(H[bad])
        # torch.cholesky_solve does not run on Kaggle's T4 (no kernel image for batches)
        half = torch.linalg.solve_triangular(L, g[..., None], upper=False)
        dx = -torch.linalg.solve_triangular(L.mT, half, upper=True)[..., 0]
        dx = torch.where((info == 0)[:, None] & torch.isfinite(dx), dx, torch.zeros_like(dx))
        shift = torch.where(shift > 1e-12 * size, shift / 4, torch.zeros_like(shift))

        slope = (g * dx).sum(-1)
        converged = -slope < CONVERGED * mu
        before, _ = merit(x, mu, problem)
        step = torch.ones_like(mu)
        if not signed:
            step = torch.minimum(step, 0.995 / (-dx / x).amax(-1).clamp_min(1e-300))
        taken = torch.zeros_like(step)
        for _ in range(25):
            value, _ = merit(x + step[:, None] * dx, mu, problem)
            good = (taken == 0) & (value <= before + 1e-4 * step * slope + 1e-13 * before.abs())
            taken = torch.where(good, step, taken)
            if bool((taken > 0).all()):
                break
            step = step / 2
        dlam = m / slack - lam + lam / slack * 2 * convolve(x, dx)
        old = x
        x = x + taken[:, None] * dx
        c = convolve(x)
        slack = (1 - c).clamp_min(1e-300)
        pairs = [(lam, dlam, slack)] if signed else [(lam, dlam, slack), (z, m / old - z - z / old * dx, x)]
        for y, dy, partner in pairs:
            y += (0.995 / (-dy / y).amax(-1).clamp_min(1e-300)).clamp(max=1)[:, None] * dy
            y.copy_(torch.minimum(torch.maximum(y, m / partner * 1e-6), m / partner * 1e6))
        now = cost(x, problem)
        better = now < best_cost
        best_cost = torch.where(better, now, best_cost)
        best_x = torch.where(better[:, None], x, best_x)
        waited += 1
        last = mu <= mu_end * 1.001
        done |= last & (converged | (waited >= patient))
        if int(done.sum()) >= DONE_SHARE * batch or steps >= STAGES * patient or time.time() > deadline:
            return best_x, best_cost, steps
        lower = ~last & (converged | (waited >= patient))
        mu = torch.where(lower, torch.maximum(mu * ratio, torch.full_like(mu, mu_end)), mu)
        waited = torch.where(lower, torch.zeros_like(waited), waited)


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
def children(x, problem, rng, rows):
    """One changed copy of every row, a random first barrier for it, and which ones are crossovers."""
    batch, n = x.shape
    rand = lambda: torch.rand(batch, 1, generator=rng, device=x.device, dtype=x.dtype)
    normal = lambda: torch.randn(x.shape, generator=rng, device=x.device, dtype=x.dtype)
    crossed = rand() < (CROSSOVER if rows > 1 else 0.0)
    # A window of another member of the island, which is mirrored first if it fits better that way (the score does not change).
    here = torch.arange(batch, device=x.device)
    other = (here + torch.randint(1, max(2, rows), (batch,), generator=rng, device=x.device)) % rows
    partner = x[here // rows * rows + other]
    partner = partner * (x.sum(-1, keepdim=True) / partner.sum(-1, keepdim=True))
    mirrored = partner.flip(-1)
    partner = torch.where(((mirrored - partner) * x).sum(-1, keepdim=True) > 0, mirrored, partner)
    width = n * 0.5 * 0.1 ** rand()
    left = rand() * (n - width)
    place = torch.arange(n, device=x.device)
    mixed = torch.where((place >= left) & (place < left + width), partner, x)
    size = NOISE[0] * (NOISE[1] / NOISE[0]) ** rand()
    size = torch.where(crossed, 0.1 * size, size)
    y = torch.where(crossed, mixed, x) * (1 + size * normal())
    scale = x.abs().mean(-1, keepdim=True)
    y = y + 0.1 * size * scale * normal() if problem == "ac3" else y.clamp_min(0) + 0.02 * size * scale
    mu = MU_START[0] * (MU_START[1] / MU_START[0]) ** rand()[:, 0] * 256 / n
    return y, mu, crossed[:, 0]


def ranking(costs, lineage, limit):
    """Rows of every island from best to worst, those beyond the limit of their lineage last, and how many are within it."""
    order = costs.argsort(-1)
    family = lineage.gather(-1, order)
    excess = (family[:, :, None] == family[:, None, :]).tril(-1).sum(-1) >= limit
    places = torch.arange(costs.shape[-1], device=costs.device) + costs.shape[-1] * excess
    return order.gather(-1, places.argsort(-1)), (~excess).sum(-1)


class Pool:
    """Distinct optima of one grid, best first."""

    def __init__(self):
        self.optima = []  # [cost, row, times found, times used]

    def add(self, value, row):
        for optimum in self.optima:
            if abs(optimum[0] - value) <= SAME * abs(value):
                optimum[2] += 1
                if value < optimum[0]:
                    optimum[:2] = [value, row.clone()]
                return
        self.optima = sorted(self.optima + [[value, row.clone(), 1, 0]], key=lambda o: o[0])[:POOL]

    def draw(self):
        place = min(range(len(self.optima)), key=lambda k: k + REUSE * self.optima[k][3])
        self.optima[place][3] += 1
        return self.optima[place][1]


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print):
    start = time.time()
    device = torch.device(device)
    gpu = device.type == "cuda"
    rng = torch.Generator(device=device).manual_seed(seed)
    end = start + time_budget_sec
    search_end = end - POLISH_SHARE * time_budget_sec
    history, total = [], 0
    best_vector, best_cost = None, math.inf

    def note(stage, x, costs, steps, **extra):
        nonlocal best_vector, best_cost, total
        k = int(costs.argmin())
        if float(costs[k]) < best_cost:
            best_cost, best_vector = float(costs[k]), x[k].cpu().numpy().copy()
        total += steps
        entry = {"t": round(time.time() - start, 1), "stage": stage, "n": x.shape[-1], "batch": len(x), "steps": steps,
                 "stage_best": abs(float(costs[k])), "best": abs(best_cost), "median": abs(float(costs.median())), **extra}
        history.append(entry)
        log(entry)

    capacity = lambda n: max(1, min(MAX_BATCH, (CELLS_GPU if gpu else CELLS_CPU) // n**2))
    stock = {}

    def fresh(count, n):
        """The best of START_CHOICE * count Adam results that were not used before."""
        need = START_CHOICE * count
        if len(stock.get(n, ())) < need:
            found, steps = starts(problem, max(need, START_CHOICE * capacity(n) // (1 if n == sizes[0] else 2)), n, START_SHARE * time_budget_sec, rng)
            note("adam", found, cost(found, problem), steps)
            stock[n] = found[torch.randperm(len(found), generator=rng, device=device)]
        chosen, stock[n] = stock[n][:need], stock[n][need:]
        return chosen[cost(chosen, problem).argsort()[:count]]

    pool = Pool()
    if warm_start is None:
        levels = len(SIZES) if gpu else 2
        sizes, weights, members = SIZES[:levels], SIZE_WEIGHTS[:levels], ISLAND_ROWS[:levels]
    else:
        x = torch.tensor(np.asarray(warm_start), dtype=torch.float64, device=device)[None]
        x = x if float(x.sum()) > 0 else -x
        sizes, weights, members = [x.shape[-1]], [1], [32]
        note("warm start", x, cost(x, problem), 0)
        if x.shape[-1] > 2 * SIZES[-1]:  # too long for matrices, nothing to gain here
            sizes, search_end = [], 0
        pool.add(float(cost(x, problem)[0]), x[0])

    for level, (n, weight) in enumerate(zip(sizes, weights)):
        rows = min(members[level], capacity(n))
        islands = capacity(n) // rows
        before, pool = pool, Pool()
        x = torch.zeros(islands * rows, n, device=device, dtype=torch.float64)
        costs = torch.full((islands * rows,), math.inf, device=device, dtype=torch.float64)
        lineage = torch.zeros(islands, rows, device=device, dtype=torch.long)
        limit = torch.full((islands, 1), rows, device=device)
        reference = torch.full((islands,), math.inf, device=device, dtype=torch.float64)
        quiet = torch.zeros(islands, device=device)
        first_mu = torch.zeros_like(costs)
        new_ones = torch.ones(islands, dtype=torch.bool, device=device)
        patience = math.ceil(QUIET_TRIES / rows)
        level_end = time.time() + (search_end - time.time()) * weight / sum(weights[level:])
        rounds = steps = ended = 0
        rate = [math.inf] * len(EFFORTS)   # wins per second of each effort, tried at least once
        used = [0] * len(EFFORTS)
        count = dict.fromkeys(("noise", "noise_wins", "cross", "cross_wins"), 0)
        reported = time.time()
        while True:
            for k in new_ones.nonzero()[:, 0].tolist():
                part = slice(k * rows, (k + 1) * rows)
                if not before.optima or float(torch.rand(1, generator=rng, device=device)) < FRESH.get(n, 0) and warm_start is None:
                    x[part], first_mu[part] = fresh(rows, n), MU_START[0] * 256 / n
                    lineage[k], limit[k] = torch.arange(rows, device=device), max(1, int(LINEAGE_SHARE * rows))
                else:
                    ancestor = before.draw()
                    ancestor = ancestor.repeat_interleave(n // len(ancestor)).expand(rows, n)
                    x[part], first_mu[part], _ = children(ancestor, problem, rng, rows)
                    x[part.start], first_mu[part.start] = ancestor[0], MU_START[0] * 256 / n
                    lineage[k], limit[k] = 0, rows
                costs[part], reference[k], quiet[k] = math.inf, math.inf, 0
            waiting = new_ones.repeat_interleave(rows)
            y, mu, crossed = children(x, problem, rng, rows)
            y, mu = torch.where(waiting[:, None], x, y), torch.where(waiting, first_mu, mu)
            effort = max(range(len(EFFORTS)), key=lambda e: rate[e])
            if float(torch.rand(1, generator=rng, device=device)) < EXPLORE:
                effort = int(torch.randint(len(EFFORTS), (1,), generator=rng, device=device))
            if rounds == 0:
                effort = len(EFFORTS) - 1
            started = time.time()
            y, new, k = newton(y, problem, mu, MU_END * 256 / n, level_end, EFFORTS[effort])
            better = new < costs - 1e-10
            if rounds:
                used[effort] += 1
                wins = int((~waiting & (new < costs - REAL_GAIN * costs.abs())).sum()) / (time.time() - started)
                rate[effort] = wins if rate[effort] == math.inf else MEMORY * rate[effort] + (1 - MEMORY) * wins
                for name, chosen in (("noise", ~crossed & ~waiting), ("cross", crossed & ~waiting)):
                    count[name] += int(chosen.sum())
                    count[name + "_wins"] += int((chosen & better).sum())
            x, costs = torch.where(better[:, None], y, x), torch.where(better, new, costs)
            rounds, steps = rounds + 1, steps + k

            table = costs.view(islands, rows)
            lead, leader = table.min(-1)
            progress = (reference == math.inf) | (lead < reference - PROGRESS * lead.abs())
            reference, quiet = torch.where(progress, lead, reference), torch.where(progress, 0, quiet + 1)
            finished = time.time() >= level_end
            new_ones = (quiet >= patience) | finished
            for k in new_ones.nonzero()[:, 0].tolist():
                if math.isfinite(float(lead[k])):
                    pool.add(float(lead[k]), x[k * rows + int(leader[k])])
                    ended += not finished
            solved = level < len(sizes) - 1 and bool(pool.optima) and pool.optima[0][2] >= SOLVED
            finished |= solved
            if finished or time.time() - reported > 0.1 * time_budget_sec:
                note("islands", x, costs, steps, rounds=rounds, islands=islands, ended=ended, efforts=list(used),
                     pool=[[round(abs(o[0]), 7), o[2], o[3]] for o in pool.optima[:8]], distinct=len(pool.optima), **count)
                reported, steps = time.time(), 0
                count = dict.fromkeys(count, 0)
            if finished:
                break
            replaced = max(1, int(REPLACE * rows)) if rows > 1 else 0
            if replaced:
                order, within = ranking(table, lineage, limit)
                choice = torch.rand(islands, replaced, generator=rng, device=device) * within.clamp(1, max(1, rows // 2))[:, None]
                offset = torch.arange(islands, device=device)[:, None] * rows
                source = (offset + order.gather(-1, choice.long())).flatten()
                worst = (offset + order[:, -replaced:]).flatten()
                x[worst], costs[worst] = x[source], costs[source]
                lineage.view(-1)[worst] = lineage.view(-1)[source]

    if sizes:
        x = torch.stack([o[1] for o in pool.optima[: min(4, capacity(sizes[-1]))]])
        mu = torch.full((len(x),), MU_END * 256 / x.shape[-1], device=device, dtype=x.dtype)
        y, new, k = newton(x, problem, mu, MU_FINAL, end)
        note("polish", y, new, k)

    vector = best_vector / np.abs(best_vector).max()
    vector[np.abs(vector) < 1e-15] = 0.0  # keeps the exact check fast
    return {"vector": vector, "score": abs(best_cost), "n": len(vector), "steps": total, "history": history, "seconds": round(time.time() - start, 1)}
