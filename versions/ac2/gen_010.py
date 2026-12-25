"""EVOLVABLE solver for ac2 on a fast card: new combs with large first steps, then calm rounds, repeated.

    run_search(problem, time_budget_sec, seed, device, warm_start, log, save, save_every) -> dict

A function of ac2 is a smooth envelope times a comb. Re-pitching the comb (`repitch`: same envelope, q teeth in
place of each one) took our record from 0.95508 to 0.96036 in 50 minutes on a T4. What that run showed:
- The rows with the largest first steps won: 0.011 to 0.0147 of a range of 0.003 to 0.015. The range moves up.
- A calm round (first step 1e-3, softer maximum, float64, no noise) gained 0.0003 and 0.002 in 19 thousand steps
  at the end, while 1.4 million steps of a noisy round before it gained nothing. So a calm round follows every
  noisy one, and combs are only compared after it.
- The two cards ended with very different combs, 367 and 1011 teeth, and nearly the same score: the pitch is still open.
All those rounds stayed on the grid of the record. Its comb has outgrown that grid: c rises and falls between
its teeth within 5 steps (median of 816 edges, every tenth within 2), and four times as many teeth left the
loss on the edges as it was (0.012 of 0.039). Zero steps at the ends are wasted too: only 60 thousand of 65536
were in use, while the judge takes 100 thousand. So the record is cut to its support and moved to 98304 steps
first. That costs 0.006 at once, which the first noisy and calm rounds have to win back. The best function of
the finer grid is handed out even if it stays behind.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

SIZES = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)  # grid sizes, coarse to fine
SIZE_WEIGHTS = (1, 1, 1, 1.5, 2, 2, 3, 4, 5, 5)          # share of the search time for each
POLISH_SHARE = 0.1                             # share of the total time spent in float64
CELLS_GPU, CELLS_CPU = 2**20, 2**14            # batch size times grid size
MAX_BATCH = 4096
POLISH_BATCH = 8

LEARNING_RATE = (1e-1, 3e-4)   # start and end of a round (heights u are of order 1)
LEVEL_DECAY = 0.7              # the first step size shrinks by this factor per grid
BETA = (30.0, 3e4)             # sharpness of the smooth maximum, start and end of a round
NOISE = 1.0                    # relative size of the perturbation of copied candidates
# On fine grids the inherited solution is good: one long annealing with moderate steps, hardly any
# noise and few rows improves it, while the large steps of the coarse grids destroy it.
FINE_SIZE = 4096
FINE_LEARNING_RATE, FINE_BETA, FINE_NOISE = (1e-2, 1e-5), (1e2, 1e5), 0.03
FINE_FIRST_STEPS = (8e-3, 5e-2)     # range of the first step size, one per row
FINE_NOISES = (3e-3, 3e-2)          # range of the noise, one per row
CALM_LEARNING_RATE, CALM_BETA = (1e-3, 1e-5), (1e3, 1e5)
# (kind, rows, weight, pitches): new combs with noise in float32, or the best rows calmly in float64
ROUNDS = (("comb", 24, 6, (1, 1.5, 1, 2, 1.25, 1)), ("calm", 12, 5, None), ("comb", 16, 3, (1, 1.25, 1.5, 1)), ("calm", 12, 5, None))
FINAL_SHARE = 0.08                  # last round, with the sharpest maximum
T4_ROW_STEPS, LEAST_GAIN = 5000, 5  # rows times steps per second on 65536 steps with one T4; a card must be so many times as fast
PITCHES = (1, 2, 1.5, 3)       # new teeth per old tooth, dealt out to the rows of a finer grid
SCREENED = (1, 2, 3, 4, 5, 6, 8, 12)   # the same for the first round after a warm start
PERIOD_FACTORS = tuple(1 + 0.0015 * k for k in range(-4, 5))   # the period is only known to about one part in the number of teeth
FEWEST_TEETH, FEWEST_STEPS = 16, 16    # a comb has at least so many teeth, and a tooth at least so many steps
PARENTS = 4                    # rows that are passed on to the next grid
WARM_ROUNDS = ((1, 12, 3, SCREENED), (1, 4, 4, (1,)), (1.5, 4, 3, PITCHES))   # (steps relative to the warm start, rows, weight, pitches)
MAX_STEPS = 98304              # the judge takes at most 100000 steps
TARGET_GPU, TARGET_CPU = 98304, 6144     # grid of all rounds, unless the support of the start fills this share of it:
FILLED, MARGIN = 0.9, 0.01               # empty steps left at each end, as a share of the support
FEW_ROWS_SIZE, FEW_ROWS_SHARE = 8192, 0.25   # from this grid on, this share of the cells
CHECK_EVERY, CHECK_EVERY_CPU = 25, 5   # steps between looks at the clock


# --------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------
def heights(u, problem):
    return u if problem == "ac3" else u * u


def autoconvolution(a):
    n = a.shape[-1]
    spectrum = torch.fft.rfft(a, n=2 * n)
    return torch.fft.irfft(spectrum * spectrum, n=2 * n)[..., : 2 * n - 1]


def exact_score(a, problem):
    """The judge's score of every row."""
    c, mass = autoconvolution(a), a.sum(-1)
    if problem != "ac2":
        return 2 * a.shape[-1] * c.amax(-1) / mass**2
    square = 2 * (c * c).sum(-1) + (c[..., 1:] * c[..., :-1]).sum(-1)
    return square / (3 * mass**2 * c.amax(-1))


def loss(a, problem, beta):
    """Smooth version of log(score), negated for ac2, one value per row."""
    c, mass = autoconvolution(a), a.sum(-1)
    top = c.detach().amax(-1, keepdim=True)
    smooth_max = top[..., 0].log() + torch.logsumexp(beta * (c / top - 1), -1) / beta
    if problem != "ac2":
        return smooth_max - 2 * mass.abs().log()
    square = 2 * (c * c).sum(-1) + (c[..., 1:] * c[..., :-1]).sum(-1)
    return smooth_max + 2 * mass.log() - square.log()


def cost(a, problem):
    """Exact score turned so that smaller is better; broken rows count as infinitely bad."""
    s = exact_score(a, problem)
    s = -s if problem == "ac2" else s
    return torch.where(torch.isfinite(s) & (a.sum(-1) > 0), s, torch.full_like(s, math.inf))


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------
def initial(batch, n, problem, rng):
    """Equal shares of noise, smooth bumps, peaks at the ends and sparse combs."""
    x = (torch.arange(n, device=rng.device) + 0.5) / n
    rand = lambda *shape: torch.rand(*shape, generator=rng, device=rng.device)
    part = batch // 4 + 1
    noise = rand(part, n)
    centre, width = rand(part, 6, 1), 0.02 + 0.3 * rand(part, 6, 1) ** 2
    bumps = (rand(part, 6, 1) * torch.exp(-(((x - centre) / width) ** 2))).sum(1) + 0.05 * rand(part, n)
    ends = (x + 0.5 / n) ** (-0.7 * rand(part, 1)) + rand(part, 1) * (1 - x + 0.5 / n) ** (-0.7 * rand(part, 1))
    ends = ends * (0.7 + 0.6 * rand(part, n))
    comb = rand(part, n) * (rand(part, n) < 0.05 + 0.5 * rand(part, 1)) + 0.02 * rand(part, n)
    a = torch.cat([noise, bumps, ends, comb])[torch.randperm(4 * part, generator=rng, device=rng.device)[:batch]]
    a = a / a.mean(-1, keepdim=True)
    if problem == "ac3":
        return a + 0.3 * torch.randn(a.shape, generator=rng, device=rng.device)
    return a.sqrt()


def perturb(u, rng, size):
    """Multiplicative noise plus a little additive noise, with a random strength per row."""
    normal = lambda: torch.randn(u.shape, generator=rng, device=u.device, dtype=u.dtype)
    strength = size * torch.rand(len(u), 1, generator=rng, device=u.device, dtype=u.dtype) ** 2
    return u * (1 + strength * normal()) + 0.1 * strength * normal()


def rescale(u):
    return u / u.square().mean(-1, keepdim=True).sqrt()


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
class Best:
    """The best heights so far, judged in float64."""

    def __init__(self, problem, log, save=None):
        self.problem, self.log, self.hand_out = problem, log, save   # save only passes the function on, a solver writes no files
        self.cost, self.vector, self.start, self.history = math.inf, None, time.time(), []

    def offer(self, u, stage, steps, deal=None):
        a = heights(u, self.problem).double()
        costs = cost(a, self.problem)
        k = int(costs.argmin())
        if float(costs[k]) < self.cost:
            self.cost, self.vector = float(costs[k]), a[k].cpu().numpy().copy()
            if self.hand_out and steps:
                self.hand_out(self.vector / np.abs(self.vector).max(), abs(self.cost))
        entry = {"t": round(time.time() - self.start, 1), "stage": stage, "n": u.shape[-1], "batch": len(u), "steps": steps,
                 "stage_best": abs(float(costs[k])), "best": abs(self.cost), "median": abs(float(costs.median())),
                 "pieces": int(((a[k, 1:] > 0.01 * a[k].mean()) & (a[k, :-1] <= 0.01 * a[k].mean())).sum()),
                 "teeth": round(u.shape[-1] / float(period(a[k : k + 1])), 1)}
        if deal is not None:   # which comb won: [q, nearest, first step size, score at the start, noise, score now], best first
            entry["deal"] = [[round(float(x[i]), 5) for x in deal] + [round(abs(float(costs[i])), 6)] for i in costs.argsort()[:12]]
        self.history.append(entry)
        self.log(entry)


def gradient(u, problem, beta, ripple):
    """Gradient of the smooth loss, row by row, in closed form with four FFTs (autograd needs twice the time).

    The FFT length 2n makes c periodic with a last entry of zero, so its neighbour products are a
    product with `ripple` in the frequency domain."""
    n = u.shape[-1]
    a = heights(u, problem)
    spectrum = torch.fft.rfft(a, n=2 * n)
    squared = spectrum * spectrum
    c = torch.fft.irfft(squared, n=2 * n)
    mass, top = a.sum(-1, keepdim=True), c.amax(-1, keepdim=True)
    pull = torch.fft.rfft(torch.softmax(c * (beta / top), -1) / top)
    if problem == "ac2":
        slope = torch.fft.irfft(squared * ripple, n=2 * n)
        pull = pull - squared * (ripple / (0.5 * (c * slope).sum(-1, keepdim=True)))
    g = 2 * torch.fft.irfft(pull * spectrum.conj(), n=2 * n)[..., :n] + (2 if problem == "ac2" else -2) / mass
    return g if problem == "ac3" else 2 * u * g


def descend(u, problem, seconds, learning_rate, beta, look=None, look_every=300):   # the first learning rate may be a column, one per row
    """One round of Adam with a time-based schedule. Returns (best u of each row, steps)."""
    n = u.shape[-1]
    m, v = torch.zeros_like(u), torch.zeros_like(u)
    best_u, best_cost = u.clone(), cost(heights(u, problem), problem)
    ripple = 4 + 2 * torch.cos(math.pi / n * torch.arange(n + 1, device=u.device, dtype=u.dtype))
    start, step, progress = time.time(), 0, 0.0
    looked = start
    with torch.no_grad():
        while progress < 1:
            lr = learning_rate[1] + (learning_rate[0] - learning_rate[1]) * 0.5 * (1 + math.cos(math.pi * progress))
            sharpness = beta[0] * (beta[1] / beta[0]) ** progress
            for _ in range(CHECK_EVERY if u.is_cuda else CHECK_EVERY_CPU):
                step += 1
                g = torch.nan_to_num(gradient(u, problem, sharpness, ripple))
                m.lerp_(g, 0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                u = u - m.div((v / (1 - 0.999**step)).sqrt_().add_(1e-12)).mul_(lr / (1 - 0.9**step))
            u = rescale(u)
            now = cost(heights(u, problem), problem)
            improved = now < best_cost
            best_cost = torch.where(improved, now, best_cost)
            best_u = torch.where(improved[:, None], u, best_u)
            float(best_cost.min())  # waits for the GPU, so the clock is honest
            progress = (time.time() - start) / max(seconds, 1e-9)
            if look and time.time() - looked > look_every and progress < 0.95:
                look(best_u, step)
                looked = time.time()
    return best_u, step


def period(a):
    """Steps per tooth of every row: the strongest line of |f^|^4 with at least FEWEST_TEETH cycles."""
    n = a.shape[-1]
    power = torch.fft.rfft(a.double(), n=4 * n).abs()          # line k has k / 4 cycles per grid
    power[..., : 4 * FEWEST_TEETH] = 0
    return n / (power.argmax(-1, keepdim=True).double() / 4)


def repitch(a, period, q, nearest, size):
    """Same envelope, q teeth in place of each one, on `size` steps; every argument has one row per function.

    New position x takes the height at phase q x mod period from the teeth to its left and right, mixed by distance
    (or from the nearest one). q = 1 only resamples. Averages over a new step are exact."""
    n = a.shape[-1]
    left = torch.nn.functional.pad(a.cumsum(-1), (1, 0))

    def mass(x):
        x = x.clamp(0, n)
        k = x.floor().clamp(max=n - 1).long()
        return torch.lerp(left.gather(-1, k), left.gather(-1, k + 1), x - k)

    x = (torch.arange(size, device=a.device, dtype=a.dtype)[None] + 0.5) * (n / size)
    phase = torch.remainder(q * x, period)
    tooth, width = (x - phase) / period, q * n / size
    height = lambda j: (mass(j * period + phase + width / 2) - mass(j * period + phase - width / 2)) / width
    low = tooth.floor()
    return torch.where(nearest, height(tooth.round()), torch.lerp(height(low), height(low + 1), tooth - low))


def lift(u, problem, batch, size, pitches, rng):
    """Rows for the next grid: the best parents, each with other combs. The first row is the best function unchanged.

    Returns the rows and, per row, its q, whether it is a nearest-tooth copy, its first step size and its score."""
    n, device = u.shape[-1], u.device
    order = cost(heights(u, problem), problem).argsort()
    rows = torch.arange(batch, device=device)
    parents = heights(u[order[rows // len(pitches) % min(len(u), PARENTS)]], problem).double()
    base = period(parents)
    q = torch.tensor(pitches, device=device, dtype=torch.float64)[rows % len(pitches)][:, None]
    q = torch.minimum(q, base * (size / n) / FEWEST_STEPS).clamp_min(0.5)
    nearest = (rows >= len(pitches))[:, None] & (torch.rand(batch, 1, generator=rng, device=device) < 0.5) & (q != 1)
    kept, costs = None, None
    for factor in PERIOD_FACTORS:
        a = repitch(parents, base * factor, q, nearest, size)
        now = cost(a, problem)
        kept = a if kept is None else torch.where((now < costs)[:, None], a, kept)
        costs = now if costs is None else torch.minimum(now, costs)
    lifted = rescale(kept if problem == "ac3" else kept.clamp_min(0).sqrt()).to(u.dtype)
    low, high = FINE_NOISES
    noise = low * (high / low) ** torch.rand(batch, 1, generator=rng, device=device, dtype=u.dtype)
    lifted = torch.cat([lifted[:1], rescale(perturb(lifted[1:], rng, noise[1:]))])
    low, high = FINE_FIRST_STEPS
    first = low * (high / low) ** torch.rand(batch, 1, generator=rng, device=device, dtype=u.dtype)
    return lifted, (q[:, 0], nearest[:, 0].double(), first[:, 0], costs.abs(), noise[:, 0])


def refill(u, problem, batch, rng, size):
    """Keep the best half of `batch`, fill the rest with perturbed copies of it."""
    order = cost(heights(u, problem), problem).argsort()
    keep = u[order[: max(1, min(len(u), batch // 2))]]
    copies = keep[torch.randint(len(keep), (batch - len(keep),), generator=rng, device=u.device)]
    return torch.cat([keep, rescale(perturb(copies, rng, size))])


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print, save=None, save_every=300):
    start = time.time()
    device = torch.device(device)
    gpu = device.type == "cuda"
    rng = torch.Generator(device=device).manual_seed(seed)
    best = Best(problem, log, save)
    left = lambda: time_budget_sec - (time.time() - start)

    if warm_start is None:
        n = FINE_SIZE
        u = rescale(initial(PARENTS, n, problem, rng)).double()
    else:
        n = len(warm_start)
        u = rescale(torch.tensor(np.asarray(warm_start, dtype=float)[None] / np.abs(warm_start).max(), device=device).sqrt())
    best.offer(u, "warm start", 0)
    target = TARGET_GPU if gpu else TARGET_CPU
    used = torch.nonzero(u[0] > 1e-6 * u.max())
    first, last = int(used[0]), int(used[-1]) + 1
    if last - first < FILLED * target or n > target:   # cut to the support, then q = 1 only resamples
        edge = int(MARGIN * (last - first))
        cut = torch.nn.functional.pad(u[:, first:last], (edge, edge))
        a, one = heights(cut, problem).double(), torch.ones(1, 1, device=device, dtype=torch.float64)
        u, n = rescale(repitch(a, period(a), one, one > 0, target).clamp_min(0).sqrt()), target
        best.offer(u, "finer grid", 0)
    finest = [math.inf, None]   # cost and heights of the best function on this grid
    pool, total = u, 0   # the best rows of all rounds, in float64

    def remember(x):
        a = heights(x, problem).double()
        costs = cost(a, problem)
        if float(costs.min()) < finest[0]:
            finest[:] = float(costs.min()), a[int(costs.argmin())].cpu().numpy()

    def result(reason=None):
        if reason:
            best.history.append({"t": round(time.time() - start, 1), "stage": reason, "n": n})
            log(best.history[-1])
        vector = best.vector / np.abs(best.vector).max()
        vector[np.abs(vector) < 1e-15] = 0.0  # keeps the exact check fast
        return {"vector": vector, "score": abs(best.cost), "n": len(vector), "steps": total, "history": best.history, "seconds": round(time.time() - start, 1),
                "ladder": {str(n): [abs(finest[0]), (finest[1] / finest[1].max()).tolist()]} if finest[1] is not None and len(vector) != n else {}}

    if gpu:   # rows times steps per second, on the batch of the first round
        rows = ROUNDS[0][1]
        test = u[:1].float().expand(rows, -1).clone()
        descend(test, problem, 1, (1e-5, 1e-5), FINE_BETA)
        begin = time.time()
        _, steps = descend(test, problem, 5, (1e-5, 1e-5), FINE_BETA)
        gain = rows * steps / (time.time() - begin) / T4_ROW_STEPS * (n / 65536)
        best.history.append({"t": round(time.time() - start, 1), "stage": "speed", "n": n, "batch": rows, "gain_over_t4": round(gain, 2)})
        log(best.history[-1])
        if gain < LEAST_GAIN and "T4" not in torch.cuda.get_device_name(device):   # on a T4 this is only a test
            return result("stop, the card is too slow")

    search_time, weights = left() * (1 - FINAL_SHARE), sum(r[2] for r in ROUNDS)
    for kind, rows, weight, pitches in ROUNDS:
        seconds, deal = min(left(), search_time * weight / weights), None
        rows = rows if gpu else min(rows, 4)
        if kind == "comb":
            x, deal = lift(pool.float(), problem, rows, n, pitches, rng)
            rates, sharpness = (deal[2][:, None], FINE_LEARNING_RATE[1]), FINE_BETA
        else:
            x, rates, sharpness = fresh[:rows].double(), CALM_LEARNING_RATE, CALM_BETA
        look = lambda y, steps: best.offer(y, kind + " so far", steps, deal)
        x, steps = descend(x, problem, seconds, rates, sharpness, look, save_every)
        total += steps
        best.offer(x, kind, steps, deal)
        x = x.double()
        if kind == "comb":   # the new rows first go through a calm round, whatever their score; the best old ones go with them
            x = x[cost(heights(x, problem), problem).argsort()]
            fresh = torch.cat([pool[:2], x])
        else:
            pool = torch.cat([pool, x])
            remember(x)
            pool = pool[cost(heights(pool, problem), problem).argsort()]
            keep = [0]   # copies of one function count once
            for i in range(1, len(pool)):
                if all(float((pool[i] - pool[j]).norm() / pool[j].norm()) > 0.02 for j in keep):
                    keep.append(i)
            pool = pool[keep[:PARENTS * 2]]
    for share, rate, beta in ((0.5, 3e-4, (3e3, 3e5)), (1.0, 1e-4, (1e4, 1e6))):
        x, steps = descend(pool[:4], problem, max(0.0, left() * share), (rate, rate * 0.01), beta)
        total += steps
        best.offer(x, "polish", steps)
        remember(x)
        pool = x
    return result()
