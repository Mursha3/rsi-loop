"""EVOLVABLE solver for ac2 far beyond 100000 steps: refine, plant new teeth, let the annealing choose.

    run_search(problem, time_budget_sec, seed, device, warm_start, log, save, save_every) -> dict

Why: our record has the same envelope as the best public function (mass by twentieth of the support), but 97
thousand steps against 1.98 million. All of the difference lies in the comb: ours has about 520 teeth, that one
several thousand, and we lose 0.0119 on the edges between the teeth of c, it loses 0.0075. Moving from 60 to 97
thousand steps gave 0.0004 in four minutes. So the record climbs LADDER, whose sizes are multiples
of each other: splitting every step keeps the score exactly, and everything after it can only help.
On each size the rows of the first round start from
- the record split (q = 1) and re-pitched combs with q teeth in place of each one (`repitch`), and
- the record after `pursue`: random fine waves (place, width, period, duty, strength) are multiplied into it and
  kept whenever the exact score rises. That plants structure which neither splitting nor re-pitching can create.
Then calm rounds without noise, first in float32 (three times as many steps), then in float64, and a sharp polish.
Functions longer than 100000 steps are beyond verify.py; verify_large.py judges them with the same formulas.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

FINE_LEARNING_RATE, FINE_BETA, FINE_NOISE = (1e-2, 1e-5), (1e2, 1e5), 0.03
FINE_FIRST_STEPS = (4e-3, 3e-2)     # range of the first step size, one per row
FINE_NOISES = (3e-3, 3e-2)          # range of the noise, one per row
CALM_LEARNING_RATE, CALM_BETA = (1e-3, 1e-5), (1e3, 1e5)
LADDER = (393216, 1966080)          # grid sizes, multiples of each other; the ranking takes 2000000 steps
LADDER_WEIGHTS = (1, 2)             # share of the time for each
LADDER_CPU, START_CPU = (12288, 24576), 6144
SHARES = {"pursue": 0.08, "comb": 0.4, "calm32": 0.2, "calm64": 0.2, "polish": 0.12}   # of the time on one grid
AT_ONCE = 2.4e6                     # rows times steps per batch
COMB_ROWS, CALM_ROWS = (3, 24), (1, 6)   # fewest and most rows
PITCHES = (1, 4, 1, 2, 3, 1, 1.5, 6, 1)   # new teeth per old tooth, dealt out to the rows; every third row is a pursued one
SAME_SIZE_PITCHES = (1, 2, 1, 1.5, 1.25, 1, 0.8, 3, 1)
PERIOD_FACTORS = tuple(1 + 0.0015 * k for k in range(-4, 5))   # the period is only known to about one part in the number of teeth
FEWEST_TEETH, FEWEST_STEPS = 16, 16      # a comb has at least so many teeth, and a tooth at least so many steps
PARENTS = 4                         # rows that are passed on to the next grid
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


def pursue(a, problem, seconds, rng, rows):
    """Multiply random fine waves into one function and keep every one that raises the exact score.

    a * (1 + s * window * (wave - 1)): the wave has mean 1, so the envelope stays. Half of the tries vary the last hit."""
    n, device = len(a), a.device
    x = (torch.arange(n, device=device, dtype=a.dtype) + 0.5) / n
    used = torch.nonzero(a > 1e-6 * a.max())
    low, high = float(used[0]) / n, float(used[-1]) / n
    now, begin, hits, tries, last, kinds = float(cost(a[None], problem)), time.time(), 0, 0, None, []
    first = now
    while time.time() - begin < seconds:
        r = torch.rand(rows, 6, generator=rng, device=device, dtype=a.dtype)
        if last is not None:
            k = rows // 2
            r[:k] = (last + 0.05 * torch.randn(k, 6, generator=rng, device=device, dtype=a.dtype)).clamp(0, 1)
        middle, width = low + (high - low) * r[:, :1], 0.003 * 100 ** r[:, 1:2]
        steps, phase = 2 * (n / 256) ** r[:, 2:3], r[:, 3:4]          # period of the wave in steps, 2 to n / 128
        duty, strength = 0.1 + 0.8 * r[:, 4:5], 0.003 * 300 ** r[:, 5:6]
        wave = torch.where((x * n / steps + phase) % 1 < duty, 1 / duty, torch.zeros((), device=device, dtype=a.dtype))
        wave = wave / wave.mean(-1, keepdim=True)
        tried = (a * (1 + strength * torch.exp(-(((x - middle) / width) ** 4)) * (wave - 1))).clamp_min(0)
        costs = cost(tried, problem)
        k, tries = int(costs.argmin()), tries + rows
        if float(costs[k]) < now - 1e-9:
            now, a, last, hits = float(costs[k]), tried[k] / tried[k].max(), r[k], hits + 1
            kinds.append([round(float(v[k]), 5) for v in (middle, width, steps, duty, strength)])
        elif hits and torch.rand((), generator=rng, device=device) < 0.05:
            last = None
    return a, {"tries": tries, "hits": hits, "gain": first - now, "score": abs(now), "last_hits": kinds[-6:]}


def distinct(pool, problem, most):
    """The best rows, copies of one function counted once."""
    pool = pool[cost(heights(pool, problem), problem).argsort()]
    keep = [0]
    for i in range(1, len(pool)):
        if all(float((pool[i] - pool[j]).norm() / pool[j].norm()) > 0.02 for j in keep):
            keep.append(i)
    return pool[keep[:most]]


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print, save=None, save_every=300):
    start = time.time()
    device = torch.device(device)
    gpu = device.type == "cuda"
    rng = torch.Generator(device=device).manual_seed(seed)
    best = Best(problem, log, save)
    left = lambda: time_budget_sec - (time.time() - start)
    if warm_start is None:   # only for tests: this solver refines a function
        warm_start = np.random.default_rng(seed).random(START_CPU) ** 4
    a = np.maximum(np.asarray(warm_start, dtype=float), 0)
    if not gpu and len(a) > START_CPU:
        a = a[: len(a) // START_CPU * START_CPU].reshape(START_CPU, -1).mean(1)
    pool = rescale(torch.tensor(a[None] / a.max(), device=device).sqrt())
    best.offer(pool, "warm start", 0)
    ladder = [(s, w) for s, w in zip(LADDER if gpu else LADDER_CPU, LADDER_WEIGHTS) if s > len(a)] or [(len(a), 1)]
    total, note = 0, lambda **e: (best.history.append({"t": round(time.time() - start, 1), **e}), log(best.history[-1]))

    for i, (size, weight) in enumerate(ladder):
        budget = max(0.0, left()) * weight / sum(w for _, w in ladder[i:])
        n, stage_end = pool.shape[-1], time.time() + budget
        rows = int(min(max(AT_ONCE // size, COMB_ROWS[0]), COMB_ROWS[1])) if gpu else 3
        calm = int(min(max(AT_ONCE // size // 1.5, CALM_ROWS[0]), CALM_ROWS[1])) if gpu else 2
        if gpu:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        one = torch.ones(1, 1, device=device, dtype=torch.float64)
        parent = heights(pool[:1], problem)
        split = repitch(parent, period(parent), one, one > 0, size)
        planted, found = pursue(split[0], problem, budget * SHARES["pursue"], rng, 2 * calm)
        note(stage="pursue", n=size, **found)
        x, deal = lift(pool.float(), problem, rows, size, PITCHES if size > n else SAME_SIZE_PITCHES, rng)
        q = deal[0].clone()
        for k in range(2, rows, 3):   # every third row: the pursued function, each with its own first step and hardly any noise
            y = rescale(planted.clamp_min(0).sqrt()[None]).to(x.dtype)
            x[k], q[k], deal[1][k], deal[4][k] = rescale(perturb(y, rng, FINE_NOISES[0]))[0], -1, 0, FINE_NOISES[0]
            deal[3][k] = found["score"]
        deal = (q, *deal[1:])
        x0 = rescale(torch.cat([split, planted[None]]).clamp_min(0).sqrt()).double()   # both also go on without the noisy round
        look = lambda kind, d=None: (lambda y, steps: best.offer(y, kind + " so far", steps, d))
        x, steps = descend(x, problem, budget * SHARES["comb"], (deal[2][:, None], FINE_LEARNING_RATE[1]), FINE_BETA, look("comb", deal), save_every)
        best.offer(x, "comb", steps, deal); total += steps
        fresh = x.double()[cost(heights(x.double(), problem), problem).argsort()]
        pool = torch.cat([distinct(x0, problem, 1), fresh[: max(1, calm - 1)]])   # combs are only compared after a calm round
        for kind in ("calm32", "calm64"):
            y = pool.float() if kind == "calm32" else pool[:calm]
            y, steps = descend(y, problem, budget * SHARES[kind], CALM_LEARNING_RATE, CALM_BETA, look(kind), save_every)
            best.offer(y, kind, steps); total += steps
            pool = distinct(torch.cat([y.double(), pool]), problem, max(calm, PARENTS))
        for share, rate, beta in ((0.5, 3e-4, (3e3, 3e5)), (1.0, 1e-4, (1e4, 1e6))):
            y, steps = descend(pool[: max(1, calm // 2)], problem, max(0.0, stage_end - time.time()) * share, (rate, rate * 0.01), beta)
            best.offer(y, "polish", steps); total += steps
            pool = distinct(torch.cat([y, pool]), problem, PARENTS)
        note(stage="grid done", n=size, rows=rows, calm=calm, memory_mb=torch.cuda.max_memory_allocated() // 2**20 if gpu else 0, best=abs(best.cost))
    vector = best.vector / np.abs(best.vector).max()
    vector[vector < 1e-12] = 0.0
    return {"vector": vector, "score": abs(best.cost), "n": len(vector), "steps": total, "history": best.history, "seconds": round(time.time() - start, 1)}
