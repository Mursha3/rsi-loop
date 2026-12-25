"""EVOLVABLE solver for ac2 at two million steps: a race of combs with a whitened gradient.

    run_search(problem, time_budget_sec, seed, device, warm_start, log, save, save_every) -> dict

Why: at 1966080 steps a T4 makes 119 steps per second and row, and nothing was converged after 15 minutes. So
1. Every step does more. A small change h of a changes c by 2 a*h, which is 2 a^ h^ in frequency, and |a^| spans four
   orders of magnitude: frequencies with a small |a^| hardly move. The gradient is therefore divided by |a^|^2 + lam,
   only over steps that are free to move. More inertia (0.97 instead of 0.9) helps as well. On 24576 steps, six
   seconds each: plain 0.955218, inertia 0.955636, whitened 0.955711, both 0.955863.
2. Every step costs less: the square of c comes from Parseval instead of a fifth transform.
3. ROUNDS is a race: each round anneals its rows, the best ones go on. Rows differ in the number of teeth, the first
   step, the whitening and the inertia, so a setting that does not pay is dropped after the first round.
Functions longer than 100000 steps are beyond verify.py; verify_large.py judges them with the same formulas.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

SIZE, SIZE_CPU, START_CPU = 1966080, 12288, 6144
# share of the time, rows, range of the first step, sharpness of the maximum, double precision
ROUNDS = ((0.25, 8, None, None, None, 1e5, False),   # first steps and first sharpness from the table of starts
          (0.20, 4, 1e-3, 3e-3, 1e3, 1e5, False),
          (0.25, 2, 1e-3, 2e-3, 1e3, 2e5, False),
          (0.18, 1, 5e-4, 5e-4, 3e3, 5e5, False),
          (0.12, 1, 1e-4, 1e-4, 1e4, 1e6, True))
# rows of the first round: new teeth per old tooth, first step, whitening (0 is none), inertia, first sharpness, noise.
# Rows with the old teeth start calmly: on 1966080 steps the split record rose from 0.962840 to 0.963041 in five minutes
# on a T4 while every comb with new teeth was still climbing back. The most promising rows come first.
STARTS = ((1, 1e-3, 3e-3, 0.97, 1e3, 3e-4), (4, 6e-3, 3e-3, 0.97, 1e2, 3e-3), (1, 3e-3, 3e-3, 0.97, 3e2, 1e-3), (2, 6e-3, 3e-3, 0.97, 1e2, 3e-3),
          (1, 1e-3, 0, 0.97, 1e3, 3e-4), (4, 6e-3, 0, 0.97, 1e2, 3e-3), (1, 6e-3, 3e-3, 0.97, 1e2, 3e-3), (3, 6e-3, 3e-3, 0.97, 1e2, 3e-3))
SAME_SIZE_STARTS = ((1, 1e-3, 3e-3, 0.97, 1e3, 3e-4), (1, 3e-3, 3e-3, 0.97, 3e2, 1e-3), (2, 6e-3, 3e-3, 0.97, 1e2, 3e-3), (1, 6e-3, 3e-3, 0.97, 1e2, 3e-3),
                    (1, 1e-3, 0, 0.97, 1e3, 3e-4), (4, 6e-3, 3e-3, 0.97, 1e2, 3e-3), (1, 2e-3, 1e-3, 0.97, 1e3, 1e-3), (1, 1e-2, 1e-2, 0.97, 1e2, 3e-3))
LAST_STEP = 1e-5
PERIOD_FACTORS = tuple(1 + 0.0015 * k for k in range(-4, 5))   # the period is only known to about one part in the number of teeth
FEWEST_TEETH, FEWEST_STEPS = 16, 16      # a comb has at least so many teeth, and a tooth at least so many steps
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


def cost(a, problem):
    """Exact score turned so that smaller is better; broken rows count as infinitely bad."""
    s = exact_score(a, problem)
    s = -s if problem == "ac2" else s
    return torch.where(torch.isfinite(s) & (a.sum(-1) > 0), s, torch.full_like(s, math.inf))


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------
def perturb(u, rng, size):   # size may have one value per row
    """Multiplicative noise plus a little additive noise, with a random strength per row."""
    normal = lambda: torch.randn(u.shape, generator=rng, device=u.device, dtype=u.dtype)
    strength = size * (0.5 + 0.5 * torch.rand(len(u), 1, generator=rng, device=u.device, dtype=u.dtype))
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


def gradient(u, beta, ripple, lam, moved):
    """Gradient of log(smooth maximum of c) + 2 log(mass) - log(square of c), row by row, with four FFTs, six if whitened.

    The FFT length 2n makes c periodic with a last entry of zero, so its neighbour products are a product with `ripple`
    in frequency. `lam` is one value per row (0: plain), `moved` the size of u below which a step counts as zero."""
    n = u.shape[-1]
    a = u * u
    spectrum = torch.fft.rfft(a, n=2 * n)
    squared = spectrum * spectrum
    c = torch.fft.irfft(squared, n=2 * n)
    mass, top = a.sum(-1, keepdim=True), c.amax(-1, keepdim=True)
    size = (squared.real.square() + squared.imag.square()) * ripple
    square = (2 * size.sum(-1, keepdim=True) - size[..., :1] - size[..., -1:]) / (2 * n)
    pull = torch.fft.rfft(torch.softmax(c * (beta / top), -1) / top) - squared * (ripple * 2 / square)
    g = 2 * torch.fft.irfft(pull * spectrum.conj(), n=2 * n)[..., :n] + 2 / mass
    white = lam[:, 0] > 0
    if bool(white.any()):
        free = g[white] * ((u[white].abs() > moved[white]) | (g[white] < 0))
        weight = 1 / ((spectrum[white].real.square() + spectrum[white].imag.square()) / mass[white] ** 2 + lam[white])
        g[white] = torch.fft.irfft(torch.fft.rfft(free, n=2 * n) * weight, n=2 * n)[..., :n]
    return 2 * u * g


def descend(u, problem, seconds, first, beta, lam, inertia, look=None, look_every=300):
    """One round of Adam with a time-based schedule; first step, first sharpness, whitening and inertia have one value per row. Returns (best u of each row, steps)."""
    n = u.shape[-1]
    first, lam, inertia, blunt = (x.to(u.dtype)[:, None] for x in (first, lam, inertia, beta[0]))
    m, v = torch.zeros_like(u), torch.zeros_like(u)
    best_u, best_cost = u.clone(), cost(heights(u, problem), problem)
    ripple = (4 + 2 * torch.cos(math.pi / n * torch.arange(n + 1, device=u.device, dtype=torch.float64))).to(u.dtype)
    start, step, progress = time.time(), 0, 0.0
    looked = start
    with torch.no_grad():
        while progress < 1:
            lr = LAST_STEP + (first - LAST_STEP) * 0.5 * (1 + math.cos(math.pi * progress))
            sharpness = blunt * (beta[1] / blunt) ** progress
            for _ in range(CHECK_EVERY if u.is_cuda else CHECK_EVERY_CPU):
                step += 1
                g = torch.nan_to_num(gradient(u, sharpness, ripple, lam, 3 * lr))
                m.mul_(inertia).add_(g * (1 - inertia))
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                u = u - m.div((v / (1 - 0.999**step)).sqrt_().add_(1e-12)).mul_(lr / (1 - inertia**step))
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


def comb(a, pitches, size, rng, problem):
    """One row per pitch: the function a with so many teeth in place of each one, for the best of a few periods, and its score."""
    a = a.expand(len(pitches), -1)
    n, base = a.shape[-1], period(a)
    q = torch.tensor(pitches, device=a.device, dtype=torch.float64)[:, None]
    q = torch.minimum(q, base * (size / n) / FEWEST_STEPS).clamp_min(0.5)
    kept, costs = None, None
    for factor in PERIOD_FACTORS:
        b = repitch(a, base * factor, q, torch.zeros_like(q, dtype=torch.bool), size)
        now = cost(b, problem)
        kept = b if kept is None else torch.where((now < costs)[:, None], b, kept)
        costs = now if costs is None else torch.minimum(now, costs)
    return kept.clamp_min(0), costs.abs()


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print, save=None, save_every=300):
    if problem != "ac2":
        raise ValueError("this solver only knows ac2")
    start, device = time.time(), torch.device(device)
    gpu = device.type == "cuda"
    rng = torch.Generator(device=device).manual_seed(seed)
    best = Best(problem, log, save)
    note = lambda **e: (best.history.append({"t": round(time.time() - start, 1), **e}), log(best.history[-1]))
    if warm_start is None:   # only for tests: this solver refines a function
        warm_start = np.random.default_rng(seed).random(START_CPU) ** 4
    a = np.maximum(np.asarray(warm_start, dtype=float), 0)
    if not gpu and len(a) > START_CPU:
        a = a[: len(a) // START_CPU * START_CPU].reshape(START_CPU, -1).mean(1)
    a, size = torch.tensor(a[None] / a.max(), device=device), SIZE if gpu else SIZE_CPU
    best.offer(rescale(a.sqrt()), "warm start", 0)
    starts = STARTS if a.shape[-1] < size else SAME_SIZE_STARTS
    column = lambda k, rows: torch.tensor([float(s[k]) for s in starts[:rows]], device=device, dtype=torch.float64)
    total, u = 0, None
    for i, (share, rows, low, high, blunt, sharp, double) in enumerate(ROUNDS):
        last = i == len(ROUNDS) - 1
        seconds = max(0.0, time_budget_sec - (time.time() - start)) * (1 if last else share / sum(r[0] for r in ROUNDS[i:]))
        rows = rows if gpu else min(rows, 4)
        if u is None:
            rows = min(rows, len(starts))
            b, raw = comb(a, [s[0] for s in starts[:rows]], size, rng, problem)
            first, lam, inertia, blunt, noise = (column(k, rows) for k in (1, 2, 3, 4, 5))
            u = rescale(perturb(rescale(b.sqrt()), rng, noise[:, None]))
            names = [[s[0], *s[1:4], round(float(x), 5)] for s, x in zip(starts, raw)]          # teeth, first step, whitening, inertia, score before
            del b
        else:
            order = costs.argsort()[:rows]
            u, lam, inertia, names = u[order], lam[order], inertia[order], [names[int(k)] for k in order]
            first = low * (high / low) ** torch.linspace(0, 1, len(u), device=device, dtype=torch.float64)
            blunt = torch.full_like(first, blunt)
        u = u.double() if double else u.float()
        torch.cuda.empty_cache() if gpu else None
        look = lambda y, k: best.offer(y, f"round {i + 1} so far", k)
        u, steps = descend(u, problem, seconds, first, (blunt, sharp), lam, inertia, look, save_every)
        total += steps
        u = u.double()
        costs = torch.cat([cost(heights(x[None], problem), problem) for x in u])
        best.offer(u, f"round {i + 1}", steps)
        note(stage="race", round=i + 1, steps=steps, rows=[[*names[int(k)], round(float(first[k]), 5), round(abs(float(costs[k])), 7)] for k in costs.argsort()],
             memory_mb=torch.cuda.max_memory_allocated() // 2**20 if gpu else 0)
    vector = best.vector / np.abs(best.vector).max()
    vector[vector < 1e-12] = 0.0
    return {"vector": vector, "score": abs(best.cost), "n": len(vector), "steps": total, "history": best.history, "seconds": round(time.time() - start, 1)}
