"""EVOLVABLE solver for ac2: a layout with a comb for each block leaves the sheet and becomes a function of two million steps.

    run_search(problem, time_budget_sec, seed, device, warm_start, log, save, save_every) -> dict

ac2_29_two_combs finds layouts a[position, phase] whose rows behind CUT (the right block) have a tooth period of their
own. With SHEET = [positions, phases] the warm start is such a sheet, written row after row. Every row of the first round
rolls it out with its own numbers of teeth, left and right; then the functions race as in ac2_20_race: whitened gradient,
inertia 0.97, every round anneals its rows and the best ones go on. Without SHEET the warm start is an ordinary function.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

SIZE, SIZE_CPU, START_CPU = 1966080, 12288, 6144
# share of the time, rows, range of the first step, sharpness of the maximum, double precision
ROUNDS = ((0.55, 4, None, None, None, 1e5, False),   # first steps and first sharpness from the table of starts
          (0.33, 2, 2e-3, 3e-3, 1e3, 2e5, False),
          (0.12, 1, 2e-4, 2e-4, 3e3, 1e6, False))
# rows of the first round: new teeth per old tooth, first step, whitening at the start (0 is none) and at the end, inertia, first sharpness, noise.
# Rows with the old teeth start calmly: on 1966080 steps the split record rose from 0.962840 to 0.963041 in five minutes
# on a T4 while every comb with new teeth was still climbing back. The most promising rows come first.
# On a T4 the whitened comb with twice the teeth reached 0.963420 from 0.963058 in five minutes; without whitening 0.9619.
STARTS = ((2, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3), (1, 3e-3, 3e-3, 3e-4, 0.97, 3e2, 1e-3), (3, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3), (4, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3),
          (2, 1e-2, 1e-2, 3e-4, 0.97, 1e2, 3e-3), (2, 4e-3, 1e-3, 1e-4, 0.97, 1e2, 3e-3), (1, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3), (2.5, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3))
SAME_SIZE_STARTS = STARTS
SHEET = None                            # [positions, phases] if the warm start is a sheet
# rows of the first round for a sheet: teeth (divisors of SIZE), mixed between rows, then as above from the first step on
CUT = 0.75                              # part of the length where the right block begins, as in the search
SHEET_STARTS = (([2063.7, 5807.7], True, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3), ([2781.9, 5807.7], True, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3),
                ([1531.3, 4111.3], True, 6e-3, 3e-3, 3e-4, 0.97, 1e2, 3e-3), ([2063.7, 4111.3], True, 2e-3, 3e-3, 3e-4, 0.97, 3e2, 1e-3))   # teeth per length, left and right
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
    first, lam, lam_end, inertia, blunt = (x.to(u.dtype)[:, None] for x in (first, *lam, inertia, beta[0]))
    m, v = torch.zeros_like(u), torch.zeros_like(u)
    best_u, best_cost = u.clone(), cost(heights(u, problem), problem)
    ripple = (4 + 2 * torch.cos(math.pi / n * torch.arange(n + 1, device=u.device, dtype=torch.float64))).to(u.dtype)
    start, step, progress = time.time(), 0, 0.0
    looked = start
    with torch.no_grad():
        while progress < 1:
            lr = LAST_STEP + (first - LAST_STEP) * 0.5 * (1 + math.cos(math.pi * progress))
            sharpness = blunt * (beta[1] / blunt) ** progress
            white = torch.where(lam > 0, lam * (lam_end / lam.clamp_min(1e-30)) ** progress, lam)
            for _ in range(CHECK_EVERY if u.is_cuda else CHECK_EVERY_CPU):
                step += 1
                g = torch.nan_to_num(gradient(u, sharpness, ripple, white, 3 * lr))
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


def roll_out(a, teeth, size):
    """The sheet a[x, th] as a comb of so many teeth (any number) on `size` steps: exact averages along th, rows mixed by distance."""
    p, q = a.shape
    left = torch.nn.functional.pad(a.cumsum(1), (1, 0))
    i = torch.arange(size, device=a.device, dtype=torch.float64)
    x = ((i + 0.5) / size * p - 0.5).clamp(0, p - 1)
    k = x.long().clamp(max=p - 2)

    def mass(row, y):                                           # integral of a row up to phase y, in cells
        turns = torch.floor(y / q)
        y = y - turns * q
        c = y.long().clamp(max=q - 1)
        return turns * left[row, q] + torch.lerp(left[row, c], left[row, c + 1], y - c)

    lo, hi = i * teeth / size * q, (i + 1) * teeth / size * q
    height = lambda row: (mass(row, hi) - mass(row, lo)) / (hi - lo)
    return torch.lerp(height(k), height(k + 1), x - k)



def two_combs(sheet, teeth, size):
    """The left block with teeth[0], the right one with teeth[1] teeth per length."""
    edge = round(size * CUT)
    return torch.cat([roll_out(sheet, teeth[0], size)[:edge], roll_out(sheet, teeth[1], size)[edge:]])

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
    if not gpu and len(a) > START_CPU and not SHEET:
        a = a[: len(a) // START_CPU * START_CPU].reshape(START_CPU, -1).mean(1)
    a, size = torch.tensor(a[None] / a.max(), device=device), SIZE if gpu else SIZE_CPU
    best.offer(rescale(a.sqrt()), "warm start", 0)
    starts = [(q, True, *rest) for q, *rest in (STARTS if a.shape[-1] < size else SAME_SIZE_STARTS)]
    if SHEET:
        sheet = a.view(SHEET[0], SHEET[1])
        starts = [r for r in SHEET_STARTS if gpu] or [([k / 16 for k in teeth], *rest) for teeth, *rest in SHEET_STARTS]
    column = lambda k, rows: torch.tensor([float(s[k]) for s in starts[:rows]], device=device, dtype=torch.float64)
    total, u = 0, None
    for i, (share, rows, low, high, blunt, sharp, double) in enumerate(ROUNDS):
        last = i == len(ROUNDS) - 1
        seconds = max(0.0, time_budget_sec - (time.time() - start)) * (1 if last else share / sum(r[0] for r in ROUNDS[i:]))
        rows = rows if gpu else min(rows, 4)
        if u is None:
            rows = min(rows, len(starts))
            if SHEET:
                b = torch.stack([two_combs(sheet, r[0], size) for r in starts[:rows]]).clamp_min(0)
                raw = torch.cat([cost(x[None], problem) for x in b]).abs()
            else:
                b, raw = comb(a, [s[0] for s in starts[:rows]], size, rng, problem)
            first, lam, lam_end, inertia, blunt, noise = (column(k, rows) for k in (2, 3, 4, 5, 6, 7))
            u = rescale(perturb(rescale(b.sqrt()), rng, noise[:, None]))
            names = [[*s[:5], round(float(x), 5)] for s, x in zip(starts, raw)]          # teeth, mixed, first step, whitening, score before
            del b
        else:
            order = costs.argsort()[:rows]
            u, lam, lam_end, inertia, names = u[order], (lam * lam_end).sqrt()[order], lam_end[order], inertia[order], [names[int(k)] for k in order]
            first = low * (high / low) ** torch.linspace(0, 1, len(u), device=device, dtype=torch.float64)
            blunt = torch.full_like(first, blunt)
        u = u.double() if double else u.float()
        torch.cuda.empty_cache() if gpu else None
        look = lambda y, k: best.offer(y, f"round {i + 1} so far", k)
        u, steps = descend(u, problem, seconds, first, (blunt, sharp), (lam, lam_end), inertia, look, save_every)
        total += steps
        u = u.double()
        costs = torch.cat([cost(heights(x[None], problem), problem) for x in u])
        best.offer(u, f"round {i + 1}", steps)
        note(stage="race", round=i + 1, steps=steps, rows=[[*names[int(k)], round(float(first[k]), 5), round(abs(float(costs[k])), 7)] for k in costs.argsort()],
             memory_mb=torch.cuda.max_memory_allocated() // 2**20 if gpu else 0)
    vector = best.vector / np.abs(best.vector).max()
    vector[vector < 1e-12] = 0.0
    return {"vector": vector, "score": abs(best.cost), "n": len(vector), "steps": total, "history": best.history, "seconds": round(time.time() - start, 1)}
