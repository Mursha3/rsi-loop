"""EVOLVABLE solver: step functions for the autocorrelation inequalities, on one GPU.

    run_search(problem, time_budget_sec, seed, device, warm_start=None) -> dict

Coarse to fine: a large batch of candidates is optimised on a short grid with Adam, the best
ones are split onto a grid twice as fine (which leaves the function, and so its score,
unchanged), perturbed and optimised again. Each grid gets one long annealing that starts with
large steps: restarts with large steps would destroy what the round before has found, and
small steps would keep a finer grid in the local optimum of the coarser one. The last share of the
time polishes the best few in float64.

New pieces: good functions consist of many narrow pieces, and splitting a step into two equal halves
only cuts old pieces up. So on fine grids half of the candidates move mass between the two halves of
every step, by a random share of up to all of it. That leaves the coarse shape as it was and gives
the annealing finer pieces to work with. The other half is split almost evenly, for comparison.
 Convolutions are batched, zero-padded FFTs.

max(f*f) is not smooth, so it is replaced by a log-sum-exp whose sharpness BETA grows during
every round. Heights are u^2 for ac1 and ac2, which keeps them non-negative without
penalties, and u itself for ac3.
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

ROUNDS = 1                 # per grid size; between rounds the worst half is replaced
LEARNING_RATE = (1e-1, 3e-4)   # start and end of a round (heights u are of order 1)
LEVEL_DECAY = 0.7              # the first step size shrinks by this factor per grid
BETA = (30.0, 3e4)             # sharpness of the smooth maximum, start and end of a round
NOISE = 1.0                    # relative size of the perturbation of copied candidates
# On fine grids the inherited solution is good: one long annealing with moderate steps, hardly any
# noise and few rows improves it, while the large steps of the coarse grids destroy it.
FINE_SIZE = 4096
FINE_LEARNING_RATE, FINE_BETA, FINE_NOISE = (1e-2, 1e-5), (1e2, 1e5), 0.03
MOVED = (0.1, 1.0)             # range of the share of its mass that a step moves from one half to the other
FEW_ROWS_SIZE, FEW_ROWS_SHARE = 8192, 0.25   # from this grid on, this share of the cells
CHECK_EVERY = 25               # steps between looks at the clock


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

    def __init__(self, problem, log):
        self.problem, self.log = problem, log
        self.cost, self.vector, self.start, self.history = math.inf, None, time.time(), []

    def offer(self, u, stage, steps, moved=None):
        a = heights(u, self.problem).double()
        costs = cost(a, self.problem)
        k = int(costs.argmin())
        if float(costs[k]) < self.cost:
            self.cost, self.vector = float(costs[k]), a[k].cpu().numpy().copy()
        entry = {"t": round(time.time() - self.start, 1), "stage": stage, "n": u.shape[-1], "batch": len(u), "steps": steps,
                 "stage_best": abs(float(costs[k])), "best": abs(self.cost), "median": abs(float(costs.median())),
                 "pieces": int(((a[k, 1:] > 0.01 * a[k].mean()) & (a[k, :-1] <= 0.01 * a[k].mean())).sum())}
        if moved is not None:  # which way of splitting won: [share of mass moved, score], best first
            entry["split"] = [[round(float(moved[i]), 3), round(abs(float(costs[i])), 6)] for i in costs.argsort()[:12]]
            entry["even_best"], entry["pieces_best"] = (abs(float(costs[part].min())) for part in (moved == 0, moved > 0))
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


def descend(u, problem, seconds, learning_rate, beta):
    """One round of Adam with a time-based schedule. Returns (best u of each row, steps)."""
    n = u.shape[-1]
    m, v = torch.zeros_like(u), torch.zeros_like(u)
    best_u, best_cost = u.clone(), cost(heights(u, problem), problem)
    ripple = 4 + 2 * torch.cos(math.pi / n * torch.arange(n + 1, device=u.device, dtype=u.dtype))
    start, step, progress = time.time(), 0, 0.0
    with torch.no_grad():
        while progress < 1:
            lr = learning_rate[1] + (learning_rate[0] - learning_rate[1]) * 0.5 * (1 + math.cos(math.pi * progress))
            sharpness = beta[0] * (beta[1] / beta[0]) ** progress
            for _ in range(CHECK_EVERY):
                step += 1
                g = torch.nan_to_num(gradient(u, problem, sharpness, ripple))
                m.lerp_(g, 0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                u = torch.addcdiv(u, m, (v / (1 - 0.999**step)).sqrt_().add_(1e-12), value=-lr / (1 - 0.9**step))
            u = rescale(u)
            now = cost(heights(u, problem), problem)
            improved = now < best_cost
            best_cost = torch.where(improved, now, best_cost)
            best_u = torch.where(improved[:, None], u, best_u)
            float(best_cost.min())  # waits for the GPU, so the clock is honest
            progress = (time.time() - start) / max(seconds, 1e-9)
    return best_u, step


def split(u, problem, batch, rng):
    """Rows for the grid twice as fine, and the share of mass that each one moved within its steps.

    The best half of the rows are split almost evenly; the others are the same ancestors with new pieces."""
    order = cost(heights(u, problem), problem).argsort()
    ancestors = u[order[torch.arange(batch // 2, device=u.device) % len(u)]]
    even = rescale(perturb(ancestors.repeat_interleave(2, -1), rng, FINE_NOISE))
    rand = lambda *shape: torch.rand(*shape, generator=rng, device=u.device, dtype=u.dtype)
    moved = MOVED[0] * (MOVED[1] / MOVED[0]) ** rand(len(ancestors), 1)
    share = moved * (2 * rand(*ancestors.shape) - 1).sign()
    a = heights(ancestors, problem)
    pieces = torch.stack([a * (1 + share), a * (1 - share)], -1).flatten(-2)
    pieces = pieces if problem == "ac3" else pieces.clamp_min(0).sqrt()
    return torch.cat([even, rescale(perturb(pieces, rng, 0.3 * FINE_NOISE))]), torch.cat([0 * moved, moved])[:, 0]


def refill(u, problem, batch, rng, size):
    """Keep the best half of `batch`, fill the rest with perturbed copies of it."""
    order = cost(heights(u, problem), problem).argsort()
    keep = u[order[: max(1, min(len(u), batch // 2))]]
    copies = keep[torch.randint(len(keep), (batch - len(keep),), generator=rng, device=u.device)]
    return torch.cat([keep, rescale(perturb(copies, rng, size))])


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print):
    start = time.time()
    device = torch.device(device)
    cells = CELLS_GPU if device.type == "cuda" else CELLS_CPU
    rng = torch.Generator(device=device).manual_seed(seed)
    best = Best(problem, log)
    batch_for = lambda n: max(4, min(MAX_BATCH, int(cells * (FEW_ROWS_SHARE if n >= FEW_ROWS_SIZE else 1)) // n))
    noise_for = lambda n: FINE_NOISE if n >= FINE_SIZE else 0.3 * NOISE

    if warm_start is None:
        sizes, weights = list(SIZES), list(SIZE_WEIGHTS)
        u = rescale(initial(batch_for(sizes[0]), sizes[0], problem, rng))
    else:
        a = torch.tensor(np.asarray(warm_start), dtype=torch.float64, device=device)
        a = a / a.abs().mean()
        u = rescale((a if problem == "ac3" else a.sqrt())[None])
        best.offer(u, "warm start", 0)
        sizes, weights = [len(a), 2 * len(a)], [1, 1]
        u = refill(u.float(), problem, batch_for(sizes[0]), rng, noise_for(sizes[0]))
    # On a slow machine or a short budget, stop at a grid that still gets enough steps.
    search_time = time_budget_sec * (1 - POLISH_SHARE)
    if device.type != "cuda" and warm_start is None:
        sizes, weights = sizes[:3], weights[:3]

    total = 0
    for k, (n, weight) in enumerate(zip(sizes, weights)):
        moved = None
        if u.shape[-1] != n:
            if n >= FINE_SIZE and n == 2 * u.shape[-1]:
                u, moved = split(u, problem, batch_for(n), rng)
            else:
                u, moved = refill(u.repeat_interleave(n // u.shape[-1], -1), problem, batch_for(n), rng, noise_for(n)), None
        seconds = search_time * weight / sum(weights) / ROUNDS
        for r in range(ROUNDS):
            fraction = LEVEL_DECAY**k  # smaller steps on finer grids, they start close
            rates = (max(LEARNING_RATE[0] * fraction, 10 * LEARNING_RATE[1]) * 0.6**r, LEARNING_RATE[1])
            fine = n >= FINE_SIZE
            u, steps = descend(u, problem, seconds, FINE_LEARNING_RATE if fine else rates, FINE_BETA if fine else BETA)
            total += steps
            best.offer(u, "search", steps, moved)
            if r < ROUNDS - 1:
                u = refill(u, problem, batch_for(n), rng, NOISE * 0.5**r)

    order = cost(heights(u, problem), problem).argsort()[:POLISH_BATCH]
    left = lambda: time_budget_sec - (time.time() - start)
    u = u[order].double()
    for share, rate, beta in ((0.5, 1e-3, (1e3, 1e5)), (1.0, 1e-4, (1e4, 1e6))):
        u, steps = descend(u, problem, max(0.0, left() * share), (rate, rate * 0.01), beta)
        total += steps
        best.offer(u, "polish", steps)

    vector = best.vector / np.abs(best.vector).max()
    vector[np.abs(vector) < 1e-15] = 0.0  # keeps the exact check fast
    return {"vector": vector, "score": abs(best.cost), "n": len(vector), "steps": total, "history": best.history,
            "seconds": round(time.time() - start, 1)}
