"""EVOLVABLE solver: step functions for the autocorrelation inequalities, on one GPU.

    run_search(problem, time_budget_sec, seed, device, warm_start=None) -> dict

Coarse to fine: a large batch of candidates is optimised on a short grid with Adam, the best
ones are split onto a grid twice as fine (which leaves the function, and so its score,
unchanged), perturbed and optimised again. Each grid gets one long annealing that starts with
large steps: restarts with large steps would destroy what the round before has found, and
small steps would keep a finer grid in the local optimum of the coarser one. The last share of the
time polishes the best few in float64.

Re-pitching: by Parseval the ac2 score is a sum of |f^|^4 over the frequencies. Good functions are a smooth
envelope times a comb of regular teeth, and the lines of the comb carry what the envelope cannot reach. The
score of the envelope is soon exhausted; what remains is lost at the edges of the teeth, and there is less of
that the finer the comb. But splitting steps never changes the frequency of the comb: it stays the one that a
grid of a few hundred steps happened to find, and gradients cannot change it either, because every tooth would
have to move at once. So on fine grids the candidates get new combs: `repitch` reads the function as height
F(envelope position, phase within the period) and writes it with q times as many teeth and the same envelope.
Several q compete on every grid, q = 1 (plain splitting) among them, and the annealing decides.

With a warm start and an even seed the search starts from that function; every other search starts from noise.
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

LEARNING_RATE = (1e-1, 3e-4)   # start and end of a round (heights u are of order 1)
LEVEL_DECAY = 0.7              # the first step size shrinks by this factor per grid
BETA = (30.0, 3e4)             # sharpness of the smooth maximum, start and end of a round
NOISE = 1.0                    # relative size of the perturbation of copied candidates
# On fine grids the inherited solution is good: one long annealing with moderate steps, hardly any
# noise and few rows improves it, while the large steps of the coarse grids destroy it.
FINE_SIZE = 4096
FINE_LEARNING_RATE, FINE_BETA, FINE_NOISE = (1e-2, 1e-5), (1e2, 1e5), 0.03
FINE_FIRST_STEPS = (3e-3, 1.5e-2)   # range of the first step size, one per row
PITCHES = (1, 2, 1.5, 3)       # new teeth per old tooth, dealt out to the rows of a finer grid
SCREENED = (1, 2, 3, 4, 5, 6, 8, 12)   # the same for the first round after a warm start
PERIOD_FACTORS = tuple(1 + 0.0015 * k for k in range(-4, 5))   # the period is only known to about one part in the number of teeth
FEWEST_TEETH, FEWEST_STEPS = 16, 16    # a comb has at least so many teeth, and a tooth at least so many steps
PARENTS = 4                    # rows that are passed on to the next grid
WARM_ROUNDS = ((1, 12, 3, SCREENED), (1, 4, 4, (1,)), (1.5, 4, 3, PITCHES))   # (steps relative to the warm start, rows, weight, pitches)
MAX_STEPS = 98304              # the judge takes at most 100000 steps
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

    def __init__(self, problem, log):
        self.problem, self.log = problem, log
        self.cost, self.vector, self.start, self.history = math.inf, None, time.time(), []

    def offer(self, u, stage, steps, deal=None):
        a = heights(u, self.problem).double()
        costs = cost(a, self.problem)
        k = int(costs.argmin())
        if float(costs[k]) < self.cost:
            self.cost, self.vector = float(costs[k]), a[k].cpu().numpy().copy()
        entry = {"t": round(time.time() - self.start, 1), "stage": stage, "n": u.shape[-1], "batch": len(u), "steps": steps,
                 "stage_best": abs(float(costs[k])), "best": abs(self.cost), "median": abs(float(costs.median())),
                 "pieces": int(((a[k, 1:] > 0.01 * a[k].mean()) & (a[k, :-1] <= 0.01 * a[k].mean())).sum()),
                 "teeth": round(u.shape[-1] / float(period(a[k : k + 1])), 1)}
        if deal is not None:   # which comb won: [q, nearest, first step size, score at the start, score now], best first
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


def descend(u, problem, seconds, learning_rate, beta):   # the first learning rate may be a column, one per row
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
    q = torch.minimum(q, base * (size / n) / FEWEST_STEPS).clamp_min(1)
    nearest = (rows >= len(pitches))[:, None] & (torch.rand(batch, 1, generator=rng, device=device) < 0.5) & (q > 1)
    kept, costs = None, None
    for factor in PERIOD_FACTORS:
        a = repitch(parents, base * factor, q, nearest, size)
        now = cost(a, problem)
        kept = a if kept is None else torch.where((now < costs)[:, None], a, kept)
        costs = now if costs is None else torch.minimum(now, costs)
    lifted = rescale(kept if problem == "ac3" else kept.clamp_min(0).sqrt()).to(u.dtype)
    lifted = torch.cat([lifted[:1], rescale(perturb(lifted[1:], rng, FINE_NOISE))])
    low, high = FINE_FIRST_STEPS
    first = low * (high / low) ** torch.rand(batch, 1, generator=rng, device=device, dtype=u.dtype)
    return lifted, (q[:, 0], nearest[:, 0].double(), first[:, 0], costs.abs())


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

    if warm_start is None or seed % 2:
        rounds = [(n, batch_for(n), weight, PITCHES) for n, weight in zip(SIZES, SIZE_WEIGHTS)]
        if device.type != "cuda":   # a slow machine only gets the first grids, the last of them with new combs
            rounds = rounds[:3] + [(FINE_SIZE, 4, 1, PITCHES)]
        u = rescale(initial(rounds[0][1], rounds[0][0], problem, rng))
    else:
        a = torch.tensor(np.asarray(warm_start), dtype=torch.float64, device=device)[None]
        u = rescale(a if problem == "ac3" else a.sqrt())
        best.offer(u, "warm start", 0)
        rounds = [(min(int(factor * a.shape[-1]), MAX_STEPS), rows if device.type == "cuda" else 2, weight, pitches) for factor, rows, weight, pitches in WARM_ROUNDS]
        u = u.float()
    search_time = time_budget_sec * (1 - POLISH_SHARE)

    total, finalists, record = 0, u, math.inf
    for k, (n, batch, weight, pitches) in enumerate(rounds):
        seconds, deal = search_time * weight / sum(r[2] for r in rounds), None
        if n >= FINE_SIZE:
            u, deal = lift(u, problem, batch, n, pitches, rng)
            rates, sharpness = (deal[2][:, None], FINE_LEARNING_RATE[1]), FINE_BETA
        else:
            if u.shape[-1] != n:
                u = refill(u.repeat_interleave(n // u.shape[-1], -1), problem, batch, rng, noise_for(n))
            rates, sharpness = (max(LEARNING_RATE[0] * LEVEL_DECAY**k, 10 * LEARNING_RATE[1]), LEARNING_RATE[1]), BETA
        u, steps = descend(u, problem, seconds, rates, sharpness)
        total += steps
        best.offer(u, "search", steps, deal)
        now = float(cost(heights(u, problem).double(), problem).min())
        if now < record:   # the polish goes to the best grid, which need not be the last one
            finalists, record = u, now

    u = finalists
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
