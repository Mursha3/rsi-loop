"""EVOLVABLE solver: improves a finished step function on a ladder of grids, on one GPU (ac1 and ac3).

    run_search(problem, time_budget_sec, seed, device, warm_start=None, save=None) -> dict

One cycle: the start is averaged down to a coarse grid, where a change and the way back to a local
optimum take only seconds, and changed hundreds of times. Then every step is split in two, which
leaves the score unchanged, the new freedom is used by the exact local solver, and the changes go on.
The best function seen so far takes over on every grid where it is ahead.

Blocks: a long search can be cut into blocks. The best function is all a block hands to the next
one, as its warm start, and save receives it every few minutes.

Shifts: good functions have a few sharp peaks, like 1 / sqrt(distance) on one side. All 16 highest peaks of
our ac3 record stood exactly on edges of the grid of 1024 steps, although it had 32768: splitting never moves
a peak, a peak between two edges is worse than on either of them, and independent noise cannot move all the
heights around it at once. So one kind of change moves peaks by whole steps of the present grid, alone or in
groups, with everything around them, and stretches what lies between (`shifted`). A solve takes seconds and a
convolution almost nothing, so hundreds of random shifts are ranked first: by the average of c with the
multipliers of the present optimum as weights, which is a lower bound for the score of the shifted function,
or by its maximum. Only the first one is solved. Noise and shifts compete; the kind with the largest gain per
second is used most.

How it fits on a T4: the solver works on one function at a time and assembles the lower triangle of
the Hessian in slices. A Cholesky factor in float32, 4 times faster than in float64 for the whole
step, is only the preconditioner of a conjugate gradient method whose products with the exact
Hessian use float64 FFTs. Negative curvature found on the way raises the shift of the diagonal.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

BASE_GPU, BASE_CPU = 2048, 64       # coarsest grid of the cycle
GRID_GPU, GRID_CPU = 16384, 256     # finest grid
START_N, START_SHARE = 64, 0.15     # only without a warm start: a short Adam search on this grid
LEVEL_WEIGHTS = (22, 30, 27, 21)    # share of the time for each grid
DOUBLE_N = 16384                    # up to this grid float64 factors fit into memory
SINGLE_LOSS = 1e-5                  # float32 factors are used unless they reach less than half of the gain of float64 on the first grid, minus this
CHECK_DOUBLE = True                 # try float64 factors once on the first grid; False where float32 is known to be enough
SLICE_CELLS = 2**23                 # cells of the Hessian assembled at once
MU_SPLIT = 2e-7                     # first barrier after a split at N = 256, scaled by 256 / N
MU_HOP = (5e-7, 2e-4)               # range of the first barrier of a hop, scaled in the same way
MU_END, MU_FINAL = 1e-9, 1e-13      # last barrier of a hop (scaled) and of the final polish
STAGES, FACTOR, PATIENCE = 8, 4, 12 # most barrier values per solve, their usual ratio, and most Newton steps for each
CONVERGED = 0.3                     # squared Newton decrement, relative to the barrier, that ends a stage
CG_STEPS, CG_TOLERANCE = 60, 1e-3
NOISE = (0.002, 0.3)                # range of the relative perturbation of a hop
ARMS = (("all", 5), ("all", 12), ("window", 5), ("window", 12), ("bound", 12), ("maximum", 12))   # kinds of changes, patience; the last two shift peaks
MU_SHIFT = (5e-7, 2e-5)             # range of the first barrier after a shift
PEAKS, APART, SHARP = 24, 400, 3.0  # most peaks, at least 1 / APART of the length apart, and so many times the mean height
FARTHEST = 512                      # peaks move by up to 1 / FARTHEST of the length
SHIFTS_GPU, SHIFTS_CPU = 768, 32    # random shifts ranked per solve
EXPLORE, MEMORY = 0.25, 0.7
POLISH_SHARE = 0.06


# --------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------
def convolve(x, y=None):
    m = 2 * x.shape[-1]
    fx = torch.fft.rfft(x, n=m)
    fy = fx if y is None else torch.fft.rfft(y, n=m)
    return torch.fft.irfft(fx * fy, n=m)[..., : m - 1]


def cost(x):
    """The judge's score of ac1 and ac3."""
    return 2 * x.shape[-1] * convolve(x).amax(-1) / x.sum(-1) ** 2


def starts(problem, batch, n, seconds, rng):
    """The best result of a batch of short Adam searches."""
    rand = lambda *shape: torch.rand(*shape, generator=rng, device=rng.device, dtype=torch.float64)
    u = (rand(batch, n) * (rand(batch, n) < 0.1 + 0.9 * rand(batch, 1)) + 0.05 * rand(batch, n)).sqrt()
    heights = (lambda u: u) if problem == "ac3" else (lambda u: u * u)
    m, v = torch.zeros_like(u), torch.zeros_like(u)
    begin, step, progress = time.time(), 0, 0.0
    while progress < 1:
        rate, beta = 3e-4 + 0.05 * (1 + math.cos(math.pi * progress)), 30.0 * 1000**progress
        for _ in range(10):
            step += 1
            u = u.detach().requires_grad_(True)
            x = heights(u)
            c = convolve(x)
            top = c.detach().amax(-1, keepdim=True)
            loss = top[..., 0].log() + torch.logsumexp(beta * (c / top - 1), -1) / beta - 2 * x.sum(-1).abs().log()
            (g,) = torch.autograd.grad(loss.sum(), u)
            with torch.no_grad():
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                u = u - rate * (m / (1 - 0.9**step)) / ((v / (1 - 0.999**step)).sqrt() + 1e-12)
        with torch.no_grad():
            u = u / u.square().mean(-1, keepdim=True).sqrt()
            float(u[0, 0])  # waits for the GPU, so the clock is honest
        progress = (time.time() - begin) / max(seconds, 1e-9)
    x = heights(u)
    return x[int(torch.nan_to_num(cost(x), nan=math.inf).argmin())], step


# --------------------------------------------------------------------------
# Newton system of one function
# --------------------------------------------------------------------------
def pull(w, x):
    """2 sum_j w[i + j] x[j], the gradient of sum(w * (x*x))."""
    m = 2 * len(x)
    return 2 * torch.fft.irfft(torch.fft.rfft(w, n=m) * torch.fft.rfft(x, n=m).conj(), n=m)[: len(x)]


class System:
    """Solves H dx = -g for H = J' diag(d) J + 2 h[i + j] + constant + diag(extra), J = d(x*x)/dx."""

    def __init__(self, n, device, single):
        self.n, self.single = n, single
        self.rows = max(1, min(n, SLICE_CELLS // n))
        self.store = torch.zeros(n + self.rows, n, device=device, dtype=torch.float32 if single else torch.float64)
        self.shift, self.spare = 0.0, 1e-6 if single else 0.0   # shift of H itself, and of the float32 factor only
        self.hold = 0       # solves before the shift is lowered again
        self.products = self.factors = 0
        self.multipliers = None   # weights of the constraints at the end of the last solve

    def assemble(self, x, d, h, constant):
        """Lower triangle of H without its extra diagonal. Entry (i + l, i) of J'DJ is 4 sum_m x[m] x[m - l] d[m + i]."""
        n, store = self.n, self.store.zero_()
        windows = torch.cat([x.new_zeros(n - 1), x]).unfold(0, n, 1)
        spectrum = torch.fft.rfft(d, n=2 * n)
        for low in range(0, n, self.rows):
            high = min(n, low + self.rows)
            part = torch.fft.rfft(windows[n - high : n - low].flip(0) * x, n=2 * n).conj_physical_().mul_(spectrum)
            part = torch.fft.irfft(part, n=2 * n)[:, : n - low]
            # The view runs along the diagonals; what falls below row n ends in the spare rows of the store.
            store.as_strided((high - low, n - low), (n, n + 1), low * n).copy_(part.mul_(4))
        H = store[:n]
        return H.add_(h.to(H.dtype).unfold(0, n, 1), alpha=2).add_(constant)

    def direction(self, x, g, d, h, constant, extra):
        H = self.assemble(x, d, h, constant)
        diagonal = H.diagonal()
        if extra is not None:
            diagonal.add_(extra.to(H.dtype))
        scale = diagonal.double().abs().clamp_min(1e-30).rsqrt()
        H.mul_(scale.to(H.dtype)[:, None]).mul_(scale.to(H.dtype))
        keep = diagonal.clone()

        def times(p):
            v = scale * p
            y = pull(2 * d * convolve(x, v), x) + pull(h, v) + constant * v.sum()
            return scale * (y if extra is None else y + extra * v) + self.shift * p

        y = None
        for attempt in range(25):
            diagonal.copy_(keep + (self.shift + self.spare))
            L, info = torch.linalg.cholesky_ex(H)
            self.factors += 1
            if int(info) == 0:
                y = self.conjugate(L, -scale * g, times) if self.single else self.back(L, -scale * g)
                if y is not None:
                    break
                self.shift = max(4 * self.shift, 1e-5)
            elif self.single and self.spare < 3e-5:
                self.spare *= 4
            else:
                self.shift = max(4 * self.shift, 1e-5 if self.single else 1e-8)
            del L
        if attempt:  # lowering a shift that is needed costs a second factor, so it is not tried every time
            self.hold = 2
        elif self.hold:
            self.hold -= 1
        else:
            self.shift = self.shift / 4 if self.shift > 1e-9 else 0.0
            if self.single:
                self.spare = max(self.spare / 2, 1e-6)
        return torch.zeros_like(x) if y is None else scale * y

    @staticmethod
    def back(L, b):
        size = b.abs().max().clamp_min(1e-300)
        half = torch.linalg.solve_triangular(L, (b / size).to(L.dtype)[:, None], upper=False)
        return size * torch.linalg.solve_triangular(L.mT, half, upper=True)[:, 0].double()

    def conjugate(self, L, b, times):
        """Preconditioned conjugate gradients; None if the matrix is not positive definite."""
        y, r = torch.zeros_like(b), b.clone()
        w = self.back(L, r)
        p, rho = w, float(r @ w)
        goal = CG_TOLERANCE**2 * rho
        for _ in range(CG_STEPS):
            q = times(p)
            self.products += 1
            curve = float(p @ q)
            if not curve > 0:
                return None
            y += rho / curve * p
            r -= rho / curve * q
            w = self.back(L, r)
            new = float(r @ w)
            if not new > goal:
                break
            p, rho = w + new / rho * p, new
        return y


# --------------------------------------------------------------------------
# Interior point Newton method
# --------------------------------------------------------------------------
def merit(x, mu, signed):
    slack = 1 - convolve(x)
    if float(slack.min()) <= 0 or not signed and float(x.min()) <= 0:
        return math.inf
    value = -2 * x.sum().abs().log() - mu * slack.log().sum()
    value = float(value if signed else value - mu * x.log().sum())
    return value if math.isfinite(value) else math.inf


def newton(x, signed, mu, mu_end, deadline, system, patience=PATIENCE):
    """Local optimum near x under c = x*x <= 1 (and x >= 0 if not signed). Returns (x, cost, steps)."""
    n = len(x)
    if not signed:
        x = torch.maximum(x, 1e-4 * x.mean())
    x = x * ((1 - min(mu * n, 0.05)) / convolve(x).max()).sqrt()
    best_x, best_cost = x, float(cost(x))
    slack = 1 - convolve(x)
    lam, z = mu / slack, None if signed else mu / x
    ratio = (mu_end / mu) ** (1 / min(STAGES - 1, max(2, math.ceil(math.log(mu / mu_end) / math.log(FACTOR)))))
    steps = waited = 0
    while True:
        steps, waited = steps + 1, waited + 1
        total = x.sum()
        g = pull(mu / slack, x) - 2 / total
        if not signed:
            g = g - mu / x
        dx = system.direction(x, g, lam / slack, lam, 2 / float(total) ** 2, None if signed else z / x)
        slope = float(g @ dx)
        before, taken = merit(x, mu, signed), 0.0
        step = 1.0 if signed else min(1.0, 0.995 / max(float((-dx / x).max()), 1e-300))
        for _ in range(25):
            if merit(x + step * dx, mu, signed) <= before + 1e-4 * step * slope + 1e-13 * abs(before):
                taken = step
                break
            step /= 2
        dlam = mu / slack - lam + lam / slack * 2 * convolve(x, dx)
        old, x = x, x + taken * dx
        slack = (1 - convolve(x)).clamp_min(1e-300)
        pairs = [(lam, dlam, slack)] if signed else [(lam, dlam, slack), (z, mu / old - z - z / old * dx, x)]
        for y, dy, partner in pairs:
            y += min(1.0, 0.995 / max(float((-dy / y).max()), 1e-300)) * dy
            y.copy_(torch.minimum(torch.maximum(y, mu / partner * 1e-6), mu / partner * 1e6))
        now = float(cost(x))
        if now < best_cost:
            best_x, best_cost = x, now
        ready = -slope < CONVERGED * mu or waited >= patience
        if ready and mu <= mu_end * 1.001 or time.time() > deadline:
            system.multipliers = lam / lam.sum()
            return best_x, best_cost, steps
        if ready:
            mu, waited = max(mu * ratio, mu_end), 0


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
def changed(x, signed, window, rng):
    """A copy of x with noise on blocks of a random size, everywhere or in a window, and a first barrier."""
    n = len(x)
    rand = lambda: float(torch.rand(1, generator=rng, device=x.device))
    block = 2 ** int(rand() * (math.log2(n / 64) + 1))
    normal = lambda: torch.randn(n // block, generator=rng, device=x.device, dtype=x.dtype).repeat_interleave(block)
    size = NOISE[0] * (NOISE[1] / NOISE[0]) ** rand()
    where = torch.ones_like(x)
    if window:
        width = n * 0.02 * 25 ** rand()
        left, place = rand() * (n - width), torch.arange(n, device=x.device)
        where = ((place >= left) & (place < left + width)).to(x.dtype)
    y = x * (1 + size * normal() * where)
    scale = x.abs().mean()
    y = y + 0.1 * size * scale * normal() * where if signed else y.clamp_min(0) + 0.02 * size * scale * where
    return y, MU_HOP[0] * (MU_HOP[1] / MU_HOP[0]) ** rand() * 256 / n


def peaks_of(x):
    """Places of the sharp peaks inside the interval, from left to right."""
    n, height = len(x), x.abs().cpu().numpy()
    apart, found = max(2, n // APART), []
    for i in np.argsort(-height)[: 40 * PEAKS]:
        if height[i] < SHARP * height.mean() or len(found) == PEAKS:
            break
        if apart <= i < n - apart and all(abs(i - j) >= apart for j in found):
            found.append(int(i))
    return sorted(found)


def shifted(x, peaks, moves):
    """One row per row of moves: every peak and its surroundings displaced by whole steps, the rest stretched, masses kept."""
    n, device = len(x), x.device
    old, new = [torch.zeros(len(moves), 1, device=device, dtype=x.dtype)], [torch.zeros(len(moves), 1, device=device, dtype=x.dtype)]
    ends = [0, *peaks, n]
    for k, place in enumerate(peaks, 1):
        for knot in (place - (place - ends[k - 1]) // 8, place + 1 + (ends[k + 1] - place) // 8):
            old.append(torch.full_like(old[0], knot))
            new.append(knot + moves[:, k - 1 : k].to(x.dtype))
    old, new = (torch.cat([*knots, torch.full_like(knots[0], n)], -1) for knots in (old, new))
    new = new.cummax(-1).values
    edge = torch.arange(n + 1, device=device, dtype=x.dtype).expand(len(moves), -1).contiguous()
    k = torch.searchsorted(new.contiguous(), edge, right=True).clamp(1, new.shape[-1] - 1)
    a, b = new.gather(-1, k - 1), new.gather(-1, k)
    source = torch.lerp(old.gather(-1, k - 1), old.gather(-1, k), ((edge - a) / (b - a).clamp_min(1e-9)).clamp(0, 1))
    left = torch.nn.functional.pad(x.cumsum(0), (1, 0))
    i = source.floor().clamp(max=n - 1).long()
    return torch.lerp(left[i], left[i + 1], source - i).diff(dim=-1)


def random_moves(count, peaks, n, rng):
    """Displacements in steps: one peak, a run of neighbours by the same amount, two peaks, or all of them a little."""
    device, k = rng.device, len(peaks)
    rand = lambda *shape: torch.rand(*shape, generator=rng, device=device)
    farthest = max(1.0, n / FARTHEST)
    size = lambda *shape: (farthest ** rand(*shape)).round() * (2 * (rand(*shape) < 0.5) - 1)
    order = torch.arange(k, device=device)[None]
    first, second = (rand(count, 1) * k).long(), (rand(count, 1) * k).long()
    one, run = (order == first), (order >= torch.minimum(first, second)) & (order <= torch.maximum(first, second))
    kind, amount = rand(count, 1), size(count, 1)
    moves = torch.where(kind < 0.4, one * amount, run * amount)
    moves = torch.where((kind >= 0.7) & (kind < 0.85), one * amount + (order == second) * size(count, 1), moves)
    moves = torch.where(kind >= 0.85, (torch.randn(count, k, generator=rng, device=device) * amount.abs() * 0.7).round(), moves)
    gaps = torch.tensor([b - a for a, b in zip([0, *peaks], [*peaks, n])], device=device)
    most = (torch.minimum(gaps[:-1], gaps[1:]) // 4).clamp_min(1)
    return torch.maximum(torch.minimum(moves, most), -most).long()


def best_shift(x, multipliers, signed, by_bound, tried, rng):
    """The most promising of many random shifts that were not tried yet, and how it ranked; None if there is none."""
    n, peaks = len(x), peaks_of(x)
    if not peaks:
        return None
    moves = random_moves(SHIFTS_GPU if x.is_cuda else SHIFTS_CPU, peaks, n, rng)
    here, total = convolve(x), x.sum()
    bound_here, maximum_here = float((here * multipliers).sum() / total**2), float(here.max() / total**2)
    bounds, maxima = [], []
    for part in moves.split(max(1, 2**22 // n)):
        y = shifted(x, peaks, part)
        c, mass = convolve(y), y.sum(-1)
        bounds.append((c * multipliers).sum(-1) / mass**2 / bound_here - 1)
        maxima.append(c.amax(-1) / mass**2 / maximum_here - 1)
    bounds, maxima = torch.cat(bounds), torch.cat(maxima)
    for i in (bounds if by_bound else maxima).argsort().tolist():
        key = tuple((p, m) for p, m in zip(peaks, moves[i].tolist()) if m)
        if key and key not in tried:
            tried.add(key)
            return shifted(x, peaks, moves[i : i + 1])[0], [len(key), max(abs(m) for _, m in key), round(float(bounds[i]), 7), round(float(maxima[i]), 5)]
    return None


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print, save=None, save_every=300):
    if problem not in ("ac1", "ac3"):
        raise ValueError("this solver is for ac1 and ac3")
    start = time.time()
    device, signed = torch.device(device), problem == "ac3"
    gpu = device.type == "cuda"
    base, finest = (BASE_GPU, GRID_GPU) if gpu else (BASE_CPU, GRID_CPU)
    rng = torch.Generator(device=device).manual_seed(seed)
    end = start + time_budget_sec
    search_end = end - POLISH_SHARE * time_budget_sec
    history, total, best = [], 0, (None, math.inf)
    kept, kept_at = math.inf, start

    def packed(x):
        vector = x.cpu().numpy()
        vector = vector / np.abs(vector).max()
        vector[np.abs(vector) < 1e-15] = 0.0  # keeps the exact check fast
        return vector

    def keep():
        """Hands out the best function if it is new and the last time is long ago."""
        nonlocal kept, kept_at
        if save and best[1] < kept and time.time() - kept_at > save_every:
            save(packed(best[0]), best[1])
            kept, kept_at = best[1], time.time()

    def note(stage, x, value, steps, **extra):
        """Keeps the best function and writes one line to the log."""
        nonlocal best, total
        if value < best[1]:
            best = x, value
        total += steps
        entry = {"t": round(time.time() - start, 1), "stage": stage, "n": len(x), "batch": 1, "steps": steps,
                 "stage_best": value, "best": best[1], "median": value, **extra}
        history.append(entry)
        log(entry)
        keep()
        return x, value

    def refine(stage, x, system, level_end):
        """The local optimum near x."""
        begin, products, factors = time.time(), system.products, system.factors
        y, value, steps = newton(x, signed, MU_SPLIT * 256 / system.n, MU_END * 256 / system.n, level_end, system)
        return note(stage, y, value, steps, float32=system.single, seconds_per_step=round((time.time() - begin) / steps, 3),
                    products=round((system.products - products) / steps, 1), factors=round((system.factors - factors) / steps, 2))

    def hops(current, system, level_end):
        """Changes the function until the time is over."""
        nonlocal best
        rate, used, wins = [math.inf] * len(ARMS), [0] * len(ARMS), [0] * len(ARMS)
        steps = count = 0
        begin = reported = time.time()
        first, tried, shifts = current[1], set(), []
        if system.multipliers is None:   # weights are only known after a solve
            note("weights", *newton(current[0], signed, MU_END * 256 / system.n, MU_END * 256 / system.n, level_end, system))
        multipliers = system.multipliers
        while level_end - time.time() > (0.7 * (time.time() - begin) / count if count else 0):
            arm = max(range(len(ARMS)), key=lambda a: (rate[a], -used[a]))
            if float(torch.rand(1, generator=rng, device=device)) < EXPLORE:
                arm = int(torch.randint(len(ARMS), (1,), generator=rng, device=device))
            tick, before = time.time(), current[1]
            kind, shift = ARMS[arm][0], None
            if kind in ("bound", "maximum"):
                shift = best_shift(current[0], multipliers, signed, kind == "bound", tried, rng)
            if shift:
                y, mu = shift[0], MU_SHIFT[0] * (MU_SHIFT[1] / MU_SHIFT[0]) ** float(torch.rand(1, generator=rng, device=device)) * 256 / system.n
            else:
                y, mu = changed(current[0], signed, kind == "window", rng)
            y, value, k = newton(y, signed, mu, MU_END * 256 / system.n, level_end, system, ARMS[arm][1])
            steps, count, used[arm], wins[arm] = steps + k, count + 1, used[arm] + 1, wins[arm] + (value < before - 1e-9)
            gain = max(0.0, before - value) / (time.time() - tick)
            rate[arm] = gain if rate[arm] == math.inf else MEMORY * rate[arm] + (1 - MEMORY) * gain
            if shift:
                shifts.append([kind[0], *shift[1], round(value - before, 9)])
            if value < before:
                current, multipliers = (y, value), system.multipliers
                tried.clear()
                best = current if value < best[1] else best
                keep()
            if time.time() - reported > 0.025 * time_budget_sec:
                note("hops", *current, steps, tries=count, used=list(used), wins=list(wins), gained=first - current[1])
                steps, reported = 0, time.time()
        return note("hops end", *current, steps, tries=count, used=list(used), wins=list(wins), gained=first - current[1],
                    seconds_per_try=round((time.time() - begin) / max(count, 1), 1), float32=system.single,
                    shifts=sorted(shifts, key=lambda s: s[-1])[:12], first_shifts=shifts[:12], peaks=[round(p / len(current[0]), 6) for p in peaks_of(current[0])])

    if warm_start is None:
        x, steps = starts(problem, 512 if gpu else 64, START_N, START_SHARE * time_budget_sec, rng)
        x = x if float(x.sum()) > 0 else -x
        note("adam", x, float(cost(x)), steps)
    else:
        x = torch.tensor(np.asarray(warm_start), dtype=torch.float64, device=device)
        x = x if float(x.sum()) > 0 else -x
        note("warm start", x, float(cost(x)), 0)

    if len(x) > base and len(x) % base == 0:
        x = x.reshape(base, -1).mean(-1)
    current, levels = (x, float(cost(x))), []
    while len(x) * 2 ** len(levels) <= finest:
        levels.append(len(x) * 2 ** len(levels))
    weights = [LEVEL_WEIGHTS[min(k, len(LEVEL_WEIGHTS) - 1)] for k in range(len(levels))]
    system, single = None, True
    for k, n in enumerate(levels):
        now = time.time()
        level_end = now + (search_end - now) * weights[k] / sum(weights[k:])
        system, full = None, False
        try:
            if k == 0 and not CHECK_DOUBLE:
                system = System(n, device, True)
                current = min(current, refine("average", x, system, level_end), key=lambda c: c[1])
            elif k == 0:  # both precisions once, on the cheapest grid
                quick = refine("average", x, System(n, device, True), level_end)
                exact = refine("average", x, System(n, device, False), level_end)
                single = quick[1] <= (current[1] + exact[1]) / 2 + SINGLE_LOSS
                current = min(current, quick, exact, key=lambda c: c[1])
                system = System(n, device, single)
            else:
                x = current[0].repeat_interleave(2)
                system = System(n, device, single)
                found = refine("split", x, system, level_end)
                if not found[1] < current[1] - 1e-9 and system.single and n <= DOUBLE_N:  # float32 was not good enough
                    system = None
                    system = System(n, device, False)
                    found = refine("split", x, system, level_end)
                current = found if found[1] < current[1] else (x, current[1])
            if best[1] < current[1] and n % len(best[0]) == 0:
                current = note("best takes over", best[0].repeat_interleave(n // len(best[0])), best[1], 0)
            current = hops(current, system, level_end)
        except torch.cuda.OutOfMemoryError:
            full = True
        if full:  # go on with the finest grid that fits
            system = None
            torch.cuda.empty_cache()
            note("out of memory", *best, 0, grid=n)
            if k and len(current[0]) == levels[k - 1]:
                system = System(levels[k - 1], device, single)
                current = hops(current, system, search_end)
            break
    if len(best[0]) <= finest:
        n = len(best[0])
        if system is None or system.n != n:
            system = None
            system = System(n, device, single)
        note("polish", *newton(best[0], signed, MU_END * 256 / n, MU_FINAL, end, system))

    vector = packed(best[0])
    return {"vector": vector, "score": best[1], "n": len(vector), "steps": total, "history": history, "seconds": round(time.time() - start, 1)}
