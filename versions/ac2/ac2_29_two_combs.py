"""EVOLVABLE solver for ac2: evolution of layouts in which the left and the right block have combs of their own.

    run_search(problem, time_budget_sec, seed, device, warm_start, log, save, save_every) -> dict

Until now a layout was one sheet a[position, phase], so both blocks shared one tooth period. If the periods do not fit
together, the left block only sees the mean of the right one, and each block may choose its own pattern. On a sheet that
is a small change: rows behind CUT belong to the right block, and in c = L*L + 2 L*R + R*R the middle term keeps only
phase frequency zero. L*L ends where R*R begins (2 CUT), so one sheet still holds all of c, with the exact maximum.
Search as in ac2_25_evolve: random cones, evolution on a middle grid, the best grow and are rolled out, now with a
number of teeth for each block.
"""
from __future__ import annotations

import base64
import math
import time
import zlib

import numpy as np
import torch

CUT = 0.75                                                      # part of the length where the right block may begin
SIZE = 1966080                                                  # steps of the final function
# positions, phases, rows, batches, share of the time, range of the first step, first and last sharpness
FIRST_LEVELS = ((64, 30, 1536, 0.06, (6e-3, 4e-2), (5e1, 1e4)), (128, 60, 256, 0.08, (5e-3, 2e-2), (1e2, 2e4)))   # positions, phases, rows, share of the time, range of the first step, sharpness
EVOLVE = (256, 120, 32, 0.52, (2e-3, 8e-3), (3e2, 5e4))
GENERATION = 192000                                             # rows x steps of one generation
LAST_LEVELS = ((512, 240, 8, 0.12, (2e-3, 6e-3), (1e2, 1e5)), (1024, 480, 3, 0.22, (1e-3, 4e-3), (2e2, 1e5)))
CPU = (((32, 16, 32, 0.15, (6e-3, 4e-2), (5e1, 1e4)),), (64, 32, 6, 0.55, (3e-3, 1e-2), (3e2, 2e4)), ((128, 64, 3, 0.3, (3e-3, 1e-2), (1e2, 2e4)),))
CPU_GENERATION = 1500
PARENTS, ALIKE = 24, 0.97                                       # sheets that breed, and the overlap from which two count as copies
CHANGES = ("other right side", "stretched", "sheared", "cone more", "sector less", "pattern", "only noise", "bent")
CHANCES = (2.0, 2, 2, 2, 1, 1.5, 1.5, 4)
REFERENCES = 2                                                  # rows of the folded warm start
NOISE = 0.02                                                    # added when a sheet grows
WHITE, INERTIA, LAST_STEP = (3e-3, 3e-4), 0.97, 1e-5             # whitening of the gradient at the start and at the end, see ac2_20_race
LEFT_TEETH, RIGHT_TEETH = (1531.3, 2063.7, 2781.9), (2903.1, 4111.3, 5807.7)   # per length; no simple ratios
FEWEST_TEETH = 16
CHECK_EVERY, CHECK_EVERY_CPU = 25, 5


class Space:
    """Line (first direction, padded) times circle: transforms and the exact square integral of c, which is linear between nodes in both directions."""

    def __init__(self, shape, device, dtype):
        self.shape, self.big, self.dims = shape, (2 * shape[0], shape[1]), (-2, -1)
        w = torch.ones((), device=device, dtype=torch.float64)
        for d, n in enumerate(self.big):
            k = torch.arange(n // 2 + 1 if d == 1 else n, device=device, dtype=torch.float64)
            w = w[..., None] * ((4 + 2 * torch.cos(2 * math.pi / n * k)) / 6)
        twice = torch.full((shape[1] // 2 + 1,), 2.0, device=device, dtype=torch.float64)
        twice[0] = twice[-1] = 1                                # rfft keeps half of the frequencies
        self.weight, self.parseval = w.to(dtype), (w * twice / (self.big[0] * self.big[1])).to(dtype)

    def there(self, a):
        return torch.fft.rfftn(a, s=self.big, dim=self.dims)

    def back(self, s):
        return torch.fft.irfftn(s, s=self.big, dim=self.dims)

    def blocks(self, a):
        """Transforms of the left and the right block, and of what each of them meets in c / 2."""
        cut = round(self.shape[0] * CUT)
        left, right = a.clone(), a.clone()
        left[:, cut:], right[:, :cut] = 0, 0
        left, right = self.there(left), self.there(right)
        meets_left, meets_right = left.clone(), right.clone()
        meets_left[..., 0] += right[..., 0]; meets_right[..., 0] += left[..., 0]
        return left, right, meets_left, meets_right

    def score(self, a):
        left, right, meets_left, meets_right = self.blocks(a)
        squared = left * meets_left + right * meets_right
        c = self.back(squared)
        s = ((squared.real.square() + squared.imag.square()) * self.parseval).sum(self.dims) / (c.sum(self.dims) * c.amax(self.dims))
        return torch.where(torch.isfinite(s), s, torch.zeros_like(s))

    def gradient(self, u, beta, moved, white):
        """Of log(smooth maximum) + 2 log(mass) - log(square), with respect to u, heights = u^2; whitened block by block, see ac2_20_race."""
        a = u * u
        mass, cut, n = a.sum(self.dims, True), round(self.shape[0] * CUT), self.shape[0]
        left, right, meets_left, meets_right = self.blocks(a)
        squared = left * meets_left + right * meets_right
        c = self.back(squared)
        top = c.amax(self.dims, True)
        square = ((squared.real.square() + squared.imag.square()) * self.parseval).sum(self.dims, True)
        e = torch.exp(beta * (c / top - 1))
        pull = torch.fft.rfftn(e / (e.sum(self.dims, True) * top), dim=self.dims) - squared * self.weight * (2 / square)
        out = torch.empty_like(u)
        for part, meets in ((slice(0, cut), meets_left), (slice(cut, n), meets_right)):
            g = torch.zeros_like(u)
            g[:, part] = 2 * self.back(pull * meets.conj())[:, part] + 2 / mass
            g = g * ((u.abs() > moved) | (g < 0))
            if white is not None:
                g = self.back(self.there(g) / ((meets.real.square() + meets.imag.square()) / mass.square() + white))
            out[:, part] = g[:, part]
        return 2 * u * out


wide = lambda x: x[:, None, None]


def descend(u, seconds, first, beta):
    """Adam with a time-based schedule; `first` is one first step size per row. Returns the best u and score of each row, and the steps."""
    space = Space(tuple(u.shape[1:]), u.device, u.dtype)
    m, v, first = torch.zeros_like(u), torch.zeros_like(u), wide(first.to(u.dtype))
    best_u, best = u.clone(), space.score(u * u)
    start, step, progress = time.time(), 0, 0.0
    with torch.no_grad():
        while progress < 1:
            lr = LAST_STEP + (first - LAST_STEP) * 0.5 * (1 + math.cos(math.pi * progress))
            sharpness, white = beta[0] * (beta[1] / beta[0]) ** progress, WHITE[0] * (WHITE[1] / WHITE[0]) ** progress
            for _ in range(CHECK_EVERY if u.is_cuda else CHECK_EVERY_CPU):
                step += 1
                g = torch.nan_to_num(space.gradient(u, sharpness, 3 * lr, white))
                m.mul_(INERTIA).add_(g * (1 - INERTIA))
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                u = u - m.div((v / (1 - 0.999**step)).sqrt_().add_(1e-12)).mul_(lr / (1 - INERTIA**step))
            u = u / u.square().mean(space.dims, True).sqrt()
            now = space.score(u * u)
            better = now > best
            best, best_u = torch.where(better, now, best), torch.where(wide(better), u, best_u)
            float(best.max())                                   # waits for the GPU, so the clock is honest
            progress = (time.time() - start) / max(seconds, 1e-9)
    return best_u, best, step


def lines(a, teeth, x, phase, width):
    """Mean height of a (1-D, float64) at `phase` of the teeth left and right of x, over `width` (parts of a tooth), mixed by distance."""
    n = len(a)
    left = torch.nn.functional.pad(a.cumsum(0), (1, 0))

    def mass(y):
        y = y.clamp(0, n)
        k = y.floor().clamp(max=n - 1).long()
        return torch.lerp(left[k], left[k + 1], y - k)

    size = n / teeth
    j = torch.floor(x * teeth - phase)
    part = x * teeth - phase - j
    height = lambda j: (mass((j + phase + width / 2) * size) - mass((j + phase - width / 2) * size)) / (width * size)
    return torch.lerp(height(j), height(j + 1), part)


def fold(a, teeth, shape):
    x = (torch.arange(shape[0], device=a.device, dtype=a.dtype)[:, None] + 0.5) / shape[0]
    phase = (torch.arange(shape[1], device=a.device, dtype=a.dtype)[None] + 0.5) / shape[1]
    return lines(a, teeth, x, phase, 1 / shape[1])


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


def layouts(rows, positions, phases, rng, device):
    """Random starts, as u (heights = u^2), and their kind: 0 cones on both sides, 1 cones on the left, 2 noise.

    A cone with apex (p, phi), opening s and lean t is the set |th - phi - t (x - p)| < s (x - p), and its height
    (X^2 - d^2)^(-1/2), X = s (x - p), makes the self-convolution constant on the doubled cone."""
    r = lambda low, high, *shape: low + (high - low) * torch.rand((rows,) + shape, generator=rng, device=device)
    e = lambda low, high, *shape: torch.exp(r(math.log(low), math.log(high), *shape))
    x = ((torch.arange(positions, device=device) + 0.5) / positions)[None, None, :, None]
    th = ((torch.arange(phases, device=device) + 0.5) / phases)[None, None, None, :]
    c4 = lambda y: y[:, :, None, None]

    def cones(far, phi, opening, lean, weight):
        d = th - c4(phi) - c4(lean) * far
        d = d - d.round()
        half = c4(opening) * far + 0.5 / phases
        return (c4(weight) * (far > 0) * (d.abs() < half) / (half * half - d * d + 0.25 / phases**2).clamp_min(1e-9).sqrt()).sum(1)

    many = 5
    apex = torch.cat([torch.zeros(rows, 1, device=device), r(0.08, 0.5, many - 1)], 1)
    there = torch.cat([torch.ones(rows, 1, device=device), (r(0, 1, many - 1) < r(0.1, 0.9, 1)).float()], 1)
    opening = e(0.15, 1.2, 1) * e(0.7, 1.4, many)
    left = cones(x - c4(apex), r(0, 1, many), opening, r(-0.3, 0.3, many) * opening, there * e(0.3, 1.5, many))
    left = left * (x[:, 0] < wide(r(0.45, 0.85)))
    some = 6
    opening = e(0.2, 8, 1) * e(0.7, 1.4, some)
    right = cones(1 - x, r(0, 1, some), opening, r(-10, 10, 1) + r(-0.5, 0.5, some), (r(0, 1, some) < r(0.2, 1, 1)).float() * e(0.3, 1.5, some))
    right = right * (x[:, 0] > wide(r(0.78, 0.96)))
    luck = r(0, 1)                                              # cones on both sides won every small test
    kind = (luck > 0.9).long() + (luck > 0.95).long()
    part = lambda y: y / y.sum((-2, -1), True).clamp_min(1e-9)
    a = part(left) + wide((kind == 0) * e(0.1, 0.6)) * part(right)
    noise = torch.rand((rows, positions, phases), generator=rng, device=device) ** wide(e(1, 10)) * x[:, 0] ** (-wide(r(0, 0.6)))
    a = torch.where(wide(kind == 2), part(noise), a)
    u = (a / a.mean((-2, -1), True)).sqrt()
    return u + wide(e(0.01, 0.2)) * torch.rand(u.shape, generator=rng, device=device), kind


def breed(u, score, rows, rng):
    """Children of the sheets u, better parents more often, and the kind of change of each."""
    device, (count, positions, phases) = u.device, u.shape
    r = lambda low, high, *shape: low + (high - low) * torch.rand((rows,) + shape, generator=rng, device=device)
    rank = torch.empty(count, dtype=torch.long, device=device)
    rank[score.argsort(descending=True)] = torch.arange(count, device=device)
    pick = lambda: torch.multinomial(torch.exp(-3.0 * rank / max(count, 1)), rows, replacement=True, generator=rng)
    parent = pick()
    a, b = u[parent], u[pick()]
    strong = torch.exp(r(math.log(0.04), 0, 1))                 # one strength per child, from tiny to large
    row, column = torch.arange(positions, device=device), torch.arange(phases, device=device)
    x = ((row + 0.5) / positions)[None, :]
    turned = lambda y, shift: y.gather(2, torch.remainder(column[None, None] - shift[:, :, None].round().long(), phases).expand(rows, positions, phases))
    kind = torch.multinomial(torch.tensor(CHANCES, device=device), rows, replacement=True, generator=rng)
    # 0: the right side of another sheet
    other = torch.where(wide(r(0, 1) < 0.5), b.flip(2), b)
    other = turned(other, (r(0, 1, 1) + r(-1, 1, 1) * (r(0, 1, 1) < 0.3) * x) * phases)
    crossed = torch.where((x < r(0.66, 0.86, 1))[:, :, None], a, other)
    # 1: positions stretched
    y = (x ** torch.exp(0.4 * strong * r(-1, 1, 1)) * positions - 0.5).clamp(0, positions - 1)
    k = y.long().clamp(max=positions - 2)
    level = lambda k: a.gather(1, k[:, :, None].expand(rows, positions, phases))
    stretched = torch.lerp(level(k), level(k + 1), (y - k)[:, :, None])
    # 2: sheared from a position on
    sheared = turned(a, 2 * strong * r(-1, 1, 1) * (x - r(0.0, 0.6, 1)).clamp_min(0) * phases)
    # 3 and 4: a cone more, a sector less
    th = ((column + 0.5) / phases)[None, None]
    apex, opening, opens = r(0.05, 0.6, 1), torch.exp(r(math.log(0.15), math.log(1.5), 1)), r(0, 1, 1) < 0.7
    far = torch.where(opens, x - apex, 1 - 0.4 * apex - x)[:, :, None]
    d = th - wide(r(0, 1)) - wide(r(-1, 1)) * far
    d, half = d - d.round(), wide(opening[:, 0]) * far + 0.5 / phases
    cone = (far > 0) * (d.abs() < half) / (half * half - d * d + 0.25 / phases**2).clamp_min(1e-9).sqrt()
    cone = cone / cone.square().mean((1, 2), True).clamp_min(1e-9).sqrt()
    more = (a * a + 0.5 * strong[:, :, None] * cone).sqrt()
    less = a * (1 - (cone > 0) * wide(r(0.5, 1)))
    # 5: a smooth pattern
    waves = torch.fft.rfft2(torch.randn((rows, positions, phases), generator=rng, device=device))
    f = torch.sqrt(torch.fft.fftfreq(positions, 1 / positions, device=device)[:, None] ** 2 + torch.arange(phases // 2 + 1, device=device)[None] ** 2)
    waves = torch.fft.irfft2(waves * torch.exp(-((f[None] / wide(r(2, 8))) ** 2)), s=(positions, phases))
    patterned = a * torch.exp(strong[:, :, None] * waves / waves.square().mean((1, 2), True).clamp_min(1e-12).sqrt())
    # 7: bent; the map is a sum of a few long waves, positions move less than phases
    freq = torch.arange(1, 4, device=device, dtype=torch.float32)
    long = lambda: ((torch.randn((rows, 3, 1), generator=rng, device=device) / freq[None, :, None]) * torch.cos(math.pi * freq[None, :, None] * x[:, None, :] + 2 * math.pi * r(0, 1, 3, 1))).sum(1)[:, :, None]
    turn = 2 * math.pi * (th[0, 0][None, None] + wide(r(0, 1)))
    move_x = strong[:, :, None] * (long() + long() * torch.cos(turn)) * 0.05 * positions * (r(0, 1, 1) < 0.6)[:, :, None]
    move_th = strong[:, :, None] * (long() + long() * torch.sin(turn)) * 0.10 * phases
    px, pt = (row[None, :, None] + move_x).clamp(0, positions - 1.001), column[None, None] + move_th
    ix, it = px.floor(), pt.floor()
    flat, at = a.reshape(rows, -1), lambda i, j: i.long().clamp(0, positions - 1) * phases + torch.remainder(j, phases).long().clamp(0, phases - 1)
    look = lambda i, j: flat.gather(1, at(i, j).expand(rows, positions, phases).reshape(rows, -1)).view(rows, positions, phases)
    bent = torch.lerp(torch.lerp(look(ix, it), look(ix, it + 1), pt - it), torch.lerp(look(ix + 1, it), look(ix + 1, it + 1), pt - it), px - ix)
    child = torch.stack([crossed, stretched, sheared, more, less, patterned, a, bent])[kind, torch.arange(rows, device=device)]
    child = child / child.square().mean((1, 2), True).clamp_min(1e-9).sqrt()
    return child + wide(torch.exp(r(math.log(3e-3), math.log(5e-2)))) * torch.rand(child.shape, generator=rng, device=device), kind, score[parent]


def distinct(u, score, most, alike=0.995):
    """Indices of the best rows; near copies (also turned along the circle) count once."""
    keep, spectra = [], None
    f = torch.fft.rfft(u, dim=-1)
    f = f / f.abs().square().sum((-2, -1), True).sqrt()
    for i in score.argsort(descending=True).tolist():
        if len(keep) == most:
            break
        if keep:
            overlap = torch.fft.irfft((f[keep] * f[i].conj()).sum(-2), n=u.shape[-1]).amax(-1) * u.shape[-1] / 2
            if float(overlap.max()) > alike:
                continue
        keep.append(i)
    return torch.tensor(keep, device=u.device)


def run_search(problem, time_budget_sec, seed, device, warm_start=None, log=print, save=None, save_every=300):
    if problem != "ac2":
        raise ValueError("this solver only knows ac2")
    start, device = time.time(), torch.device(device)
    gpu = device.type == "cuda"
    (first_levels, evolve, last_levels), size, work = ((FIRST_LEVELS, EVOLVE, LAST_LEVELS), SIZE, GENERATION) if gpu else (CPU, 30720, CPU_GENERATION)
    rng = torch.Generator(device=device).manual_seed(seed)
    history, total = [], 0
    kinds = ("cones", "left cones", "noise", "record", "bred")

    def note(**e):
        history.append({"t": round(time.time() - start, 1), **e})
        log(history[-1])

    def exact(a):                                               # score of an ordinary function
        n = len(a)
        s = torch.fft.rfft(a.double(), n=2 * n)
        c = torch.fft.irfft(s * s, n=2 * n)[: 2 * n - 1]
        return float((2 * (c * c).sum() + (c[1:] * c[:-1]).sum()) / (3 * c.sum() * c.max()))

    if warm_start is None:
        warm_start = np.random.default_rng(seed).random(6144) ** 4
    record = torch.tensor(np.maximum(np.asarray(warm_start, dtype=float), 0), device=device)
    on = torch.nonzero(record > 1e-9 * record.max())[:, 0]
    a = record[on[0] : on[-1] + 1]

    def strongest(lo, hi, most):                                # teeth per length of a stretch of the warm start
        x = torch.arange(len(a), device=device) / len(a)
        power = torch.fft.rfft(a * (x > lo) * (x < hi), n=4 * len(a)).abs()
        power[: 4 * (250 if gpu else FEWEST_TEETH)] = 0; power[4 * most :] = 0
        return float(power.argmax()) / 4

    own = strongest(0.0, 0.3, 3000), strongest(0.9, 0.97, 12000)
    note(stage="periods", left=own[0], right=own[1])

    def reference(shape):
        cut, sheets = round(shape[0] * CUT), []
        for k, part in ((0, slice(0, cut)), (1, slice(cut, None))):   # the period whose fold has the most contrast
            best = max((fold(a, own[k] + d, shape)[part] for d in np.arange(-3, 3.01, 0.25)), key=lambda x: float(x.square().sum()))
            sheets.append(best)
        x = torch.cat(sheets)[None]
        value = float(Space(shape, device, torch.float64).score(x)[0])
        return (x / x.mean() + 1e-3).sqrt().float().repeat(REFERENCES, 1, 1), round(value, 6)

    def grow(shape):
        x = u.repeat_interleave(shape[0] // u.shape[1], 1).repeat_interleave(shape[1] // u.shape[2], 2)
        y, folded = reference(shape)
        x, k = torch.cat([x, y]), torch.cat([kind, torch.full((len(y),), 3, device=device)])
        return x + NOISE * torch.randn(x.shape, generator=rng, device=device), k, folded

    def anneal(x, seconds, steps, beta):
        first = torch.exp(math.log(steps[0]) + math.log(steps[1] / steps[0]) * torch.rand(len(x), generator=rng, device=device))
        return descend(x, seconds, first, beta)

    every = (*first_levels, evolve, *last_levels)
    allowed = lambda i: max(0.0, time_budget_sec - 10 * gpu - (time.time() - start)) * every[i][3] / sum(l[3] for l in every[i:])
    summary = lambda score, kind, most: [[kinds[int(k)], round(float(s), 6)] for s, k in zip(score[:most], kind[:most])]
    u = kind = None
    for i, (positions, phases, rows, share, steps, beta) in enumerate(every):
        shape, folded, seconds = (positions, phases), None, allowed(i)
        if u is None:
            x, k = layouts(rows, positions, phases, rng, device)
        else:
            x, k, folded = grow(shape)
        if every[i] is not evolve:
            x, score, count = anneal(x, seconds, steps, beta)
            total += count
            most = PARENTS if every[min(i + 1, len(every) - 1)] is evolve else every[i + 1][2] if i + 1 < len(every) else 3
            keep = distinct(x, score, most, 0.995)
            u, score, kind = x[keep], score[keep], k[keep]
            note(stage="level", shape=[len(x), positions, phases], steps=count, folded_record=folded, record=round(float(score[kind == 3].max()), 6) if (kind == 3).any() else None, best=summary(score, kind, 6))
            continue
        end, wins, tries, turn, rate = time.time() + seconds, [0] * len(CHANGES), [0] * len(CHANGES), 0, None
        pool_u = pool_score = pool_kind = None
        while time.time() < end:
            made = None
            if pool_u is not None:
                x, made, before = breed(pool_u, pool_score, rows, rng)
                k = pool_kind.new_full((rows,), 4)              # bred
            begin = time.time()
            x, score, count = anneal(x, min(end - begin, work / rate) if rate else min(seconds / 6, work / 8e3 if gpu else 3.0), steps, beta)
            rate, total, best = len(x) * count / (time.time() - begin), total + count, float(score.max())
            if made is not None:
                for m, better in zip(made.tolist(), (score > before).tolist()):
                    tries[m] += 1; wins[m] += better
                x, score, k = torch.cat([pool_u, x]), torch.cat([pool_score, score]), torch.cat([pool_kind, k])
            keep = distinct(x, score, PARENTS, ALIKE)
            pool_u, pool_score, pool_kind = x[keep], score[keep], k[keep]
            if turn < 3 or turn % 5 == 0 or time.time() >= end:
                note(stage="evolved", turn=turn, steps=count, batch=round(best, 6), pool=[len(keep), round(float(pool_score[len(keep) // 2]), 6)], best=summary(pool_score, pool_kind, 5),
                     wins={n: [w, m] for n, w, m in zip(CHANGES, wins, tries)}, folded_record=folded)
            turn += 1
        keep = slice(0, every[i + 1][2])
        u, score, kind = pool_u[keep], pool_score[keep], pool_kind[keep]
    winner, cut, value, b, rows = u[0].double().square(), None, 0.0, None, []
    for j in range(min(3, len(u))):                             # rolled out, only to see what the function is worth before it is annealed itself
        sheet = u[j].double().square(); cut = round(len(sheet) * CUT)
        for left in LEFT_TEETH if gpu else (211.3,):
            for right in RIGHT_TEETH if gpu else (311.7,):
                y = roll_out(sheet, left, size); z = roll_out(sheet, right, size); edge = round(size * CUT)
                y[edge:] = z[edge:]
                now = exact(y); rows.append([kinds[int(kind[j])], left, right, round(now, 6)])
                if now > value:
                    value, b = now, y
    note(stage="rolled out", rows=sorted(rows, key=lambda r: -r[-1])[:8], record=round(exact(record), 6))
    vector = (b / b.max()).cpu().numpy()
    vector[vector < 1e-12] = 0.0
    pack = lambda x: base64.b64encode(zlib.compress(np.float16((x.sqrt() / x.sqrt().max()).cpu().numpy()).tobytes(), 9)).decode()
    others = [u[j].double().square() for j in range(min(3, len(u)))]
    return {"vector": vector, "score": value, "n": len(vector), "steps": total, "history": history, "seconds": round(time.time() - start, 1),
            "state": {"shape": list(winner.shape), "winner_u": pack(winner), "others_u": [pack(x) for x in others], "scores": [round(float(x), 7) for x in score[:3]], "kinds": [kinds[int(q)] for q in kind[:3]]}}
