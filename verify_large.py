"""Second judge for ac2 functions that are too long for verify.py (more than 100000 steps, up to 2000000).

verify.py stays the untouched judge of the project; this file changes nothing in it. It uses the same formula,
    C2 = sum(y1^2 + y1 y2 + y2^2) / (3 sum(c) max(c)),   c = a * a, y = (0, c, 0), neighbours y1, y2,
but computes c with an FFT, because a direct convolution would take hours.

    python -I verify_large.py best_solution.npy [--exact]

--exact needs heights that are whole numbers below 2^26 (`whole` makes them). Then every c_k is a whole number:
the FFTs of the 13-bit halves are rounded, and the result is checked as a polynomial identity A(x)^2 = C(x)
modulo three primes at random points, which a wrong c_k passes with probability below 1e-8 per prime.
The score then comes from whole-number sums and one division with 50 digits.
"""
import argparse, json, secrets, sys

import numpy as np
from numpy.fft import irfft, rfft

MAX_N = 2_000_000
TARGET = 0.9626
PRIMES = (2147483647, 2147483629, 2147483587)


def validate(vec):
    a = np.asarray(vec)
    if a.ndim != 1 or a.dtype.kind not in "fiu" or not 1 <= len(a) <= MAX_N:
        raise ValueError(f"need a 1-D real array with 1 to {MAX_N} heights")
    a = a.astype(np.float64)
    if not np.isfinite(a).all() or (a < 0).any() or a.max() == 0:
        raise ValueError("heights must be finite, not negative and not all zero")
    return a / 2.0 ** np.frexp(a.max())[1]


def length(n):
    """A length of at least 2n that the FFT handles fast."""
    best = 1 << (2 * n - 1).bit_length()
    for m in (9, 15, 5, 3, 25, 27, 45, 75, 81):
        size = m
        while size < 2 * n:
            size *= 2
        best = min(best, size)
    return best


def score(vec):
    a = validate(vec); n, size = len(a), length(len(a))
    c = np.maximum(irfft(rfft(a, size) ** 2, size)[: 2 * n - 1], 0)
    return float((2 * (c @ c) + c[1:] @ c[:-1]) / (3 * a.sum() ** 2 * c.max()))


def whole(vec, bits=26):
    """The same function with heights rounded to whole numbers below 2^bits."""
    a = np.asarray(vec, dtype=np.float64)
    return np.rint(a / a.max() * (2**bits - 1))


def value_mod(coefficients, x, p):
    """Polynomial with these coefficients at x modulo p < 2^31, in blocks."""
    block = 2048
    powers = np.ones(block, dtype=np.uint64)
    for i in range(1, block):
        powers[i] = int(powers[i - 1]) * x % p
    rows = np.pad(coefficients % p, (0, -len(coefficients) % block)).astype(np.uint64).reshape(-1, block)
    total, step = 0, pow(x, block, p)
    for v in ((rows * powers % p).sum(1) % p)[::-1]:
        total = (total * step + int(v)) % p
    return total


def exact(vec, digits=50):
    import mpmath
    a = validate(vec); h = np.asarray(vec, dtype=np.float64)
    if (h != np.rint(h)).any() or h.max() >= 2**26:
        raise ValueError("--exact needs whole heights below 2^26")
    n, size, h = len(a), length(len(a)), h.astype(np.int64)
    low, high = rfft((h & 8191).astype(float), size), rfft((h >> 13).astype(float), size)
    parts, worst = [], 0.0
    for spectrum in (low * low, 2 * low * high, high * high):
        real = irfft(spectrum, size)[: 2 * n - 1]; r = np.rint(real)
        worst = max(worst, float(np.abs(real - r).max())); parts.append(r.astype(np.int64))
    if worst > 0.25:
        raise ValueError("FFT too inaccurate for rounding")
    for p in PRIMES:
        x = secrets.randbelow(p - 2) + 2
        c_mod = (parts[0] % p + (parts[1] % p) * (2**13 % p) + (parts[2] % p) * (2**26 % p) % p) % p
        if value_mod(c_mod, x, p) != pow(value_mod(h, x, p), 2, p):
            raise ValueError("the convolution fails its exact check")
    c = [l + (m << 13) + (g << 26) for l, m, g in zip(*(q.tolist() for q in parts))]
    square = 2 * sum(v * v for v in c) + sum(v * w for v, w in zip(c, c[1:]))
    mass = sum(h.tolist())
    if sum(c) != mass * mass:
        raise ValueError("the convolution fails its sum check")
    with mpmath.workdps(digits + 10):
        return mpmath.nstr(mpmath.mpf(square) / (3 * mass * mass * max(c)), digits)


def report(vec, problem="ac2", with_exact=False):
    try:
        if problem != "ac2":
            raise ValueError("only ac2")
        s = score(vec)
        result = {"valid": True, "judge": "verify_large", "problem": "ac2", "score": s, "n": len(vec), "target": TARGET, "beats_target": s > TARGET}
        return result | ({"exact": exact(vec)} if with_exact else {})
    except ValueError as error:
        return {"valid": False, "judge": "verify_large", "problem": problem, "reason": str(error)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("solution"); p.add_argument("--exact", action="store_true"); a = p.parse_args()
    result = report(np.load(a.solution, allow_pickle=False), "ac2", a.exact)
    print(json.dumps(result, indent=2)); sys.exit(0 if result["valid"] else 1)
