"""IMMUTABLE JUDGE for the three autocorrelation inequalities. The RSI loop must never edit it.

A solution is a 1-D float64 array a = (a_1 .. a_N): the heights of a step function f with N
equal steps on [-1/4, 1/4]. With c = a * a (full discrete convolution), f*f is continuous and
piecewise linear on [-1/2, 1/2] and takes the values c_k / (2N) at its nodes, zero at both ends.

    ac1  minimise  C1 <= 2N max(c) / sum(a)^2                      f >= 0
    ac2  maximise  C2 >= ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf)     f >= 0
    ac3  minimise  C3 <= |2N max(c) / sum(a)^2|                    f real, any sign

For ac2 the 2-norm is the exact integral of a squared piecewise linear function,
h/3 (y1^2 + y1 y2 + y2^2) on every interval, not a Riemann sum. All three ratios do not depend
on the scale of a. Formulas taken from DeepMind's own verification cells:
    ac1, ac2   alphaevolve_repository_of_problems, autocorrelation_problems.ipynb
    ac3        alphaevolve_results, mathematical_results.ipynb, section B.3
               (|max f*f|, not the easier-to-confuse variant max |f*f|)

    python -I verify.py best_solution.npy --problem ac2 [--exact]

prints JSON; exit code 0 if the solution is valid, 1 if not.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

MAX_N = 100_000  # the convolution is computed directly, without FFT, in O(N^2)
PROBLEMS = {
    "ac1": {"goal": "min", "signed": False, "alphaevolve": 1.5032, "target": 1.5028609},
    "ac2": {"goal": "max", "signed": False, "alphaevolve": 0.961, "target": 0.9626},
    "ac3": {"goal": "min", "signed": True, "alphaevolve": 1.4557, "target": 1.4488860},
}


class Invalid(ValueError):
    """The array is not an admissible solution."""


def validate(vec, problem):
    """Return `vec` scaled by a power of two (exact) to a maximum height in [0.5, 1)."""
    if problem not in PROBLEMS:
        raise Invalid(f"unknown problem {problem!r}")
    if type(vec) is not np.ndarray or vec.dtype != np.float64 or vec.ndim != 1:
        raise Invalid("expected a 1-D numpy array of float64")
    if not 1 <= len(vec) <= MAX_N:
        raise Invalid(f"length must be between 1 and {MAX_N}")
    if not np.isfinite(vec).all():
        raise Invalid("NaN or infinity")
    if not PROBLEMS[problem]["signed"] and (vec < 0).any():
        raise Invalid("negative height")
    top = float(np.abs(vec).max())
    if top == 0:
        raise Invalid("all heights are zero")
    scaled = np.ldexp(vec, -math.frexp(top)[1])
    # A total mass this small is all rounding error (possible only with mixed signs).
    if abs(math.fsum(scaled)) < 1e-6 * math.fsum(np.abs(scaled)):
        raise Invalid("total mass is zero up to rounding")
    return scaled


def score(vec, problem):
    """The bound given by the step function, in float64 with a direct convolution."""
    a = validate(vec, problem)
    c = np.convolve(a, a)
    if problem in ("ac1", "ac3"):
        return float(abs(2 * len(a) * c.max() / math.fsum(a) ** 2))
    y = np.concatenate(([0.0], c, [0.0]))
    # The common step width h = 1 / (2N) cancels.
    l2_squared = math.fsum(y[:-1] ** 2 + y[:-1] * y[1:] + y[1:] ** 2) / 3
    return float(l2_squared / (math.fsum(c) * c.max()))


def _exact_integers(a):
    """Integers m with a = m * 2^e for one common e."""
    parts = [math.frexp(v) for v in a.tolist()]
    low = min(e for m, e in parts if m) - 53
    return [int(m * 2**53) << (e - 53 - low) if m else 0 for m, e in parts]


def _exact_convolution(p, q):
    """Convolution of two lists of non-negative integers, through one big multiplication."""
    width = (max(p).bit_length() + max(q).bit_length() + len(p).bit_length()) // 8 + 1
    pack = lambda v: int.from_bytes(b"".join(x.to_bytes(width, "little") for x in v), "little")
    size = len(p) + len(q) - 1
    raw = (pack(p) * pack(q)).to_bytes(width * (size + 1), "little")
    return [int.from_bytes(raw[k * width : (k + 1) * width], "little") for k in range(size)]


def verify_exact_mpmath(vec, problem, digits=50):
    """Independent check for records: exact integer arithmetic, then one division in mpmath.

    The convolution, the maximum and all sums are exact, so no rounding or FFT error can
    enter. Returns the score as a decimal string with `digits` digits.
    """
    import mpmath

    validate(vec, problem)
    m = _exact_integers(vec)
    plus = [max(x, 0) for x in m]
    c = _exact_convolution(plus, plus)
    if min(m) < 0:
        minus = [max(-x, 0) for x in m]
        cross, square = _exact_convolution(plus, minus), _exact_convolution(minus, minus)
        c = [x - 2 * y + z for x, y, z in zip(c, cross, square)]
    assert sum(c) == sum(m) ** 2
    if problem in ("ac1", "ac3"):
        top, bottom = abs(2 * len(m) * max(c)), sum(m) ** 2
    else:
        y = [0, *c, 0]
        top, bottom = sum(u * u + u * v + v * v for u, v in zip(y, y[1:])), 3 * sum(c) * max(c)
    with mpmath.workdps(digits + 10):
        return mpmath.nstr(mpmath.mpf(top) / mpmath.mpf(bottom), digits, strip_zeros=False)


def better(problem, new, old):
    """True if score `new` beats score `old`."""
    return new < old if PROBLEMS[problem]["goal"] == "min" else new > old


def report(vec, problem, exact=False):
    try:
        result = {"valid": True, "problem": problem, "score": score(vec, problem), "n": len(vec)}
        if exact:
            result["exact"] = verify_exact_mpmath(vec, problem)
        info = PROBLEMS[problem]
        for name in ("alphaevolve", "target"):
            result[name] = info[name]
            result[f"beats_{name}"] = better(problem, result["score"], info[name])
        return result
    except Invalid as error:
        return {"valid": False, "problem": problem, "reason": str(error)}


def main():
    parser = argparse.ArgumentParser(description="Judge a step function for ac1, ac2 or ac3.")
    parser.add_argument("solution")
    parser.add_argument("--problem", required=True, choices=PROBLEMS)
    parser.add_argument("--exact", action="store_true", help="also check in exact arithmetic")
    args = parser.parse_args()
    try:
        vec = np.load(args.solution, allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        result = {"valid": False, "problem": args.problem, "reason": f"cannot read file: {error}"}
    else:
        result = report(vec, args.problem, args.exact)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
