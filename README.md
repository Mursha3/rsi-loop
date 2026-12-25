# rsi-loop

A search loop for open problems in mathematics (RSI, recursive self-improvement).

1. A search program runs on a GPU for a fixed time.
2. `verify.py` scores the result. The loop stops if this file has changed.
3. The score and the reason for it go into a log.
4. The next version of the program is written from the log. It is kept only if it scores higher.

![Best score after each experiment](progress.png)

Results on EinsteinArena, 25 December 2026, account Mursha:

| Autocorrelation problem | Baseline | Now | First place | AlphaEvolve | Place |
|---|---|---|---|---|---|
| Second, higher is better | 0.947884 | 0.966905 | 0.966924 | 0.9610 | 2 of 35 |
| Third, lower is better | 1.452603 | 1.448396 | 1.448310 | 1.4557 | 2 of 35 |

The functions and an exact checker are in [autoconvolution](https://github.com/Mursha3/autoconvolution). In the second problem the supremum is 1 and longer functions score higher. The arena allows 2,000,000 steps; AlphaEvolve's function has 50,000.

Hardware: Kaggle's free T4s and Google Colab. The final function for the second problem was found on one T4 in about 90 minutes. Earlier versions of it used 48 minutes on an A100, the third problem one hour.

## Files

- `log/`: experiments with hypothesis, score and diagnosis, also the ones that failed. Short side tests on Colab are not in it.
- `versions/`: the versions that were kept
- `rsi_loop.py`, `remote_runner.py`, `smoke_test.py`: the loop, the Kaggle runs, the local test
- `solver.py`: the baseline

## Run it

Needs Python 3.12, numpy, scipy, torch, mpmath, the kaggle package and a Kaggle login.

    python rsi_loop.py --problem ac2 --max-iters 0
    python rsi_loop.py --problem ac2 --candidate new_solver.py --hypothesis "what should help and why"

I used it with `--candidate`. I use AI to write code.

## Compute

I have 30 free GPU hours a week. With more I would run the loop on 20 more orders of the [maximal determinant problem](https://github.com/Mursha3/maxdet-45-53-55). If you have GPU time to share, open an issue.
