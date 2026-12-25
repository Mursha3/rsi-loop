"""Run a solver briefly on the CPU, then judge its result in a separate process.

    python smoke_test.py --problem ac2 [--solver solver.py] [--seconds 3] [--warm-start x.npy]

Exit code 0 only if the solver returns a valid solution on time. The solver runs in its own
process, in a temporary folder and without the parent's environment, so that a solver written
by a language model sees no API keys. forbidden() also refuses imports and calls that a solver
never needs. That stops accidents and lazy tricks; it is not a sandbox for hostile code.
"""
import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP = ("SYSTEMROOT", "SYSTEMDRIVE", "PATH", "TEMP", "TMP", "WINDIR", "NUMBER_OF_PROCESSORS", "PATHEXT", "COMSPEC")
IMPORTS = {"__future__", "math", "time", "random", "itertools", "functools", "collections", "dataclasses", "typing", "copy", "numpy", "scipy", "torch"}
NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "__builtins__", "__loader__", "__spec__"}
ATTRIBUTES = {"system", "popen", "load", "save", "savez", "savetxt", "tofile", "fromfile", "loadtxt", "genfromtxt", "memmap", "hub", "multiprocessing",
              "distributed", "cpp_extension", "ctypeslib", "__globals__", "__subclasses__", "__builtins__", "__import__", "modules"}
CHILD = """
import json, sys
import numpy as np
sys.path.insert(0, ".")
import solver
problem, seconds, seed, warm = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
result = solver.run_search(problem, seconds, seed, "cpu", np.load("warm.npy") if warm == "1" else None)
np.save("best_solution.npy", np.asarray(result["vector"], dtype=np.float64))
print("CLAIMED", float(result["score"]), "STEPS", int(result["steps"]), "SECONDS", result["seconds"])
"""


def forbidden(source):
    """Reasons to refuse a solver before running it, or an empty list."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"syntax error in line {error.lineno}: {error.msg}"]
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or "."]
            found |= {f"import of {name}" for name in names if name.split(".")[0] not in IMPORTS}
            found |= {f"import of {name}" for name in names if set(name.split(".")) & ATTRIBUTES}
        elif isinstance(node, ast.Name) and node.id in NAMES:
            found.add(f"use of {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in ATTRIBUTES:
            found.add(f"use of .{node.attr}")
    return sorted(found)


def smoke_test(solver, problem, seconds=3.0, seed=0, warm_start=None, threads=None):
    """Returns (ok, judge's report or None, log)."""
    reasons = forbidden(Path(solver).read_text(encoding="utf-8"))
    if reasons:
        return False, None, "refused before running: " + "; ".join(reasons)
    environment = {k: v for k, v in os.environ.items() if k.upper() in KEEP} | {"PYTHONUTF8": "1"}
    if threads:
        environment["OMP_NUM_THREADS"] = str(threads)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        shutil.copy(solver, Path(tmp) / "solver.py")
        if warm_start:
            shutil.copy(warm_start, Path(tmp) / "warm.npy")
        command = [sys.executable, "-c", CHILD, problem, str(seconds), str(seed), "1" if warm_start else "0"]
        try:
            run = subprocess.run(command, cwd=tmp, env=environment, capture_output=True, text=True, timeout=seconds * 3 + 60)
        except subprocess.TimeoutExpired:
            return False, None, f"timeout: a {seconds} s search did not finish within {seconds * 3 + 60} s"
        log = run.stdout + run.stderr
        if run.returncode != 0:
            return False, None, log
        judge = [sys.executable, "-I", str(HERE / "verify.py"), str(Path(tmp) / "best_solution.npy"), "--problem", problem]
        report = json.loads(subprocess.run(judge, capture_output=True, text=True).stdout)
        return report["valid"], report, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problem", required=True, choices=("ac1", "ac2", "ac3"))
    parser.add_argument("--solver", default=str(HERE / "solver.py"))
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-start")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    ok, report, log = smoke_test(args.solver, args.problem, args.seconds, args.seed, args.warm_start, args.threads)
    print(log.strip())
    print(json.dumps(report))
    sys.exit(0 if ok else 1)
