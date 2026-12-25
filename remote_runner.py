"""Run solver.py on Kaggle (2x Tesla T4), fetch the result and judge it here.

    python remote_runner.py --problem ac2 --time-budget 180 [--seed 0] [--solver solver.py]
                            [--warm-start x.npy] [--slot worker] [--dry-run]

Two runs can go on at the same time (Kaggle's limit for GPU sessions) if they use different
slots: every slot is a kernel of its own.

--dry-run executes the generated worker on this computer with two CPU processes instead.
Everything of one run is kept in runs/<run id>/. Exit code 0 only for a verified solution.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / "kaggle_worker"
RUNS = HERE / "runs"
SLUG = "autocorrelation-rsi-"  # the slot name follows
POLL_SECONDS = 15
QUEUE_SECONDS = 3 * 3600  # how long a kernel may wait for a machine; 17 minutes were seen on the first run
# The login token lasts 3 hours after a login and 12 hours after a renewal, and the Kaggle CLI
# (kagglesdk 0.1.40) renews it only 30 minutes after it has expired. Until then every call is refused, although the kernels keep running.
OUTAGE_SECONDS = 45 * 60
MAX_SOURCE = 900_000  # Kaggle refuses sources of about 1 MB


class RemoteError(RuntimeError):
    """The run did not produce a verified solution."""


def kaggle(*args, check=True, timeout=180):
    """Call the Kaggle CLI that belongs to this Python. With check=False the answer includes error messages."""
    tool = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
    command = [str(tool) if tool.exists() else "kaggle", *map(str, args)]
    run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env=os.environ | {"PYTHONUTF8": "1"}, timeout=timeout)
    if check and run.returncode != 0:
        raise RemoteError(f"kaggle {' '.join(map(str, args[:2]))} failed: {(run.stdout + run.stderr).strip()[-1500:]}")
    return run.stdout if check else run.stdout + run.stderr


def outlast(call, log=print):
    """The answer of call(), repeated while Kaggle does not answer or refuses the expired token."""
    start = None
    while True:
        try:
            return call()
        except (RemoteError, subprocess.TimeoutExpired) as error:
            if start is None:
                start = time.time()
                log(f"no access to Kaggle, trying again for up to {OUTAGE_SECONDS // 60} min: {str(error)[:200]}")
            if time.time() - start > OUTAGE_SECONDS:
                raise
        time.sleep(60)


def username():
    match = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not match or match.group(1) == "None":
        raise RemoteError("not logged in to Kaggle, run: kaggle auth login")
    return match.group(1)


def push_folder(slot):
    return WORKER if slot == "worker" else WORKER / slot


def build(task, solver, warm_start, owner):
    """Write runner.py and kernel-metadata.json for one task into the folder of its slot."""
    target = push_folder(task["slot"])
    target.mkdir(exist_ok=True)
    payload = {
        "task": task,
        "solver": Path(solver).read_text(encoding="utf-8"),
        "verify": (HERE / "verify.py").read_text(encoding="utf-8"),
        "warm_start": base64.b64encode(Path(warm_start).read_bytes()).decode() if warm_start else None,
    }
    packed = base64.b64encode(zlib.compress(json.dumps(payload).encode(), 9)).decode()
    source = (WORKER / "runner_template.py").read_text(encoding="utf-8").replace("@@PAYLOAD@@", packed)
    if len(source) > MAX_SOURCE:
        raise RemoteError(f"runner.py has {len(source)} bytes, too many for Kaggle; use a shorter warm start")
    (target / "runner.py").write_text(source, encoding="utf-8")
    metadata = {
        "id": f"{owner}/{SLUG}{task['slot']}",
        "title": SLUG + task["slot"],
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def dry_run(task, folder):
    environment = os.environ | {"WORKER_OUT": str(folder), "WORKER_DRY_RUN": "1", "PYTHONUTF8": "1"}
    run = subprocess.run([sys.executable, str(push_folder(task["slot"]) / "runner.py")], env=environment, capture_output=True,
                         text=True, encoding="utf-8", timeout=task["time_budget"] * 3 + 180)
    (folder / "worker.log").write_text(run.stdout + run.stderr, encoding="utf-8")


def fetch(kernel, folder):
    """Download the output. True if it belongs to this run and not to an earlier version."""
    kaggle("kernels", "output", kernel, "-p", folder, "--force", check=False, timeout=600)
    for log in folder.glob("*.log"):  # Kaggle stores the log as JSON records
        try:
            records = json.loads(log.read_text(encoding="utf-8"))
            (folder / "worker.txt").write_text("".join(r.get("data", "") for r in records), encoding="utf-8")
        except (json.JSONDecodeError, AttributeError):
            shutil.copy(log, folder / "worker.txt")
    text = (folder / "worker.txt").read_text(encoding="utf-8") if (folder / "worker.txt").exists() else ""
    return folder.name in text


def run_on_kaggle(task, folder, owner, log):
    kernel = f"{owner}/{SLUG}{task['slot']}"
    limit = int(task["time_budget"] * 1.5 + 420)
    start, last, lost = time.time(), None, None  # lost: since when Kaggle has not answered
    while not task.get("resumed"):  # Kaggle refuses a third GPU session, then wait until one of the two ends
        answer = kaggle("kernels", "push", "-p", push_folder(task["slot"]), "--timeout", limit, check=False, timeout=300).strip()
        if "successfully pushed" in answer:
            break
        locked_out = "authentication required" in answer.lower()
        lost = (lost or time.time()) if locked_out else None
        waited = time.time() - lost > OUTAGE_SECONDS if locked_out else time.time() - start > QUEUE_SECONDS
        if waited or not (locked_out or "session count" in answer.lower()):
            raise RemoteError(f"Kaggle refused the kernel: {answer[-1500:]}")
        if last is None:
            log("waiting for access to Kaggle" if locked_out else f"waiting for a free GPU session: {answer[-200:]}")
            last = "WAITING"
        time.sleep(60)
    log("waiting for a run that is already on Kaggle" if task.get("resumed") else answer)
    start, last, lost = time.time(), None, None
    deadline = start + QUEUE_SECONDS  # moves once the kernel runs, so a long queue costs no running time
    while True:
        # Give up only after one more look: the computer may have slept past the deadline.
        final = time.time() > deadline
        if not final or lost:
            time.sleep(60 if lost else POLL_SECONDS)
        try:
            answer = kaggle("kernels", "status", kernel)
            if lost:
                log(f"access is back after {time.time() - lost:.0f} s")
                deadline += time.time() - lost  # time without access does not count
                final = time.time() > deadline
            lost = None
        except (RemoteError, subprocess.TimeoutExpired) as error:
            if lost is None:
                lost = time.time()
                log(f"status check failed, trying again for up to {OUTAGE_SECONDS // 60} min: {str(error)[:200]}")
            if time.time() - lost > OUTAGE_SECONDS:
                raise RemoteError("Kaggle does not answer status checks, the kernel may still be running (see --resume in rsi_loop.py)") from error
            continue
        match = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', answer)
        state = match.group(1).upper() if match else answer.strip()
        if state != last:
            log(f"[{time.time() - start:5.0f} s] {state}")
            last = state
            if state == "RUNNING":
                deadline = time.time() + limit + 300
        if state in ("COMPLETE", "ERROR") or state.startswith("CANCEL"):
            if fetch(kernel, folder):
                return state
            log("the finished version belongs to an earlier run, waiting")
        if final:
            raise RemoteError(f"no result after {time.time() - start:.0f} s, last state {last}")


def judge(path, problem):
    command = [sys.executable, "-I", str(HERE / "verify.py"), str(path), "--problem", problem]
    return json.loads(subprocess.run(command, capture_output=True, text=True).stdout)


def run_remote(problem, time_budget, seed=0, solver=HERE / "solver.py", warm_start=None, dry=False, log=print, slot="worker", resume=None):
    """Returns {"report", "metrics", "folder", "log"}; raises RemoteError without a verified solution.

    resume: id of a run that was sent to Kaggle before; it is only waited for and fetched."""
    task = {"run_id": f"{time.strftime('%Y%m%d-%H%M%S')}-{problem}-s{seed}-{slot}", "slot": slot, "problem": problem, "time_budget": time_budget, "seed": seed}
    if resume:
        if not resume.endswith(f"-{problem}-s{seed}-{slot}") or not (RUNS / resume).is_dir():
            raise RemoteError(f"{resume} is not a run of {problem} with seed {seed} in slot {slot}")
        task.update(run_id=resume, resumed=True)
    folder = RUNS / task["run_id"]
    folder.mkdir(parents=True, exist_ok=bool(resume))
    owner = "dry-run" if dry else outlast(username, log)
    if not resume:
        build(task, solver, warm_start, owner)
        shutil.copy(solver, folder / "solver.py")
    state = dry_run(task, folder) if dry else run_on_kaggle(task, folder, owner, log)
    text = "\n".join(p.read_text(encoding="utf-8") for p in (folder / "worker.txt", folder / "worker.log") if p.exists() and (dry or p.suffix == ".txt"))
    solution, metrics = folder / "best_solution.npy", folder / "metrics.json"
    if not solution.exists():
        raise RemoteError(f"worker ended ({state}) without a solution:\n{text[-4000:]}")
    report = judge(solution, problem)
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    if not report["valid"]:
        raise RemoteError(f"verify.py rejected the solution: {report['reason']}")
    return {"report": report, "metrics": json.loads(metrics.read_text()), "folder": folder, "log": text}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problem", required=True, choices=("ac1", "ac2", "ac3"))
    parser.add_argument("--time-budget", type=int, default=180, help="search time per GPU in seconds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--solver", default=str(HERE / "solver.py"))
    parser.add_argument("--warm-start")
    parser.add_argument("--slot", default="worker")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        result = run_remote(args.problem, args.time_budget, args.seed, args.solver, args.warm_start, args.dry_run, slot=args.slot)
    except RemoteError as error:
        sys.exit(f"FAILED: {error}")
    print(json.dumps(result["report"], indent=2))
    print("GPU load:", result["metrics"]["gpu_load_percent"], "| files:", result["folder"])


if __name__ == "__main__":
    main()
