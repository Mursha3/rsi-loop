"""Kaggle worker: one independent search on each of the two Tesla T4 GPUs.

remote_runner.py turns this template into runner.py by filling in PAYLOAD (compressed JSON
with the task, solver.py, verify.py and an optional warm start), because Kaggle uploads only
one code file per kernel. Do not edit runner.py by hand.
"""
import base64
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
import traceback
import zlib
from pathlib import Path

PAYLOAD = "@@PAYLOAD@@"
OUT = Path(os.environ.get("WORKER_OUT", "/kaggle/working"))
DRY_RUN = bool(os.environ.get("WORKER_DRY_RUN"))  # two CPU processes, for tests without a GPU
GPUS = (0, 1)


def read_payload():
    return json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))


def search(gpu, task, code):
    """Runs in its own process, which sees only one GPU."""
    try:
        sys.path.insert(0, str(code))
        import numpy as np
        import torch

        import solver

        if DRY_RUN:
            device, name = "cpu", "cpu"
        else:
            assert torch.cuda.device_count() == 1, "the process must see exactly one GPU"
            device, name = "cuda:0", torch.cuda.get_device_name(0)
        seed = task["seed"] * 1000 + gpu
        print(f"[gpu {gpu}] pid {os.getpid()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, {name}, seed {seed}", flush=True)
        warm = code / "warm_start.npy"
        result = solver.run_search(
            task["problem"], task["time_budget"], seed, device,
            np.load(warm) if warm.exists() else None,
            log=lambda entry: print(f"[gpu {gpu}] {json.dumps(entry) if isinstance(entry, dict) else entry}", flush=True),
        )
        np.save(code / f"gpu{gpu}.npy", np.asarray(result.pop("vector"), dtype=np.float64))
        result.update(gpu=gpu, device=name, seed=seed, peak_memory_mb=0 if DRY_RUN else torch.cuda.max_memory_allocated() // 2**20)
        (code / f"gpu{gpu}.json").write_text(json.dumps(result, default=float))
    except BaseException:
        text = traceback.format_exc()
        (code / f"gpu{gpu}.error").write_text(text)
        print(f"[gpu {gpu}] FAILED\n{text}", flush=True)
        sys.exit(1)


def watch(samples, stop):
    """Sample the load of both GPUs, as evidence that they worked at the same time."""
    query = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
    while not stop.wait(3):
        try:
            rows = subprocess.run(query, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            samples.append([int(row.split(",")[1]) for row in rows])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass


def main():
    start = time.time()
    payload = read_payload()
    task = payload["task"]
    print("task:", json.dumps(task), flush=True)
    if not DRY_RUN:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
        import torch  # only counts devices here, the searches run in fresh processes

        print("torch", torch.__version__, "GPUs", torch.cuda.device_count(), flush=True)
        assert torch.cuda.device_count() == 2, "expected 2 GPUs"

    code = OUT / "work"
    code.mkdir(parents=True, exist_ok=True)
    (code / "solver.py").write_text(payload["solver"], encoding="utf-8")
    (code / "verify.py").write_text(payload["verify"], encoding="utf-8")
    if payload["warm_start"]:
        (code / "warm_start.npy").write_bytes(base64.b64decode(payload["warm_start"]))

    context = multiprocessing.get_context("spawn")  # CUDA does not survive a fork
    workers = []
    for gpu in GPUS:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)  # inherited by the process started next
        worker = context.Process(target=search, args=(gpu, task, code))
        worker.start()
        workers.append(worker)
    samples, stop = [], threading.Event()
    if not DRY_RUN:
        threading.Thread(target=watch, args=(samples, stop), daemon=True).start()
    deadline = time.time() + task["time_budget"] * 1.5 + 120
    for worker in workers:
        worker.join(max(1, deadline - time.time()))
        if worker.is_alive():
            print("a search ignored its time budget and is stopped", flush=True)
            worker.kill()
    stop.set()

    sys.path.insert(0, str(code))
    import numpy as np
    import verify

    runs, best = [], None
    for gpu in GPUS:
        path = code / f"gpu{gpu}.npy"
        if not path.exists():
            error = code / f"gpu{gpu}.error"
            runs.append({"gpu": gpu, "error": error.read_text()[-3000:] if error.exists() else "stopped without a result"})
            continue
        vector = np.load(path, allow_pickle=False)
        judged = verify.report(vector, task["problem"])
        runs.append(json.loads((code / f"gpu{gpu}.json").read_text()) | {"judged": judged})
        if judged["valid"] and (best is None or verify.better(task["problem"], judged["score"], best[0])):
            best = judged["score"], vector, gpu
    busy = [s for s in samples if len(s) == 2]
    metrics = {
        "task": task,
        "score": best and best[0],
        "n": best and len(best[1]),
        "best_gpu": best and best[2],
        "steps": sum(run.get("steps", 0) for run in runs),
        "gpu_count": len(GPUS),
        "gpu_load_percent": [round(sum(s[g] for s in busy) / len(busy), 1) for g in GPUS] if busy else None,
        "both_busy_share": round(sum(min(s) > 0 for s in busy) / len(busy), 3) if busy else None,
        "seconds": round(time.time() - start, 1),
        "runs": runs,
    }
    if best:
        np.save(OUT / "best_solution.npy", best[1])
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    for name in os.listdir(code):  # keep Kaggle's output small
        if (code / name).is_file():
            os.remove(code / name)
    print("RESULT", json.dumps({k: metrics[k] for k in ("score", "n", "best_gpu", "steps", "gpu_load_percent", "both_busy_share", "seconds")}), flush=True)
    sys.exit(0 if best else 1)


if __name__ == "__main__":
    main()
