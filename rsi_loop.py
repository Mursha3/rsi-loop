"""Self-improvement loop: a language model proposes one change to solver.py at a time,
a Kaggle run measures it, and only improvements are kept.

    python rsi_loop.py --problem ac2 --max-iters 10 --gpu-budget-sec 600

Needs a Kaggle login, and DEEPSEEK_API_KEY for the automatic mode. Without a key, a person or
an agent can act as the researcher and run one experiment at a time under the same rules:

    python rsi_loop.py --problem ac2 --gpu-budget-sec 600 --candidate new_solver.py \\
        --hypothesis "what should help and why" --diagnosis "why the last one ended as it did"

The loop stops by itself after --max-iters, or when fewer
than --min-quota-hours of the weekly GPU quota would be left, or when the quota cannot be read.
Two experiments can run at the same time if they use different values of --slot.
It can be interrupted and started again: everything is read back from archive/<problem>/.

    gen_XXX/        accepted versions: solver.py, best_solution.npy, report with exact score
    rejected/       versions that failed or were not better, with their logs
    history.jsonl   one line per experiment
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import verify
from remote_runner import RUNS, RemoteError, kaggle, outlast, run_remote
from smoke_test import smoke_test

HERE = Path(__file__).resolve().parent
VERIFY_SHA256 = "1837fbedef986f086c02b48f8a3bfe1d9d3d147f98a91ff1f85acf7e411f7ec2"
REPAIRS = 3          # chances to fix a solver that fails the local test, per iteration
LOG_CHARS = 9000     # how much of a run's log the model sees
MIN_GAIN = 1e-9      # smaller improvements are rounding noise


class Stop(Exception):
    """A safety limit was reached."""


# --------------------------------------------------------------------------
# Language model
# --------------------------------------------------------------------------
def static_prompt():
    """The cached prefix. It must be the same bytes in every call: nothing variable goes here."""
    brief = (HERE / "prompts" / "research_brief.md").read_text(encoding="utf-8")
    judge = (HERE / "verify.py").read_text(encoding="utf-8")
    return f"{brief}\n# verify.py (the judge, read-only)\n\n```python\n{judge}```\n"


class Model:
    def __init__(self, base_url, name):
        self.url, self.name = base_url.rstrip("/"), name
        self.key = os.environ.pop("DEEPSEEK_API_KEY", "").strip()  # removed, so no child process inherits it
        if not self.key:
            raise Stop("DEEPSEEK_API_KEY is not set")
        self.prefix = static_prompt()
        self.usage = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        offered = [m["id"] for m in self.request("GET", "/models")["data"]]
        if name not in offered:
            raise Stop(f"model {name!r} is not offered by the API, choose one with --model: {', '.join(offered)}")

    def request(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        for attempt in range(6):
            try:
                call = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
                with urllib.request.urlopen(call, timeout=900) as answer:
                    return json.loads(answer.read())
            except urllib.error.HTTPError as error:
                text = error.read().decode(errors="replace")[:500]
                if error.code not in (408, 429) and error.code < 500:
                    raise Stop(f"the API refused the request ({error.code}): {text}") from None
                reason = f"{error.code}: {text}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
                reason = str(error)
            print(f"  API attempt {attempt + 1} failed ({reason}), retrying")
            time.sleep(min(60, 2**attempt * 2))
        raise Stop("the language model API does not answer")

    def ask(self, conversation):
        """`conversation` follows the cached prefix."""
        messages = [{"role": "system", "content": self.prefix}, *conversation]
        answer = self.request("POST", "/chat/completions", {"model": self.name, "messages": messages, "max_tokens": 32000, "stream": False})
        usage = answer.get("usage", {})
        self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage["cached_tokens"] += usage.get("prompt_cache_hit_tokens", 0)
        self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        return answer["choices"][0]["message"]["content"] or ""


def parse(answer):
    """(diagnosis, hypothesis, solver source); the source is None if the format is wrong."""
    field = lambda name: (re.search(rf"{name}\W*?:\W*(.+?)(?=\n\s*\n|\n\W*(?:HYPOTHESIS|DIAGNOSIS)|\n```|\Z)", answer, re.S) or [None, ""])[1]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)\n```", answer, re.S)
    source = max(blocks, key=len).rstrip() + "\n" if blocks else None
    if source and "def run_search" not in source:
        source = None
    return " ".join(field("DIAGNOSIS").split()), " ".join(field("HYPOTHESIS").split()), source


# --------------------------------------------------------------------------
# Archive
# --------------------------------------------------------------------------
class Archive:
    def __init__(self, problem):
        self.problem = problem
        self.root = HERE / "archive" / problem
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = self.root / "history.jsonl"
        self.reload()

    def reload(self):
        self.history = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    @contextlib.contextmanager
    def locked(self):
        """Exclusive access to the newest history, for two loops on one archive."""
        lock = self.root / "lock"
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
                break
            except OSError:  # Windows reports a lock that is just being deleted as a PermissionError
                with contextlib.suppress(OSError):
                    if time.time() - lock.stat().st_mtime > 300:  # left behind by a crash
                        lock.unlink()
                time.sleep(0.2)
        try:
            self.reload()
            yield
        finally:
            lock.unlink(missing_ok=True)

    def next_iteration(self):
        return max((entry["iteration"] for entry in self.history), default=-1) + 1

    @property
    def accepted(self):
        return [entry for entry in self.history if entry["status"] == "accepted"]

    @property
    def best(self):
        """Newest accepted entry; each accepted one beats all before it."""
        return self.accepted[-1] if self.accepted else None

    def folder(self, entry):
        return self.root / entry["folder"]

    def add(self, entry, source, result=None, log=""):
        accepted = entry["status"] == "accepted"
        name = f"gen_{len(self.accepted):03d}" if accepted else f"rejected/iter_{entry['iteration']:03d}"
        folder = self.root / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        entry["folder"] = name
        (folder / "solver.py").write_text(source or "", encoding="utf-8")
        (folder / "worker_log.txt").write_text(log, encoding="utf-8")
        if result:
            shutil.copy(result["folder"] / "best_solution.npy", folder)
            (folder / "metrics.json").write_text(json.dumps(result["metrics"], indent=1), encoding="utf-8")
            report = dict(result["report"])
            if accepted:
                report["exact"] = entry["exact"] = verify.verify_exact_mpmath(np.load(folder / "best_solution.npy"), self.problem)
            (folder / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        self.history.append(entry)
        self.save()

    def diagnose(self, iteration, text):
        if text:
            with self.locked():
                (entry,) = [e for e in self.history if e["iteration"] == iteration]
                entry["diagnosis"] = text
                self.save()

    def save(self):
        text = "".join(json.dumps(entry) + "\n" for entry in self.history)
        self.log.with_suffix(".tmp").write_text(text, encoding="utf-8")
        self.log.with_suffix(".tmp").replace(self.log)

    def table(self):
        rows = ["| # | status | score | N | seconds | hypothesis | diagnosis |", "|---|---|---|---|---|---|---|"]
        for e in self.history:
            score = f"{e['score']:.10f}" if e.get("score") is not None else "-"
            rows.append(f"| {e['iteration']} | {e['status']} | {score} | {e.get('n') or '-'} | {e.get('seconds') or '-'} | {e['hypothesis'][:400]} | {e.get('diagnosis', '')[:400]} |")
        return "\n".join(rows)


# --------------------------------------------------------------------------
# Loop
# --------------------------------------------------------------------------
def gpu_hours_left():
    """Remaining weekly GPU quota in hours. An answer that cannot be read stops the loop."""
    text = outlast(lambda: kaggle("quota", "--format", "json"))
    try:
        (row,) = [row for row in json.loads(text) if row["resource"] == "GPU"]
        return float(re.fullmatch(r"([\d.]+)h", row["remaining"]).group(1))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Stop(f"cannot read the GPU quota: {text.strip()[:300]!r}") from None


def check_limits(args):
    if hashlib.sha256((HERE / "verify.py").read_bytes()).hexdigest() != VERIFY_SHA256:
        raise Stop("verify.py has been changed, refusing to continue")
    if args.dry_run:
        return
    left, needed = gpu_hours_left(), args.gpu_budget_sec / 3600
    print(f"GPU quota left: {left:.1f} h, this run needs {needed:.1f} h")
    if left - needed < args.min_quota_hours:
        raise Stop(f"less than {args.min_quota_hours} h of GPU quota would be left")


def shorten(text):
    return text if len(text) <= LOG_CHARS else f"{text[:LOG_CHARS // 3]}\n...\n{text[-LOG_CHARS * 2 // 3:]}"


def local_test(path, archive, problem):
    """Empty string if the solver passes the CPU test from scratch and with a warm start."""
    for warm in (None, archive.folder(archive.best) / "best_solution.npy"):
        ok, report, log = smoke_test(path, problem, seconds=3.0, warm_start=warm)
        if not ok:
            where = "with a warm start" if warm else "from scratch"
            return f"The local 3 s CPU test failed ({where}). Judge: {json.dumps(report)}\n\n{shorten(log)}"
    return ""


def propose(model, archive, args, iteration):
    """Ask for a new solver until it passes the local test. Returns (entry, source or None, log)."""
    best = archive.best
    solver = (archive.folder(best) / "solver.py").read_text(encoding="utf-8")
    last = archive.history[-1]
    log = (archive.folder(last) / "worker_log.txt").read_text(encoding="utf-8")
    goal = "lower" if verify.PROBLEMS[args.problem]["goal"] == "min" else "higher"
    conversation = [{"role": "user", "content": f"""Problem to improve now: {args.problem} ({goal} is better). Search time per GPU: {args.gpu_budget_sec} s.
Best verified score so far: {best['score']:.12f} (experiment {best['iteration']}).

# Experiments so far

{archive.table()}

# Current best solver.py (experiment {best['iteration']}), change this one

```python
{solver}```

# Log of the last experiment ({last['iteration']}, {last['status']})

```
{shorten(log)}
```
"""}]
    entry = {"iteration": iteration, "status": "smoke_failed", "score": None, "hypothesis": "", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    source = problem_text = ""
    for attempt in range(1 + REPAIRS):
        answer = model.ask(conversation)
        diagnosis, hypothesis, source = parse(answer)
        if attempt == 0:
            archive.diagnose(last["iteration"], diagnosis)
        entry["hypothesis"] = hypothesis or entry["hypothesis"] or "(no hypothesis stated)"
        if source is None:
            problem_text = "Your answer has no complete ```python block that defines run_search (it may have been cut off). Send the full solver.py again."
        else:
            candidate = archive.root / f"candidate_{args.slot}.py"
            candidate.write_text(source, encoding="utf-8")
            problem_text = local_test(candidate, archive, args.problem)
            if not problem_text:
                return entry, source, ""
            problem_text += "\n\nFix this and send the full solver.py again."
        print(f"  local test failed (attempt {attempt + 1}): {problem_text.splitlines()[0][:150]}")
        conversation += [{"role": "assistant", "content": answer}, {"role": "user", "content": problem_text}]
    return entry, None, f"{problem_text}\n\n--- last solver ---\n{source or ''}"


def measure(source, archive, args, iteration):
    path = archive.root / f"candidate_{args.slot}.py"
    path.write_text(source, encoding="utf-8")
    warm = archive.folder(archive.best) / "best_solution.npy" if args.warm_start and archive.best else None
    return run_remote(args.problem, args.gpu_budget_sec, seed=args.seed, solver=path, warm_start=warm, dry=args.dry_run, slot=args.slot, resume=args.resume)


def experiment(entry, source, log, archive, args):
    """Measure a solver that passed the local test, keep it only if it is better."""
    result = None
    entry.update(seconds=args.gpu_budget_sec, seed=args.seed)
    if source is not None:
        try:
            result = measure(source, archive, args, entry["iteration"])
        except RemoteError as error:
            entry["status"], log = "remote_failed", str(error)
        else:
            log = result["log"]
            entry.update(score=result["report"]["score"], n=result["report"]["n"])
    with archive.locked():  # another loop may have added experiments in the meantime
        best = archive.best["score"]
        entry["iteration"] = archive.next_iteration()
        if result:
            improved = verify.better(args.problem, entry["score"], best) and abs(entry["score"] - best) > MIN_GAIN
            entry["status"] = "accepted" if improved else "not_better"
        archive.add(entry, source, result, log)
    print(f"  experiment {entry['iteration']} {entry['status']}: {entry['score']} (best before: {best:.12f})")


def try_candidate(archive, args):
    """One experiment proposed from outside. A solver that fails the local test is not recorded."""
    source = Path(args.candidate).read_text(encoding="utf-8")
    failure = local_test(args.candidate, archive, args.problem)
    if failure:
        raise Stop(failure)
    if args.diagnosis:
        archive.diagnose(archive.history[-1]["iteration"] if args.diagnosis_of is None else args.diagnosis_of, args.diagnosis)
    print(f"new experiment: {args.hypothesis}")
    entry = {"iteration": archive.next_iteration(), "status": "", "score": None, "hypothesis": args.hypothesis, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    experiment(entry, source, "", archive, args)


def run(args):
    check_limits(args)
    archive = Archive(args.problem)
    model = Model(args.base_url, args.model) if args.max_iters > 0 and not args.candidate else None
    if not archive.accepted:
        print("experiment 0: measuring the baseline solver.py")
        source = (HERE / "solver.py").read_text(encoding="utf-8")
        result = measure(source, archive, args, 0)
        entry = {"iteration": 0, "status": "accepted", "score": result["report"]["score"], "n": result["report"]["n"], "hypothesis": "baseline", "seconds": args.gpu_budget_sec, "seed": args.seed, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        archive.add(entry, source, result, result["log"])
        print(f"  baseline score {entry['score']:.12f}")

    if args.candidate:
        try_candidate(archive, args)
    else:
        for _ in range(args.max_iters):
            check_limits(args)
            archive.reload()
            iteration = archive.next_iteration()
            print(f"experiment {iteration}: best so far {archive.best['score']:.12f}")
            entry, source, log = propose(model, archive, args, iteration)
            print(f"  hypothesis: {entry['hypothesis'][:300]}")
            experiment(entry, source, log, archive, args)
            print(f"  tokens so far: {model.usage}")
    print(f"done, best {args.problem}: {archive.best['score']:.12f} in archive/{args.problem}/{archive.best['folder']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problem", required=True, choices=tuple(verify.PROBLEMS))
    parser.add_argument("--max-iters", type=int, default=10, help="0 only measures the baseline and needs no API key")
    parser.add_argument("--gpu-budget-sec", type=int, default=600, help="search time per GPU and experiment")
    parser.add_argument("--min-quota-hours", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0, help="the same for all experiments, so that they are comparable")
    parser.add_argument("--warm-start", action="store_true", help="start every run from the best vector so far; finds better numbers, but says less about the solver")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--candidate", help="run one experiment with this solver instead of asking a language model")
    parser.add_argument("--resume", metavar="RUN_ID", help="with --candidate: fetch this earlier run (folder in runs/) instead of starting one")
    parser.add_argument("--hypothesis", default="", help="needed with --candidate")
    parser.add_argument("--diagnosis", default="", help="with --candidate: why an earlier experiment ended as it did")
    parser.add_argument("--diagnosis-of", type=int, help="number of that experiment, by default the newest")
    parser.add_argument("--slot", default="worker", help="name of the Kaggle kernel; two slots can run at the same time")
    parser.add_argument("--dry-run", action="store_true", help="measure on this computer's CPU instead of Kaggle")
    args = parser.parse_args()
    if args.candidate and not args.hypothesis:
        parser.error("--candidate needs --hypothesis")
    try:
        run(args)
    except (Stop, RemoteError) as reason:
        sys.exit(f"STOP: {reason}")
    except KeyboardInterrupt:
        sys.exit("interrupted; start again with the same command to continue")


if __name__ == "__main__":
    main()
