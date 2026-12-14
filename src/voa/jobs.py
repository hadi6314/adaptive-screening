"""The process pool behind the scripts of Part 3 and the revision (``scripts/day14_trained.py``,
``scripts/allocation_menu_map.py``, ``scripts/fresh_bank_scores.py``, ``scripts/regime_draws.py``),
as the earlier map scripts run theirs: tasks run on a forkserver pool in a fixed order, results do
not depend on the number of workers, the output is rewritten every few minutes ("complete": false
until the end), a task that fails is listed under "failed" while the run goes on, and a rerun with
resume=OUT.json keeps the finished tasks and runs the rest."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import numpy as np

SAVE_EVERY = 180.0  # seconds


def parse(argv, doc: str, defaults: dict):
    """OUT.json and key=value options over ``defaults`` (each option takes its default's type)."""
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(doc)
    opts = {"workers": os.cpu_count() or 1, "resume": "", **defaults}
    for a in argv[2:]:
        if "=" not in a:
            raise SystemExit(f"options are key=value, not {a!r}")
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = v if isinstance(opts[k], str) else type(opts[k])(v)
    if opts["workers"] < 1:
        raise SystemExit("workers must be at least 1")
    return argv[1], opts


def write(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def run(out: str, opts: dict, tasks: list, worker, key, label=lambda r: "", header: dict | None = None,
        keep=(), seed: int = 0, order: str = "shuffle"):
    """Run ``worker`` on every task not finished in ``opts["resume"]``. ``key(task)`` and
    ``key(result)`` must agree (a result's identity); ``keep``: the options a resumed file must share;
    ``order``: "shuffle" (long and short tasks spread over the pool, by ``seed``) or "as given"."""
    t0 = time.time()
    payload = {"options": opts, "numpy": np.__version__, "python": sys.version.split()[0], **(header or {}),
               "results": [], "failed": [], "complete": False}
    done = set()
    if opts.get("resume"):
        old = json.load(open(opts["resume"]))
        if any(old["options"].get(k) != opts[k] for k in keep):
            raise SystemExit("resume file was written with other options")
        payload["results"] = old["results"]
        done = {key(r) for r in old["results"]}
    if len({key(t) for t in tasks}) != len(tasks):
        raise ValueError("two tasks share a key")
    todo = [t for t in tasks if key(t) not in done]
    if order == "shuffle":
        todo = [todo[i] for i in np.random.default_rng(seed).permutation(len(todo))]
    workers = int(opts["workers"])
    print(f"{len(tasks)} tasks, {len(todo)} to run, {len(done)} kept; {workers} workers; numpy {np.__version__}",
          flush=True)
    last = [time.time()]
    n_done = [0]

    def save(force=False):
        if force or time.time() - last[0] > SAVE_EVERY:
            payload["seconds"] = time.time() - t0
            write(out, payload)
            last[0] = time.time()

    def record(res):
        payload["results"].append(res)
        n_done[0] += 1
        secs = res.get("seconds", {}).get("total", float("nan"))
        print(f"[{n_done[0]}/{len(todo)}] {label(res)}: {secs:.0f}s [{time.time() - t0:.0f}s]", flush=True)
        save()

    def fail(task, tb):
        payload["failed"].append({"task": task, "traceback": tb})
        print(f"FAILED {key(task)}:\n{tb}", flush=True)
        save(force=True)

    try:
        if workers > 1 and len(todo) > 1:
            pending = list(todo)
            running = {}
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as ex:
                while pending or running:
                    while pending and len(running) < workers:
                        t = pending.pop(0)
                        running[ex.submit(worker, t)] = t
                    finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
                    for f in finished:
                        t = running.pop(f)
                        try:
                            record(f.result())
                        except BrokenProcessPool:
                            raise
                        except Exception:  # noqa: BLE001 -- keep going; the task is listed as failed
                            fail(t, traceback.format_exc())
        else:
            for t in todo:
                try:
                    record(worker(t))
                except Exception:  # noqa: BLE001
                    fail(t, traceback.format_exc())
    except BrokenProcessPool:
        save(force=True)
        raise SystemExit(f"a worker process died (often: out of memory). {len(payload['results'])} results are "
                         f"saved in {out}; rerun with resume={out} and fewer workers.")
    payload["results"].sort(key=lambda r: tuple(str(x) for x in key(r)))
    payload["complete"] = not payload["failed"] and len(payload["results"]) == len(tasks)
    save(force=True)
    print(f"done: {len(payload['results'])} results, {len(payload['failed'])} failed, in {payload['seconds']:.0f}s "
          f"-> {out}", flush=True)
    return payload
