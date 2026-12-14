"""Stage 2: train recurrent PPO policies at the Stage 2 settings and score them on Stage 1's test banks.

Every task trains one policy (one setting, price per test and seed; ``voa.rl.tasks.rl_task``): fresh
training seasons at every iteration, the checkpoint chosen on a fixed validation bank, then the
deterministic policy scored on the setting's Stage 1 test bank with Stage 1's simulator seed and 16
replicates, so the results line up with every Stage 1 class. Allocation tasks first imitate Stage 1's
fixed county schedule at their price (``voa.rl.warmstart``). The oracle tasks train an actor that is
also told the scenario (``voa.rl.settings.ORACLE``): how close training can get to the ceiling.

Usage: python scripts/rl_map.py OUT.json [workers=N] [alloc_workers=K] [settings=all|single|allocation|name,...]
         [seeds=0,1,2] [oracle=yes|no|only] [controls=none|calendar,volume] [fresh=no|yes]
         [iterations=N] [seasons=N] [resume=PATH]
- workers: processes (default: all cores); alloc_workers: at most this many allocation tasks at once,
  which need several times the memory of single-site tasks (default: what 80% of this machine's
  memory allows, at the per-task peaks measured in the pilot);
- iterations, seasons: override the training budget of every task (default: the registered one);
- controls: instead of the registered actors, train these controls (``voa.rl.features.CONTROLS``:
  "calendar" sees only the calendar and its own orders, "volume" also the volumes tested), at the
  registered prices and seeds with the registered budget; no oracle tasks (Part 3 of the
  pre-registration);
- fresh: also score every policy on its setting's fresh test bank (``voa.rl.tasks.fresh_test_bank``).
OUT.json is rewritten every few minutes while the run goes on ("complete": false until every task
has finished). A task that fails is listed under "failed" and the run goes on; rerun with
resume=OUT.json to run what is missing. Each result holds the learning curve, the chosen checkpoint's
weights (base64 float32), and per-scenario infections and tests per person on the validation and
test banks. Needs PyTorch (CPU is enough).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import numpy as np
import torch

from voa.rl import TORCH_VERSION
from voa.rl.ppo import config_dict
from voa.rl.features import CONTROLS
from voa.rl.settings import ALLOC, ORACLE, PRICES, SEEDS, SINGLE
from voa.rl.tasks import rl_task, task_config

SAVE_EVERY = 180.0  # seconds
# Peak memory per task (GB), with a margin over the pilot's peaks (0.44 single site, 1.0 allocation):
# an allocation task backpropagates through 16 weeks for ten counties.
TASK_GB = {"single": 0.75, "allocation": 1.5}


def write(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def memory_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return float("nan")


def default_alloc_workers(workers, mem_gb):
    """As many allocation tasks as 80% of the memory allows, with the other workers on single-site tasks."""
    if not np.isfinite(mem_gb):
        return max(1, workers // 2)
    room = 0.8 * mem_gb - workers * TASK_GB["single"]
    return int(max(1, min(workers, room // (TASK_GB["allocation"] - TASK_GB["single"]))))


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    opts = {"workers": os.cpu_count() or 1, "alloc_workers": 0, "settings": "all",
            "seeds": ",".join(str(s) for s in SEEDS), "oracle": "yes", "controls": "none", "fresh": "no",
            "iterations": 0, "seasons": 0, "resume": ""}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = v if isinstance(opts[k], str) else type(opts[k])(v)
    if opts["oracle"] not in ("yes", "no", "only"):
        raise SystemExit("oracle must be yes, no or only")
    if opts["fresh"] not in ("yes", "no"):
        raise SystemExit("fresh must be yes or no")
    if opts["controls"] != "none":
        bad = [c for c in opts["controls"].split(",") if c not in CONTROLS]
        if bad:
            raise SystemExit(f"unknown controls {bad}; known: {list(CONTROLS)}")
    if opts["workers"] < 1:
        raise SystemExit("workers must be at least 1")
    if opts["alloc_workers"] <= 0:
        opts["alloc_workers"] = default_alloc_workers(opts["workers"], memory_gb())
    return argv[1], opts


def chosen_settings(spec):
    if spec == "all":
        return list(SINGLE) + list(ALLOC)
    if spec == "single":
        return list(SINGLE)
    if spec == "allocation":
        return list(ALLOC)
    names = spec.split(",")
    for n in names:
        if n not in PRICES:
            raise SystemExit(f"unknown setting {n!r}; known: {sorted(PRICES)}")
    return names


def overrides(o):
    """The run's overrides of the registered training budget."""
    config = {}
    if o["iterations"]:
        config["iterations"] = int(o["iterations"])
    if o["seasons"]:
        config["seasons"] = int(o["seasons"])
    return config


def task_list(o):
    settings = chosen_settings(o["settings"])
    seeds = [int(s) for s in o["seeds"].split(",")]
    config = overrides(o)
    fresh = o["fresh"] == "yes"
    tasks = []
    if o["controls"] != "none":
        return [{"setting": s, "price": p, "seed": k, "oracle": False, "control": c, "fresh": fresh,
                 "config": dict(config)}
                for c in o["controls"].split(",") for s in settings for p in PRICES[s] for k in seeds]
    if o["oracle"] != "only":
        tasks += [{"setting": s, "price": p, "seed": k, "oracle": False, "config": dict(config)}
                  for s in settings for p in PRICES[s] for k in seeds]
    if o["oracle"] != "no":
        tasks += [{"setting": s, "price": p, "seed": k, "oracle": True, "config": dict(config)}
                  for s, p in ORACLE if s in settings for k in seeds]
    if fresh:
        for t in tasks:
            t["fresh"] = True
    return tasks


def key(t):
    return (t["setting"], float(t["price"]), int(t["seed"]), bool(t["oracle"]), t.get("control") or "")


def run(todo, workers, alloc_workers, record, fail):
    """Run the tasks on a process pool, never more than ``alloc_workers`` allocation tasks at once
    (they start first, being the longest); the other workers take single-site tasks."""
    heavy = [t for t in todo if t["setting"] in ALLOC]
    light = [t for t in todo if t["setting"] not in ALLOC]
    running = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as ex:
        def fill():
            while len(running) < workers:
                n_heavy = sum(1 for t in running.values() if t["setting"] in ALLOC)
                if heavy and n_heavy < alloc_workers:
                    t = heavy.pop(0)
                elif light:
                    t = light.pop(0)
                else:
                    return
                running[ex.submit(rl_task, t)] = t

        fill()
        while running:
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for f in done:
                t = running.pop(f)
                try:
                    record(f.result())
                except BrokenProcessPool:
                    raise
                except Exception:  # noqa: BLE001 -- keep going; the task is listed as failed
                    fail(t, traceback.format_exc())
            fill()


def main():
    out, o = parse(sys.argv)
    t0 = time.time()
    tasks = task_list(o)
    payload = {"options": o, "numpy": np.__version__, "torch": torch.__version__, "torch_expected": TORCH_VERSION,
               "memory_gb": memory_gb(), "cpu_count": os.cpu_count(),
               "ppo_config": {k: config_dict(task_config(k, overrides(o))) for k in ("cadence", "allocation")},
               "prices": {s: list(PRICES[s]) for s in chosen_settings(o["settings"])},
               "results": [], "failed": [], "complete": False}
    done = set()
    if o["resume"]:
        old = json.load(open(o["resume"]))
        keep = ("settings", "seeds", "oracle", "controls", "fresh", "iterations", "seasons")
        defaults = {"controls": "none", "fresh": "no"}  # files written before these options existed
        if any(old["options"].get(k, defaults.get(k)) != o[k] for k in keep):
            raise SystemExit("resume file was written with other options")
        payload["results"] = old["results"]
        done = {key(r) for r in old["results"]}
    todo = [t for t in tasks if key(t) not in done]
    # long tasks first within each kind: the allocation settings, then the single site
    todo.sort(key=lambda t: (t["setting"] in SINGLE, t["setting"], t.get("control") or "", t["price"], t["seed"],
                             t["oracle"]))
    print(f"{len(tasks)} tasks, {len(todo)} to run, {len(done)} kept; {o['workers']} workers, at most "
          f"{o['alloc_workers']} on allocation tasks; {payload['memory_gb']:.0f} GB memory; "
          f"torch {torch.__version__}, numpy {np.__version__}", flush=True)
    last = time.time()
    n_done = 0

    def save(force=False):
        nonlocal last
        if force or time.time() - last > SAVE_EVERY:
            payload["seconds"] = time.time() - t0
            write(out, payload)
            last = time.time()

    def record(res):
        nonlocal n_done
        payload["results"].append(res)
        n_done += 1
        print(f"[{n_done}/{len(todo)}] {res['setting']} price {res['price']:.3g} seed {res['seed']}"
              f"{' oracle' if res['oracle'] else ''}{' ' + res['control'] if res.get('control') else ''}: "
              f"best iteration {res['best_iteration']}, "
              f"{res['seconds']['total']:.0f}s, {res.get('max_rss_mb', float('nan')):.0f} MB "
              f"[{time.time() - t0:.0f}s]", flush=True)
        save()

    def fail(task, tb):
        payload["failed"].append({"task": task, "traceback": tb})
        print(f"FAILED {key(task)}:\n{tb}", flush=True)
        save(force=True)

    try:
        if o["workers"] > 1:
            run(todo, o["workers"], o["alloc_workers"], record, fail)
        else:
            for t in todo:
                try:
                    record(rl_task(t))
                except Exception:  # noqa: BLE001
                    fail(t, traceback.format_exc())
    except BrokenProcessPool:
        save(force=True)
        raise SystemExit(f"a worker process died (often: out of memory). {len(payload['results'])} results are "
                         f"saved in {out}; rerun with resume={out} and a smaller alloc_workers or workers.")
    payload["results"].sort(key=key)
    payload["complete"] = not payload["failed"] and len(payload["results"]) == len(tasks)
    save(force=True)
    print(f"done: {len(payload['results'])} results, {len(payload['failed'])} failed, in {payload['seconds']:.0f}s "
          f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
