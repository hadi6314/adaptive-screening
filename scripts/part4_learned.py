"""Part 4 of docs/stage2_preregistration.md: the learned policies (``voa.rl.part4``).

- part=capacity (Part 4a): the four county settings' registered policies and controls retrained with the capacity
  scale known before the season, at the registered prices and seeds with the registered budget, warm start and
  checkpoint choice; each scored on Stage 1's test bank (as registered) and on Part 4's fresh bank. actors chooses
  among the registered actor ("learned") and the two controls ("calendar", "volume"): 72 policies each, 216 in all.
  With registered=PATH (the registered allocation run file, scripts/rl_map.py of 7 December), also the registered
  policies, frozen, replayed with the pre-season scale on Part 4's fresh bank (4 tasks; a secondary analysis).
- part=hard_budget (Part 4b): one policy per setting, budget (``voa.part4.HARD_BUDGETS``) and seed, trained at
  price 0 with the budget as each season's kit stock: 19 budgets x 3 seeds, 57 policies.

Usage: python scripts/part4_learned.py OUT.json part=capacity|hard_budget [actors=learned,calendar,volume]
         [registered=PATH] [settings=all|name,...] [workers=N] [alloc_workers=K] [seeds=0,1,2] [resume=PATH]
         (tests only: [iterations=N] [seasons=N] [n_fresh=N] [n_train=N] [fresh_seed=N])
OUT.json is rewritten every few minutes ("complete": false until every task has finished). A task that fails is
listed under "failed" and the run goes on; rerun with resume=OUT.json to run what is missing. Needs PyTorch (CPU).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import numpy as np
import torch

from voa import part4
from voa.rl import TORCH_VERSION
from voa.rl.part4 import learned_task
from voa.rl.ppo import config_dict
from voa.rl.settings import ALLOC, PRICES, SEEDS
from voa.rl.tasks import task_config

SAVE_EVERY = 180.0  # seconds
TASK_GB = {"single": 0.75, "allocation": 1.5}  # as scripts/rl_map.py
ACTORS = ("learned", "calendar", "volume")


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
    """As scripts/rl_map.py: as many county tasks as 80% of the memory allows."""
    if not np.isfinite(mem_gb):
        return max(1, workers // 2)
    room = 0.8 * mem_gb - workers * TASK_GB["single"]
    return int(max(1, min(workers, room // (TASK_GB["allocation"] - TASK_GB["single"]))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    opts = {"part": "", "actors": ",".join(ACTORS), "registered": "", "settings": "all",
            "workers": os.cpu_count() or 1, "alloc_workers": 0, "seeds": ",".join(str(s) for s in SEEDS),
            "iterations": 0, "seasons": 0,
            "n_fresh": part4.N_FRESH4, "n_train": 200, "fresh_seed": part4.FRESH4_SEED, "resume": ""}
    for a in argv[2:]:
        if "=" not in a:
            raise SystemExit(f"options are key=value, not {a!r}")
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = v if isinstance(opts[k], str) else type(opts[k])(v)
    if opts["part"] not in ("capacity", "hard_budget"):
        raise SystemExit("part must be capacity or hard_budget")
    bad = [a for a in opts["actors"].split(",") if a not in ACTORS]
    if bad:
        raise SystemExit(f"unknown actors {bad}; known: {list(ACTORS)}")
    known = ALLOC if opts["part"] == "capacity" else part4.HARD_BUDGETS
    if opts["settings"] != "all" and not set(opts["settings"].split(",")) <= set(known):
        raise SystemExit(f"settings: 'all' or names among {sorted(known)}")
    if opts["registered"] and opts["part"] != "capacity":
        raise SystemExit("registered= replays the registered county policies: part=capacity only")
    if opts["workers"] < 1:
        raise SystemExit("workers must be at least 1")
    if opts["alloc_workers"] <= 0:
        opts["alloc_workers"] = default_alloc_workers(opts["workers"], memory_gb())
    return argv[1], opts


def overrides(o):
    """Overrides of the registered training budget (tests only)."""
    config = {}
    if o["iterations"]:
        config["iterations"] = int(o["iterations"])
    if o["seasons"]:
        config["seasons"] = int(o["seasons"])
    return config


def chosen(o, names):
    return [s for s in names if o["settings"] == "all" or s in o["settings"].split(",")]


def task_list(o):
    seeds = [int(s) for s in o["seeds"].split(",")]
    config = overrides(o)
    small = {} if o["n_fresh"] == part4.N_FRESH4 else {"n_fresh": int(o["n_fresh"])}
    if o["fresh_seed"] != part4.FRESH4_SEED:  # tests and smoke runs: a stand-in fresh bank
        small["fresh_seed"] = int(o["fresh_seed"])
    if o["part"] == "capacity":
        tasks = [{"part": "capacity", "setting": s, "price": p, "seed": k, "oracle": False,
                  "control": None if a == "learned" else a, "config": dict(config), **small}
                 for a in o["actors"].split(",") for s in chosen(o, ALLOC) for p in PRICES[s] for k in seeds]
        if o["registered"]:
            tasks += [{"part": "replay", "setting": s, "path": o["registered"], "reps": 16, **small}
                      for s in chosen(o, ALLOC)]
        return tasks
    if o["n_train"] != 200:
        small["n_train"] = int(o["n_train"])
    return [{"part": "hard_budget", "setting": s, "level": lv, "seed": k, "config": dict(config), **small}
            for s in chosen(o, part4.HARD_BUDGETS) for lv in part4.HARD_BUDGETS[s] for k in seeds]


def key(t):
    if t["part"] == "replay":
        return ("replay", t["setting"], "", -1, "")
    lv = str(t["level"]) if t["part"] == "hard_budget" else f"{float(t['price']):.7g}"
    return (t["part"], t["setting"], lv, int(t["seed"]), t.get("control") or "")


def run(todo, workers, alloc_workers, record, fail):
    """As scripts/rl_map.py: a process pool, never more than ``alloc_workers`` county tasks at once (they start
    first, being the longest)."""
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
                running[ex.submit(learned_task, t)] = t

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
               "fresh_bank": {"master_seed": int(o["fresh_seed"]), "seasons": int(o["n_fresh"]),
                              "simulator_seed": part4.FRESH4_EVAL_SEED},
               "inputs": {os.path.basename(o["registered"]): sha256(o["registered"])} if o["registered"] else {},
               "results": [], "failed": [], "complete": False}
    if o["part"] == "capacity":
        payload["prices"] = {s: list(PRICES[s]) for s in ALLOC}
    else:
        payload["budgets"] = {s: list(v) for s, v in part4.HARD_BUDGETS.items()}
    done = set()
    if o["resume"]:
        old = json.load(open(o["resume"]))
        keep = ("part", "actors", "registered", "settings", "seeds", "iterations", "seasons", "n_fresh", "n_train",
                "fresh_seed")
        if any(old["options"].get(k) != o[k] for k in keep):
            raise SystemExit("resume file was written with other options")
        payload["results"] = old["results"]
        done = {key(r) for r in old["results"]}
    if len({key(t) for t in tasks}) != len(tasks):
        raise SystemExit("two tasks share a key")
    todo = [t for t in tasks if key(t) not in done]
    todo.sort(key=lambda t: (t["setting"] not in ALLOC, t["part"] != "replay", key(t)))
    print(f"{len(tasks)} tasks, {len(todo)} to run, {len(done)} kept; {o['workers']} workers, at most "
          f"{o['alloc_workers']} on county tasks; {payload['memory_gb']:.0f} GB memory; "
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
        print(f"[{n_done}/{len(todo)}] {' '.join(str(x) for x in key(res) if x not in ('', -1))}: "
              f"{res['seconds']['total']:.0f}s [{time.time() - t0:.0f}s]", flush=True)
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
                    record(learned_task(t))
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
