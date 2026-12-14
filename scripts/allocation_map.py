"""Allocation map: the value of adapting where (and when) to screen, for the ten-county allocation task,
compared at equal average testing.

For every setting (``voa.allocmap.design``: the five network regimes at three budgets, and the
registered budget with a one-county surge or wide transmission uncertainty) and every price per
test, finds the best fixed schedule, the scenario-known schedules, the two-week-learning schedules and
the tuned hotspot rules (``voa.allocmap.alloc_task``), on a process pool. Results do not depend on the
number of workers.

Usage: python scripts/allocation_map.py OUT.json [workers=N] [prices=p1,p2,...] [settings=all|ids]
         [n_train=200] [n_test=100] [reps=16] [rule_reps=2,8] [seed=20261206] [max_sweeps=40]
         [resume=PATH]
  settings: "all", or a comma list of setting ids (a00, ...), regimes (independent, ...), levers
            (local_surge, wide_transmission) or "budgets" (the 15 settings without a lever).
  resume: a JSON written by an earlier run with the same options; its finished tasks are kept.
OUT.json is rewritten every few minutes while the run goes on ("complete": false until the end).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from voa.allocmap import LEVERS, REGIMES, alloc_task, design

# 11 prices per test, doubling from 0.00125 to 1.28 infections per test. In the pilot (independent regime,
# registered budget) every class spent nearly the whole capacity up to 0.02, the fixed schedule nothing from 0.16
# and the scenario-known schedules nothing from 0.32. The ends leave room for settings whose tests are worth less
# (the doubled budget) or more.
DEFAULT_PRICES = ",".join(f"{0.00125 * 2 ** k:.7g}" for k in range(11))
SAVE_EVERY = 180.0  # seconds


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    opts = {"workers": os.cpu_count() or 1, "prices": DEFAULT_PRICES, "settings": "all", "n_train": 200,
            "n_test": 100, "reps": 16, "rule_reps": "2,8", "seed": 20261206, "max_sweeps": 40, "resume": ""}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = v if isinstance(opts[k], str) else type(opts[k])(v)
    return argv[1], opts


def select(settings, spec):
    if spec == "all":
        return sorted(settings)
    chosen = set()
    for name in spec.split(","):
        if name in settings:
            chosen.add(name)
        elif name in REGIMES:
            chosen.update(k for k, s in settings.items() if s.regime == name)
        elif name in LEVERS[1:]:
            chosen.update(k for k, s in settings.items() if s.lever == name)
        elif name == "budgets":
            chosen.update(k for k, s in settings.items() if s.lever == "none")
        else:
            raise SystemExit(f"unknown setting {name!r}")
    return sorted(chosen)


def write(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def main():
    out, o = parse(sys.argv)
    t0 = time.time()
    settings = design()
    prices = [float(p) for p in o["prices"].split(",")]
    chosen = select(settings, o["settings"])
    payload = {"options": o, "numpy": np.__version__,
               "design": {k: dataclasses.asdict(v) for k, v in settings.items()},
               "prices": prices, "results": [], "complete": False}
    done = set()
    if o["resume"]:
        old = json.load(open(o["resume"]))
        keep = ("prices", "settings", "n_train", "n_test", "reps", "rule_reps", "seed", "max_sweeps")
        if any(old["options"][k] != o[k] for k in keep if k in old["options"]):
            raise SystemExit("resume file was written with other options")
        payload["results"] = old["results"]
        done = {(r["setting"], r["price"]) for r in old["results"]}
    tasks = [{"setting": sid, "spec": dataclasses.asdict(settings[sid]), "price": price, "n_train": o["n_train"],
              "n_test": o["n_test"], "reps": o["reps"], "rule_reps": [int(x) for x in o["rule_reps"].split(",")],
              "seed": o["seed"], "max_sweeps": o["max_sweeps"]}
             for sid in chosen for price in prices if (sid, price) not in done]
    tasks = [tasks[i] for i in np.random.default_rng(o["seed"]).permutation(len(tasks))]
    print(f"{len(chosen)} settings x {len(prices)} prices: {len(tasks)} tasks to run, {len(done)} kept; "
          f"{o['workers']} workers", flush=True)
    last = time.time()
    n_done = 0

    def record(res):
        nonlocal last, n_done
        payload["results"].append(res)
        n_done += 1
        print(f"[{n_done}/{len(tasks)}] {res['setting']} price {res['price']:.3g}: {res['seconds']['total']:.0f}s "
              f"[{time.time() - t0:.0f}s]", flush=True)
        if time.time() - last > SAVE_EVERY:
            payload["seconds"] = time.time() - t0
            write(out, payload)
            last = time.time()

    if o["workers"] > 1:
        with ProcessPoolExecutor(max_workers=o["workers"], mp_context=get_context("forkserver")) as ex:
            for fut in as_completed([ex.submit(alloc_task, t) for t in tasks]):
                record(fut.result())
    else:
        for t in tasks:
            record(alloc_task(t))
    payload["results"].sort(key=lambda r: (r["setting"], r["price"]))
    payload["seconds"] = time.time() - t0
    payload["complete"] = True
    write(out, payload)
    print(f"done: {len(payload['results'])} results in {payload['seconds']:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
