"""Regime map: the value of adapting across levers, compared at equal average testing.

For every point of the design (``voa.regimemap.design``: one-lever sweeps around the base and
the surge regime, and a transmission centre x spread grid) and every price per test, finds the
best static calendar, the scenario-known calendars, the two-week-learning calendars and the
tuned threshold rule (``voa.regimemap.frontier_task``), on a process pool. Results do not depend
on the number of workers.

Usage: python scripts/regime_map.py OUT.json [workers=N] [prices=p1,p2,...] [points=all|names]
         [n_train=200] [n_test=100] [reps=16] [rule_reps=2,8] [seed=20261205] [resume=PATH]
         [rule_stride=1]
  points: "all", or a comma list of sweep names (centre, spread, surge_factor, surge_share,
          surge_window, turnaround, sensitivity, grid) and point ids (p000, ...).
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

from voa.regimemap import design, frontier_task

# 14 prices per test, doubling from 2.5e-5 to 0.2048 infections per test. In the pilot, calendars spent 55-79
# tests per person at the lowest price and 0-5 at the highest (9-11 at transmission centre 0.40 with 0.0512,
# hence the two top prices); halving the spacing moved the base point's ceiling at 16 tests by about 5%.
DEFAULT_PRICES = ",".join(f"{2.5e-5 * 2 ** k:.7g}" for k in range(14))
SAVE_EVERY = 180.0  # seconds


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    opts = {"workers": os.cpu_count() or 1, "prices": DEFAULT_PRICES, "points": "all", "n_train": 200,
            "n_test": 100, "reps": 16, "rule_reps": "2,8", "seed": 20261205, "resume": "", "rule_stride": 1}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = v if isinstance(opts[k], str) else type(opts[k])(v)
    return argv[1], opts


def select(points, sweeps, spec):
    if spec == "all":
        return sorted(points)
    chosen = set()
    for name in spec.split(","):
        if name in sweeps:
            chosen.update(p for _, p in sweeps[name])
        elif name in points:
            chosen.add(name)
        else:
            raise SystemExit(f"unknown sweep or point {name!r}; sweeps: {sorted(sweeps)}")
    return sorted(chosen)


def write(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def main():
    out, o = parse(sys.argv)
    t0 = time.time()
    points, sweeps = design()
    prices = [float(p) for p in o["prices"].split(",")]
    chosen = select(points, sweeps, o["points"])
    payload = {"options": o, "numpy": np.__version__,
               "design": {"points": {k: dataclasses.asdict(v) for k, v in points.items()},
                          "sweeps": {k: [[val, pid] for val, pid in v] for k, v in sweeps.items()}},
               "prices": prices, "results": [], "complete": False}
    done = set()
    if o["resume"]:
        old = json.load(open(o["resume"]))
        keep = ("prices", "points", "n_train", "n_test", "reps", "rule_reps", "seed", "rule_stride")
        if any(old["options"][k] != o[k] for k in keep if k in old["options"]):
            raise SystemExit("resume file was written with other options")
        payload["results"] = old["results"]
        done = {(r["point"], r["price"]) for r in old["results"]}
    tasks = [{"point": pid, "levers": dataclasses.asdict(points[pid]), "price": price, "n_train": o["n_train"],
              "n_test": o["n_test"], "reps": o["reps"], "rule_reps": [int(x) for x in o["rule_reps"].split(",")],
              "seed": o["seed"], "rule_stride": o["rule_stride"]}
             for pid in chosen for price in prices if (pid, price) not in done]
    # spread long and short tasks over the pool (fixed order, so runs are repeatable)
    tasks = [tasks[i] for i in np.random.default_rng(o["seed"]).permutation(len(tasks))]
    print(f"{len(chosen)} points x {len(prices)} prices: {len(tasks)} tasks to run, {len(done)} kept; "
          f"{o['workers']} workers", flush=True)
    last = time.time()
    n_done = 0

    def record(res):
        nonlocal last, n_done
        payload["results"].append(res)
        n_done += 1
        print(f"[{n_done}/{len(tasks)}] {res['point']} price {res['price']:.3g}: {res['seconds']['total']:.0f}s "
              f"[{time.time() - t0:.0f}s]", flush=True)
        if time.time() - last > SAVE_EVERY:
            payload["seconds"] = time.time() - t0
            write(out, payload)
            last = time.time()

    if o["workers"] > 1:
        with ProcessPoolExecutor(max_workers=o["workers"], mp_context=get_context("forkserver")) as ex:
            for fut in as_completed([ex.submit(frontier_task, t) for t in tasks]):
                record(fut.result())
    else:
        for t in tasks:
            record(frontier_task(t))
    payload["results"].sort(key=lambda r: (r["point"], r["price"]))
    payload["seconds"] = time.time() - t0
    payload["complete"] = True
    write(out, payload)
    print(f"done: {len(payload['results'])} results in {payload['seconds']:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
