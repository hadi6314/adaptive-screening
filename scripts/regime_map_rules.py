"""Regime map, rule class only: re-tunes the threshold rules with a wider rule family at every point and
price of the regime map, with the same banks, seeds and random-number streams as
``scripts/regime_map.py``, so the results replace the rule class of that run.

The default family (``voa.regimemap.FAMILIES["extended"]``, 3,840 rules) adds fallback cadences of
every 10th, 15th and 20th operating day and two gentler escalation ladders, (10, 5, 3) and (15, 10, 5)
instead of (5, 3, 1). With the Stage 1 fallbacks (none or every 5th operating day) the rules can spend
fewer than 16 tests per person only by switching screening off for good after a quiet week.

Usage: python scripts/regime_map_rules.py OUT.json [workers=N] [prices=p1,p2,...] [points=all|names]
         [n_train=200] [n_test=100] [reps=16] [rule_reps=2,8] [seed=20261205] [family=extended]
         [resume=PATH]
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

from voa.regimemap import FAMILIES, design, rule_task

DEFAULT_PRICES = ",".join(f"{2.5e-5 * 2 ** k:.7g}" for k in range(14))  # as scripts/regime_map.py
SAVE_EVERY = 180.0  # seconds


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


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    opts = {"workers": os.cpu_count() or 1, "prices": DEFAULT_PRICES, "points": "all", "n_train": 200,
            "n_test": 100, "reps": 16, "rule_reps": "2,8", "seed": 20261205,
            "family": "extended", "resume": ""}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = v if isinstance(opts[k], str) else type(opts[k])(v)
    return argv[1], opts


def main():
    out, o = parse(sys.argv)
    t0 = time.time()
    points, sweeps = design()
    prices = [float(p) for p in o["prices"].split(",")]
    chosen = select(points, sweeps, o["points"])
    if o["family"] not in FAMILIES:
        raise SystemExit(f"unknown family {o['family']!r}; known: {sorted(FAMILIES)}")
    payload = {"options": o, "numpy": np.__version__,
               "design": {"points": {k: dataclasses.asdict(v) for k, v in points.items()},
                          "sweeps": {k: [[val, pid] for val, pid in v] for k, v in sweeps.items()}},
               "prices": prices, "results": [], "complete": False}
    done = set()
    if o["resume"]:
        old = json.load(open(o["resume"]))
        keep = ("prices", "points", "n_train", "n_test", "reps", "rule_reps", "seed", "family")
        if any(old["options"][k] != o[k] for k in keep if k in old["options"]):
            raise SystemExit("resume file was written with other options")
        payload["results"] = old["results"]
        done = {(r["point"], r["price"]) for r in old["results"]}
    tasks = [{"point": pid, "levers": dataclasses.asdict(points[pid]), "price": price, "n_train": o["n_train"],
              "n_test": o["n_test"], "reps": o["reps"], "rule_reps": [int(x) for x in o["rule_reps"].split(",")],
              "seed": o["seed"], "family": o["family"]}
             for pid in chosen for price in prices if (pid, price) not in done]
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
            for fut in as_completed([ex.submit(rule_task, t) for t in tasks]):
                record(fut.result())
    else:
        for t in tasks:
            record(rule_task(t))
    payload["results"].sort(key=lambda r: (r["point"], r["price"]))
    payload["seconds"] = time.time() - t0
    payload["complete"] = True
    write(out, payload)
    print(f"done: {len(payload['results'])} results in {payload['seconds']:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
