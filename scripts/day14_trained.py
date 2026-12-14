"""The day-14 class with its first two weeks fitted on the training banks (Part 3 of
docs/stage2_preregistration.md; the first pre-submission review).

The maps' day-14 class (``learn14``) fits its common first two weeks on the test scenarios it is
scored on. This run fits them on each setting's 200 training scenarios instead, holds them fixed,
and searches each test scenario's calendar or schedule after day 14 as before
(``voa.regimemap.learn14_trained_task``, ``voa.allocmap.learn14_trained_task``). The static/fixed
class and the in-sample day-14 class are recomputed beside it with the maps' code and random
numbers, so the three line up with the published maps. It runs at the prices listed in
``src/voa/data/day14_trained_prices.json``: those around 16 tests per person at every regime-map
point and around the full budget at every allocation setting (and the Stage 2 spends).

Usage: python scripts/day14_trained.py OUT.json [workers=N] [maps=regime,allocation] [resume=PATH]
OUT.json is rewritten every few minutes ("complete": false until every task has finished); a task
that fails is listed under "failed" and the run goes on; rerun with resume=OUT.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import dataclasses
import json
import sys
from importlib import resources

from voa import allocmap, jobs, regimemap

REGIME_SEED, ALLOC_SEED = 20261205, 20261206  # the maps' seeds (scripts/regime_map.py, scripts/allocation_map.py)


def prices():
    return json.loads(resources.files("voa").joinpath("data/day14_trained_prices.json").read_text())


def task_list(maps):
    pr = prices()
    points, _ = regimemap.design()
    settings = allocmap.design()
    tasks = []
    if "regime" in maps:
        tasks += [{"map": "regime", "point": p, "levers": dataclasses.asdict(points[p]), "price": float(q),
                   "n_train": 200, "n_test": 100, "reps": 16, "seed": REGIME_SEED}
                  for p, qs in sorted(pr["regime"].items()) for q in qs]
    if "allocation" in maps:
        tasks += [{"map": "allocation", "setting": s, "spec": dataclasses.asdict(settings[s]), "price": float(q),
                   "n_train": 200, "n_test": 100, "reps": 16, "seed": ALLOC_SEED, "max_sweeps": 40}
                  for s, qs in sorted(pr["allocation"].items()) for q in qs]
    return tasks


def worker(task):
    res = (regimemap.learn14_trained_task if task["map"] == "regime" else allocmap.learn14_trained_task)(task)
    res["map"] = task["map"]
    return res


def key(t):
    return (t["map"], t.get("point") or t.get("setting"), float(t["price"]))


def main():
    out, o = jobs.parse(sys.argv, __doc__, {"maps": "regime,allocation"})
    maps = o["maps"].split(",")
    if not set(maps) <= {"regime", "allocation"}:
        raise SystemExit("maps: regime, allocation or both")
    tasks = task_list(maps)
    jobs.run(out, o, tasks, worker, key, label=lambda r: f"{r['map']} {key(r)[1]} price {r['price']:.4g}",
             header={"prices_file": prices()["sources"]}, keep=("maps",), seed=REGIME_SEED)


if __name__ == "__main__":
    main()
