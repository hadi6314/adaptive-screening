"""Allocation classes on the learned policies' weekly menu (Part 3 of
docs/stage2_preregistration.md; the first pre-submission review).

At the four Stage 2 allocation settings (independent and sparse at half the registered budget,
travelling wave and synchronized at the registered budget) and the allocation map's 21 prices,
finds every class on the learned policies' menu (a weekly spend and county tilts;
``voa.allocmenu.menu_task``): the fixed schedule (training bank), the scenario-known schedules,
the day-14 schedules with their first two weeks fitted in sample and on the training bank, and a
weekly hotspot rule on the menu, tuned on the training bank; each scored under mean field and in
the simulator on the Stage 1 test bank and (fresh=yes, the default) on the fresh test bank
(``voa.freshbank``), the fixed schedule and the rules held as fitted.

Usage: python scripts/allocation_menu_map.py OUT.json [workers=N] [settings=a00,a03,a10,a13]
         [prices=p1,...] [fresh=yes|no] [resume=PATH]
OUT.json is rewritten every few minutes ("complete": false until every task has finished); a task
that fails is listed under "failed" and the run goes on; rerun with resume=OUT.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import dataclasses
import sys

from voa import allocmap, allocmenu, jobs
from voa.rl.settings import ALLOC

SEED = 20261206  # the allocation map's seed (scripts/allocation_map.py): its banks, searches and random numbers
# The allocation map's prices: 11 doubling from 0.00125 (6 December) and the 10 half-steps between them (9 December)
PRICES = ",".join(f"{q:.7g}" for q in sorted([0.00125 * 2 ** k for k in range(11)]
                                              + [0.00125 * 2 ** (k + 0.5) for k in range(10)]))


def task_list(o):
    design = allocmap.design()
    settings = o["settings"].split(",")
    for s in settings:
        if s not in design:
            raise SystemExit(f"unknown setting {s!r}")
    prices = [float(q) for q in o["prices"].split(",")]
    return [{"setting": s, "spec": dataclasses.asdict(design[s]), "price": q, "n_train": 200, "n_test": 100,
             "reps": 16, "rule_reps": [2, 8], "seed": SEED, "max_sweeps": 40, "known_random_starts": 2,
             "fresh": o["fresh"] == "yes"} for s in settings for q in prices]


def key(t):
    return (t["setting"], float(t["price"]))


def main():
    out, o = jobs.parse(sys.argv, __doc__, {"settings": ",".join(ALLOC.values()), "prices": PRICES, "fresh": "yes"})
    if o["fresh"] not in ("yes", "no"):
        raise SystemExit("fresh must be yes or no")
    jobs.run(out, o, task_list(o), allocmenu.menu_task, key, label=lambda r: f"{r['setting']} price {r['price']:.4g}",
             keep=("settings", "prices", "fresh"), seed=SEED)


if __name__ == "__main__":
    main()
