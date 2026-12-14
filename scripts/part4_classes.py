"""Part 4 of docs/stage2_preregistration.md: Stage 1's classes on Part 4's fresh banks (``voa.part4``).

- part=capacity (Part 4a): the four county settings at the allocation map's 21 prices, under the capacity scale
  known before the season: the fixed schedule and the two hotspot rules refitted on Stage 1's training bank (the
  rules retuned with the pre-season scale), the day-14 class fitted on training, the scenario-known schedules; every
  class scored on Part 4's fresh bank, the rules also on Stage 1's test bank. 84 tasks.
- part=hard_budget (Part 4b): every Stage 2 setting at each of its budgets (``voa.part4.HARD_BUDGETS``), at price 0
  with the budget as each season's kit stock: the static calendar or fixed schedule, the tuned rules, the day-14
  class fitted on training, the scenario-known calendars or schedules; every class scored on Part 4's fresh bank.
  19 tasks.

Usage: python scripts/part4_classes.py OUT.json part=capacity|hard_budget [settings=all|name,...] [workers=N]
         [resume=PATH]
         (tests only: [n_fresh=N] [n_train=N] [rule_stride=N] [fresh_seed=N])
OUT.json is rewritten every few minutes ("complete": false until every task has finished); a task that fails is
listed under "failed" and the run goes on; rerun with resume=OUT.json. NumPy only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys

from voa import jobs, part4
from voa.rl.settings import ALLOC

ALLOC_PRICES = sorted([0.00125 * 2 ** k for k in range(11)] + [0.00125 * 2 ** (k + 0.5) for k in range(10)])


def _p(q):
    return float(f"{q:.7g}")  # as the maps' scripts write their prices


def task_list(o):
    defaults = (("n_fresh", part4.N_FRESH4), ("rule_stride", 1), ("fresh_seed", part4.FRESH4_SEED))
    small = {k: int(o[k]) for k, default in defaults if int(o[k]) != default}  # tests and smoke runs only
    n_train = int(o["n_train"])
    names = ALLOC if o["part"] == "capacity" else part4.HARD_BUDGETS
    if o["settings"] != "all" and not set(o["settings"].split(",")) <= set(names):
        raise SystemExit(f"settings: 'all' or names among {sorted(names)}")
    chosen = [s for s in names if o["settings"] == "all" or s in o["settings"].split(",")]
    if o["part"] == "capacity":
        return [{"part": "capacity", "setting": s, "price": _p(q), "n_train": n_train, "reps": 16, "rule_reps": [2, 8],
                 "seed": part4.ALLOC_SEED, "max_sweeps": 40, "known_random_starts": 2, **small}
                for s in chosen for q in ALLOC_PRICES]
    return [{"part": "hard_budget", "setting": s, "level": lv, "n_train": n_train, "reps": 16, "rule_reps": [2, 8],
             "seed": part4.ALLOC_SEED if s in ALLOC else part4.REGIME_SEED, "family": "extended", "max_sweeps": 40,
             "known_random_starts": 2, **small}
            for s in chosen for lv in part4.HARD_BUDGETS[s]]


def key(t):
    return (t["part"], t["setting"], f"{float(t['price']):.7g}" if t["part"] == "capacity" else str(t["level"]))


def main():
    out, o = jobs.parse(sys.argv, __doc__, {"part": "", "settings": "all", "n_fresh": part4.N_FRESH4, "n_train": 200,
                                            "rule_stride": 1, "fresh_seed": part4.FRESH4_SEED})
    if o["part"] not in ("capacity", "hard_budget"):
        raise SystemExit("part must be capacity or hard_budget")
    tasks = task_list(o)
    jobs.run(out, o, tasks, part4.classes_task, key, label=lambda r: " ".join(key(r)[1:]),
             header={"fresh_bank": {"master_seed": int(o["fresh_seed"]), "seasons": int(o["n_fresh"]),
                                    "simulator_seed": part4.FRESH4_EVAL_SEED},
                     "budgets": {s: list(v) for s, v in part4.HARD_BUDGETS.items()}},
             keep=("part", "settings", "n_fresh", "n_train", "rule_stride", "fresh_seed"), seed=part4.ALLOC_SEED)


if __name__ == "__main__":
    main()
