"""Part 3 of docs/stage2_preregistration.md: every class of the Stage 2 settings scored on fresh
test banks (``voa.freshscores``).

Parts:
- regime: the four single-site Stage 2 points at the regime map's 27 prices: the static calendar and
  the re-tuned rule (refitted on Stage 1's training bank, as in the map), the day-14 class with its
  first two weeks fitted on the training bank, the scenario-known calendars searched on the fresh
  scenarios;
- allocation: the four Stage 2 allocation settings at the allocation map's 21 prices: the fixed
  schedule and the two hotspot rules (refitted as in the map), the day-14 class fitted on training,
  the scenario-known schedules;
- learned: the registered learned policies, read from the two Stage 2 run files (rl_single=PATH,
  rl_allocation=PATH: the outputs of scripts/rl_map.py of 7 December), played on the fresh banks
  (needs PyTorch).
The controls (scripts/rl_map.py controls=calendar,volume fresh=yes) and the classes on the learned
policies' menu (scripts/allocation_menu_map.py) score themselves on the same fresh banks.

Usage: python scripts/fresh_bank_scores.py OUT.json [workers=N] [parts=regime,allocation,learned]
         [rl_single=PATH] [rl_allocation=PATH] [resume=PATH]
OUT.json is rewritten every few minutes ("complete": false until every task has finished); a task
that fails is listed under "failed" and the run goes on; rerun with resume=OUT.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import dataclasses
import hashlib
import sys

from voa import allocmap, freshscores, jobs, regimemap
from voa.freshbank import FRESH_EVAL_SEED, FRESH_SEED, N_FRESH
from voa.rl.settings import ALLOC, SINGLE

REGIME_SEED, ALLOC_SEED = 20261205, 20261206  # the maps' seeds
REGIME_PRICES = sorted([2.5e-5 * 2 ** k for k in range(14)] + [2.5e-5 * 2 ** (k + 0.5) for k in range(13)])
ALLOC_PRICES = sorted([0.00125 * 2 ** k for k in range(11)] + [0.00125 * 2 ** (k + 0.5) for k in range(10)])


def _p(q):
    return float(f"{q:.7g}")  # as the maps' scripts write their prices


def task_list(o):
    parts = o["parts"].split(",")
    points, _ = regimemap.design()
    design = allocmap.design()
    tasks = []
    if "regime" in parts:
        tasks += [{"map": "regime", "point": p, "levers": dataclasses.asdict(points[p]), "price": _p(q), "n_train": 200,
                   "reps": 16, "rule_reps": [2, 8], "seed": REGIME_SEED, "family": "extended"}
                  for p in SINGLE.values() for q in REGIME_PRICES]
    if "allocation" in parts:
        tasks += [{"map": "allocation", "setting": s, "spec": dataclasses.asdict(design[s]), "price": _p(q),
                   "n_train": 200, "reps": 16, "rule_reps": [2, 8], "seed": ALLOC_SEED, "max_sweeps": 40,
                   "known_random_starts": 2} for s in ALLOC.values() for q in ALLOC_PRICES]
    if "learned" in parts:
        for name, path in (("single", o["rl_single"]), ("allocation", o["rl_allocation"])):
            if not path:
                raise SystemExit(f"parts=learned needs rl_{name}=PATH (the Stage 2 run file)")
            names = SINGLE if name == "single" else ALLOC
            tasks += [{"map": "learned", "setting": s, "price": 0.0, "path": path, "reps": 16} for s in names]
    return tasks


def worker(task):
    if task["map"] == "regime":
        return freshscores.regime_fresh_task(task)
    if task["map"] == "allocation":
        return freshscores.alloc_fresh_task(task)
    return freshscores.learned_fresh_task(task)


def key(t):
    return (t["map"], t.get("point") or t.get("setting"), float(t["price"]))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out, o = jobs.parse(sys.argv, __doc__, {"parts": "regime,allocation,learned", "rl_single": "", "rl_allocation": ""})
    if not set(o["parts"].split(",")) <= {"regime", "allocation", "learned"}:
        raise SystemExit("parts: regime, allocation, learned")
    tasks = task_list(o)
    inputs = {os.path.basename(p): sha256(p) for p in (o["rl_single"], o["rl_allocation"]) if p}
    jobs.run(out, o, tasks, worker, key, label=lambda r: f"{r['map']} {key(r)[1]} price {r['price']:.4g}",
             header={"fresh_bank": {"master_seed": FRESH_SEED, "seasons": N_FRESH, "simulator_seed": FRESH_EVAL_SEED},
                     "inputs": inputs},
             keep=("parts", "rl_single", "rl_allocation"), seed=REGIME_SEED)


if __name__ == "__main__":
    main()
