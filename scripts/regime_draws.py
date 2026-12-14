"""New settings for the stylized model's out-of-sample check (Part 3 of
docs/stage2_preregistration.md; the first pre-submission review).

The stylized model's constant was calibrated on the regime map, and its fit was measured on the map
itself. This run draws new settings within the map's lever ranges by Latin hypercube
(``voa.regimemap.random_points``: 32 settings) and, at the map's 27 prices, finds the map's classes
under mean field, as the map finds them: the static calendar on the training bank, the
scenario-known and day-14 calendars on the test bank (``voa.regimemap.mf_frontier_task``), so the
frozen approximation can be checked against the ceilings there.

Usage: python scripts/regime_draws.py OUT.json [workers=N] [n_points=32] [resume=PATH]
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

from voa import jobs, regimemap

PRICES = sorted(float(f"{q:.7g}") for q in [2.5e-5 * 2 ** k for k in range(14)] + [2.5e-5 * 2 ** (k + 0.5) for k in range(13)])


def key(t):
    return (t["point"], float(t["price"]))


def main():
    out, o = jobs.parse(sys.argv, __doc__, {"n_points": 32})
    points = regimemap.random_points(o["n_points"])
    tasks = [{"point": p, "levers": dataclasses.asdict(lev), "price": q, "n_train": 200, "n_test": 100}
             for p, lev in points.items() for q in PRICES]
    jobs.run(out, o, tasks, regimemap.mf_frontier_task, key, label=lambda r: f"{r['point']} price {r['price']:.4g}",
             header={"points": {p: dataclasses.asdict(v) for p, v in points.items()}, "prices": PRICES,
                     "draw_seed": regimemap.DRAW_SEED}, keep=("n_points",), seed=regimemap.DRAW_SEED)


if __name__ == "__main__":
    main()
