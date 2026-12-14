"""School-size ceiling on report-driven screening: belief-state information relaxation.

For each test scenario and replicate path of a school-size regime:
  1. the belief model (posterior over hidden exposed and infectious counts given everything a
     report-driven policy sees; the scenario revealed, as in the large-population ceiling)
     runs the tuned threshold rule and the static plan on the path's observation noise;
  2. a local search finds the best calendar in hindsight of that noise, from several starts
     (the rule's realized calendar, the static plan and, where outbreaks stay on the grid, no
     screening), optionally minus a penalty with conditional mean zero;
  3. the mean over paths of the hindsight optimum bounds from below the expected loss of
     every report-driven full-roster policy (Haugh and Lacedelli, 2020), up to search error.

Penalty "continuation": the value of a belief is approximated by the best of mean-field
continuations "next screen on the j-th operating day, then the scenario's mean-field calendar",
linear in the posterior means; the penalty is that value after each day's observations minus
its exact expectation over all possible observations.

Usage (Databricks: script=belief_bounds.py, args="school_1000 workers=62"):
  python scripts/belief_bounds.py OUT.json REGIME [workers=N] [scenarios=100] [replicates=2]
         [penalty=continuation|none] [horizon=15] [scale=1.0] [paths_per_task=2] [seed=20261204]
         [starts=rule,static,empty] [mem_budget=4000000]

Memory: each worker's largest array in the belief update is capped at mem_budget float64
numbers (32 MB by default), which keeps a worker under about 250 MB even on the largest
wide-surge outbreaks.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from voa.beliefbound import SCHOOL_SETTINGS, bound_task, mf_continuation_tables
from voa.meanfield import weekly_calendar
from voa.mfsearch import best_calendar
from voa.regimes import STAGE1_ZETA, regime_banks


def parse(argv):
    out, regime = argv[1], argv[2]
    opts = {"workers": os.cpu_count() or 1, "scenarios": 100, "replicates": 2, "penalty": "continuation",
            "horizon": 15, "scale": 1.0, "paths_per_task": 2, "seed": 20261204, "starts": "",
            "mem_budget": 4_000_000}
    for a in argv[3:]:
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = type(opts[k])(v) if not isinstance(opts[k], str) else v
    if regime not in SCHOOL_SETTINGS:
        raise SystemExit(f"regime must be one of {sorted(SCHOOL_SETTINGS)}")
    return out, regime, opts


def mean_ci(x, groups):
    """Mean and 95% interval, clustered by scenario."""
    x, groups = np.asarray(x, float), np.asarray(groups)
    g = np.unique(groups)
    cm = np.array([x[groups == k].mean() for k in g])
    ci = None
    if len(g) > 1:
        se = cm.std(ddof=1) / np.sqrt(len(g))
        ci = [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]
    return {"mean": float(x.mean()), "ci95": ci, "n_paths": int(len(x)), "n_scenarios": int(len(g))}


def main():
    out, regime, o = parse(sys.argv)
    t0 = time.time()
    _, test, pop = regime_banks(regime)
    zeta = STAGE1_ZETA[regime]
    cfg = SCHOOL_SETTINGS[regime]
    scen = np.arange(min(o["scenarios"], test.shape[0]))
    tables = None
    if o["penalty"] == "continuation":
        static = weekly_calendar(np.array(cfg["static_plan"]), test.operating)
        starts = [static, weekly_calendar(np.full(16, 1), test.operating),
                  weekly_calendar(np.full(16, 5), test.operating)]
        ref, _ = best_calendar(test.take(scen), zeta, True, starts)
        tables = mf_continuation_tables(test, scen, ref, zeta, horizon_opdays=o["horizon"])
        print(f"reference calendars and continuation tables: {time.time() - t0:.0f}s", flush=True)
    starts_used = [x for x in o["starts"].split(",") if x] or list(cfg["starts"])
    pairs = [(int(s), int(r)) for s in scen for r in range(o["replicates"])]
    tasks = []
    for lo in range(0, len(pairs), o["paths_per_task"]):
        chunk = pairs[lo:lo + o["paths_per_task"]]
        sc_ = [p[0] for p in chunk]
        sub = None
        if tables is not None:
            idx = np.array(sc_)
            sub = {"scenario": idx, "A": tables["A"][idx], "theta": tables["theta"][idx], "ref": tables["ref"][idx]}
        tasks.append({"regime": regime, "zeta": list(zeta), "scenarios": sc_, "replicates": [p[1] for p in chunk],
                      "master_seed": o["seed"], "penalty": o["penalty"], "scale": o["scale"], "tables": sub,
                      "starts": starts_used, "mem_budget": o["mem_budget"]})
    rows = []
    with ProcessPoolExecutor(max_workers=o["workers"], mp_context=get_context("forkserver")) as ex:
        futs = [ex.submit(bound_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if i % max(1, len(futs) // 20) == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} tasks done [{time.time() - t0:.0f}s]", flush=True)
    rows.sort(key=lambda r: (r["scenario"], r["replicate"]))
    g = [r["scenario"] for r in rows]
    summary = {
        "rule": mean_ci([r["rule"] for r in rows], g),
        "static": mean_ci([r["static"] for r in rows], g),
        "bound": mean_ci([r["bound"] for r in rows], g),
        "rule_minus_bound": mean_ci([r["rule_objective"] - r["bound"] for r in rows], g),
        "static_minus_bound": mean_ci([r["static_objective"] - r["bound"] for r in rows], g),
        "rule_screens": float(np.mean([r["rule_screens"] for r in rows])),
        "bound_screens": float(np.mean([r["bound_screens"] for r in rows])),
        "winning_start": {k: int(sum(1 for r in rows if int(np.argmin(r["bound_by_start"])) == i))
                          for i, k in enumerate(starts_used)},
        "max_rule_overflow": float(max(r["rule_overflow"] for r in rows)),
        "max_static_overflow": float(max(r["static_overflow"] for r in rows)),
    }
    res = {"regime": regime, "population": pop, "zeta": list(zeta), "options": o, "settings": cfg,
           "numpy": np.__version__, "summary": summary, "paths": rows, "seconds": time.time() - t0}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
