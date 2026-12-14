"""School-size belief-state bounds with part of the scenario hidden (process pool).

Usage:
    python scripts/hidden_belief_bounds.py OUT.json REGIME [workers=N] [scenarios=100] [replicates=2]
         [hide=level|week|both] [levels=6] [weeks=2,5,9] [horizon=15] [scale=1.0]
         [starts=rule,static] [revealed=0] [checkpoint=0] [max_passes=50] [mem_budget=4000000]
         [prune_tol=0] [paths_per_task=2] [seed=20261204]

REGIME is school_1000 or school_1000_wide_surge. hide picks what the decision maker does not
know: the transmission level (uniform on ``levels`` bin midpoints of the regime's range), the
surge week (uniform on weeks 2-12, or on ``weeks``), or both (the default in the surge regime;
school_1000 has no surges). Everything else about the scenario stays revealed. Hiding both
costs about as much as the product of the two; each partial version is a valid, lower bound
for the version that hides both. Each worker task
builds the per-hypothesis continuation tables for its scenario, runs the tuned rule, the static
plan and the level-hidden mean-field calendar in the mixture belief model, and searches the
hindsight calendar with the mixture continuation penalty (``voa.hiddenbelief``).

revealed: also bound each hypothesis as a revealed scenario on the same paths' uniforms, which
gives the bound with the scenario known in the same design (-1: every hypothesis; k > 0: k
hypotheses sampled per task, an unbiased estimate under the uniform prior; 0: skip).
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

from voa.beliefbound import SCHOOL_SETTINGS
from voa.hiddenbelief import HIDDEN_STARTS, hidden_bound_task, hidden_spec, hide_setup
from voa.regimes import STAGE1_ZETA


def parse(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out, regime = argv[1], argv[2]
    opts = {"workers": 1, "scenarios": 100, "replicates": 2, "hide": "", "levels": 6, "weeks": "", "horizon": 15,
            "scale": 1.0, "starts": "", "revealed": 0, "checkpoint": 0, "max_passes": 50, "mem_budget": 4_000_000,
            "prune_tol": 0.0, "paths_per_task": 2, "seed": 20261204}
    for a in argv[3:]:
        k, _, v = a.partition("=")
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


def ratio_ci(num, den, groups, n_boot=4000, seed=7):
    """Ratio of means with a 95% scenario-bootstrap interval."""
    num, den, groups = np.asarray(num, float), np.asarray(den, float), np.asarray(groups)
    g = np.unique(groups)
    sn = np.array([num[groups == k].sum() for k in g])
    sd = np.array([den[groups == k].sum() for k in g])
    est = float(sn.sum() / sd.sum())
    ci = None
    if len(g) > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        r = sn[idx].sum(axis=1) / sd[idx].sum(axis=1)
        ci = [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]
    return {"ratio": est, "ci95": ci}


def main():
    out, regime, o = parse(sys.argv)
    t0 = time.time()
    zeta = STAGE1_ZETA[regime]
    (lo, hi), _ = hidden_spec(regime)
    hide, levels, weeks, _ = hide_setup(regime, o["hide"] or None, o["levels"])
    if o["weeks"] and weeks is not None:
        weeks = [int(w) for w in o["weeks"].split(",") if w]
    starts = [x for x in o["starts"].split(",") if x] or list(HIDDEN_STARTS)
    scen = np.arange(o["scenarios"])
    pairs = [(int(s), int(r)) for s in scen for r in range(o["replicates"])]
    tasks = []
    for lo_ in range(0, len(pairs), o["paths_per_task"]):
        chunk = pairs[lo_:lo_ + o["paths_per_task"]]
        tasks.append({"regime": regime, "zeta": list(zeta), "scenarios": [p[0] for p in chunk],
                      "replicates": [p[1] for p in chunk], "master_seed": o["seed"], "hide": hide,
                      "levels": o["levels"], "surge_weeks": weeks, "horizon": o["horizon"], "scale": o["scale"],
                      "starts": starts, "revealed": o["revealed"], "checkpoint": o["checkpoint"],
                      "max_passes": o["max_passes"],
                      "mem_budget": o["mem_budget"], "prune_tol": o["prune_tol"]})
    rows = []
    with ProcessPoolExecutor(max_workers=o["workers"], mp_context=get_context("forkserver")) as ex:
        futs = [ex.submit(hidden_bound_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if i % max(1, len(futs) // 20) == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} tasks done [{time.time() - t0:.0f}s]", flush=True)
    rows.sort(key=lambda r: (r["scenario"], r["replicate"]))
    g = [r["scenario"] for r in rows]
    col = {k: np.array([r[k] for r in rows]) for k in rows[0] if isinstance(rows[0][k], (int, float))}
    summary = {
        "rule": mean_ci(col["rule"], g),
        "static": mean_ci(col["static"], g),
        "hidden_calendar": mean_ci(col["hidden_calendar"], g),
        "bound": mean_ci(col["bound"], g),
        "rule_minus_bound": mean_ci(col["rule_objective"] - col["bound"], g) if "rule_objective" in col else None,
        "static_minus_bound": mean_ci(col["static_objective"] - col["bound"], g) if "static_objective" in col else None,
        "rule_penalty_mean": mean_ci(col["rule"] - col["rule_objective"], g) if "rule_objective" in col else None,
        "rule_share_of_static_minus_bound": (ratio_ci(col["static_objective"] - col["rule_objective"],
                                                      col["static_objective"] - col["bound"], g)
                                             if "rule_objective" in col and "static_objective" in col else None),
        "rule_screens": float(col["rule_screens"].mean()),
        "bound_screens": float(col["bound_screens"].mean()),
        "hidden_calendar_mf": float(col["hidden_calendar_mf"].mean()),
        "known_calendar_mf": float(col["known_calendar_mf"].mean()),
        "winning_start": {k: int(sum(1 for r in rows if int(np.argmin(r["bound_by_start"])) == i))
                          for i, k in enumerate(starts)},
        "max_rule_overflow": float(col["rule_overflow"].max()),
        "max_static_overflow": float(col["static_overflow"].max()),
        "max_hidden_calendar_overflow": float(col["hidden_calendar_overflow"].max()),
    }
    if o["revealed"]:
        summary["revealed"] = {
            "bound": mean_ci(col["revealed_bound"], g),
            "rule": mean_ci(col["revealed_rule"], g),
            "static": mean_ci(col["revealed_static"], g),
            "known_calendar": mean_ci(col["revealed_known"], g),
            "hidden_minus_revealed_bound": mean_ci(col["bound"] - col["revealed_bound"], g),
            "rule_mixture_minus_revealed": mean_ci(col["rule"] - col["revealed_rule"], g),
            "static_mixture_minus_revealed": mean_ci(col["static"] - col["revealed_static"], g),
            "max_overflow": float(col["revealed_max_overflow"].max()),
        }
    res = {"regime": regime, "zeta": list(zeta), "options": o, "settings": SCHOOL_SETTINGS[regime],
           "hidden": {"mode": hide, "level_range": [lo, hi] if levels is not None else None,
                      "levels": None if levels is None else [float(v) for v in levels], "surge_weeks": weeks},
           "numpy": np.__version__, "summary": summary, "paths": rows, "seconds": time.time() - t0}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
