"""Stage 2's final comparison: learned policies against Stage 1's classes at equal spend.

Reads the learned policies (``scripts/rl_map.py`` output) and Stage 1's per-scenario results on the
same test banks (``scripts/regime_map.py``, ``scripts/regime_map_rules.py``,
``scripts/allocation_map.py``), and writes three tables (``voa.rl.compare`` does the reading):
- rl_map.csv: every trained policy, with its validation and test results and Stage 1's classes at
  the same price;
- rl_equal_spend.csv: per setting and spend, every class's infections, gains over the fixed
  calendar or schedule, shares of the ceiling and the learned policy's lead over the tuned rule, the
  day-14 class and the ceiling, with 95% intervals; the learned class's rows per training seed follow;
- rl_oracle_check.csv: each oracle policy (and the plain one trained at the same price) at its own
  spend, against the frontiers there.

Usage: python scripts/rl_compare.py OUTDIR rl=PATH[,PATH...] regime_map=PATH regime_map_rules=PATH
         allocation_map=PATH [boot=2000] [partial=no]
Spends and classes are fixed below, as in the Stage 2 pre-registration (docs/stage2_preregistration.md).
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

from voa.rl.compare import N_BOOT, at_own_spend, class_arrays, compare, select_by_validation, test_loss, valid_loss
from voa.rl.settings import ALLOC, ORACLE, SEEDS, SINGLE

# Spends compared (tests per person per season; allocation: fractions of the season's capacity, and
# "full", the largest spend every class reaches). PRIMARY: the pre-registered comparisons.
SPENDS = {
    "base": (4.0, 6.0, 8.0, 16.0),
    "turnaround4": (8.0, 12.0, 16.0),
    "sensitivity05": (4.0, 6.0, 8.0),
    "spread09": (6.0, 8.0, 16.0),
    "independent_half": (0.25, 0.5, 0.75, "full"),
    "sparse_half": (0.25, 0.5, 0.75, "full"),
    "wave": (0.25, 0.5, 0.75, "full"),
    "sync": (0.25, 0.5, 0.75, "full"),
}
PRIMARY = {
    "base": (4.0, 6.0, 8.0),
    "turnaround4": (8.0, 12.0, 16.0),
    "sensitivity05": (4.0, 6.0, 8.0),
    "spread09": (6.0, 8.0),
    "independent_half": (0.5, "full"),
    "sparse_half": (0.5, "full"),
    "wave": (0.5, "full"),
    "sync": (0.5, "full"),
}
# Stage 1 class names: ours <- theirs. "rule" is the tuned rule each Stage 1 headline used.
SINGLE_CLASSES = {"fixed": "static", "known": "known", "day14": "learn14", "rule_stage1": "rule"}  # rule: extended family
ALLOC_CLASSES = {"fixed": "fixed", "known": "known", "day14": "learn14", "rule": "hotspot_when",
                 "rule_fixed_spend": "hotspot"}
PAIRS = (("rl", "rule"), ("rl", "day14"), ("rl", "known"))


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    o = {"rl": "", "regime_map": "", "regime_map_rules": "", "allocation_map": "", "boot": str(N_BOOT), "partial": "no"}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown option {k}; known: {sorted(o)}")
        o[k] = v
    return argv[1], o


def load(path, partial):
    d = json.load(open(path))
    if not d.get("complete", False) and partial != "yes":
        raise SystemExit(f"{path} is not complete (rerun with partial=yes to read it anyway)")
    return d


def stage1_single(rm, rr, point):
    rows = sorted([r for r in rm["results"] if r["point"] == point], key=lambda r: r["price"])
    rules = {r["price"]: r for r in rr["results"] if r["point"] == point}
    prices = [r["price"] for r in rows]
    cls = {ours: class_arrays([{"test": r["classes"][theirs]} for r in rows]) for ours, theirs in SINGLE_CLASSES.items()}
    cls["rule"] = class_arrays([{"test": rules[p]["rule_class"]} for p in prices])
    return prices, cls, None


def stage1_alloc(am, sid):
    rows = sorted([r for r in am["results"] if r["setting"] == sid], key=lambda r: r["price"])
    prices = [r["price"] for r in rows]
    cls = {ours: class_arrays([{"test": r["classes"][theirs]} for r in rows]) for ours, theirs in ALLOC_CLASSES.items()}
    return prices, cls, float(np.mean(rows[0]["season_capacity"]))


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.5f}"


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in keys})


def main():
    out, o = parse(sys.argv)
    os.makedirs(out, exist_ok=True)
    B = int(o["boot"])
    results = []
    for p in o["rl"].split(","):
        results += load(p, o["partial"])["results"]
    keys = [(r["setting"], float(r["price"]), int(r["seed"]), bool(r["oracle"])) for r in results]
    if len(set(keys)) != len(keys):
        raise SystemExit("the learned-policy files repeat a task")
    rm, rr = load(o["regime_map"], "no"), load(o["regime_map_rules"], "no")
    am = load(o["allocation_map"], "no")

    map_rows, spend_rows, oracle_rows = [], [], []
    for setting in list(SINGLE) + list(ALLOC):
        mine = [r for r in results if r["setting"] == setting]
        if not mine:
            continue
        prices, cls, cap = stage1_single(rm, rr, SINGLE[setting]) if setting in SINGLE else stage1_alloc(am, ALLOC[setting])
        sid = SINGLE.get(setting) or ALLOC[setting]
        chosen = select_by_validation(results, setting)
        chosen_keys = {(float(r["price"]), int(r["seed"])) for r in chosen}
        # every trained policy, with Stage 1's classes at its price
        for r in sorted(mine, key=lambda r: (r["oracle"], r["price"], r["seed"])):
            k = int(np.flatnonzero(np.isclose(prices, r["price"]))[0])
            row = {"setting": setting, "stage1_id": sid, "price": float(r["price"]), "seed": int(r["seed"]),
                   "oracle": bool(r["oracle"]), "selected": (not r["oracle"]) and (float(r["price"]), int(r["seed"])) in chosen_keys,
                   "iterations": int(r["config"]["iterations"]), "best_iteration": int(r["best_iteration"]),
                   "valid_priced_loss_per_1000": 1000 * valid_loss(r),
                   "test_tests_per_person": float(np.mean(r["test"]["sim_tests"])),
                   "test_infections_per_1000": 1000 * float(np.mean(r["test"]["sim_inf"])),
                   "test_priced_loss_per_1000": 1000 * test_loss(r)}
            for c, (ci, ct) in cls.items():
                row[f"{c}_test_priced_loss_per_1000"] = 1000 * float(np.mean(ci[k] + r["price"] * ct[k]))
            row["seconds"] = float(r["seconds"]["total"])
            map_rows.append(row)
        # the pre-registered comparison: the learned class (one policy per price) with Stage 1's classes
        spends = [s if s == "full" or cap is None else s * cap for s in SPENDS[setting]]
        labels = [str(s) if setting in SINGLE else ("full budget" if s == "full" else f"{int(100 * s)}% of capacity")
                  for s in SPENDS[setting]]
        primary = set(PRIMARY[setting])
        classes = dict(cls, rl=class_arrays(chosen))
        rows = compare(classes, spends, pairs=PAIRS, n_boot=B)
        for lab, s, row in zip(labels, SPENDS[setting], rows):
            spend_rows.append({"setting": setting, "stage1_id": sid, "spend_level": lab, "primary": s in primary,
                               "class_rl": "validation-selected", "rl_prices": len(chosen), **row})
        # the learned class per training seed, at the same spends (secondary)
        xs = [r["tests_per_person"] for r in rows]
        for seed in SEEDS:
            own = select_by_validation(results, setting, seed=seed)
            if not own:
                continue
            srows = compare({"fixed": cls["fixed"], "known": cls["known"], "rl": class_arrays(own)}, xs, n_boot=B)
            for lab, s, row in zip(labels, SPENDS[setting], srows):
                spend_rows.append({"setting": setting, "stage1_id": sid, "spend_level": lab, "primary": s in primary,
                                   "class_rl": f"seed {seed}", "rl_prices": len(own), **row})
        # oracle check: each oracle policy and the plain policy at the same price, at their own spends
        for s, p in ORACLE:
            if s != setting:
                continue
            for oracle in (True, False):
                pick = [r for r in select_by_validation(results, setting, oracle=oracle) if np.isclose(r["price"], p)]
                for r in pick:
                    res = at_own_spend((r["test"]["sim_inf"], r["test"]["sim_tests"]), cls, n_boot=B)
                    oracle_rows.append({"setting": setting, "stage1_id": sid, "price": p, "oracle": oracle,
                                        "seed": int(r["seed"]), **res})
    write_csv(os.path.join(out, "rl_map.csv"), map_rows)
    write_csv(os.path.join(out, "rl_equal_spend.csv"), spend_rows)
    write_csv(os.path.join(out, "rl_oracle_check.csv"), oracle_rows)
    print(f"{len(map_rows)} policies, {len(spend_rows)} equal-spend rows, {len(oracle_rows)} oracle rows -> {out}")


if __name__ == "__main__":
    main()
