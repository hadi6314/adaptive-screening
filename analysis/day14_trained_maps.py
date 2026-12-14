"""Part 3, secondary analysis 3: the day-14 class with its first two weeks fitted on the training bank, on the two maps.

The maps' day-14 class (``learn14``) shares one calendar or schedule across the test scenarios for the first two weeks
and then follows one per scenario; that first fortnight was fitted on the test scenarios themselves.
scripts/day14_trained.py (cluster run of 10 December) fitted it on the 200 training scenarios instead
(``learn14_trained``), at prices that bracket the reported spends on the maps' day-14 frontiers
(src/voa/data/day14_trained_prices.json), and recomputed the fixed and in-sample day-14 classes at those prices.

Each class is read as stage1_maps.py reads the maps' day-14 class, with its functions: mean field, the means over the
100 test scenarios, Stage 1's 2,000 resamples (seed 20261206 for the regime map, 20261208 for the allocation map), the
fixed class's calendars as candidates of the day-14 class at the regime map (the nested family, fixed_family.json), the
scenario-known class mixed in each scenario. Spends: 16 tests per person at every regime-map point and the Stage 2
spends at the four Stage 2 points; the full budget at every allocation setting and 25, 50 and 75% of capacity at the
four Stage 2 settings (the allocation map's spends, recomputed in each resample). At the allocation map the simulator's
reading is given too, as the map gives it. A class is not read where its frontier does not reach a spend (no estimate
or no interval where fewer than 95% of resamples reach it).

Reported: each class's gain over the fixed class and share of the ceiling, and what fitting the first fortnight on
training rather than on the test scenarios costs, against the in-sample class at the same prices (``insample_subset``).
The share read with the map's full price grid (``map``) is given as a check that the subset brackets the spend.

Writes OUT_DIR/day14_trained_regime.csv, day14_trained_allocation.csv and day14_trained_checks.json.

Usage (from the repository root):
    PYTHONPATH=src python -P analysis/day14_trained_maps.py OUT_DIR day14=DAY14.json \\
        regime_map=A.json,B.json regime_map_rules=C.json,D.json allocation_map=E.json,F.json \\
        fixed=source_data/fixed_family.json
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import stage1_maps as sm  # noqa: E402  (the maps' reading)
from rl_compare import SPENDS  # noqa: E402  (the registered Stage 2 spends)

import voa.regimemap as rm  # noqa: E402
from voa.rl.settings import ALLOC, SINGLE  # noqa: E402


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and not np.isfinite(v) else (f"{v:.6g}" if isinstance(v, float) else v))
                        for k, v in r.items()})


def quantities(F, Kn, T, Lsub, Lmap):
    """Per spend, arrays (B + 1,): estimates and intervals of the gains, shares and the cost of fitting on training."""
    with np.errstate(invalid="ignore", divide="ignore"):
        q = {"fixed_infections_per_1000": 1000 * F, "ceiling_per_1000": 1000 * (F - Kn),
             "trained_gain_over_fixed_per_1000": 1000 * (F - T), "trained_share_of_ceiling": (F - T) / (F - Kn),
             "insample_subset_share_of_ceiling": (F - Lsub) / (F - Kn), "map_share_of_ceiling": (F - Lmap) / (F - Kn),
             "cost_of_training_fit_per_1000": 1000 * (T - Lsub), "cost_of_training_fit_share": (T - Lsub) / (F - Kn)}
    out = {}
    for k, v in q.items():
        e, lo, hi = sm.est(v[None, :])
        out[k], out[k + "_lo95"], out[k + "_hi95"] = float(e[0]), float(lo[0]), float(hi[0])
    return out


def regime_part(d14, main_paths, rules_paths, fixed_path, checks):
    a = sm.regime_arrays(main_paths, rules_paths, fixed_path)
    P, pi, K, ki, arr, pts = a["P"], a["pi"], a["K"], a["ki"], a["arr"], a["pts"]
    W = sm.weights(20261206)
    by = {}
    for r in d14["results"]:
        if r["map"] == "regime":
            by.setdefault(r["point"], []).append(r)
    stage2 = {sid: name for name, sid in SINGLE.items()}
    rows, same = [], {"fixed": 0, "insample": 0, "cells": 0}
    for p in P:
        rr = sorted(by[p], key=lambda r: float(r["price"]))
        ix = [ki[float(r["price"])] for r in rr]
        i = pi[p]
        for r, k in zip(rr, ix):
            same["cells"] += 1
            same["fixed"] += int(np.array_equal(np.asarray(r["classes"]["static"]["mf_inf"]), arr["static_mf_inf"][i, k]))
            same["insample"] += int(np.array_equal(np.asarray(r["classes"]["learn14"]["mf_inf"]), arr["learn14_mf_inf"][i, k]))
        fam_inf, fam_tst = pts["static_mf_inf"][i], pts["static_mf_tests"][i]   # the fixed class's calendars (candidates)
        trained = (np.vstack([np.array([r["classes"]["learn14_trained"]["mf_inf"] for r in rr]), fam_inf]),
                   np.vstack([np.array([r["classes"]["learn14_trained"]["mf_tests"] for r in rr]), fam_tst]))
        insub = (np.vstack([arr["learn14_mf_inf"][i, ix], fam_inf]), np.vstack([arr["learn14_mf_tests"][i, ix], fam_tst]))
        spends = sorted({16.0} | ({float(s) for s in SPENDS[stage2[p]]} if p in stage2 else set()))
        sp = np.array(spends)

        def at(inf, tst):
            mi, mt = inf @ W, tst @ W
            return np.stack([rm.at_spend(mt[:, b], mi[:, b], sp) for b in range(W.shape[1])], axis=1)   # (spends, B + 1)
        F = at(pts["static_mf_inf"][i], pts["static_mf_tests"][i])
        Kn = sm.known_frontier(pts["known_mf_tests"][i], pts["known_mf_inf"][i], W, sp)[0].T
        T, Ls, Lm = at(*trained), at(*insub), at(pts["learn14_mf_inf"][i], pts["learn14_mf_tests"][i])
        for j, s in enumerate(spends):
            rows.append({"point": p, "stage2_setting": stage2.get(p, ""), "tests_per_person": s,
                         "prices": ";".join(f"{float(r['price']):.7g}" for r in rr),
                         **quantities(F[j], Kn[j], T[j], Ls[j], Lm[j])})
    checks["regime"] = {"tasks": sum(len(v) for v in by.values()), "points": len(by),
                        "fixed_identical_to_map": f"{same['fixed']}/{same['cells']}",
                        "insample_identical_to_map": f"{same['insample']}/{same['cells']}"}
    return rows


def allocation_part(d14, paths, checks):
    a = sm.allocation_arrays(paths)
    SET, si_, ACLS, aarr, cap, AK = (a[k] for k in ("SET", "si_", "ACLS", "aarr", "cap", "AK"))
    aki = {q: j for j, q in enumerate(AK)}
    WA = sm.weights(20261208)
    amean = {c: {f: aarr[c][f] @ WA for f in ("inf", "tests")} for c in ACLS}
    capm = cap @ WA
    FRAC = [0.25, 0.5, 0.75]
    xspend = np.full((len(SET), sm.B + 1, 4), np.nan)
    xspend[:, :, :3] = capm[:, :1, None] * np.array(FRAC)[None, None, :]
    reach = {c: amean[c]["tests"].max(axis=1) for c in ACLS}
    for c in (("known", "mf"), ("known", "sim")):
        reach[c] = np.stack([sm.known_frontier(aarr[("known", "mf")]["tests"][i], aarr[("known", "mf")]["inf"][i], WA, None,
                                               *((aarr[("known", "sim")]["tests"][i], aarr[("known", "sim")]["inf"][i])
                                                 if c[1] == "sim" else (None, None)))[1] for i in range(len(SET))])
    xspend[:, :, -1] = np.min(np.stack([reach[c] for c in ACLS]), axis=0)   # as stage1_maps.allocation
    by = {}
    for r in d14["results"]:
        if r["map"] == "allocation":
            by.setdefault(r["setting"], []).append(r)
    stage2 = {sid: name for name, sid in ALLOC.items()}
    labels = [f"{int(100 * f)}% of capacity" for f in FRAC] + ["full budget"]
    rows, same = [], {"fixed": 0, "insample": 0, "cells": 0}
    for s in SET:
        i = si_[s]
        rr = sorted(by[s], key=lambda r: float(r["price"]))
        ix = [aki[float(r["price"])] for r in rr]
        for r, k in zip(rr, ix):
            same["cells"] += 1
            same["fixed"] += int(np.array_equal(np.asarray(r["classes"]["fixed"]["mf_inf"]), aarr[("fixed", "mf")]["inf"][i, k]))
            same["insample"] += int(np.array_equal(np.asarray(r["classes"]["learn14"]["mf_inf"]), aarr[("learn14", "mf")]["inf"][i, k]))
        js = [3] + ([0, 1, 2] if s in stage2 else [])
        for m in ("mf", "sim"):
            def at(inf, tst):
                mi, mt = inf @ WA, tst @ WA
                return np.stack([rm.at_spend(mt[:, b], mi[:, b], xspend[i, b]) for b in range(WA.shape[1])], axis=1)   # (4, B + 1)
            F = at(aarr[("fixed", m)]["inf"][i], aarr[("fixed", m)]["tests"][i])
            sc = (aarr[("known", "sim")]["tests"][i], aarr[("known", "sim")]["inf"][i]) if m == "sim" else (None, None)
            Kn = sm.known_frontier(aarr[("known", "mf")]["tests"][i], aarr[("known", "mf")]["inf"][i], WA, xspend[i], *sc)[0].T
            T = at(np.array([r["classes"]["learn14_trained"][f"{m}_inf"] for r in rr]),
                   np.array([r["classes"]["learn14_trained"][f"{m}_tests"] for r in rr]))
            Ls = at(aarr[("learn14", m)]["inf"][i, ix], aarr[("learn14", m)]["tests"][i, ix])
            Lm = at(aarr[("learn14", m)]["inf"][i], aarr[("learn14", m)]["tests"][i])
            for j in sorted(js):
                rows.append({"setting": s, "stage2_setting": stage2.get(s, ""), "scored_by": "mean field" if m == "mf" else "simulator",
                             "spend_level": labels[j], "tests_per_person": float(xspend[i, 0, j]),
                             "prices": ";".join(f"{float(r['price']):.7g}" for r in rr),
                             **quantities(F[j], Kn[j], T[j], Ls[j], Lm[j])})
    checks["allocation"] = {"tasks": sum(len(v) for v in by.values()), "settings": len(by),
                            "fixed_identical_to_map": f"{same['fixed']}/{same['cells']}",
                            "insample_identical_to_map": f"{same['insample']}/{same['cells']}"}
    return rows


def main(argv):
    out_dir = argv[1]
    o = dict(a.split("=", 1) for a in argv[2:])
    os.makedirs(out_dir, exist_ok=True)
    d14 = json.load(open(o["day14"]))
    assert d14["complete"] and not d14["failed"] and d14["numpy"] == "2.5.1"
    checks = {"input": sm.sha([o["day14"]])}
    reg = regime_part(d14, o["regime_map"].split(","), o["regime_map_rules"].split(","), o.get("fixed"), checks)
    alo = allocation_part(d14, o["allocation_map"].split(","), checks)
    write(os.path.join(out_dir, "day14_trained_regime.csv"), reg)
    write(os.path.join(out_dir, "day14_trained_allocation.csv"), alo)
    json.dump(checks, open(os.path.join(out_dir, "day14_trained_checks.json"), "w"), indent=1)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main(sys.argv)
