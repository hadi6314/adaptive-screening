"""Stage 1 map tables from the cluster runs: the single-site regime map and the ten-county allocation map.

Rebuilds regime_map.csv, regime_map_equal_spend.csv, allocation_map.csv and allocation_equal_spend.csv (and
stage1_checks.json, the checks quoted in Section 8.8) from the runs' raw outputs. Each map may come from several runs of
the same script that differ only in their prices (the original runs at 14 and 11 doubling prices, and the half-step
refinements between them); their tasks are pooled. The method is the Stage 1 analysis's:
- frontier means over the 100 test scenarios, per setting, price and class;
- each class read at fixed spends on the lower convex hull of its (tests, infections) points, mixing two policies
  between frontier points (voa.regimemap.at_spend);
- the scenario-known class, which knows the scenario before the season, may mix its policies differently in each
  scenario: its frontier is read on the scenarios' own hulls, at the same mean spend (``known_frontier``). The
  mixtures are chosen on the mean-field hulls, which carry no noise, and the simulator scores those same mixtures,
  as the calendars themselves were chosen in mean field and scored in the simulator. With ``known=common`` the class
  mixes at a common price like the other classes, as in the first analysis;
- 95% intervals from 2,000 resamples of the test scenarios, every frontier recomputed in each resample
  (seed 20261206 for the regime map, 20261208 for the allocation map; column 0 is the sample itself); no interval
  where fewer than 95% of resamples reach the spend.

- with ``fixed=source_data/fixed_family.json`` (written by analysis/fixed_family.py) the regime map's fixed class adds the
  nested family's calendars: its policies are the calendars with the least training priced loss at some price among
  the searched ones and the family's, and they are also candidates of the scenario-known class (in each scenario) and
  of the day-14 class, as the fixed calendar at each price already is in the cluster runs, so the classes stay ordered.

With the original runs alone, ``known=common`` and no ``fixed`` it reproduces the first analysis's four tables byte for
byte. Needs the study's repository on the Python path (package ``voa``) and numpy and pandas:

    PYTHONPATH=<repo>/src python analysis/stage1_maps.py OUT_DIR regime_map=A.json[,B.json] \\
        regime_map_rules=C.json[,D.json] allocation_map=E.json[,F.json] [known=scenario|common] [fixed=PATH]
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import voa.allocmap as am
import voa.regimemap as rm

LEV = ["centre", "spread", "surge_factor", "surge_share", "surge_window", "turnaround", "sensitivity"]
SPEND = np.array([4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0])
B = 2000
S = 100


def load(paths: list[str], unit: str) -> tuple[dict, list[float], list[dict]]:
    """Pool the tasks of runs of one script that differ only in their prices; check them."""
    runs = [json.load(open(p)) for p in paths]
    first = runs[0]
    for p, r in zip(paths, runs):
        assert r["complete"], f"{p}: incomplete run"
        assert r["numpy"] == "2.5.1", f"{p}: numpy {r['numpy']}"
        assert r["design"] == first["design"], f"{p}: design differs between runs"
        oo = {k: v for k, v in r["options"].items() if k not in ("prices", "workers", "resume")}
        assert oo == {k: v for k, v in first["options"].items() if k not in ("prices", "workers", "resume")}, f"{p}: options differ"
    prices = sorted(float(q) for r in runs for q in r["prices"])
    assert len(prices) == len(set(prices)), "runs share a price"
    results = [t for r in runs for t in r["results"]]
    keys = [(t[unit], float(t["price"])) for t in results]
    assert len(keys) == len(set(keys)), "duplicate tasks"
    return first, prices, results


def sha(paths):
    return {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths}


def weights(seed: int, n: int = S, b: int = B) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)], axis=1) / n
    return np.concatenate([np.full((n, 1), 1.0 / n), w], axis=1)


def est(x, need=0.95):
    """Estimate (the sample) and 95% percentile interval over resamples; no interval where the estimate is missing or
    fewer than 95% of resamples reach the spend."""
    with np.errstate(invalid="ignore"):
        lo, hi = np.nanpercentile(x[:, 1:], [2.5, 97.5], axis=1)
    e = x[:, 0]
    bad = ~np.isfinite(e) | (np.isfinite(x[:, 1:]).mean(axis=1) < need)
    return e, np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


def known_frontier(tests, inf, w, spends, score_tests=None, score_inf=None):
    """Scenario-known class at mean spends: each scenario mixes its own policies, so the frontier is the cheapest way
    to reach the mean spend by moving along the scenarios' own lower hulls (a fractional knapsack over their edges,
    taken in increasing order of infections per test). tests, inf: (K, S) per-scenario points over the prices, which
    choose the mixtures (mean field, which has no noise to select on); score_tests, score_inf: optional (K, S) scores
    of the same policies (the simulator), used to value the chosen mixtures. w: (S, B) scenario weights, each column
    summing to 1; spends: (n,) or (B, n), or None for the reachable range only. Returns the frontier values and, for
    each spend, the spend width of the step it falls on (both (B, n)); NaN outside the reachable range. With spends
    None, returns the least and largest reachable mean spend instead (both (B,)). With rm.budget_frontier()
    (VOA_FRONTIER=budget), the frontier of Equation (2): each scenario's hull stops at its fewest infections, and
    beyond the mean spend at which every scenario has reached them the budget is slack and the value stays there; the
    reachable range is the registered one, so the full budgets keep their values."""
    st = tests if score_tests is None else score_tests
    si = inf if score_inf is None else score_inf
    hull = rm.lower_hull if spends is None else rm.frontier_hull
    x0s, y0s, dS, dJ, sS, sJ, who = [], [], [], [], [], [], []
    for s in range(tests.shape[1]):
        h = hull(tests[:, s], inf[:, s])
        x0s.append(st[h[0], s])
        y0s.append(si[h[0], s])
        dS.append(np.diff(tests[h, s]))
        dJ.append(np.diff(inf[h, s]))
        sS.append(np.diff(st[h, s]))
        sJ.append(np.diff(si[h, s]))
        who.append(np.full(len(h) - 1, s))
    dS, dJ, sS, sJ, who = (np.concatenate(v) for v in (dS, dJ, sS, sJ, who))
    order = np.argsort(dJ / dS, kind="stable")
    sS, sJ, who = sS[order], sJ[order], who[order]
    x0, y0 = np.array(x0s) @ w, np.array(y0s) @ w
    cs = np.vstack([x0[None, :], x0[None, :] + np.cumsum(sS[:, None] * w[who], axis=0)])
    cj = np.vstack([y0[None, :], y0[None, :] + np.cumsum(sJ[:, None] * w[who], axis=0)])
    if score_tests is not None:
        cs = np.maximum.accumulate(cs, axis=0)   # scored spend along the chosen path; guard against tiny reversals
    if spends is None:
        return cs[0], cs[-1]
    spends = np.broadcast_to(np.asarray(spends, float), (w.shape[1], np.shape(spends)[-1]))
    val = np.full(spends.shape, np.nan)
    wid = np.full(spends.shape, np.nan)
    flat = rm.budget_frontier()
    for b in range(w.shape[1]):
        x = spends[b]
        xr = np.minimum(x, cs[-1, b]) if flat else x   # Equation (2): slack beyond every scenario's fewest infections
        ok = (x >= cs[0, b]) & (xr <= cs[-1, b])
        val[b] = np.where(ok, np.interp(xr, cs[:, b], cj[:, b]), np.nan)
        i = np.clip(np.searchsorted(cs[:, b], xr), 1, len(cs) - 1)
        wid[b] = np.where(ok, np.where(xr < x, 0.0, cs[i, b] - cs[i - 1, b]), np.nan)
    return val, wid


def seg_width(x, y, x0):
    h = rm.frontier_hull(x, y)
    xs = x[h]
    if rm.budget_frontier() and xs[0] <= x0 and x0 >= xs[-1]:
        return 0.0   # at or beyond the fewest infections: that policy alone
    i = np.searchsorted(xs, x0)
    return np.nan if (i == 0 and x0 < xs[0]) or i >= len(xs) else (0.0 if xs[i] == x0 else xs[i] - xs[i - 1])


def regime_arrays(main_paths, rules_paths, fixed_path=None) -> dict:
    """The regime map's per-scenario points: ``arr`` holds every class at every price, (points, prices, scenarios) per
    field; ``pts`` each class's policies at each point, (policies, scenarios), with the nested family's calendars in the
    fixed class (and as candidates of the scenario-known and day-14 classes) when ``fixed_path`` is given."""
    points, sweeps = rm.design()
    design = {k: dict(v.__dict__) for k, v in points.items()}
    raw, K, results = load(main_paths, "point")
    rraw, RK, rresults = load(rules_paths, "point")
    assert raw["design"]["points"] == design and rraw["design"]["points"] == design, "design differs from the code's"
    assert RK == K, "rules runs and main runs cover different prices"
    P = sorted(points)
    pi = {p: i for i, p in enumerate(P)}
    ki = {q: j for j, q in enumerate(K)}
    assert len(results) == len(P) * len(K) and len(rresults) == len(P) * len(K), "missing tasks"
    arr = {}
    for c, ms in (("static", ("mf", "sim")), ("known", ("mf", "sim")), ("learn14", ("mf", "sim")), ("rule1", ("sim",)), ("rule", ("sim",))):
        for m in ms:
            for f in ("inf", "tests"):
                arr[f"{c}_{m}_{f}"] = np.full((len(P), len(K), S), np.nan)
    for r in results:
        a, b = pi[r["point"]], ki[float(r["price"])]
        for c, v in r["classes"].items():
            cc = "rule1" if c == "rule" else c          # the main run's rule is Stage 1's; the re-tuned rule comes from the rules run
            for m in ("mf", "sim"):
                if f"{m}_inf" in v:
                    arr[f"{cc}_{m}_inf"][a, b] = v[f"{m}_inf"]
                    arr[f"{cc}_{m}_tests"][a, b] = v[f"{m}_tests"]
    for r in rresults:
        a, b = pi[r["point"]], ki[float(r["price"])]
        arr["rule_sim_inf"][a, b] = r["rule_class"]["sim_inf"]
        arr["rule_sim_tests"][a, b] = r["rule_class"]["sim_tests"]
    assert not any(np.isnan(v).any() for v in arr.values()), "missing values"

    # each class's policies at each point, (policies, scenarios). With fixed_path (analysis/fixed_family.py) the fixed class
    # is the training hull of the searched calendars and the nested family's, and its calendars are also candidates of the
    # scenario-known class (in each scenario) and of the day-14 class, as the fixed calendar at each price already is
    pts = {k_: [v_[i] for i in range(len(P))] for k_, v_ in arr.items()}
    fam = None
    if fixed_path:
        fam = json.load(open(fixed_path))
        assert fam["inputs"] == [os.path.basename(x) for x in main_paths], "fixed_family.json comes from other runs"
        assert np.allclose(sorted(fam["prices"]), K), "fixed_family.json covers other prices"
        assert all(fam["options"][k_] == raw["options"][k_] for k_ in ("seed", "reps", "n_train", "n_test"))
        byp = {d["point"]: d["members"] for d in fam["points"]}
        for i, p in enumerate(P):
            mem = byp[p]
            for m in ("mf", "sim"):
                for f in ("inf", "tests"):
                    st = np.array([arr[f"static_{m}_{f}"][i, ki[float(mm["prices"][0])]] if mm["source"] == "searched"
                                   else np.asarray(mm[f"{m}_{f}"], float) for mm in mem])
                    pts[f"static_{m}_{f}"][i] = st
                    pts[f"known_{m}_{f}"][i] = np.vstack([arr[f"known_{m}_{f}"][i], st])
                    pts[f"learn14_{m}_{f}"][i] = np.vstack([arr[f"learn14_{m}_{f}"][i], st])
    return dict(points=points, sweeps=sweeps, design=design, raw=raw, K=K, results=results, rresults=rresults, P=P, pi=pi, ki=ki,
                arr=arr, pts=pts, fam=fam, byp=byp if fam else None)


def regime(out_dir, main_paths, rules_paths, known_mode="scenario", fixed_path=None) -> dict:
    t0 = time.time()
    a_ = regime_arrays(main_paths, rules_paths, fixed_path)
    points, sweeps, raw, K, results, rresults = a_["points"], a_["sweeps"], a_["raw"], a_["K"], a_["results"], a_["rresults"]
    P, pi, ki, arr, pts, fam, byp = a_["P"], a_["pi"], a_["ki"], a_["arr"], a_["pts"], a_["fam"], a_["byp"]

    CLS = [("static", "mf"), ("known", "mf"), ("learn14", "mf"), ("static", "sim"), ("known", "sim"), ("learn14", "sim"),
           ("rule1", "sim"), ("rule", "sim")]
    W = weights(20261206)
    mean_inf = {c: [x_ @ W for x_ in pts[f"{c[0]}_{c[1]}_inf"]] for c in CLS}
    mean_tst = {c: [x_ @ W for x_ in pts[f"{c[0]}_{c[1]}_tests"]] for c in CLS}
    at, kwid = {}, {}
    for c in CLS:
        if c[0] == "known" and known_mode == "scenario":
            score = (lambda p: (pts["known_sim_tests"][p], pts["known_sim_inf"][p])) if c[1] == "sim" else (lambda p: (None, None))
            vw = [known_frontier(pts["known_mf_tests"][p], pts["known_mf_inf"][p], W, SPEND, *score(p)) for p in range(len(P))]
            at[c] = np.stack([v for v, _ in vw])
            kwid[c] = np.stack([wd[0] for _, wd in vw])
        else:
            at[c] = np.stack([np.stack([rm.at_spend(mean_tst[c][p][:, b], mean_inf[c][p][:, b], SPEND) for b in range(B + 1)])
                              for p in range(len(P))])
    q = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        q["static_mf"] = est(1000.0 * at[("static", "mf")])
        q["ceiling_mf"] = est(1000.0 * (at[("static", "mf")] - at[("known", "mf")]))
        q["ceiling_mf_rel"] = est((at[("static", "mf")] - at[("known", "mf")]) / at[("static", "mf")])
        q["learn14_share_mf"] = est((at[("static", "mf")] - at[("learn14", "mf")]) / (at[("static", "mf")] - at[("known", "mf")]))
        q["static_sim"] = est(1000.0 * at[("static", "sim")])
        q["ceiling_sim"] = est(1000.0 * (at[("static", "sim")] - at[("known", "sim")]))
        q["rule_gain_sim"] = est(1000.0 * (at[("static", "sim")] - at[("rule", "sim")]))
        q["rule_share_sim"] = est((at[("static", "sim")] - at[("rule", "sim")]) / (at[("static", "sim")] - at[("known", "sim")]))
        q["rule1_gain_sim"] = est(1000.0 * (at[("static", "sim")] - at[("rule1", "sim")]))
        q["rule1_share_sim"] = est((at[("static", "sim")] - at[("rule1", "sim")]) / (at[("static", "sim")] - at[("known", "sim")]))
        q["rule_vs_rule1_sim"] = est(1000.0 * (at[("rule1", "sim")] - at[("rule", "sim")]))
        q["learn14_gain_mf"] = est(1000.0 * (at[("static", "mf")] - at[("learn14", "mf")]))   # for the figures

    member = {p: [] for p in P}
    for s_, v_ in sweeps.items():
        for val, p in v_:
            member[p].append(s_ if s_ != "grid" else f"grid{tuple(round(x, 3) for x in val)}")
    CNAME = {"rule1": "rule_stage1"}

    def static_row(i, k):
        """Index of the fixed class's member that the search found at price K[k] (None if not in the class)."""
        if fam is None:
            return k
        mem = byp[P[i]]
        return next((j for j, mm in enumerate(mem) if mm["source"] == "searched" and float(K[k]) in [float(x) for x in mm["prices"]]), None)
    with open(os.path.join(out_dir, "regime_map.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["point", *LEV, "sweeps", "price_per_test", "class", "scored_by", "tests_per_person", "tests_lo95", "tests_hi95",
                    "infections_per_1000", "infections_lo95", "infections_hi95"] + (["family_screening_days"] if fam else []))

        def row_out(p, price, c, j, extra):
            ti, ii = mean_tst[c][pi[p]][j], 1000 * mean_inf[c][pi[p]][j]
            tl, th = np.percentile(ti[1:], [2.5, 97.5])
            il, ih = np.percentile(ii[1:], [2.5, 97.5])
            lvp = points[p].__dict__
            w.writerow([p, *[round(lvp[x], 6) for x in LEV], ";".join(member[p]), price, CNAME.get(c[0], c[0]),
                        "mean field" if c[1] == "mf" else "simulator", f"{ti[0]:.4f}", f"{tl:.4f}", f"{th:.4f}",
                        f"{ii[0]:.4f}", f"{il:.4f}", f"{ih:.4f}"] + extra)
        for p in P:
            for k, price in enumerate(K):
                for c in CLS:
                    j = static_row(pi[p], k) if c[0] == "static" else k
                    if j is not None:
                        row_out(p, price, c, j, [""] if fam else [])
            if fam:
                for j, mm in enumerate(byp[p]):
                    if mm["source"] == "family":
                        for c in CLS:
                            if c[0] == "static":
                                row_out(p, "", c, j, [mm["days"]])
    gap = {c: (kwid[c] if c in kwid else
               np.array([[seg_width(mean_tst[c][pi[p]][:, 0], mean_inf[c][pi[p]][:, 0], s_) for s_ in SPEND] for p in P])) for c in CLS}
    cols = [("static_mf", "static_infections_per_1000_mf"), ("ceiling_mf", "ceiling_per_1000_mf"),
            ("ceiling_mf_rel", "ceiling_share_of_static_infections_mf"), ("learn14_share_mf", "learn14_share_of_ceiling_mf"),
            ("static_sim", "static_infections_per_1000_sim"), ("ceiling_sim", "ceiling_per_1000_sim"),
            ("rule_gain_sim", "rule_gain_over_static_per_1000_sim"), ("rule_share_sim", "rule_share_of_ceiling_sim"),
            ("rule1_gain_sim", "stage1_rule_gain_over_static_per_1000_sim"), ("rule1_share_sim", "stage1_rule_share_of_ceiling_sim"),
            ("rule_vs_rule1_sim", "rule_minus_stage1_rule_per_1000_sim")]
    with open(os.path.join(out_dir, "regime_map_equal_spend.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["point", *LEV, "sweeps", "tests_per_person"]
        for _, n in cols:
            head += [n, n + "_lo95", n + "_hi95"]
        head += [f"hull_gap_tests_{CNAME.get(c[0], c[0])}_{c[1]}" for c in CLS]
        w.writerow(head)
        for p in P:
            lvp = points[p].__dict__
            for jj, s_ in enumerate(SPEND):
                row_ = [p, *[round(lvp[x], 6) for x in LEV], ";".join(member[p]), s_]
                for key, _ in cols:
                    row_ += [("" if np.isnan(v_) else f"{v_:.5f}") for v_ in (q[key][0][pi[p], jj], q[key][1][pi[p], jj], q[key][2][pi[p], jj])]
                row_ += [("" if np.isnan(gap[c][pi[p], jj]) else f"{gap[c][pi[p], jj]:.2f}") for c in CLS]
                w.writerow(row_)

    # every estimate and interval, the hull gaps and the scenario-known frontier on a fine spend grid, for the figures
    fine = np.round(np.arange(0.5, 60.001, 0.25), 2)
    w0 = np.full((S, 1), 1.0 / S)
    curves = {}
    for m in ("mf", "sim"):
        curves[f"known_curve_{m}"] = np.stack([
            (known_frontier(pts["known_mf_tests"][p], pts["known_mf_inf"][p], w0, fine,
                            *((pts["known_sim_tests"][p], pts["known_sim_inf"][p]) if m == "sim" else (None, None)))[0][0]
             if known_mode == "scenario"
             else rm.at_spend(mean_tst[("known", m)][p][:, 0], mean_inf[("known", m)][p][:, 0], fine)) for p in range(len(P))])
    np.savez_compressed(os.path.join(out_dir, "regime_map_estimates.npz"), points=np.array(P), spend=SPEND, prices=np.array(K),
                        fine_spend=fine, **curves,
                        **{f"{k_}_{n}": v_[i] for k_, v_ in q.items() for i, n in enumerate(("est", "lo", "hi"))},
                        **{f"gap_{c[0]}_{c[1]}": gap[c] for c in CLS},
                        rule_sim_least_spend=arr["rule_sim_tests"].mean(-1).min(axis=1),
                        **({"fixed_members": np.array([len(byp[p]) for p in P]),
                            "fixed_family_members": np.array([sum(mm["source"] == "family" for mm in byp[p]) for p in P])} if fam else {}))

    # checks quoted in Section 8.8: mean field against the simulator, per (point, price, class), and the two ceilings
    zs, rel = [], []
    for c in ("static", "known", "learn14"):
        a_sim = pts["static_sim_inf"] if c == "static" else [arr[f"{c}_sim_inf"][i] for i in range(len(P))]
        a_mf = pts["static_mf_inf"] if c == "static" else [arr[f"{c}_mf_inf"][i] for i in range(len(P))]
        for xs_, xm_ in zip(a_sim, a_mf):
            dlt = xs_ - xm_
            m = dlt.mean(-1)
            se = dlt.std(-1, ddof=1) / np.sqrt(S)
            zs.append(np.abs(m / np.where(se > 0, se, np.nan)).ravel())
            rel.append((m / xm_.mean(-1)).ravel())
    zs, rel = np.concatenate(zs), np.concatenate(rel)
    j16 = int(np.where(SPEND == 16.0)[0][0])
    dce = np.abs(q["ceiling_mf"][0][:, j16] - q["ceiling_sim"][0][:, j16])
    widths = {f"{c[0]}_{c[1]}": {f"{s_:g}": [float(np.nanmedian(gap[c][:, j] / s_)), float(np.nanpercentile(gap[c][:, j] / s_, 90)),
                                             float(np.nanmax(gap[c][:, j] / s_))] for j, s_ in enumerate(SPEND)} for c in CLS}
    fixed_info = {} if not fam else {"fixed_class": {
        "input": sha([fixed_path]), "members": int(sum(len(byp[p]) for p in P)),
        "family_members": int(sum(mm["source"] == "family" for p in P for mm in byp[p])),
        "searched_dropped": int(sum(d["searched_dropped"] for d in fam["points"])),
        "points_with_family_members": int(sum(any(mm["source"] == "family" for mm in byp[p]) for p in P))}}
    return {**fixed_info, "prices": len(K), "tasks": len(results), "rules_tasks": len(rresults), "inputs": sha(main_paths + rules_paths),
            "mf_vs_sim": {"cells": int(zs.size), "median_abs_rel_pct": 100 * float(np.nanmedian(np.abs(rel))),
                          "max_abs_rel_pct": 100 * float(np.nanmax(np.abs(rel))), "median_abs_z": float(np.nanmedian(zs)),
                          "max_abs_z": float(np.nanmax(zs)), "share_abs_z_over_1_96": float(np.nanmean(zs > 1.96)),
                          "ceiling_16_median_abs_diff_per_1000": float(np.nanmedian(dce)), "ceiling_16_max_abs_diff_per_1000": float(np.nanmax(dce))},
            "hull_gap_over_spend_median_p90_max": widths, "seconds": time.time() - t0}


def allocation_arrays(paths) -> dict:
    """The allocation map's per-scenario points: ``aarr[(class, scorer)]`` holds infections and tests, (settings, prices,
    scenarios), and ``cap`` each setting's season capacity per scenario."""
    D = am.design()
    raw, AK, results = load(paths, "setting")
    assert raw["design"] == {k: dataclasses.asdict(v) for k, v in D.items()}, "design differs from the code's"
    SET = sorted(D)
    si_ = {s_: i for i, s_ in enumerate(SET)}
    aki = {q_: j for j, q_ in enumerate(AK)}
    assert len(results) == len(SET) * len(AK), "missing tasks"
    ACLS = [("fixed", "mf"), ("known", "mf"), ("learn14", "mf"), ("fixed", "sim"), ("known", "sim"), ("learn14", "sim"),
            ("hotspot", "sim"), ("hotspot_when", "sim")]
    aarr = {c: {f: np.full((len(SET), len(AK), S), np.nan) for f in ("inf", "tests")} for c in ACLS}
    cap = np.full((len(SET), S), np.nan)
    for r in results:
        a, b = si_[r["setting"]], aki[float(r["price"])]
        if np.isnan(cap[a]).all():
            cap[a] = r["season_capacity"]
        assert np.allclose(cap[a], r["season_capacity"]), "season capacity differs between prices"
        for (c, m) in ACLS:
            aarr[(c, m)]["inf"][a, b] = r["classes"][c][f"{m}_inf"]
            aarr[(c, m)]["tests"][a, b] = r["classes"][c][f"{m}_tests"]
    assert all(not np.isnan(v).any() for d in aarr.values() for v in d.values()), "missing values"
    return dict(D=D, raw=raw, AK=AK, results=results, SET=SET, si_=si_, ACLS=ACLS, aarr=aarr, cap=cap)


def allocation(out_dir, paths, known_mode="scenario") -> dict:
    t0 = time.time()
    a_ = allocation_arrays(paths)
    D, AK, results, SET, si_, ACLS, aarr, cap = (a_[k] for k in ("D", "AK", "results", "SET", "si_", "ACLS", "aarr", "cap"))
    WA = weights(20261208)
    amean = {c: {f: aarr[c][f] @ WA for f in ("inf", "tests")} for c in ACLS}
    capm = cap @ WA
    FRAC = [0.25, 0.5, 0.75]
    NS = len(FRAC) + 1
    xspend = np.full((len(SET), B + 1, NS), np.nan)
    xspend[:, :, :len(FRAC)] = capm[:, :1, None] * np.array(FRAC)[None, None, :]
    reach = {c: amean[c]["tests"].max(axis=1) for c in ACLS}           # largest mean spend on each class's frontier
    if known_mode == "scenario":
        for c in (("known", "mf"), ("known", "sim")):
            reach[c] = np.stack([known_frontier(aarr[("known", "mf")]["tests"][i], aarr[("known", "mf")]["inf"][i], WA, None,
                                                *((aarr[("known", "sim")]["tests"][i], aarr[("known", "sim")]["inf"][i]) if c[1] == "sim"
                                                  else (None, None)))[1] for i in range(len(SET))])
    xspend[:, :, -1] = np.min(np.stack([reach[c] for c in ACLS]), axis=0)   # the largest spend every class reaches
    aat = {c: np.full((len(SET), B + 1, NS), np.nan) for c in ACLS}
    akwid = {}
    for c in ACLS:
        if c[0] == "known" and known_mode == "scenario":
            akwid[c] = np.full((len(SET), NS), np.nan)
            for i in range(len(SET)):
                sc = (aarr[("known", "sim")]["tests"][i], aarr[("known", "sim")]["inf"][i]) if c[1] == "sim" else (None, None)
                v, wd = known_frontier(aarr[("known", "mf")]["tests"][i], aarr[("known", "mf")]["inf"][i], WA, xspend[i], *sc)
                aat[c][i] = v
                akwid[c][i] = wd[0]
            continue
        for i in range(len(SET)):
            for b in range(B + 1):
                aat[c][i, b] = rm.at_spend(amean[c]["tests"][i, :, b], amean[c]["inf"][i, :, b], xspend[i, b])
    F, Kn, L = aat[("fixed", "mf")], aat[("known", "mf")], aat[("learn14", "mf")]
    Fs, Ks, Ls = aat[("fixed", "sim")], aat[("known", "sim")], aat[("learn14", "sim")]
    H, Hw = aat[("hotspot", "sim")], aat[("hotspot_when", "sim")]
    with np.errstate(invalid="ignore", divide="ignore"):
        aq = {"spend": est(xspend), "fixed_mf": est(1000 * F), "ceiling_mf": est(1000 * (F - Kn)), "ceiling_mf_rel": est((F - Kn) / F),
              "learn14_share_mf": est((F - L) / (F - Kn)), "fixed_sim": est(1000 * Fs), "ceiling_sim": est(1000 * (Fs - Ks)),
              "learn14_share_sim": est((Fs - Ls) / (Fs - Ks)), "hotspot_gain_sim": est(1000 * (Fs - H)),
              "hotspot_share_sim": est((Fs - H) / (Fs - Ks)), "when_gain_sim": est(1000 * (Fs - Hw)),
              "when_share_sim": est((Fs - Hw) / (Fs - Ks)), "learn14_gain_mf": est(1000 * (F - L))}
    with open(os.path.join(out_dir, "allocation_map.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "regime", "budget_scale", "lever", "season_capacity_tests_per_person", "price_per_test", "class", "scored_by",
                    "tests_per_person", "tests_lo95", "tests_hi95", "infections_per_1000", "infections_lo95", "infections_hi95"])
        for s_ in SET:
            i = si_[s_]
            for k_, price in enumerate(AK):
                for c in ACLS:
                    ti, ii = amean[c]["tests"][i, k_], 1000 * amean[c]["inf"][i, k_]
                    tl, th = np.percentile(ti[1:], [2.5, 97.5])
                    il, ih = np.percentile(ii[1:], [2.5, 97.5])
                    w.writerow([s_, D[s_].regime, D[s_].capacity_scale, D[s_].lever, f"{cap[i].mean():.4f}", price, c[0],
                                "mean field" if c[1] == "mf" else "simulator", f"{ti[0]:.4f}", f"{tl:.4f}", f"{th:.4f}", f"{ii[0]:.4f}",
                                f"{il:.4f}", f"{ih:.4f}"])
    agap = {c: (akwid[c] if c in akwid else
                np.array([[seg_width(amean[c]["tests"][i, :, 0], amean[c]["inf"][i, :, 0], xspend[i, 0, j]) for j in range(NS)]
                          for i in range(len(SET))])) for c in ACLS}
    acols = [("spend", "tests_per_person"), ("fixed_mf", "fixed_infections_per_1000_mf"), ("ceiling_mf", "ceiling_per_1000_mf"),
             ("ceiling_mf_rel", "ceiling_share_of_fixed_infections_mf"), ("learn14_share_mf", "learn14_share_of_ceiling_mf"),
             ("fixed_sim", "fixed_infections_per_1000_sim"), ("ceiling_sim", "ceiling_per_1000_sim"), ("learn14_share_sim", "learn14_share_of_ceiling_sim"),
             ("hotspot_gain_sim", "hotspot_gain_over_fixed_per_1000_sim"), ("hotspot_share_sim", "hotspot_share_of_ceiling_sim"),
             ("when_gain_sim", "hotspot_when_gain_over_fixed_per_1000_sim"), ("when_share_sim", "hotspot_when_share_of_ceiling_sim")]
    LABEL_SP = [f"{int(100 * f)}% of capacity" for f in FRAC] + ["full budget"]
    with open(os.path.join(out_dir, "allocation_equal_spend.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["setting", "regime", "budget_scale", "lever", "season_capacity_tests_per_person", "spend_level"]
        for _, n in acols:
            head += [n, n + "_lo95", n + "_hi95"]
        head += [f"hull_gap_tests_{c[0]}_{c[1]}" for c in ACLS]
        w.writerow(head)
        for s_ in SET:
            i = si_[s_]
            for j in range(NS):
                row_ = [s_, D[s_].regime, D[s_].capacity_scale, D[s_].lever, f"{cap[i].mean():.4f}", LABEL_SP[j]]
                for key, _ in acols:
                    row_ += [("" if np.isnan(v_) else f"{v_:.5f}") for v_ in (aq[key][0][i, j], aq[key][1][i, j], aq[key][2][i, j])]
                row_ += [("" if np.isnan(agap[c][i, j]) else f"{agap[c][i, j]:.3f}") for c in ACLS]
                w.writerow(row_)
    np.savez_compressed(os.path.join(out_dir, "allocation_map_estimates.npz"), settings=np.array(SET), prices=np.array(AK),
                        capacity=cap.mean(1), **{f"{k_}_{n}": v_[i] for k_, v_ in aq.items() for i, n in enumerate(("est", "lo", "hi"))},
                        **{f"gap_{c[0]}_{c[1]}": agap[c] for c in ACLS})
    zz, rel_ = [], []
    for c in ("fixed", "known", "learn14"):
        dl = aarr[(c, "sim")]["inf"] - aarr[(c, "mf")]["inf"]
        m_ = dl.mean(-1)
        se_ = dl.std(-1, ddof=1) / np.sqrt(S)
        zz.append(np.abs(np.where(se_ > 0, m_ / np.where(se_ > 0, se_, 1), 0.0)).ravel())
        rel_.append((m_ / aarr[(c, "mf")]["inf"].mean(-1)).ravel())
    zz, rel_ = np.concatenate(zz), np.concatenate(rel_)
    dc = np.abs(aq["ceiling_mf"][0][:, -1] - aq["ceiling_sim"][0][:, -1])
    return {"prices": len(AK), "tasks": len(results), "inputs": sha(paths),
            "mf_vs_sim": {"cells": int(zz.size), "median_rel_pct": 100 * float(np.median(rel_)), "min_rel_pct": 100 * float(rel_.min()),
                          "max_rel_pct": 100 * float(rel_.max()), "median_abs_z": float(np.median(zz)), "max_abs_z": float(zz.max()),
                          "share_abs_z_over_1_96": float(np.mean(zz > 1.96)),
                          "ceiling_full_median_abs_diff_per_1000": float(np.median(dc)), "ceiling_full_max_abs_diff_per_1000": float(dc.max())},
            "hull_gap_over_capacity_max": {f"{c[0]}_{c[1]}": [float(np.nanmax(agap[c][:, j] / cap.mean(1))) for j in range(NS)] for c in ACLS},
            "seconds": time.time() - t0}


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    out_dir = argv[1]
    files = dict(a.split("=", 1) for a in argv[2:])
    known = files.pop("known", "scenario")     # "common": the scenario-known class mixes at a common price, as first published
    assert known in ("scenario", "common")
    fixed = files.pop("fixed", None)           # source_data/fixed_family.json: the fixed class with the nested family's calendars
    os.makedirs(out_dir, exist_ok=True)
    checks = {"regime_map": regime(out_dir, files["regime_map"].split(","), files["regime_map_rules"].split(","), known, fixed),
              "allocation_map": allocation(out_dir, files["allocation_map"].split(","), known)}
    checks["known_class_mixing"] = known
    json.dump(checks, open(os.path.join(out_dir, "stage1_checks.json"), "w"), indent=1)
    return checks


if __name__ == "__main__":
    main(sys.argv)
