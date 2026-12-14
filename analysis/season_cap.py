"""The ceiling with a per-season cap, and how the pooled classes spread their spend over seasons (Sections 8.1 and 8.5).

The map's estimand compares the classes at equal mean spend over the 100 test scenarios: a pooled budget, which lets a
policy spend more in some seasons and less in others. With a per-season cap of b tests per person, no season may spend
more than b, its spend given the scenario counting any mixing of two policies:
- the scenario-known class takes, in each scenario, the best mixture of its policies on that scenario's lower hull
  whose spend is at most b: its own point at b, or the hull's lowest point where more tests no longer avert
  infections in that scenario;
- the fixed class takes the mixture of its calendars, with the same weights in every scenario, that has the least mean
  infections among those whose spend stays within b in every scenario (a linear program);
- a lower variant caps the scenario-known class only and keeps the fixed class's pooled frontier.
The classes' policies are the map's (the fixed class with the nested family's calendars, analysis/fixed_family.py). As on
the map, the mixtures are chosen in mean field and scored in mean field and in the simulator, and the 95% intervals come
from the map's 2,000 resamples of the test scenarios (seed 20261206), every frontier and linear program recomputed in
each resample. For the pooled classes the script also records how their spend varies over seasons at each mean spend:
the fixed and scenario-known classes in mean field and in the simulator (mixtures chosen as on the map), the re-tuned
threshold rule in the simulator.

With ``allocation_map=E.json,F.json`` it does the same for the ten-county map instead, at 25, 50 and 75% of the
season's capacity and at the full budget (the map's classes; seed 20261208, as on the map).

Writes source_data/season_cap.csv, source_data/season_spend_quantiles.csv and source_data/season_cap_summary.json, or
source_data/season_cap_allocation.csv. Needs the study's repository (package ``voa``) on the Python path, numpy, pandas
and scipy:

    PYTHONPATH=<repo>/src python analysis/season_cap.py regime_map=A.json,B.json regime_map_rules=C.json,D.json \\
        fixed=source_data/fixed_family.json [workers=2]
    PYTHONPATH=<repo>/src python analysis/season_cap.py allocation_map=E.json,F.json [workers=2]
"""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import voa.regimemap as rm

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("stage1_maps", HERE / "stage1_maps.py")
s1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s1)

SPEND, S, B = s1.SPEND, s1.S, s1.B
SEED = 20261206
G = {}   # per-point arrays, shared with the workers by fork


def truncated_hulls(t, j):
    """Per scenario, the lower hull of (t, j) up to its lowest point: list of vertex index arrays."""
    out = []
    for s in range(t.shape[1]):
        h = rm.lower_hull(t[:, s], j[:, s])
        out.append(h[: int(np.argmin(j[h, s])) + 1])
    return out


def capped_known(hulls, t_mf, j_mf, t_sim, j_sim, b):
    """(4, S): mean-field infections and tests, simulator infections and tests, of each scenario's best mixture with
    spend at most b (chosen in mean field); NaN where the scenario cannot spend that little."""
    out = np.full((4, len(hulls)), np.nan)
    for s, h in enumerate(hulls):
        x = t_mf[h, s]
        if b < x[0]:
            continue
        if b >= x[-1]:
            i1 = i2 = h[-1]
            phi = 0.0
        else:
            k = int(np.searchsorted(x, b, side="right")) - 1
            i1, i2 = h[k], h[k + 1]
            phi = (b - x[k]) / (x[k + 1] - x[k])
        for r, a in enumerate((j_mf, t_mf, j_sim, t_sim)):
            out[r, s] = (1 - phi) * a[i1, s] + phi * a[i2, s]
    return out


def capped_fixed(T, J, b, w):
    """Common weights over the fixed calendars (n,) with spend at most b in every scenario of positive weight and the
    least weighted mean infections (mean field); None if no mixture stays within b."""
    use = w > 0
    r = linprog(J @ w, A_ub=T[:, use].T, b_ub=np.full(int(use.sum()), b), A_eq=np.ones((1, T.shape[0])), b_eq=[1.0],
                bounds=(0, None), method="highs")
    return r.x if r.status == 0 else None


def pooled_mixture(t_mean, j_mean, b):
    """Two hull vertices and the weight of the second that reach mean spend b (as voa.regimemap.at_spend); with
    rm.budget_frontier(), on the frontier of Equation (2), whose fewest infections are played alone at any larger b."""
    h = rm.frontier_hull(t_mean, j_mean)
    x = t_mean[h]
    if rm.budget_frontier() and x[0] <= b and b >= x[-1]:
        return h[-1], h[-1], 0.0
    if b < x[0] or b > x[-1]:
        return None
    k = min(int(np.searchsorted(x, b, side="right")) - 1, len(h) - 2)
    phi = (b - x[k]) / (x[k + 1] - x[k])
    return h[k], h[k + 1], phi


def known_positions(t, j, b, score_t=None):
    """Per-scenario spend of the pooled scenario-known class at mean spend b: the fractional knapsack of
    s1.known_frontier with equal scenario weights, read in the scorer's spend (``score_t``, the simulator) or in t. With
    rm.budget_frontier(), each scenario's hull stops at its fewest infections, where it stays once b is slack."""
    st = t if score_t is None else score_t
    hulls = [rm.frontier_hull(t[:, s], j[:, s]) for s in range(t.shape[1])]
    edges = [(s, k, (j[h[k + 1], s] - j[h[k], s]) / (t[h[k + 1], s] - t[h[k], s])) for s, h in enumerate(hulls) for k in range(len(h) - 1)]
    edges.sort(key=lambda e: e[2])
    pos = np.array([st[h[0], s] for s, h in enumerate(hulls)], float)
    total = pos.mean()
    if b < total:
        return None
    for s, k, _ in edges:
        h = hulls[s]
        step = st[h[k + 1], s] - st[h[k], s]
        if total + step / S >= b:
            pos[s] += (b - total) * S
            return pos
        pos[s] += step
        total += step / S
    return pos if rm.budget_frontier() else None   # Equation (2): every scenario at its fewest infections


def one_point(i):
    g = G["pts"]
    P, W = G["P"], G["W"]
    smf_t, smf_j = g["static_mf_tests"][i], g["static_mf_inf"][i]
    ssim_t, ssim_j = g["static_sim_tests"][i], g["static_sim_inf"][i]
    kmf_t, kmf_j = g["known_mf_tests"][i], g["known_mf_inf"][i]
    ksim_t, ksim_j = g["known_sim_tests"][i], g["known_sim_inf"][i]
    rule_t, rule_j = g["rule_sim_tests"][i], g["rule_sim_inf"][i]
    n_res = W.shape[1]
    # pooled frontiers in every resample, as on the map
    F_mf = np.stack([rm.at_spend(smf_t @ W[:, c], smf_j @ W[:, c], SPEND) for c in range(n_res)])
    F_sim = np.stack([rm.at_spend(ssim_t @ W[:, c], ssim_j @ W[:, c], SPEND) for c in range(n_res)])
    K_mf = s1.known_frontier(kmf_t, kmf_j, W, SPEND)[0]
    K_sim = s1.known_frontier(kmf_t, kmf_j, W, SPEND, ksim_t, ksim_j)[0]
    hulls = truncated_hulls(kmf_t, kmf_j)
    rows, spread = [], []
    for jb, b in enumerate(SPEND):
        kc = capped_known(hulls, kmf_t, kmf_j, ksim_t, ksim_j, b)
        Kc_mf, Kc_sim = kc[0] @ W, kc[2] @ W
        Fc_mf, Fc_sim = np.full(n_res, np.nan), np.full(n_res, np.nan)
        cap_mean = cap_max = np.nan
        members_used = 0
        for c in range(n_res):
            x = capped_fixed(smf_t, smf_j, b, W[:, c])
            if x is None:
                continue
            Fc_mf[c], Fc_sim[c] = x @ (smf_j @ W[:, c]), x @ (ssim_j @ W[:, c])
            if c == 0:
                cap_mean, cap_max, members_used = float((x @ smf_t).mean()), float((x @ smf_t).max()), int((x > 1e-9).sum())
        rows.append(dict(point=P[i], tests_per_person=b, F_mf=F_mf[:, jb], F_sim=F_sim[:, jb], K_mf=K_mf[:, jb], K_sim=K_sim[:, jb],
                         Fc_mf=Fc_mf, Fc_sim=Fc_sim, Kc_mf=Kc_mf, Kc_sim=Kc_sim, fixed_cap_spend_mean=cap_mean,
                         fixed_cap_spend_max=cap_max, fixed_cap_members=members_used,
                         known_cap_spend_mean_mf=float(np.nanmean(kc[1])), known_cap_spend_mean_sim=float(np.nanmean(kc[3]))))
        # how the pooled classes spread their spend over seasons (the sample itself); a season's severity is its
        # infections under the pooled fixed class in mean field
        m = pooled_mixture(smf_t.mean(1), smf_j.mean(1), b)
        sev = None if m is None else (1 - m[2]) * smf_j[m[0]] + m[2] * smf_j[m[1]]
        for cls, by, t_, j_ in (("fixed", "mean field", smf_t, smf_j), ("fixed", "simulator", ssim_t, ssim_j),
                                ("re-tuned rule", "simulator", rule_t, rule_j)):
            m = pooled_mixture(t_.mean(1), j_.mean(1), b)
            if m is not None:
                spread.append((P[i], b, cls, by, (1 - m[2]) * t_[m[0]] + m[2] * t_[m[1]], sev))
        for by, sc_ in (("mean field", None), ("simulator", ksim_t)):
            per = known_positions(kmf_t, kmf_j, b, sc_)
            if per is not None:
                spread.append((P[i], b, "scenario-known", by, per, sev))
    return rows, spread


def one_setting(i):
    """The allocation map's per-season cap at one setting (the map's classes and spends)."""
    a, W, xs = G["aarr"], G["W"], G["xspend"][i]
    ft_mf, fj_mf = a[("fixed", "mf")]["tests"][i], a[("fixed", "mf")]["inf"][i]
    fj_sim = a[("fixed", "sim")]["inf"][i]
    kt_mf, kj_mf = a[("known", "mf")]["tests"][i], a[("known", "mf")]["inf"][i]
    kt_sim, kj_sim = a[("known", "sim")]["tests"][i], a[("known", "sim")]["inf"][i]
    n_res = W.shape[1]
    F = np.stack([rm.at_spend(ft_mf @ W[:, c], fj_mf @ W[:, c], xs) for c in range(n_res)])
    K = s1.known_frontier(kt_mf, kj_mf, W, xs)[0]
    hulls = truncated_hulls(kt_mf, kj_mf)
    rows = []
    for jb, b in enumerate(xs):
        kc = capped_known(hulls, kt_mf, kj_mf, kt_sim, kj_sim, b)
        Fc, Fcs = np.full(n_res, np.nan), np.full(n_res, np.nan)
        for c in range(n_res):
            x = capped_fixed(ft_mf, fj_mf, b, W[:, c])
            if x is not None:
                Fc[c], Fcs[c] = x @ (fj_mf @ W[:, c]), x @ (fj_sim @ W[:, c])
        rows.append(dict(i=i, j=jb, b=b, F=F[:, jb], K=K[:, jb], Fc=Fc, Kc=kc[0] @ W, Fcs=Fcs, Kcs=kc[2] @ W))
    return rows


def allocation_main(opts):
    t0 = time.time()
    a_ = s1.allocation_arrays(opts["allocation_map"].split(","))
    W = s1.weights(20261208)
    if "resamples" in opts:
        W = W[:, : int(opts["resamples"]) + 1]
    cap = a_["cap"]
    capm = cap.mean(1)
    frac = [0.25, 0.5, 0.75]
    eq = pd.read_csv(HERE.parent / "source_data" / "allocation_equal_spend.csv")
    aa, w0 = a_["aarr"], np.full((S, 1), 1.0 / S)
    xspend = []
    for s_ in a_["SET"]:
        i = a_["si_"][s_]
        reach = []                     # the full budget: the largest mean spend every class reaches, as on the map
        for c in a_["ACLS"]:
            if c[0] == "known":
                sc = (aa[("known", "sim")]["tests"][i], aa[("known", "sim")]["inf"][i]) if c[1] == "sim" else (None, None)
                reach.append(float(s1.known_frontier(aa[("known", "mf")]["tests"][i], aa[("known", "mf")]["inf"][i], w0, None, *sc)[1][0]))
            else:
                reach.append(float(aa[c]["tests"][i].mean(1).max()))
        xspend.append(np.array([capm[i] * f for f in frac] + [min(reach)]))
    G.update(aarr=a_["aarr"], W=W, xspend=xspend)
    with mp.get_context("fork").Pool(int(opts.get("workers", 2))) as pool:
        out = pool.map(one_setting, range(len(a_["SET"])), chunksize=1)
    labels = [f"{int(100 * f)}% of capacity" for f in frac] + ["full budget"]
    D = a_["D"]
    recs = []
    for r in (r for o in out for r in o):
        s_ = a_["SET"][r["i"]]
        with np.errstate(invalid="ignore", divide="ignore"):
            q = {"ceiling_per_1000_mf": 1000 * (r["F"] - r["K"]), "ceiling_cap_per_1000_mf": 1000 * (r["Fc"] - r["Kc"]),
                 "cap_share_of_ceiling_mf": (r["Fc"] - r["Kc"]) / (r["F"] - r["K"]),
                 "ceiling_cap_known_only_per_1000_mf": 1000 * (r["F"] - r["Kc"]),
                 "ceiling_cap_per_1000_sim": 1000 * (r["Fcs"] - r["Kcs"])}
        rec = {"setting": s_, "regime": D[s_].regime, "budget_scale": D[s_].capacity_scale, "lever": D[s_].lever,
               "spend_level": labels[r["j"]], "tests_per_person": r["b"]}
        for k, v in q.items():
            e, lo, hi = s1.est(np.asarray(v, float)[None, :])
            rec.update({k: float(e[0]), k + "_lo95": float(lo[0]), k + "_hi95": float(hi[0])})
        recs.append(rec)
    out_df = pd.DataFrame(recs).sort_values(["setting", "tests_per_person"])
    chk = out_df.merge(eq[["setting", "spend_level", "ceiling_per_1000_mf"]], on=["setting", "spend_level"], suffixes=("", "_map"))
    d = (chk.ceiling_per_1000_mf - chk.ceiling_per_1000_mf_map).abs().max()
    assert d < 1e-3, f"pooled allocation ceilings differ from the map by {d}"
    dest = pathlib.Path(opts.get("out", HERE.parent / "source_data"))
    out_df.to_csv(dest / "season_cap_allocation.csv", index=False, float_format="%.5f")
    for lab in labels:
        c = out_df[out_df.spend_level == lab]
        print(f"{lab}: pooled median {c.ceiling_per_1000_mf.median():.2f}, capped median {c.ceiling_cap_per_1000_mf.median():.2f}, "
              f"kept median {100 * c.cap_share_of_ceiling_mf.median():.0f}% (10th-90th {100 * c.cap_share_of_ceiling_mf.quantile(.1):.0f}-"
              f"{100 * c.cap_share_of_ceiling_mf.quantile(.9):.0f}%)")
    print(f"{time.time() - t0:.0f} s")


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    if "allocation_map" in opts:
        return allocation_main(opts)
    t0 = time.time()
    a_ = s1.regime_arrays(opts["regime_map"].split(","), opts["regime_map_rules"].split(","), opts["fixed"])
    W = s1.weights(SEED)
    if "resamples" in opts:                      # for a quick test only; the tables use all 2,000
        W = W[:, : int(opts["resamples"]) + 1]
    G.update(P=a_["P"], pts=a_["pts"], W=W, points=a_["points"])
    todo = [a_["P"].index(p) for p in opts["points"].split(",")] if "points" in opts else range(len(a_["P"]))
    workers = int(opts.get("workers", 2))
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(one_point, todo, chunksize=1)
    if "points" in opts or "resamples" in opts:
        HERE_OUT = pathlib.Path(opts.get("out", "/tmp"))
    else:
        HERE_OUT = HERE.parent / "source_data"
    rows = [r for o in out for r in o[0]]
    spread = [t for o in out for t in o[1]]

    def est(x):
        e, lo, hi = s1.est(np.asarray(x, float)[None, :])
        return float(e[0]), float(lo[0]), float(hi[0])

    lev = {p: a_["points"][p].__dict__ for p in a_["P"]}
    recs = []
    for r in rows:
        with np.errstate(invalid="ignore", divide="ignore"):
            q = {"fixed_infections_per_1000_mf": 1000 * r["F_mf"], "ceiling_per_1000_mf": 1000 * (r["F_mf"] - r["K_mf"]),
                 "fixed_cap_infections_per_1000_mf": 1000 * r["Fc_mf"], "known_cap_infections_per_1000_mf": 1000 * r["Kc_mf"],
                 "ceiling_cap_per_1000_mf": 1000 * (r["Fc_mf"] - r["Kc_mf"]),
                 "ceiling_cap_known_only_per_1000_mf": 1000 * (r["F_mf"] - r["Kc_mf"]),
                 "cap_share_of_ceiling_mf": (r["Fc_mf"] - r["Kc_mf"]) / (r["F_mf"] - r["K_mf"]),
                 "cap_known_only_share_of_ceiling_mf": (r["F_mf"] - r["Kc_mf"]) / (r["F_mf"] - r["K_mf"]),
                 "fixed_infections_per_1000_sim": 1000 * r["F_sim"], "ceiling_per_1000_sim": 1000 * (r["F_sim"] - r["K_sim"]),
                 "ceiling_cap_per_1000_sim": 1000 * (r["Fc_sim"] - r["Kc_sim"]),
                 "cap_share_of_ceiling_sim": (r["Fc_sim"] - r["Kc_sim"]) / (r["F_sim"] - r["K_sim"])}
        rec = {"point": r["point"], **{k: round(v, 6) for k, v in lev[r["point"]].items()}, "tests_per_person": r["tests_per_person"]}
        for k, v in q.items():
            e, lo, hi = est(v)
            rec.update({k: e, k + "_lo95": lo, k + "_hi95": hi})
        rec.update({k: r[k] for k in ("fixed_cap_spend_mean", "fixed_cap_spend_max", "fixed_cap_members",
                                      "known_cap_spend_mean_mf", "known_cap_spend_mean_sim")})
        recs.append(rec)
    cap = pd.DataFrame(recs)
    # the pooled values must be the map's
    eq = pd.read_csv(HERE.parent / "source_data" / "regime_map_equal_spend.csv")
    chk = cap.merge(eq[["point", "tests_per_person", "ceiling_per_1000_mf", "ceiling_per_1000_sim", "static_infections_per_1000_mf"]],
                    on=["point", "tests_per_person"], suffixes=("", "_map"))
    for a_c, b_c in (("ceiling_per_1000_mf", "ceiling_per_1000_mf_map"), ("ceiling_per_1000_sim", "ceiling_per_1000_sim_map"),
                     ("fixed_infections_per_1000_mf", "static_infections_per_1000_mf")):
        assert (chk[a_c].isna() == chk[b_c].isna()).all(), f"{a_c}: reach differs from the map"
        d = (chk[a_c] - chk[b_c]).abs().max()
        assert d < 1e-4, f"{a_c} differs from the map by {d}"
    cap.to_csv(HERE_OUT / "season_cap.csv", index=False, float_format="%.5f")

    qs = []
    for p, b, cls, by, per, sev in spread:
        with np.errstate(invalid="ignore"):
            rho = float(pd.Series(per).rank().corr(pd.Series(sev).rank())) if sev is not None and np.ptp(per) > 0 else np.nan
        qs.append({"point": p, "tests_per_person": b, "class": cls, "scored_by": by, "mean": per.mean(),
                   **{f"p{int(q)}": float(np.percentile(per, q)) for q in (10, 25, 50, 75, 90)}, "min": per.min(), "max": per.max(),
                   "share_over_1_5x": float((per > 1.5 * b).mean()), "share_under_0_5x": float((per < 0.5 * b).mean()),
                   "rank_corr_with_fixed_infections": rho})
    pd.DataFrame(qs).to_csv(HERE_OUT / "season_spend_quantiles.csv", index=False, float_format="%.4f")

    summ = {"inputs": s1.sha(opts["regime_map"].split(",") + opts["regime_map_rules"].split(",") + [opts["fixed"]]),
            "seconds": time.time() - t0, "by_spend": {}}
    for b in SPEND:
        c = cap[cap.tests_per_person == b]
        sh, sk = c.cap_share_of_ceiling_mf, c.cap_known_only_share_of_ceiling_mf
        summ["by_spend"][f"{b:g}"] = {
            "points": int(c.ceiling_cap_per_1000_mf.notna().sum()),
            "median_ceiling_mf": float(c.ceiling_per_1000_mf.median()), "median_ceiling_cap_mf": float(c.ceiling_cap_per_1000_mf.median()),
            "cap_share_median": float(sh.median()), "cap_share_p10": float(sh.quantile(.1)), "cap_share_p90": float(sh.quantile(.9)),
            "cap_known_only_share_median": float(sk.median()),
            "cap_share_sim_median": float(c.cap_share_of_ceiling_sim.median()),
            "max_abs_mf_minus_sim_cap_ceiling": float((c.ceiling_cap_per_1000_mf - c.ceiling_cap_per_1000_sim).abs().max()),
            "median_abs_mf_minus_sim_cap_ceiling": float((c.ceiling_cap_per_1000_mf - c.ceiling_cap_per_1000_sim).abs().median()),
            "fixed_cap_members_max": int(c.fixed_cap_members.max())}
    json.dump(summ, open(HERE_OUT / "season_cap_summary.json", "w"), indent=1)
    print(json.dumps(summ["by_spend"], indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv)
