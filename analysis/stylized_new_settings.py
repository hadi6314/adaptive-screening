"""Part 3, secondary analysis 5: the stylized model and the full model's second-order estimate on 32 new settings.

The cluster run of 11 December (scripts/regime_draws.py) drew 32 settings by Latin hypercube within the regime map's
ranges (voa.regimemap.random_points, seed 20261212) and found the map's fixed, scenario-known and day-14 calendars at
the map's 27 prices, in mean field, as the map finds them (200 training and 100 test scenarios each). This script reads
them as the published map reads its mean-field ceilings and compares them with the two approximations, with the
manuscript's scripts unchanged:
- the fixed class completed by the nested family (analysis/fixed_family.py, ``one_point``), the scenario-known class
  mixed in each scenario with the fixed class's calendars as candidates, read at the map's nine spends with Stage 1's
  2,000 resamples (analysis/stage1_maps.py: ``weights``, ``known_frontier``, ``est``);
- the stylized ceiling with kappa frozen at the map's calibration (analysis/stylized_model.py, the value written in
  source_data/stylized_vs_regime_map.csv), on its domain: no scenario's R at or above 0.95 at the fixed intensity and
  both ceilings positive;
- the full model's second-order estimate with half-window 0.25 b (analysis/marginal_value_check.py), on its domain:
  implied reallocation at most the spend. The implied reallocation sd(J')/E[J''] needs a positive mean curvature
  (Appendix A); marginal_value_check.add_checks tests only that it is at most the spend, which also admits a negative
  value. On the regime map no point has a non-positive mean curvature; at six points of the new settings it is zero to
  rounding (|E[J'']| < 1e-14, slightly negative), and those are counted outside the domain here (``domain_check``).
The same summaries are computed for the regime map from its published tables, so the two sit side by side: points in
each domain, the ceilings outside it, rank correlations, median ratios with interquartile ranges and absolute errors
(median, 90th percentile, largest), overall and with and without surges.

Writes OUT_DIR/stylized_vs_new_settings.csv, marginal_value_vs_new_settings.csv, new_settings_equal_spend.csv
(ceilings with intervals) and stylized_new_settings_summary.csv, and prints the summary. With ``summary=yes`` it
reads the first three from OUT_DIR and only redoes the summary.

Usage (from the repository root):
    PYTHONPATH=src python -P analysis/stylized_new_settings.py OUT_DIR draws=DRAWS.json \\
        regime_map=A.json [workers=2] [summary=yes]
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixed_family as ff  # noqa: E402
import marginal_value_check as mvc  # noqa: E402
import stage1_maps as sm  # noqa: E402
import stylized_model as sty  # noqa: E402

import voa.regimemap as rm  # noqa: E402

LEV = ["centre", "spread", "surge_factor", "surge_share", "surge_window", "turnaround", "sensitivity"]
DRAWS_SEED = 20261212
NEW = {}   # the drawn settings, set in the parent before the pool forks


def _design():
    return NEW, {}


def one(job: dict) -> dict:
    """One new setting: the fixed class with the nested family (fixed_family.one_point, reading the drawn setting in
    place of a map point), the nested family's outcomes for the second-order estimate, and the stylized parameters."""
    rm.design = _design           # fixed_family.one_point builds its banks from rm.design()[0][point]
    t0 = time.time()
    res = ff.one_point(job)
    lev = NEW[job["point"]]
    train, test = rm.point_banks(lev, job["n_train"], job["n_test"])
    J, Sp = mvc.outcomes(mvc.nested_family(train), test)
    return {"point": job["point"], "fixed": res, "J": J, "Sp": Sp, "P": sty.scen_params(test), "seconds": time.time() - t0}


def ceilings(draws: dict, fixed: dict, pid: str) -> pd.DataFrame:
    """The map's mean-field reading at its nine spends: the fixed class (with the family) and the scenario-known class,
    mixed in each scenario, with Stage 1's resamples (seed 20261206)."""
    rows = {float(r["price"]): r for r in draws["results"] if r["point"] == pid}
    K = sorted(rows)
    st_i = np.array([np.asarray(rows[float(m["prices"][0])]["classes"]["static"]["mf_inf"]) if m["source"] == "searched"
                     else np.asarray(m["mf_inf"], float) for m in fixed["members"]])
    st_t = np.array([np.asarray(rows[float(m["prices"][0])]["classes"]["static"]["mf_tests"]) if m["source"] == "searched"
                     else np.asarray(m["mf_tests"], float) for m in fixed["members"]])
    kn_i = np.vstack([np.array([rows[k]["classes"]["known"]["mf_inf"] for k in K]), st_i])
    kn_t = np.vstack([np.array([rows[k]["classes"]["known"]["mf_tests"] for k in K]), st_t])
    W = sm.weights(20261206)
    mi, mt = st_i @ W, st_t @ W
    F = np.stack([rm.at_spend(mt[:, b], mi[:, b], sm.SPEND) for b in range(W.shape[1])], axis=1)        # (9, B + 1)
    Kn = sm.known_frontier(kn_t, kn_i, W, sm.SPEND)[0].T
    with np.errstate(invalid="ignore"):
        q = {"static_infections_per_1000_mf": sm.est(1000 * F), "ceiling_per_1000_mf": sm.est(1000 * (F - Kn)),
             "ceiling_share_of_static_infections_mf": sm.est((F - Kn) / F)}
    out = {"point": pid, "tests_per_person": sm.SPEND}
    for k, (e, lo, hi) in q.items():
        out[k], out[k + "_lo95"], out[k + "_hi95"] = e, lo, hi
    return pd.DataFrame(out)


def family_of(d: pd.DataFrame) -> np.ndarray:
    return np.select([d.surge_factor > 1, ~np.isclose(d.sensitivity, 0.8), d.turnaround != 0],
                     ["surges", "sensitivity", "turnaround"], default="transmission")


def describe(d: pd.DataFrame, est: str, dom: str, name: str, ref: str = "ceiling_mf") -> list:
    """The registered summaries of one approximation on its domain, overall and with and without surges."""
    out = []
    for grp, g in (("all", d), ("surges", d[d.family == "surges"]), ("without surges", d[d.family != "surges"])):
        inside, outside = g[g[dom]], g[~g[dom]]
        x = inside[[est, ref]].dropna()
        x = x[np.isfinite(x[est])]
        r = x[est] / x[ref]
        ae = (x[est] - x[ref]).abs()
        rho = float(np.corrcoef(x[est].rank(), x[ref].rank())[0, 1]) if len(x) > 2 else np.nan
        out.append({"approximation": name, "group": grp, "points": len(g), "in_domain": len(inside),
                    "median_ceiling_in_domain": float(inside[ref].median()), "median_ceiling_outside": float(outside[ref].median()),
                    "outside_share_of_summed_ceilings": float(outside[ref].sum() / g[ref].sum()),
                    "rank_correlation": rho, "median_ratio": float(r.median()), "ratio_q25": float(r.quantile(.25)),
                    "ratio_q75": float(r.quantile(.75)), "abs_error_median": float(ae.median()),
                    "abs_error_p90": float(ae.quantile(.9)), "abs_error_max": float(ae.max())})
    return out


def domain_check(mv: pd.DataFrame) -> pd.DataFrame:
    """The second-order estimate's domain: a positive mean curvature and an implied reallocation at most the spend."""
    mv = mv.copy()
    mv["in_domain"] = (mv.curvature_mean > 0) & (mv.reallocation_over_spend <= 1.0)
    return mv


def summarize(out_dir: str, st: pd.DataFrame, mv: pd.DataFrame) -> pd.DataFrame:
    key = f"second_order_h{mvc.H_MAIN:.2f}"
    map_st = pd.read_csv(os.path.join(HERE, "..", "source_data", "stylized_vs_regime_map.csv"))
    map_mv = domain_check(pd.read_csv(os.path.join(HERE, "..", "source_data", "marginal_value_vs_regime_map.csv")))
    mv = domain_check(mv)
    summ = []
    for where, s_, m_ in (("regime map", map_st, map_mv), ("new settings", st, mv)):
        for row in describe(s_, "ceiling_sty", "subcritical", "stylized ceiling") + describe(m_, key, "in_domain", "second order (full model)"):
            summ.append({"settings": where, **row})
    sd = pd.DataFrame(summ)
    sd.to_csv(os.path.join(out_dir, "stylized_new_settings_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(sd.round(3).to_string(index=False))
    print(f"second order: points with a non-positive mean curvature, counted outside the domain: "
          f"{int((mv.curvature_mean <= 0).sum())} of {len(mv)} (regime map: {int((map_mv.curvature_mean <= 0).sum())})")
    return sd


def main(argv):
    out_dir = argv[1]
    o = dict(a.split("=", 1) for a in argv[2:])
    os.makedirs(out_dir, exist_ok=True)
    if o.get("summary") == "yes":
        path = os.path.join(out_dir, "marginal_value_vs_new_settings.csv")
        mv = domain_check(pd.read_csv(path, float_precision="round_trip"))
        mv.to_csv(path, index=False)
        summarize(out_dir, pd.read_csv(os.path.join(out_dir, "stylized_vs_new_settings.csv")), mv)
        return
    draws = json.load(open(o["draws"]))
    assert draws["complete"] and not draws["failed"] and draws["numpy"] == "2.5.1"
    pts = rm.random_points(len(draws["points"]), seed=DRAWS_SEED)
    assert all(dict(v.__dict__) == draws["points"][k] for k, v in pts.items()), "the drawn settings differ from the code's"
    NEW.update(pts)
    o0 = json.load(open(o["regime_map"]))["options"]          # the map's seeds, replicates and bank sizes
    jobs = [{"point": p, "searched": {float(r["price"]): r["static_calendar_days"] for r in draws["results"] if r["point"] == p},
             "seed": o0["seed"], "reps": o0["reps"], "n_train": o0["n_train"], "n_test": o0["n_test"]} for p in sorted(pts)]
    kappa = float(pd.read_csv(os.path.join(HERE, "..", "source_data", "stylized_vs_regime_map.csv")).kappa.iloc[0])
    t0 = time.time()
    res = {}
    with get_context("fork").Pool(int(o.get("workers", 2))) as pool:
        for r in pool.imap(one, jobs):
            res[r["point"]] = r
            print(f"{r['point']}: {len(r['fixed']['members'])} fixed calendars, {r['seconds']:.0f} s [{time.time() - t0:.0f} s]", flush=True)
    eq, sty_rows, mv_rows = [], [], []
    for p in sorted(pts):
        lev = pts[p]
        c = ceilings(draws, res[p]["fixed"], p)
        for k in LEV:
            c[k] = getattr(lev, k)
        eq.append(c)
        kw = dict(sI=float(lev.sensitivity), sE=0.35 * float(lev.sensitivity) / 0.8, d=int(lev.turnaround))
        for _, r in c.iterrows():
            b = float(r.tests_per_person)
            sf, sg, rmax = sty.ceiling(b, res[p]["P"], kappa, **kw)
            R = sty.J(kappa * b / sty.T, res[p]["P"], **kw)[1]
            sty_rows.append(dict(point=p, **{k: getattr(lev, k) for k in LEV}, tests=b,
                                 static_mf=r.static_infections_per_1000_mf, static_sty=sf, ceiling_mf=r.ceiling_per_1000_mf,
                                 ceiling_mf_lo=r.ceiling_per_1000_mf_lo95, ceiling_mf_hi=r.ceiling_per_1000_mf_hi95,
                                 ceiling_sty=sg, maxR_fixed=rmax, ceiling_2nd=sty.second_order(b, res[p]["P"], kappa, **kw),
                                 Rbar=R.mean(), sdR=R.std()))
        a = mvc.analyse(res[p]["J"], res[p]["Sp"], sm.SPEND)
        a.insert(0, "point", p)
        for k in LEV:
            a[k] = getattr(lev, k)
        a["static_mf"] = c.static_infections_per_1000_mf.values
        a["ceiling_mf"] = c.ceiling_per_1000_mf.values
        mv_rows.append(a)
    eqd = pd.concat(eq, ignore_index=True)
    st = pd.DataFrame(sty_rows)
    st["family"] = family_of(st)
    st["subcritical"] = (st.maxR_fixed < sty.MAX_R) & np.isfinite(st.ceiling_sty) & (st.ceiling_sty > 0) & (st.ceiling_mf > 0)
    st.insert(0, "kappa", kappa)
    mv = pd.concat(mv_rows, ignore_index=True)
    mv["known_mf"] = mv.static_mf - mv.ceiling_mf
    mv = mv.merge(st[["point", "tests", "family", "subcritical", "ceiling_sty", "ceiling_2nd"]], on=["point", "tests"],
                  how="left", validate="one_to_one")
    mv = domain_check(mvc.add_checks(mv))
    eqd.to_csv(os.path.join(out_dir, "new_settings_equal_spend.csv"), index=False)
    st.to_csv(os.path.join(out_dir, "stylized_vs_new_settings.csv"), index=False)
    mv.to_csv(os.path.join(out_dir, "marginal_value_vs_new_settings.csv"), index=False)
    summarize(out_dir, st, mv)      # side by side with the map, from its published tables
    print(f"kappa {kappa:.5f} (frozen); {len(pts)} settings, {len(st)} points; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv)
