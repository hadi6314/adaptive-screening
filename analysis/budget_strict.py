"""The budget per season, checked season by season (answer to the second pre-submission review, comment 1).

analysis/season_cap.py bounds each class's spend given the scenario, counting a mixture of two policies at its average:
a scenario-wise mean budget. A policy that draws one of two calendars for the season can then spend more than b in that
season. This script reads the two classes under a strict, pathwise rule instead, in mean field: the fixed class plays one
calendar whose spend is at most b in every test scenario (mixing such calendars cannot do better), the scenario-known
class plays, in each scenario, its best policy whose spend in that scenario is at most b. The policies are the map's (the
fixed class with the nested family's calendars). It is a diagnostic, not an optimized hard-budget estimate: the classes
can only use the spends their policies happen to have, and in the simulator a season's spend varies around the mean
field's.

- part=strict (default): the strict ceiling at every regime-map point and spend, chosen in mean field and scored in
  mean field and in the simulator, beside the pooled one, with the map's 2,000 resamples (seed 20261206; every choice
  remade in each resample); with allocation_map= the same at the ten-county map's settings and spends (seed 20261208).
- part=seasons: the simulator season by season. The fixed calendars that the scenario-wise budget mixes (Table 3) and
  the strict choice are simulated again with the cluster's replicates and random streams (16 per scenario), keeping each
  simulated season's spend, and the share of seasons that spend more than b is counted. A re-simulated calendar must
  reproduce the cluster's per-scenario means (checked). The scenario-known class's schedules are not stored in the runs,
  so for it only the per-scenario simulator means are compared with b.

Writes source_data/budget_strict.csv, source_data/budget_strict_allocation.csv or source_data/budget_seasons.csv.

    PYTHONPATH=src python -P analysis/budget_strict.py regime_map=A.json,B.json \\
        regime_map_rules=C.json,D.json fixed=source_data/fixed_family.json [part=strict|seasons] [workers=2]
    PYTHONPATH=src python -P analysis/budget_strict.py allocation_map=E.json,F.json [workers=2]
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import season_cap as sc  # noqa: E402  (the map's arrays, the scenario-wise budget's choices)

s1, rm = sc.s1, sc.rm
SPEND = sc.SPEND
TOL = 1e-9
G = {}


def strict_fixed(T, J, b, w):
    """The fixed calendar with the least weighted mean infections among those whose spend is at most b in every
    scenario of positive weight (mean field); None if none is."""
    use = w > 0
    feas = (T[:, use] <= b + TOL).all(axis=1)
    if not feas.any():
        return None
    ix = np.flatnonzero(feas)
    return int(ix[np.argmin((J[ix] @ w))])


def strict_known(T, J, b):
    """Per scenario, the index of the best policy whose spend in that scenario is at most b (mean field)."""
    M = np.where(T <= b + TOL, J, np.inf)
    return M.argmin(axis=0), np.isfinite(M.min(axis=0))


def _est(x):
    e, lo, hi = s1.est(np.asarray(x, float)[None, :])
    return float(e[0]), float(lo[0]), float(hi[0])


def one_point(i):
    g, W, P = G["pts"], G["W"], G["P"]
    smf_t, smf_j = g["static_mf_tests"][i], g["static_mf_inf"][i]
    ssim_t, ssim_j = g["static_sim_tests"][i], g["static_sim_inf"][i]
    kmf_t, kmf_j = g["known_mf_tests"][i], g["known_mf_inf"][i]
    ksim_t, ksim_j = g["known_sim_tests"][i], g["known_sim_inf"][i]
    n_res, S_ = W.shape[1], np.arange(kmf_t.shape[1])
    F_mf = np.stack([rm.at_spend(smf_t @ W[:, c], smf_j @ W[:, c], SPEND) for c in range(n_res)])
    F_sim = np.stack([rm.at_spend(ssim_t @ W[:, c], ssim_j @ W[:, c], SPEND) for c in range(n_res)])
    K_mf = s1.known_frontier(kmf_t, kmf_j, W, SPEND)[0]
    K_sim = s1.known_frontier(kmf_t, kmf_j, W, SPEND, ksim_t, ksim_j)[0]
    rows = []
    for jb, b in enumerate(SPEND):
        kix, ok = strict_known(kmf_t, kmf_j, b)
        Ks_mf, Ks_sim = kmf_j[kix, S_] @ W, ksim_j[kix, S_] @ W
        Fs_mf, Fs_sim = np.full(n_res, np.nan), np.full(n_res, np.nan)
        k0 = None
        for c in range(n_res):
            k = strict_fixed(smf_t, smf_j, b, W[:, c])
            if k is None:
                continue
            Fs_mf[c], Fs_sim[c] = smf_j[k] @ W[:, c], ssim_j[k] @ W[:, c]
            if c == 0:
                k0 = k
        r = {"point": P[i], "tests_per_person": b, "known_all_scenarios_within": bool(ok.all())}
        with np.errstate(invalid="ignore", divide="ignore"):
            q = {"ceiling_per_1000_mf": 1000 * (F_mf[:, jb] - K_mf[:, jb]),
                 "ceiling_per_1000_sim": 1000 * (F_sim[:, jb] - K_sim[:, jb]),
                 "strict_fixed_infections_per_1000_mf": 1000 * Fs_mf, "strict_known_infections_per_1000_mf": 1000 * Ks_mf,
                 "ceiling_strict_per_1000_mf": 1000 * (Fs_mf - Ks_mf), "ceiling_strict_per_1000_sim": 1000 * (Fs_sim - Ks_sim),
                 "strict_share_of_ceiling_mf": (Fs_mf - Ks_mf) / (F_mf[:, jb] - K_mf[:, jb])}
        for k_, v in q.items():
            e, lo, hi = _est(v)
            r.update({k_: e, k_ + "_lo95": lo, k_ + "_hi95": hi})
        if k0 is not None:
            r.update(strict_fixed_calendar=k0, strict_fixed_spend_mf_max=float(smf_t[k0].max()),
                     strict_fixed_spend_sim_mean=float(ssim_t[k0].mean()),
                     strict_fixed_scenarios_sim_mean_above=int((ssim_t[k0] > b + TOL).sum()))
        r["strict_known_scenarios_sim_mean_above"] = int((ksim_t[kix, S_][ok] > b + TOL).sum())
        rows.append(r)
    return rows


def one_setting(i):
    a, W, xs = G["aarr"], G["W"], G["xspend"][i]
    ft_mf, fj_mf = a[("fixed", "mf")]["tests"][i], a[("fixed", "mf")]["inf"][i]
    ft_sim, fj_sim = a[("fixed", "sim")]["tests"][i], a[("fixed", "sim")]["inf"][i]
    kt_mf, kj_mf = a[("known", "mf")]["tests"][i], a[("known", "mf")]["inf"][i]
    kt_sim, kj_sim = a[("known", "sim")]["tests"][i], a[("known", "sim")]["inf"][i]
    n_res, S_ = W.shape[1], np.arange(kt_mf.shape[1])
    F = np.stack([rm.at_spend(ft_mf @ W[:, c], fj_mf @ W[:, c], xs) for c in range(n_res)])
    K = s1.known_frontier(kt_mf, kj_mf, W, xs)[0]
    rows = []
    for jb, b in enumerate(xs):
        kix, ok = strict_known(kt_mf, kj_mf, b)
        Ks, Ks_sim = kj_mf[kix, S_] @ W, kj_sim[kix, S_] @ W
        Fs, Fs_sim = np.full(n_res, np.nan), np.full(n_res, np.nan)
        for c in range(n_res):
            k = strict_fixed(ft_mf, fj_mf, b, W[:, c])
            if k is not None:
                Fs[c], Fs_sim[c] = fj_mf[k] @ W[:, c], fj_sim[k] @ W[:, c]
        with np.errstate(invalid="ignore", divide="ignore"):
            q = {"ceiling_per_1000_mf": 1000 * (F[:, jb] - K[:, jb]), "ceiling_strict_per_1000_mf": 1000 * (Fs - Ks),
                 "ceiling_strict_per_1000_sim": 1000 * (Fs_sim - Ks_sim),
                 "strict_share_of_ceiling_mf": (Fs - Ks) / (F[:, jb] - K[:, jb])}
        r = {"i": i, "j": jb, "b": float(b), "known_all_scenarios_within": bool(ok.all())}
        for k_, v in q.items():
            e, lo, hi = _est(v)
            r.update({k_: e, k_ + "_lo95": lo, k_ + "_hi95": hi})
        rows.append(r)
    return rows


def seasons_point(job):
    """Season-by-season spends of the fixed calendars that the scenario-wise budget mixes and of the strict choice."""
    import voa.policies as Pol
    from voa.fastsim import simulate
    i, pid = job["i"], job["point"]
    g, P = G["pts"], G["P"]
    smf_t, smf_j, ssim_t = g["static_mf_tests"][i], g["static_mf_inf"][i], g["static_sim_tests"][i]
    w0 = G["W"][:, 0]
    plan, used = [], set()
    for b in SPEND:
        x = sc.capped_fixed(smf_t, smf_j, b, w0)
        mix = [] if x is None else [(int(k), float(x[k])) for k in np.flatnonzero(x > 1e-9)]
        k0 = strict_fixed(smf_t, smf_j, b, w0)
        plan.append((b, mix, k0))
        used |= {k for k, _ in mix} | ({k0} if k0 is not None else set())
    o = G["options"]
    points, _ = rm.design()
    _, test = rm.point_banks(points[pid], o["n_train"], o["n_test"])
    S, T, N, reps = test.shape[0], test.shape[1], float(test.population[0, 0]), int(o["reps"])
    spend = {}
    for k in sorted(used):
        c = np.zeros(T, bool)
        c[np.asarray(G["days"][pid][k], int)] = True
        cal = np.tile(c, (S, 1))
        s = simulate(test.replicate(reps), Pol.ScreeningDays(np.repeat(cal, reps, axis=0)), np.random.default_rng([o["seed"], 1]))
        per = (s.screens / N).reshape(S, reps)
        assert np.allclose(per.mean(1), ssim_t[k], rtol=2e-6, atol=1e-9), f"{pid} calendar {k}: not the cluster's scores"
        spend[k] = per
    rows = []
    for b, mix, k0 in plan:
        r = {"point": pid, "tests_per_person": b}
        if mix:
            r.update(mixed_calendars=len(mix),
                     cap_share_seasons_above=float(sum(w * (spend[k] > b + TOL).mean() for k, w in mix)),
                     cap_share_seasons_above_mf=float(sum(w * (smf_t[k] > b + TOL).mean() for k, w in mix)),
                     cap_largest_season_spend=float(max(spend[k].max() for k, w in mix)))
        if k0 is not None:
            r.update(strict_share_seasons_above=float((spend[k0] > b + TOL).mean()),
                     strict_largest_season_spend=float(spend[k0].max()),
                     strict_share_seasons_above_by_more_than_1pct=float((spend[k0] > 1.01 * b).mean()))
        rows.append(r)
    return rows


def calendar_days(a_):
    """Each fixed-class member's screening days, per point, in the order of the map's arrays."""
    days = {}
    by_price = {(r["point"], round(float(r["price"]), 12)): r["static_calendar_days"] for r in a_["results"]}
    for p, mem in a_["byp"].items():
        days[p] = [by_price[(p, round(float(m["prices"][0]), 12))] if m["source"] == "searched" else m["calendar_days"]
                   for m in mem]
    return days


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    t0 = time.time()
    workers = int(opts.get("workers", 2))
    dest = pathlib.Path(opts.get("out", HERE.parent / "source_data"))
    if "allocation_map" in opts:
        a_ = s1.allocation_arrays(opts["allocation_map"].split(","))
        W = s1.weights(20261208)
        if "resamples" in opts:
            W = W[:, : int(opts["resamples"]) + 1]
        aa, w0 = a_["aarr"], np.full((s1.S, 1), 1.0 / s1.S)
        capm = a_["cap"].mean(1)
        xspend = []
        for s_ in a_["SET"]:
            i = a_["si_"][s_]
            reach = []
            for c in a_["ACLS"]:
                if c[0] == "known":
                    scr = (aa[("known", "sim")]["tests"][i], aa[("known", "sim")]["inf"][i]) if c[1] == "sim" else (None, None)
                    reach.append(float(s1.known_frontier(aa[("known", "mf")]["tests"][i], aa[("known", "mf")]["inf"][i], w0, None, *scr)[1][0]))
                else:
                    reach.append(float(aa[c]["tests"][i].mean(1).max()))
            xspend.append(np.array([capm[i] * f for f in (0.25, 0.5, 0.75)] + [min(reach)]))
        G.update(aarr=aa, W=W, xspend=xspend)
        with mp.get_context("fork").Pool(workers) as pool:
            out = pool.map(one_setting, range(len(a_["SET"])), chunksize=1)
        labels = ["25% of capacity", "50% of capacity", "75% of capacity", "full budget"]
        recs = []
        for r in (r for o in out for r in o):
            s_ = a_["SET"][r["i"]]
            D = a_["D"][s_]
            recs.append({"setting": s_, "regime": D.regime, "budget_scale": D.capacity_scale, "lever": D.lever,
                         "spend_level": labels[r["j"]], "tests_per_person": r["b"],
                         **{k: v for k, v in r.items() if k not in ("i", "j", "b")}})
        df = pd.DataFrame(recs).sort_values(["setting", "tests_per_person"])
        old = pd.read_csv(HERE.parent / "source_data" / "season_cap_allocation.csv")
        chk = df.merge(old[["setting", "spend_level", "ceiling_per_1000_mf"]], on=["setting", "spend_level"], suffixes=("", "_old"))
        d = (chk.ceiling_per_1000_mf - chk.ceiling_per_1000_mf_old).abs().max()
        assert d < 1e-3, f"pooled allocation ceilings differ from season_cap_allocation.csv by {d}"
        df.to_csv(dest / "budget_strict_allocation.csv", index=False, float_format="%.5f")
        print(f"{len(df)} rows -> {dest / 'budget_strict_allocation.csv'} ({time.time() - t0:.0f} s)")
        return
    a_ = s1.regime_arrays(opts["regime_map"].split(","), opts["regime_map_rules"].split(","), opts["fixed"])
    W = s1.weights(sc.SEED)
    if "resamples" in opts:
        W = W[:, : int(opts["resamples"]) + 1]
    G.update(P=a_["P"], pts=a_["pts"], W=W, options=a_["raw"]["options"], days=calendar_days(a_))
    todo = [a_["P"].index(p) for p in opts["points"].split(",")] if "points" in opts else range(len(a_["P"]))
    part = opts.get("part", "strict")
    with mp.get_context("fork").Pool(workers) as pool:
        if part == "seasons":
            out = pool.map(seasons_point, [{"i": i, "point": a_["P"][i]} for i in todo], chunksize=1)
        else:
            out = pool.map(one_point, todo, chunksize=1)
    df = pd.DataFrame([r for o in out for r in o])
    name = "budget_seasons.csv" if part == "seasons" else "budget_strict.csv"
    if part != "seasons":
        old = pd.read_csv(HERE.parent / "source_data" / "season_cap.csv")
        chk = df.merge(old[["point", "tests_per_person", "ceiling_per_1000_mf"]], on=["point", "tests_per_person"], suffixes=("", "_old"))
        d = (chk.ceiling_per_1000_mf - chk.ceiling_per_1000_mf_old).abs().max()
        assert d < 1e-3, f"pooled ceilings differ from season_cap.csv by {d}"
    df.to_csv(dest / name, index=False, float_format="%.6g")
    print(f"{len(df)} rows -> {dest / name} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(sys.argv)
