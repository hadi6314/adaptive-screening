"""Stage 2's learned policies against the refined Stage 1 classes (Section 8.6): a sensitivity analysis beside the
registered comparison (Tables 6 and 7), which stays as registered.

The registered comparison read Stage 1's first runs (14 single-site and 11 allocation prices, doubling), with every class
mixed at a common price. The refined classes are the published map's: 27 and 21 prices; at one site the fixed class
holds the nested family's calendars too (analysis/fixed_family.py); the scenario-known class mixes within each scenario,
its mixtures chosen in mean field and scored in the simulator. The learned class is the registered one (one
validation-selected policy per price, voa.rl.compare.select_by_validation), scored on the same 100 test scenarios, and
so are the numeric spends: each registered row's tests per person, except at the "full budget", the largest spend that
every class reaches, which is recomputed with the refined classes in each resample as registered; its numeric value is
written beside the registered one, so that no row is joined on a label alone. Every quantity is paired by scenario: 2,000 resamples of the test scenarios (weights seed
20261207), the same resample for every class, every frontier recomputed in each resample; no interval where fewer than
95% of resamples reach the spend.

Also records how the learned policies, the fixed class and the scenario-known class spread their spend over seasons at
each primary spend (the learned class mixes two prices' policies across seasons, as on the frontier).

Writes source_data/stage2_refined_sensitivity.csv and source_data/stage2_season_spend.csv (or, with out=DIR, the two
files in DIR). Needs the study's repository
(package ``voa``) on the Python path, numpy, pandas and scipy:

    PYTHONPATH=<repo>/src python analysis/stage2_refined.py rl=SINGLE.json,ALLOC.json regime_map=A.json,B.json \\
        regime_map_rules=C.json,D.json allocation_map=E.json,F.json fixed=source_data/fixed_family.json
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd

import voa.regimemap as rm
from voa.rl.compare import class_arrays, select_by_validation
from voa.rl.settings import ALLOC, SINGLE

HERE = pathlib.Path(__file__).resolve().parent
SD = HERE.parent / "source_data"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s1 = _module("stage1_maps")
sc = _module("season_cap")
SEED = 20261207


def frontier(t, j, W, spends):
    """A class mixing two of its policies across seasons, at each spend, in every resample: (resamples + 1, spends).
    ``spends``: (spends,) or one row per resample."""
    sp = np.broadcast_to(np.asarray(spends, float), (W.shape[1], np.shape(spends)[-1]))
    return np.stack([rm.at_spend(t @ W[:, c], j @ W[:, c], sp[c]) for c in range(W.shape[1])])


def main(argv):
    o = dict(a.split("=", 1) for a in argv[1:])
    out_dir = pathlib.Path(o.get("out", SD))              # the capacity replay writes its own copy (capacity_corrected.py)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [r for p in o["rl"].split(",") for r in json.load(open(p))["results"]]
    reg = pd.concat([pd.read_csv(SD / "stage2" / "rl_equal_spend.csv"), pd.read_csv(SD / "stage2_allocation" / "rl_equal_spend.csv")])
    reg = reg[reg.class_rl == "validation-selected"].assign(spend_level=lambda d: d.spend_level.astype(str))
    reg = reg.drop_duplicates(["setting", "spend_level"])      # the allocation file repeats the single-site rows
    single = s1.regime_arrays(o["regime_map"].split(","), o["regime_map_rules"].split(","), o["fixed"])
    alloc = s1.allocation_arrays(o["allocation_map"].split(","))
    W = s1.weights(SEED)
    rows, spread = [], []
    for setting, sid in {**SINGLE, **ALLOC}.items():
        rl_inf, rl_t = class_arrays(select_by_validation(results, setting))
        r_reg = reg[reg.setting == setting].reset_index(drop=True)
        spends = r_reg.tests_per_person.to_numpy(float)
        if setting in SINGLE:
            i, g = single["P"].index(sid), single["pts"]
            cls = {"fixed": (g["static_sim_tests"][i], g["static_sim_inf"][i]), "day14": (g["learn14_sim_tests"][i], g["learn14_sim_inf"][i]),
                   "rule": (g["rule_sim_tests"][i], g["rule_sim_inf"][i])}
            kn = (g["known_mf_tests"][i], g["known_mf_inf"][i], g["known_sim_tests"][i], g["known_sim_inf"][i])
            fixed_mf = (g["static_mf_tests"][i], g["static_mf_inf"][i])
        else:
            i, a = alloc["si_"][sid], alloc["aarr"]
            cls = {"fixed": (a[("fixed", "sim")]["tests"][i], a[("fixed", "sim")]["inf"][i]),
                   "day14": (a[("learn14", "sim")]["tests"][i], a[("learn14", "sim")]["inf"][i]),
                   "rule": (a[("hotspot_when", "sim")]["tests"][i], a[("hotspot_when", "sim")]["inf"][i])}
            kn = (a[("known", "mf")]["tests"][i], a[("known", "mf")]["inf"][i], a[("known", "sim")]["tests"][i], a[("known", "sim")]["inf"][i])
            fixed_mf = (a[("fixed", "mf")]["tests"][i], a[("fixed", "mf")]["inf"][i])
        # the full budget is the largest spend every class reaches, recomputed in each resample, as registered; its
        # numeric value is reported beside the registered one rather than joined on the label
        sp = np.tile(spends, (W.shape[1], 1))
        full = [k for k, lab in enumerate(r_reg.spend_level.astype(str)) if lab == "full budget"]
        if full:
            def top(t):                # each class's largest mean spend, computed as the frontier reads it
                return np.array([(t @ W[:, c]).max() for c in range(W.shape[1])])
            reach = [top(t) for t, _ in cls.values()] + [top(rl_t), s1.known_frontier(kn[0], kn[1], W, None, kn[2], kn[3])[1]]
            for k in full:
                sp[:, k] = np.min(np.stack(reach), axis=0)
        v = {c: frontier(t, j, W, sp) for c, (t, j) in cls.items()}
        v["rl"] = frontier(rl_t, rl_inf, W, sp)
        v["known"] = s1.known_frontier(kn[0], kn[1], W, sp, kn[2], kn[3])[0]
        F, K, L = v["fixed"], v["known"], v["rl"]
        with np.errstate(invalid="ignore", divide="ignore"):
            q = {"fixed_infections_per_1000": 1000 * F, "known_infections_per_1000": 1000 * K, "rl_infections_per_1000": 1000 * L,
                 "ceiling_per_1000": 1000 * (F - K), "rl_gain_over_fixed_per_1000": 1000 * (F - L), "rl_share_of_ceiling": (F - L) / (F - K),
                 "rule_gain_over_fixed_per_1000": 1000 * (F - v["rule"]), "rl_ahead_of_rule_per_1000": 1000 * (v["rule"] - L),
                 "rl_ahead_of_day14_per_1000": 1000 * (v["day14"] - L)}
        est = {k: s1.est(x.T) for k, x in q.items()}
        for j, r in r_reg.iterrows():
            row = {"setting": setting, "stage1_id": sid, "spend_level": r.spend_level, "primary": bool(r.primary),
                   "tests_per_person": sp[0, j], "registered_tests_per_person": spends[j],
                   "registered_rl_gain_over_fixed_per_1000": r.rl_gain_over_fixed_per_1000,
                   "registered_rl_gain_over_fixed_per_1000_lo95": r.rl_gain_over_fixed_per_1000_lo95,
                   "registered_rl_gain_over_fixed_per_1000_hi95": r.rl_gain_over_fixed_per_1000_hi95,
                   "registered_rl_share_of_ceiling": r.rl_share_of_ceiling, "registered_ceiling_per_1000": r.known_gain_over_fixed_per_1000}
            for k, (e, lo, hi) in est.items():
                row.update({k: e[j], k + "_lo95": lo[j], k + "_hi95": hi[j]})
            rows.append(row)
            if not r.primary:
                continue
            b = sp[0, j]
            # how each class spreads its spend over seasons at this spend (the sample itself, simulator spends)
            m = sc.pooled_mixture(fixed_mf[0].mean(1), fixed_mf[1].mean(1), b)
            sev = None if m is None else (1 - m[2]) * fixed_mf[1][m[0]] + m[2] * fixed_mf[1][m[1]]
            for name, (t, jj) in (("learned", (rl_t, rl_inf)), ("fixed", cls["fixed"]), ("rule", cls["rule"])):
                m = sc.pooled_mixture(t.mean(1), jj.mean(1), b)
                if m is not None:
                    spread.append((setting, sid, r.spend_level, b, name, (1 - m[2]) * t[m[0]] + m[2] * t[m[1]], sev))
            per = sc.known_positions(kn[0], kn[1], b, kn[2])
            if per is not None:
                spread.append((setting, sid, r.spend_level, b, "scenario-known", per, sev))
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "stage2_refined_sensitivity.csv", index=False, float_format="%.5f")
    qs = []
    for setting, sid, lab, b, name, per, sev in spread:
        rho = float(pd.Series(per).rank().corr(pd.Series(sev).rank())) if sev is not None and np.ptp(per) > 0 else np.nan
        qs.append({"setting": setting, "stage1_id": sid, "spend_level": lab, "tests_per_person": b, "class": name, "mean": per.mean(),
                   **{f"p{q_}": float(np.percentile(per, q_)) for q_ in (10, 25, 50, 75, 90)}, "min": per.min(), "max": per.max(),
                   "rank_corr_with_fixed_infections": rho})
    pd.DataFrame(qs).to_csv(out_dir / "stage2_season_spend.csv", index=False, float_format="%.4f")
    pr = out[out.primary]
    print(pr[["setting", "spend_level", "tests_per_person", "registered_tests_per_person", "registered_rl_gain_over_fixed_per_1000", "rl_gain_over_fixed_per_1000",
              "rl_gain_over_fixed_per_1000_lo95", "rl_gain_over_fixed_per_1000_hi95", "registered_rl_share_of_ceiling",
              "rl_share_of_ceiling", "rl_ahead_of_rule_per_1000"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv)
