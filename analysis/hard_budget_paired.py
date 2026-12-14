"""Paired contrasts of the hard-budget and pooled county ceilings on Part 4's fresh scenarios, and the pooled ceiling
with the scenario-known class mixing scenario by scenario (Table 10; fourth pre-submission review, 13 December 2026).
Exploratory: added after the fourth review, not pre-registered.

Both ceilings are scored on the same 100 fresh scenarios of Part 4 and resampled with the same 2,000 draws: Part 4's
comparisons draw each resample as rng.integers(0, S, S) from a generator seeded with Part 4's seed (BOOT4_SEED),
compare_frozen all of them before reading any spend and compare_hard one per resample, so draw r is the same resample
on both sides. This script reads both ceilings draw by draw and gives the hard minus the pooled ceiling and their ratio,
with 95% percentile intervals (pointwise, conditional on the fitted policies). It first checks that it reproduces both
published ceilings and their intervals.

- The pooled ceiling of Table 10 (hard_budget_common.py) is Part 4a's frozen reading: each class mixes two prices with
  the same weights in every scenario, fixed on Stage 1's test bank, and its fresh infections are moved to the target
  along that bank's segment (voa.rl.frozen, the frontier read with the budget as an upper limit).
- The hard-budget ceiling (part4_hard_budget.csv) is the difference of the two classes' simulated means, each class
  playing one policy within the kit stock in every season.
- At the full budget the hard stock is the bank's own kit stock (voa.part4.budget returns None), which every season
  of the pooled runs already obeyed, so the exact ceilings are equal and the contrast checks the estimators only.

Sensitivity to the oracle's mixing. Section 6.2 lets the scenario-known class mix its prices scenario by scenario under
one mean budget; Table 10's pooled reading mixes in common. Over the same candidate prices (the registered grid), both
classes are refitted on the fresh scenarios' mean-field scores: the fixed class and a common lottery of the
scenario-known class read on the hull of their mean points at the target, and a scenario lottery of the scenario-known
class, the fractional knapsack over every scenario's hull edges until the mean spend reaches the target. Each is then
scored on the archived simulator outcomes of the same scenarios, without any adjustment, and resampled with the same
draws, weights held fixed. The simulator outcomes choose no weight.

Writes source_data/part4/hard_budget_paired.csv.

Usage:
    PYTHONPATH=src python -P analysis/hard_budget_paired.py classes=CAPCLS.json hard=HARDCLS.json \
        allocation_map=AM1.json,AM2.json
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

from voa import regimemap as rm  # noqa: E402

rm.FRONTIER = "budget"

from fresh_compare import REG_ALLOC, _at, load, pooled, sim, stack  # noqa: E402
from voa.part4 import BOOT4_SEED  # noqa: E402
from voa.rl.frozen import mixture, play, read  # noqa: E402
from voa.rl.settings import ALLOC  # noqa: E402

N_BOOT = 2000


def draws(S: int, n: int = N_BOOT, seed: int = BOOT4_SEED) -> list:
    """Part 4's resamples of S scenarios, in the order both of its readers draw them."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, S, S) for _ in range(n)]


def interval(x) -> tuple:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return tuple(float(v) for v in np.quantile(x, [0.025, 0.975]))


def scenario_mixture(inf, tests, b: float):
    """Weights (S, P) of a class that mixes its P policies scenario by scenario, minimizing the mean of ``inf`` (P, S)
    at a mean of ``tests`` (P, S) of at most b: every scenario starts at its least spend on the frontier of Equation (2)
    (its lower hull up to its fewest infections), and the hull edges of all scenarios are taken in decreasing order of
    infections averted per test until the mean spend reaches b, the last one in part. None if even the least spends
    exceed b."""
    inf, tests = np.asarray(inf, float), np.asarray(tests, float)
    P, S = inf.shape
    W = np.zeros((S, P))
    need = float(b) * S
    edges = []
    for s in range(S):
        h = rm.budget_hull(tests[:, s], inf[:, s])
        W[s, h[0]] = 1.0
        need -= tests[h[0], s]
        for a, c in zip(h[:-1], h[1:]):
            edges.append(((inf[a, s] - inf[c, s]) / (tests[c, s] - tests[a, s]), s, a, c, tests[c, s] - tests[a, s]))
    if need < -1e-12 * S:
        return None
    for _, s, a, c, dt in sorted(edges, key=lambda e: -e[0]):
        if need <= 0:
            break
        f = min(1.0, need / dt)
        W[s, a] -= f
        W[s, c] += f
        need -= f * dt
    return W


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    c4run = load(opts["classes"], "no")
    hard_run = load(opts["hard"], "no")
    if c4run["options"]["part"] != "capacity" or hard_run["options"]["part"] != "hard_budget":
        raise SystemExit("classes= must be Part 4a's classes run, hard= Part 4b's")
    maps = [load(p, "no") for p in opts["allocation_map"].split(",")]
    published = pd.read_csv(HERE.parent / "source_data" / "part4" / "hard_budget_common.csv")
    hard_pub = pd.read_csv(HERE.parent / "source_data" / "part4" / "part4_hard_budget.csv")
    hard_pub = hard_pub[hard_pub["variant"] == "validation-selected"]
    out = []
    for setting, sid in ALLOC.items():
        rows = pooled(maps, "setting", sid)
        prices = [float(r["price"]) for r in rows]
        c4 = {round(float(r["price"]), 12): r for r in c4run["results"] if r["setting"] == setting}
        reg = _at(prices, REG_ALLOC)
        fit = {c: stack([sim(rows[i]["classes"][c]) for i in reg]) for c in ("fixed", "known")}
        score = {c: stack([sim(c4[round(prices[i], 12)]["classes"][c]) for i in reg]) for c in ("fixed", "known")}
        mf = {c: (np.array([c4[round(prices[i], 12)]["classes"][c]["mf_inf"] for i in reg], float),
                  np.array([c4[round(prices[i], 12)]["classes"][c]["mf_tests"] for i in reg], float))
              for c in ("fixed", "known")}
        S = score["fixed"][0].shape[1]
        ix_all = draws(S)
        for h in sorted((r for r in hard_run["results"] if r["setting"] == setting),
                        key=lambda r: float(r["budget_tests_per_person"])):
            b = float(h["budget_tests_per_person"])
            level = "full budget" if str(h["level"]) == "full" else f"{int(round(100 * float(h['level'])))}% of capacity"
            # the pooled ceiling as Table 10 reads it, draw by draw
            mix = {c: mixture(*fit[c], b) for c in fit}
            est = {c: read(mix[c], *score[c])[0] for c in fit}
            pooled_est = 1000 * (est["fixed"] - est["known"])
            pooled_r = np.array([1000 * (read(mix["fixed"], *score["fixed"], ix)[0]
                                         - read(mix["known"], *score["known"], ix)[0]) for ix in ix_all])
            # the hard-budget ceiling, draw by draw
            hf, hk = (np.asarray(h["classes"][c]["sim_inf"], float) for c in ("fixed", "known"))
            hard_est = 1000 * (hf.mean() - hk.mean())
            hard_r = np.array([1000 * (hf[ix].mean() - hk[ix].mean()) for ix in ix_all])
            # reproduce what was published
            pub = published[(published["setting"] == setting) & np.isclose(published["tests_per_person"], b)]
            hp = hard_pub[(hard_pub["setting"] == setting) & np.isclose(hard_pub["budget_tests_per_person"], b)]
            if len(pub) != 1 or len(hp) != 1:
                raise SystemExit(f"{setting} {b}: no published row to check against")
            pub, hp = pub.iloc[0], hp.iloc[0]
            for a, want in ((pooled_est, pub["pooled_ceiling_per_1000"]),
                            (interval(pooled_r)[0], pub["pooled_ceiling_per_1000_lo95"]),
                            (interval(pooled_r)[1], pub["pooled_ceiling_per_1000_hi95"]),
                            (hard_est, hp["known_gain_over_fixed_per_1000"]),
                            (interval(hard_r)[0], hp["known_gain_over_fixed_per_1000_lo95"]),
                            (interval(hard_r)[1], hp["known_gain_over_fixed_per_1000_hi95"])):
                if not np.isclose(a, want, rtol=1e-5, atol=1e-6):
                    raise SystemExit(f"{setting} {b}: {a} does not reproduce the published {want}")
            # the oracle's mixing: both classes refitted on the fresh scenarios' mean-field scores
            mf_fixed, mf_common = mixture(*mf["fixed"], b), mixture(*mf["known"], b)
            fx_i, fx_t = play(mf_fixed, *score["fixed"])
            kc_i, kc_t = play(mf_common, *score["known"])
            W = scenario_mixture(*mf["known"], b)
            ks_i = (W * score["known"][0].T).sum(axis=1)
            ks_t = (W * score["known"][1].T).sum(axis=1)
            common_est, scen_est = 1000 * (fx_i.mean() - kc_i.mean()), 1000 * (fx_i.mean() - ks_i.mean())
            scen_r = np.array([1000 * (fx_i[ix].mean() - ks_i[ix].mean()) for ix in ix_all])
            common_r = np.array([1000 * (fx_i[ix].mean() - kc_i[ix].mean()) for ix in ix_all])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_r, ratio_s_r = hard_r / pooled_r, hard_r / scen_r
            out.append({
                "setting": setting, "stage1_id": sid, "budget_level": level, "tests_per_person": b,
                "same_constraint": level == "full budget",
                "pooled_ceiling_per_1000": pooled_est,
                "pooled_ceiling_per_1000_lo95": interval(pooled_r)[0], "pooled_ceiling_per_1000_hi95": interval(pooled_r)[1],
                "hard_ceiling_per_1000": hard_est,
                "hard_ceiling_per_1000_lo95": interval(hard_r)[0], "hard_ceiling_per_1000_hi95": interval(hard_r)[1],
                "hard_minus_pooled_per_1000": hard_est - pooled_est,
                "hard_minus_pooled_per_1000_lo95": interval(hard_r - pooled_r)[0],
                "hard_minus_pooled_per_1000_hi95": interval(hard_r - pooled_r)[1],
                "hard_over_pooled": hard_est / pooled_est,
                "hard_over_pooled_lo95": interval(ratio_r)[0], "hard_over_pooled_hi95": interval(ratio_r)[1],
                "common_lottery_ceiling_per_1000": common_est,
                "common_lottery_ceiling_per_1000_lo95": interval(common_r)[0],
                "common_lottery_ceiling_per_1000_hi95": interval(common_r)[1],
                "scenario_lottery_ceiling_per_1000": scen_est,
                "scenario_lottery_ceiling_per_1000_lo95": interval(scen_r)[0],
                "scenario_lottery_ceiling_per_1000_hi95": interval(scen_r)[1],
                "hard_over_scenario_lottery": hard_est / scen_est,
                "hard_over_scenario_lottery_lo95": interval(ratio_s_r)[0],
                "hard_over_scenario_lottery_hi95": interval(ratio_s_r)[1],
                "fixed_refit_tests_per_person": float(fx_t.mean()),
                "known_common_lottery_tests_per_person": float(kc_t.mean()),
                "known_scenario_lottery_tests_per_person": float(ks_t.mean()),
                "known_scenario_lottery_mf_tests_per_person": float((W * mf["known"][1].T).sum(axis=1).mean()),
                "known_scenario_lottery_scenarios_mixing": int(np.sum((W > 1e-12).sum(axis=1) > 1)),
                "fixed_refit_mix": f"{mf_fixed.k1},{mf_fixed.k2},{mf_fixed.phi:.6g}",
                "known_common_lottery_mix": f"{mf_common.k1},{mf_common.k2},{mf_common.phi:.6g}",
            })
            print(f"{setting:17s} {level:16s} pooled {pooled_est:7.2f} hard {hard_est:7.2f} "
                  f"diff {hard_est - pooled_est:7.2f} [{interval(hard_r - pooled_r)[0]:.2f}, "
                  f"{interval(hard_r - pooled_r)[1]:.2f}] ratio {hard_est / pooled_est:.3f} "
                  f"[{interval(ratio_r)[0]:.3f}, {interval(ratio_r)[1]:.3f}] | common {common_est:7.2f} "
                  f"scenario {scen_est:7.2f} hard/scen {hard_est / scen_est:.3f}")
    path = HERE.parent / "source_data" / "part4" / "hard_budget_paired.csv"
    pd.DataFrame(out).to_csv(path, index=False, float_format="%.7g")
    print(f"{len(out)} rows -> {path}")


if __name__ == "__main__":
    main(sys.argv)
