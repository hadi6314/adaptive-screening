"""Large-population ceiling on the value of adaptivity (single-site cadence task).

For each regime, with the Stage 1 banks and normalizers:
  1. check the mean-field (MF) model against stochastic means for fixed cadences;
  2. fit static schedules on the training bank under MF, in two classes:
       weekly plan  one cadence per week (0, 5, 3, 1), as in Stage 1;
       calendar     any set of operating days with a full-roster screen, the class that
                    contains every schedule an adaptive cadence rule can produce;
  3. find the best schedule for each test scenario under MF (the scenario known in advance),
     in both classes;
  4. evaluate every schedule in the stochastic simulator on the test bank, with fresh
     replicates, paired with the static weekly plan.

Why this is a ceiling. Knowing the scenario at the start is more information than any
report-driven policy has. With the scenario known and a large population, the epidemic is
nearly deterministic, so the best policy is a fixed schedule for that scenario. The MF loss of
the per-scenario optimum is therefore the large-population limit of a lower bound on the loss
of any adaptive policy in the same class. "Static minus scenario-known" bounds the value of
adaptivity there. The stochastic evaluation checks that the gain is attainable at this
population size. The searches are local; a random-restart check reports how often they stop
short.

Usage: python scripts/meanfield_bounds.py OUT.json [regime ...]
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from voa import policies as P
from voa.diagnostics import evaluate_policy, paired_diff, scalar_loss, summarize
from voa.fastsim import simulate
from voa.meanfield import mf_loss, simulate_mf, weekly_calendar
from voa.mfsearch import best_calendar, best_weekly, random_restart_gap
from voa.regimes import REGIMES, STAGE1_ZETA, regime_banks

OUT = sys.argv[1]
WANT = sys.argv[2:] or [r for r, spec in REGIMES.items() if spec["large"]]
R_EVAL = 16


def stochastic(test, policy, rng, zeta):
    loss, out = evaluate_policy(test, policy, R_EVAL, rng, zeta)
    return loss, {**summarize(loss), "infections": float(out.infections.mean()),
                  "uipd": float(out.uipd.mean()), "screens": float(out.screens.mean())}


def run_regime(regime, rng):
    t0 = time.time()
    train, test, pop = regime_banks(regime)
    zeta = STAGE1_ZETA[regime]
    S, T, _ = test.shape
    op = test.operating
    res = {"regime": regime, "population": pop, "zeta": zeta, "r_eval": R_EVAL}

    # 1. MF against stochastic means, fixed cadences
    res["mf_check"] = {}
    for name, k in (("every5", 5), ("every3", 3), ("daily", 1)):
        plan = np.full(16, k)
        lm = mf_loss(simulate_mf(test, weekly_calendar(np.tile(plan, (S, 1)), op)), zeta)
        out = simulate(test.replicate(R_EVAL), P.weekly_plan(plan), rng)
        ls = scalar_loss(out, zeta).reshape(S, R_EVAL)
        res["mf_check"][name] = {
            "mf_mean": float(lm.mean()), "stochastic_mean": float(ls.mean()),
            "mean_abs_scenario_diff": float(np.abs(lm - ls.mean(1)).mean()),
            "mean_scenario_mc_se": float((ls.std(1, ddof=1) / np.sqrt(R_EVAL)).mean())}

    # 2. static schedules fitted on the training bank
    plan_w, _ = best_weekly(train, zeta, per_scenario=False)
    plan_w = plan_w[0]
    starts = [weekly_calendar(plan_w, op), weekly_calendar(np.full(16, 3), op)]
    cal_d, _ = best_calendar(train, zeta, per_scenario=False, starts=starts)
    cal_d = cal_d[0]

    # 3. schedules for each test scenario known in advance
    known_w, lw = best_weekly(test, zeta, per_scenario=True, extra_starts=[plan_w])
    known_d, ld = best_calendar(test, zeta, per_scenario=True, starts=[weekly_calendar(known_w, op), cal_d])

    mf = {
        "static_weekly": float(mf_loss(simulate_mf(test, weekly_calendar(np.tile(plan_w, (S, 1)), op)), zeta).mean()),
        "static_calendar": float(mf_loss(simulate_mf(test, np.tile(cal_d, (S, 1))), zeta).mean()),
        "known_weekly": float(lw.mean()),
        "known_calendar": float(ld.mean()),
    }
    mf["ceiling_weekly"] = mf["static_weekly"] - mf["known_weekly"]
    mf["ceiling_calendar"] = mf["static_calendar"] - mf["known_calendar"]
    mf["calendar_vs_weekly_static"] = mf["static_weekly"] - mf["static_calendar"]
    res["mf"] = mf
    res["static_weekly_plan"] = plan_w.tolist()
    res["static_calendar_days"] = np.flatnonzero(cal_d).tolist()
    res["known_weekly_distinct_plans"] = int(len({tuple(p) for p in known_w}))
    res["known_calendar_screening_days"] = {"mean": float(known_d.sum(1).mean()), "min": int(known_d.sum(1).min()),
                                            "max": int(known_d.sum(1).max())}

    # 4. stochastic evaluation, paired with the static weekly plan
    rep = lambda a: np.repeat(a, R_EVAL, axis=0)  # noqa: E731  per-scenario schedules
    L, res["stochastic"] = {}, {}
    for name, pol in (("static_weekly", P.weekly_plan(plan_w)), ("static_calendar", P.ScreeningDays(cal_d)),
                      ("known_weekly", P.weekly_plan(rep(known_w))), ("known_calendar", P.ScreeningDays(rep(known_d)))):
        L[name], res["stochastic"][name] = stochastic(test, pol, rng, zeta)
    res["contrasts_vs_static_weekly"] = {k: paired_diff(L[k], L["static_weekly"]) for k in L if k != "static_weekly"}

    # search check: random restarts for 20 scenarios
    res["search_check"] = random_restart_gap(test.take(np.arange(20)), zeta, lw[:20], 5, rng)
    res["seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    rng = np.random.default_rng(20261206)
    results = {}
    for regime in WANT:
        results[regime] = r = run_regime(regime, rng)
        m, c = r["mf"], r["contrasts_vs_static_weekly"]
        print(f"{regime}: MF static weekly {m['static_weekly']:.4f} calendar {m['static_calendar']:.4f} | "
              f"known weekly {m['known_weekly']:.4f} calendar {m['known_calendar']:.4f} | "
              f"ceiling weekly {m['ceiling_weekly']:.4f} calendar {m['ceiling_calendar']:.4f} | "
              f"stochastic vs static weekly: static calendar {c['static_calendar']['diff']:+.4f}, "
              f"known weekly {c['known_weekly']['diff']:+.4f}, known calendar {c['known_calendar']['diff']:+.4f} "
              f"({r['seconds']:.0f}s)", flush=True)
        with open(OUT, "w") as fh:
            json.dump(results, fh, indent=1)
