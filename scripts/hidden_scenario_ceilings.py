"""Large-population ceilings with part of the scenario hidden (single-site cadence task).

The ceilings of meanfield_bounds.py let the decision maker know the whole scenario at the
start, including the week an importation surge begins. Two checks on how much of that is
foresight no report-driven policy has, in the large-population limit, where reports reveal the
epidemic's course (src/voa/infosearch.py):
  1. surge timing hidden (import_surge). Each test scenario is re-run with its surge starting in
     each of the 11 possible weeks, equally likely. The decision maker learns that a surge has
     started only when the reports show it, two or three days later. The best contingency plan
     is one calendar until then and one calendar per surge week afterwards. It is compared with
     the scenario-known calendars on the same variants, and with one calendar per scenario that
     never reacts to the surge.
  2. learning delay (all large regimes): one calendar common to every scenario for the first
     7, 14 or 28 days, then the best calendar for each scenario (surge timing still hidden in
     the surge regime).
The surge-regime schedules and the Stage 1 tuned rule are re-run in the stochastic simulator
(16 replicates per variant). Static schedules are those of results/meanfield_bounds.json.

Usage: python scripts/hidden_scenario_ceilings.py OUT.json [workers=N] [scenarios=100]
         [regimes=import_surge,wide_transmission,base,tight_budget] [seed=20261204]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from voa import policies as P
from voa.diagnostics import evaluate_policy
from voa.infosearch import group_mean, known_task, realize, search_contingent, surge_variants
from voa.meanfield import mf_loss, simulate_mf, weekly_calendar
from voa.regimes import STAGE1_ZETA, regime_banks

# Stage 1 selected rules (scripts/cadence_regimes.py, tuned on the training banks)
RULES = {
    "base": (0.0006, 0.001, 0.002, P.EVERY5, P.EVERY5, "confirmed", "daily"),
    "wide_transmission": (0.0003, 0.002, 0.004, P.NONE, P.EVERY5, "confirmed", "daily"),
    "import_surge": (0.0022, 0.0035, 0.006, P.EVERY5, P.EVERY5, "positivity", "daily"),
    "tight_budget": (0.003, 0.006, 1.0, P.EVERY5, P.EVERY5, "positivity", "daily"),
}
DELAYS = (7, 14, 28)
R_EVAL = 16
HERE = os.path.dirname(os.path.abspath(__file__))


def parse(argv):
    out = argv[1]
    opts = {"workers": os.cpu_count() or 1, "scenarios": 100,
            "regimes": "import_surge,wide_transmission,base,tight_budget", "seed": 20261204}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in opts:
            raise SystemExit(f"unknown option {k}; known: {sorted(opts)}")
        opts[k] = type(opts[k])(v) if not isinstance(opts[k], str) else v
    return out, opts


def known(regime, n_scen, n_rows, variants, plan_w, cal_d, workers):
    """Scenario-known calendars for every row, on a process pool (results do not depend on it)."""
    chunks = np.array_split(np.arange(n_rows), max(1, min(workers * 4, n_rows)))
    tasks = [{"regime": regime, "n_scenarios": n_scen, "variants": variants, "rows": c.tolist(),
              "plan_w": plan_w.tolist(), "cal_d": cal_d.tolist()} for c in chunks if len(c)]
    T = cal_d.size
    cal, loss = np.zeros((n_rows, T), bool), np.zeros(n_rows)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as ex:
            for idx, c, l in ex.map(known_task, tasks):
                cal[idx], loss[idx] = c, l
    else:
        for t in tasks:
            idx, c, l = known_task(t)
            cal[idx], loss[idx] = c, l
    return cal, loss


def ci_by_group(x, group, rng, B=4000):
    """Mean of x (rows, ...) and a 95% bootstrap interval over groups (base scenarios)."""
    g = group_mean(np.asarray(x).reshape(len(group), -1).mean(axis=1), group)
    bs = g[rng.integers(0, len(g), (B, len(g)))].mean(axis=1)
    return {"mean": float(g.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


def delays(sc, zeta, group, starts, cal_d, parent, leaf, levels):
    """Loss after a learning delay of each length: one common calendar before it."""
    out = {}
    for d0 in DELAYS:
        _, _, _, l = search_contingent(sc, zeta, group, starts, cal_d, parent, leaf, d0=d0, levels=levels)
        out[d0] = float(l.mean())
    return out


def surge_regime(o, static, t0):
    regime = "import_surge"
    zeta = STAGE1_ZETA[regime]
    _, base, pop = regime_banks(regime, surges=False)
    base = base.take(np.arange(o["scenarios"]))
    rows, group, starts = surge_variants(base)
    S, R, T = base.shape[0], rows.shape[0], rows.shape[1]
    plan_w = np.array(static["static_weekly_plan"])
    cal_d = np.zeros(T, bool)
    cal_d[static["static_calendar_days"]] = True
    cal_w = weekly_calendar(plan_w, rows.operating)
    l_sw = mf_loss(simulate_mf(rows, np.tile(cal_w, (R, 1))), zeta)
    l_sc = mf_loss(simulate_mf(rows, np.tile(cal_d, (R, 1))), zeta)
    k_cal, l_known = known(regime, S, R, True, plan_w, cal_d, o["workers"])
    print(f"{regime}: scenario-known calendars for {R} variants [{time.time() - t0:.0f}s]", flush=True)
    never, zT, zR = np.full(R, -1), np.zeros(T, bool), np.zeros((R, T), bool)
    # one calendar per scenario that never reacts to the surge (two starts, best per scenario)
    flats = [search_contingent(rows, zeta, group, never, zT, np.tile(s, (S, 1)), zR, levels=("parent",))
             for s in (cal_d, cal_w)]
    pick = np.argmin(np.stack([group_mean(f[3], group) for f in flats]), axis=0)
    flat = np.stack([flats[pick[g]][1][g] for g in range(S)])
    l_flat = np.concatenate([flats[pick[g]][3][group == g] for g in range(S)])
    # contingency plans (three starts, best per scenario)
    runs = [search_contingent(rows, zeta, group, starts, zT, par0, leaf0, levels=("parent", "leaf"))
            for par0, leaf0 in ((flat, flat[group]), (flat, k_cal), (np.tile(cal_d, (S, 1)), k_cal))]
    pick = np.argmin(np.stack([group_mean(r[3], group) for r in runs]), axis=0)
    parent = np.stack([runs[pick[g]][1][g] for g in range(S)])
    leaf = np.concatenate([runs[pick[g]][2][group == g] for g in range(S)])
    cal_h, reveal = realize(zT, parent, leaf, group, starts)
    l_h = mf_loss(simulate_mf(rows, cal_h), zeta)
    print(f"{regime}: no-reaction and contingency searches [{time.time() - t0:.0f}s]", flush=True)
    beaten = l_h < l_known - 1e-12
    l_kb = np.minimum(l_known, l_h)          # the contingency plan's calendar is also a scenario-known candidate
    rng = np.random.default_rng([o["seed"], 1])
    res = {"population": pop, "n_scenarios": S, "n_variants": R, "surge_weeks": sorted(set((starts // 7).tolist())),
           "mf": {"static_weekly": float(l_sw.mean()), "static_calendar": float(l_sc.mean()),
                  "no_reaction": float(l_flat.mean()), "contingency": float(l_h.mean()),
                  "scenario_known": float(l_kb.mean())},
           "foresight_gap_mf": ci_by_group(l_h - l_kb, group, rng),
           "search": {"variants_where_contingency_beat_known_search": int(beaten.sum()),
                      "max_improvement": float(np.max(np.maximum(l_known - l_h, 0))),
                      "reveal_two_days_after_start": float(np.mean(reveal == starts + 2)),
                      "screens": {"contingency": float(cal_h.sum(1).mean()), "no_reaction": float(flat.sum(1).mean()),
                                  "scenario_known": float(k_cal.sum(1).mean())}}}
    m = res["mf"]
    res["ceilings_mf"] = {"scenario_known": m["static_calendar"] - m["scenario_known"],
                          "surge_timing_hidden": m["static_calendar"] - m["contingency"],
                          "no_reaction": m["static_calendar"] - m["no_reaction"]}
    # stochastic re-runs at the regime's population size
    rep = lambda a: np.repeat(a, R_EVAL, axis=0)  # noqa: E731
    pols = {"static_weekly": P.weekly_plan(plan_w), "static_calendar": P.ScreeningDays(cal_d),
            "rule": P.ThresholdCadence(*RULES[regime][:5], signal=RULES[regime][5], review=RULES[regime][6]),
            "no_reaction": P.ScreeningDays(rep(flat[group])), "contingency": P.ScreeningDays(rep(cal_h)),
            "scenario_known": P.ScreeningDays(rep(k_cal))}
    L = {}
    for k, (name, pol) in enumerate(pols.items()):
        L[name], _ = evaluate_policy(rows, pol, R_EVAL, np.random.default_rng([o["seed"], 10 + k]), zeta)
    res["stochastic"] = {name: {"mean": float(L[name].mean()),
                                "vs_static_weekly": ci_by_group(L[name] - L["static_weekly"], group, rng)}
                         for name in pols}
    res["stochastic"]["contingency_minus_scenario_known"] = ci_by_group(L["contingency"] - L["scenario_known"], group, rng)
    st = {k: v["mean"] for k, v in res["stochastic"].items() if k != "contingency_minus_scenario_known"}
    gain = st["static_calendar"] - st["rule"]
    res["rule_share"] = {"of_scenario_known_ceiling": gain / (st["static_calendar"] - st["scenario_known"]),
                         "of_surge_timing_hidden_ceiling": gain / (st["static_calendar"] - st["contingency"])}
    d = delays(rows, zeta, group, starts, cal_d, parent, leaf, ("root", "parent", "leaf"))
    res["learning_delay_mf"] = {str(k): {"loss": v, "share_of_scenario_known_ceiling":
                                         (m["static_calendar"] - v) / res["ceilings_mf"]["scenario_known"]}
                                for k, v in d.items()}
    print(f"{regime}: stochastic re-runs and learning delays [{time.time() - t0:.0f}s]", flush=True)
    return res


def plain_regime(regime, o, static, t0):
    zeta = STAGE1_ZETA[regime]
    _, test, pop = regime_banks(regime)
    test = test.take(np.arange(o["scenarios"]))
    S, T = test.shape[0], test.shape[1]
    plan_w = np.array(static["static_weekly_plan"])
    cal_d = np.zeros(T, bool)
    cal_d[static["static_calendar_days"]] = True
    k_cal, l_known = known(regime, S, S, False, plan_w, cal_d, o["workers"])
    l_sc = mf_loss(simulate_mf(test, np.tile(cal_d, (S, 1))), zeta)
    ceiling = float(l_sc.mean() - l_known.mean())
    d = delays(test, zeta, np.arange(S), np.full(S, -1), cal_d, k_cal, np.zeros((S, T), bool), ("root", "parent"))
    print(f"{regime}: scenario-known calendars and learning delays [{time.time() - t0:.0f}s]", flush=True)
    return {"population": pop, "n_scenarios": S,
            "mf": {"static_calendar": float(l_sc.mean()), "scenario_known": float(l_known.mean())},
            "ceiling_mf": ceiling,
            "learning_delay_mf": {str(k): {"loss": v, "share_of_scenario_known_ceiling": (float(l_sc.mean()) - v) / ceiling}
                                  for k, v in d.items()}}


def main():
    out, o = parse(sys.argv)
    t0 = time.time()
    statics = json.load(open(os.path.join(HERE, "..", "results", "meanfield_bounds.json")))
    res = {"options": o, "numpy": np.__version__}
    for regime in [r for r in o["regimes"].split(",") if r]:
        if regime == "import_surge":
            res[regime] = surge_regime(o, statics[regime], t0)
        else:
            res[regime] = plain_regime(regime, o, statics[regime], t0)
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)
    res["seconds"] = time.time() - t0
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("options",)}, indent=1)[:4000])


if __name__ == "__main__":
    main()
