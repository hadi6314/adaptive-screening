"""Stage 1 regime comparison for the single-site cadence task.

For each regime: fresh training (200) and test (100) scenario banks; loss
normalizers from the every-fifth-operating-day reference on the training bank
(as in the registered study); then
  V_static : best common weekly plan (coordinate descent on training scenarios)
  V_rule   : best tuned adaptive threshold rule (4 families, training only)
  V_scen   : scenario-clairvoyant weekly plans (selection replicates disjoint
             from scoring replicates); reported for large populations only
All values are mean balanced loss on the test bank with fresh replicates.

Usage: python scripts/cadence_regimes.py OUT.json [regime ...]
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np

from voa import policies as P
from voa.diagnostics import (
    block_plans,
    evaluate_plans,
    evaluate_policy,
    optimize_plans,
    paired_diff,
    summarize,
)
from voa.regimes import REGIMES, regime_banks

OUT = sys.argv[1]
WANT = sys.argv[2:]


def threshold_grid():
    out = []
    pos = dict(t1=[0.0022, 0.0026, 0.003, 0.0035], t2=[0.003, 0.0035, 0.004, 0.005, 0.006],
               t3=[0.006, 0.008, 0.01, 0.015, 1.0])
    conf = dict(t1=[0.0001, 0.0003, 0.0006, 0.001], t2=[0.0003, 0.0006, 0.001, 0.002, 0.004],
                t3=[0.001, 0.002, 0.004, 0.008, 1.0])
    for signal, g in (("positivity", pos), ("confirmed", conf)):
        for review in ("weekly", "daily"):
            for t1, t2, t3 in itertools.product(g["t1"], g["t2"], g["t3"]):
                if not (t1 < t2 < t3):
                    continue
                for floor, start in itertools.product([P.NONE, P.EVERY5], [P.EVERY3, P.EVERY5]):
                    out.append((t1, t2, t3, floor, start, signal, review))
    return out


def run_regime(regime, rng):
    t0 = time.time()
    spec = REGIMES[regime]
    train, test, pop = regime_banks(regime)
    S = test.shape[0]
    r_fit = 4 if spec["large"] else 32
    r_eval = 16 if spec["large"] else 128
    # normalizers from the every-fifth reference on training scenarios
    _, ref_out = evaluate_policy(train, P.fixed(P.EVERY5), 8, rng, (1.0, 1.0, 1.0))
    zeta = tuple(float(v) for v in ref_out.objective().mean(axis=0))
    zeta = tuple(max(v, 1e-9) for v in zeta)
    res = {"regime": regime, "population": pop, "zeta": zeta, "r_fit": r_fit, "r_eval": r_eval}
    L = {}

    def score(name, pol):
        L[name], out = evaluate_policy(test, pol, r_eval, rng, zeta)
        res.setdefault("policies", {})[name] = {
            **summarize(L[name]), "infections": float(out.infections.mean()),
            "uipd": float(out.uipd.mean()), "screens_per_person": float(out.screens.mean() / pop)}

    for name, pol in {"never_screen": P.NeverScreen(), "fixed_every5": P.fixed(P.EVERY5),
                      "fixed_every3": P.fixed(P.EVERY3), "fixed_daily": P.fixed(P.DAILY)}.items():
        score(name, pol)
    # best static weekly plan
    blocks = block_plans(4)
    reps_b = 2 if spec["large"] else 8
    rows = np.repeat(blocks, train.shape[0] * reps_b, axis=0)
    big = train.take(np.tile(np.repeat(np.arange(train.shape[0]), reps_b), len(blocks)))
    lb, _ = evaluate_plans(big, rows, rng, zeta)
    best_block = blocks[int(np.argmin(lb.reshape(len(blocks), -1).mean(axis=1)))]
    plan, hist = optimize_plans(train, reps=r_fit, rng=rng, zeta=zeta, per_scenario=False,
                                init_plan=best_block, sweeps=4)
    plan = plan[0]
    res["static_plan"] = plan.tolist()
    score("best_static_plan", P.CalendarCadence(np.repeat(plan, 7)[:112]))
    # tuned adaptive threshold rules (each family), training only
    grid = threshold_grid()
    fam_best = {}
    for fam in itertools.product(("positivity", "confirmed"), ("weekly", "daily")):
        cands = [g for g in grid if (g[5], g[6]) == fam]
        sc = [evaluate_policy(train, P.ThresholdCadence(*g[:5], signal=g[5], review=g[6]),
                              2 if spec["large"] else 8, rng, zeta)[0].mean() for g in cands]
        top = [cands[i] for i in np.argsort(sc)[:8]]
        re = [evaluate_policy(train, P.ThresholdCadence(*g[:5], signal=g[5], review=g[6]),
                              8 if spec["large"] else 32, rng, zeta)[0].mean() for g in top]
        fam_best[fam] = (top[int(np.argmin(re))], float(min(re)))
    best_fam = min(fam_best, key=lambda f: fam_best[f][1])
    for fam, (g, _) in fam_best.items():
        score(f"threshold_{fam[0]}_{fam[1]}", P.ThresholdCadence(*g[:5], signal=g[5], review=g[6]))
    res["threshold_params"] = {f"{f[0]}_{f[1]}": list(map(lambda x: x if isinstance(x, str) else float(x), g))
                               for f, (g, _) in fam_best.items()}
    res["best_rule_family_on_training"] = f"{best_fam[0]}_{best_fam[1]}"
    rule_name = f"threshold_{best_fam[0]}_{best_fam[1]}"
    # scenario-clairvoyant plans (large populations only)
    if spec["large"]:
        plans_s, hist_s = optimize_plans(test, reps=8, rng=rng, zeta=zeta, per_scenario=True,
                                         init_plan=plan, sweeps=4)
        lsc, out = evaluate_plans(test.replicate(r_eval), np.repeat(plans_s, r_eval, axis=0), rng, zeta)
        L["scenario_clairvoyant"] = lsc.reshape(S, r_eval)
        res["policies"]["scenario_clairvoyant"] = {**summarize(L["scenario_clairvoyant"]),
                                                   "infections": float(out.infections.mean()),
                                                   "uipd": float(out.uipd.mean()),
                                                   "screens_per_person": float(out.screens.mean() / pop)}
    res["contrasts_vs_best_static_plan"] = {k: paired_diff(L[k], L["best_static_plan"]) for k in L if k != "best_static_plan"}
    res["selected_rule"] = rule_name
    res["seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    results = {}
    rng = np.random.default_rng(20261204)
    for regime in (WANT or list(REGIMES)):
        results[regime] = run_regime(regime, rng)
        r = results[regime]
        c = r["contrasts_vs_best_static_plan"]
        print(f"{regime}: static {r['policies']['best_static_plan']['mean']:.4f}  rule[{r['selected_rule']}] "
              f"{c[r['selected_rule']]['diff']:+.4f} {c[r['selected_rule']]['ci95']}"
              + (f"  clairvoyant {c['scenario_clairvoyant']['diff']:+.4f} {c['scenario_clairvoyant']['ci95']}" if 'scenario_clairvoyant' in c else "")
              + f"  ({r['seconds']:.0f}s)", flush=True)
        with open(OUT, "w") as fh:
            json.dump(results, fh, indent=1)
