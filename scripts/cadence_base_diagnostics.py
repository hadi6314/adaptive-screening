"""Stage 1 diagnostics for the single-site cadence task under the registered design.

Writes JSON with: benchmark policies, best common weekly plan (V_static),
scenario-clairvoyant weekly plans (V_scen, cross-fitted), intensity-only
clairvoyance (constant cadence chosen per scenario), and tuned threshold rules.
All final numbers are on the registered 100-scenario test bank with fresh replicates.

Usage: python scripts/cadence_base_diagnostics.py OUT.json
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np

from voa import policies as P
from voa.diagnostics import (
    N_WEEKS,
    block_plans,
    evaluate_plans,
    evaluate_policy,
    optimize_plans,
    paired_diff,
    summarize,
)
from voa.scen import fresh_bank, registered_bank, registered_design, registered_normalizers

ZETA = registered_normalizers("cadence")
OUT = sys.argv[1] if len(sys.argv) > 1 else "cadence_base.json"
R_EVAL = 16
t_start = time.time()
rng = np.random.default_rng(20261203)

test = registered_bank("cadence", "test")
design = registered_design("cadence")
train = fresh_bank(design, n_cases=200, master_seed=7_2026_1203, split="training")
S_test = test.shape[0]
res = {"zeta": ZETA, "weights": [0.4, 0.3, 0.3], "n_test_scenarios": S_test, "r_eval": R_EVAL}

# ---- 1. benchmark policies on the test bank
bench = {
    "never_screen": P.NeverScreen(),
    "fixed_every5": P.fixed(P.EVERY5),
    "fixed_every3": P.fixed(P.EVERY3),
    "fixed_daily": P.fixed(P.DAILY),
    "two_phase_3to5_day28": P.two_phase(P.EVERY3, P.EVERY5, 28),
    "legacy_reactive_best": P.ReactiveCadence(P.EVERY5, P.DAILY, 0.005, 0.001, 5),
}
L = {}
for name, pol in bench.items():
    L[name], out = evaluate_policy(test, pol, R_EVAL, rng, ZETA)
    res.setdefault("benchmarks", {})[name] = {
        **summarize(L[name]),
        "infections": float(out.infections.mean()),
        "uipd": float(out.uipd.mean()),
        "screens": float(out.screens.mean()),
    }
print("benchmarks done", round(time.time() - t_start, 1), "s", flush=True)

# ---- 2. best common weekly plan (open loop) fitted on the training bank
blocks = block_plans(4)
n_b = len(blocks)
reps_b = 2
rows = np.repeat(blocks, train.shape[0] * reps_b, axis=0)
big = train.take(np.tile(np.repeat(np.arange(train.shape[0]), reps_b), n_b))
loss_b, _ = evaluate_plans(big, rows, rng, ZETA)
loss_b = loss_b.reshape(n_b, -1).mean(axis=1)
best_block = blocks[int(np.argmin(loss_b))]
plan_static, hist = optimize_plans(train, reps=4, rng=rng, zeta=ZETA, per_scenario=False,
                                   init_plan=best_block, sweeps=4)
plan_static = plan_static[0]
res["static_plan"] = {"best_block_plan": best_block.tolist(), "plan": plan_static.tolist(),
                      "sweep_changes": hist}
L["static_plan"], out = evaluate_plans(test.replicate(R_EVAL), np.tile(plan_static, (S_test * R_EVAL, 1)), rng, ZETA)
L["static_plan"] = L["static_plan"].reshape(S_test, R_EVAL)
res["benchmarks"]["best_static_weekly_plan"] = {**summarize(L["static_plan"]),
                                                "infections": float(out.infections.mean()),
                                                "uipd": float(out.uipd.mean()),
                                                "screens": float(out.screens.mean())}
print("static plan", plan_static.tolist(), res["benchmarks"]["best_static_weekly_plan"]["mean"],
      round(time.time() - t_start, 1), "s", flush=True)

# ---- 3. scenario-clairvoyant plans (fit on replicate set A, score on fresh replicates)
plans_scen, hist = optimize_plans(test, reps=8, rng=rng, zeta=ZETA, per_scenario=True,
                                  init_plan=plan_static, sweeps=4)
rows = np.repeat(plans_scen, R_EVAL, axis=0)
l_scen, out = evaluate_plans(test.replicate(R_EVAL), rows, rng, ZETA)
L["scen_clairvoyant"] = l_scen.reshape(S_test, R_EVAL)
res["scenario_clairvoyant"] = {**summarize(L["scen_clairvoyant"]), "sweep_changes": hist,
                               "infections": float(out.infections.mean()),
                               "uipd": float(out.uipd.mean()),
                               "screens": float(out.screens.mean()),
                               "distinct_plans": int(len({tuple(p) for p in plans_scen}))}
print("scenario-clairvoyant", res["scenario_clairvoyant"]["mean"], round(time.time() - t_start, 1), "s", flush=True)

# intensity-only clairvoyance: constant cadence chosen per scenario (on set A)
const = {k: L[name] for k, name in [(5, "fixed_every5"), (3, "fixed_every3"), (1, "fixed_daily"), (0, "never_screen")]}
selA = {}
for k in const:
    la, _ = evaluate_plans(test.replicate(8), np.full((S_test * 8, N_WEEKS), k), rng, ZETA)
    selA[k] = la.reshape(S_test, 8).mean(axis=1)
ks = list(selA)
choice = np.argmin(np.stack([selA[k] for k in ks]), axis=0)
L["scen_constant"] = np.stack([const[ks[c]][j] for j, c in enumerate(choice)])
res["scenario_clairvoyant_constant_cadence"] = {**summarize(L["scen_constant"]),
                                                "choice_counts": {str(ks[c]): int(n) for c, n in zip(*np.unique(choice, return_counts=True))}}

# ---- 4. realizable adaptive rules tuned on the training bank
grid = []
for t1, t2, t3 in itertools.product([0.0022, 0.0026, 0.003, 0.0035], [0.003, 0.0035, 0.004, 0.005, 0.006], [0.006, 0.008, 0.01, 0.015, 1.0]):
    if not (t1 < t2 < t3):
        continue
    for floor, start in itertools.product([P.NONE, P.EVERY5], [P.EVERY3, P.EVERY5]):
        grid.append((t1, t2, t3, floor, start))
scores = []
for g in grid:
    l, _ = evaluate_policy(train, P.ThresholdCadence(*g), 2, rng, ZETA)
    scores.append(l.mean())
order = np.argsort(scores)
# re-score the top 10 with more replicates to reduce selection noise
top = [grid[i] for i in order[:10]]
rescored = [evaluate_policy(train, P.ThresholdCadence(*g), 8, rng, ZETA)[0].mean() for g in top]
best_rule = top[int(np.argmin(rescored))]
L["threshold_rule"], out = evaluate_policy(test, P.ThresholdCadence(*best_rule), R_EVAL, rng, ZETA)
res["threshold_rule"] = {"params": {"t1": best_rule[0], "t2": best_rule[1], "t3": best_rule[2],
                                    "floor": best_rule[3], "start": best_rule[4]},
                         "grid_size": len(grid), **summarize(L["threshold_rule"]),
                         "infections": float(out.infections.mean()), "uipd": float(out.uipd.mean()),
                         "screens": float(out.screens.mean())}
print("threshold rule", best_rule, res["threshold_rule"]["mean"], round(time.time() - t_start, 1), "s", flush=True)

# ---- 5. paired contrasts versus the best static plan
ref = "static_plan"
res["contrasts_vs_best_static_plan"] = {
    name: paired_diff(L[name], L[ref]) for name in L if name != ref
}
res["seconds"] = time.time() - t_start
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res["contrasts_vs_best_static_plan"], indent=1))
