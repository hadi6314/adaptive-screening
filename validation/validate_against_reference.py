"""Check the batched simulator against the original reference kernel and the sealed panel.

Requires the rebuilt project's scientific core (package ``covid_rl`` from
02_Research_Workspace/src in the handover folder) and its sealed episode panel:

    pip install --no-deps -e /path/to/02_Research_Workspace
    export COVID_RL_WORKSPACE=/path/to/02_Research_Workspace
    python validation/validate_against_reference.py cadence 4 40 out.json
    python validation/validate_against_reference.py allocation 2 40 out.json

For each policy the reference kernel runs every registered test scenario with
R_REF replicates and the fast simulator with R_FAST replicates. The script
reports means, within-scenario standard deviations and a scenario-paired z score
for each raw endpoint, and also the sealed panel means (4 replicates).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from covid_rl.domain.action import ScreeningCadence as SC
from covid_rl.environments.episode import run_episode
from covid_rl.policies.baselines import (
    FixedCadencePolicy,
    NeverScreenPolicy,
    ReactiveCadencePolicy,
    ReactiveHotspotAllocationPolicy,
    StaticShareAllocationPolicy,
    TwoPhaseCadencePolicy,
)
from covid_rl.scenarios.factory import ScenarioSplit, build_synthetic_scenario_bank
from covid_rl.simulator.kernel import SimulationKernel
from covid_rl.simulator.parameters import AssayParameters, DiseaseHazards
from voa import policies as P
from voa.fastsim import simulate
from voa.scen import registered_bank

WORKSPACE = Path(os.environ["COVID_RL_WORKSPACE"])
PANEL = WORKSPACE / "artifacts/confirmatory_v3/merged/synthetic_confirmatory/evaluation.parquet"
ENDPOINTS = ["infections", "uipd", "cost", "screens"]


def legacy_test_cases(task):
    from covid_rl.scenarios.factory import SyntheticScenarioDesign
    from covid_rl.scenarios.safe_records import NetworkRegime

    sd = json.loads((WORKSPACE / "artifacts/confirmatory_v3/registry/confirmatory_study.json").read_text())
    sd = sd[task]["scientific_inputs"]["scenario_design"]
    cases = sd["cases_per_regime"]
    design = SyntheticScenarioDesign(
        site_ids=tuple(sd["site_ids"]), populations=tuple(int(p) for p in sd["populations"]),
        horizon_days=int(sd["horizon_days"]), confirmation_delay_days=int(sd["confirmation_delay_days"]),
        episode_kit_budget=int(sd["episode_kit_budget"]), master_seed=int(sd["master_seed"]),
        training_cases_per_regime=int(cases["training"]), validation_cases_per_regime=int(cases["validation"]),
        test_cases_per_regime=int(cases["test"]), regimes=tuple(NetworkRegime(r) for r in sd["regimes"]),
        operating_weekdays=tuple(sd["operating_weekdays"]), beta_level_range=tuple(sd["beta_level_range"]),
        external_hazard_range=tuple(sd["external_hazard_range"]), coupling_range=tuple(sd["coupling_range"]),
        capacity_fraction_range=tuple(sd["capacity_fraction_range"]),
        initial_exposed_fraction_range=tuple(sd["initial_exposed_fraction_range"]),
        initial_infectious_fraction_range=tuple(sd["initial_infectious_fraction_range"]),
        initial_recovered_fraction=float(sd["initial_recovered_fraction"]),
        temporal_amplitude=float(sd["temporal_amplitude"]), sparse_in_degree=int(sd["sparse_in_degree"]),
        schema_version=str(sd["schema_version"]),
    )
    return list(build_synthetic_scenario_bank(design, ScenarioSplit.TEST).cases)


def kernel():
    return SimulationKernel(
        disease=DiseaseHazards(
            exposed_progression_hazard=0.28, infectious_symptom_hazard=0.1,
            infectious_recovery_hazard=0.1, symptomatic_recovery_hazard=0.14,
            symptomatic_death_hazard=0.0001,
        ),
        assay=AssayParameters(
            exposed_sensitivity=0.35, infectious_sensitivity=0.8, specificity=0.998,
            confirmation_delay_days=1, screening_cost=1.0, confirmation_cost=5.0,
            false_positive_quarantine_day_cost=10.0,
        ),
    )


def case_spend(case, fraction):
    cap = case.scenario.daily_screening_capacity
    op = [int(cap[d]) for d in range(case.scenario.horizon_days) if case.scenario.is_operating_day(d)]
    return int(round(fraction * max(op)))


def case_shares(case):
    raw = np.sum(case.scenario.raw_influence_weights, axis=0)
    if raw.sum() == 0:
        raw = np.ones(len(case.initial_state.sites))
    return tuple(float(v) for v in raw / raw.sum())


def reference_policies(task, case):
    if task == "cadence":
        return {
            "never_screen": NeverScreenPolicy(),
            "fixed_cadence_best": FixedCadencePolicy(SC.EVERY_THREE_OPERATING_DAYS),
            "two_phase_cadence_best": TwoPhaseCadencePolicy(
                SC.EVERY_THREE_OPERATING_DAYS, SC.EVERY_FIVE_OPERATING_DAYS, 28),
            "reactive_cadence_best": ReactiveCadencePolicy(
                base_cadence=SC.EVERY_FIVE_OPERATING_DAYS, alert_cadence=SC.EVERY_OPERATING_DAY,
                positivity_threshold=0.005, positivity_change_threshold=0.001,
                alert_duration_operating_days=5),
        }
    return {
        "never_screen": NeverScreenPolicy(),
        "validation_selected_static_allocation": StaticShareAllocationPolicy(
            case_shares(case), case_spend(case, 1.0)),
        "reactive_hotspot": ReactiveHotspotAllocationPolicy(
            case_spend(case, 1.0), positivity_weight=0.5, confirmation_weight=2.0,
            positivity_exponent=1.0, trend_weight=1.0),
    }


def fast_policies(task):
    if task == "cadence":
        return {
            "never_screen": P.NeverScreen(),
            "fixed_cadence_best": P.fixed(P.EVERY3),
            "two_phase_cadence_best": P.two_phase(P.EVERY3, P.EVERY5, 28),
            "reactive_cadence_best": P.ReactiveCadence(P.EVERY5, P.DAILY, 0.005, 0.001, 5),
        }
    return {
        "never_screen": P.NeverScreen(),
        "validation_selected_static_allocation": P.StaticShares("raw_in_strength", 1.0),
        "reactive_hotspot": P.Hotspot(0.5, 2.0, 1.0, 1.0, 1.0),
    }


def main():
    task, r_ref, r_fast, out_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    arrays = registered_bank(task, "test")
    cases = legacy_test_cases(task)
    assert [c.scenario.scenario_id for c in cases] == arrays.meta["scenario_ids"]
    k = kernel()
    names = list(fast_policies(task))
    rows, timing = [], {}
    t0, n_ref = time.time(), 0
    for j, case in enumerate(cases):
        for r in range(r_ref):
            pols = reference_policies(task, case)
            for name in names:
                res = run_episode(
                    initial_state=case.initial_state, scenario=case.scenario, kernel=k,
                    policy=pols[name],
                    master_seed=(case.simulation_seed + 7919 * r + 104729 * names.index(name)) % (1 << 63),
                )
                m = res.metrics
                rows.append(dict(engine="reference", policy=name, scenario=j, rep=r,
                                 infections=m.internal_infections + m.external_infections,
                                 uipd=m.unisolated_infectious_person_days,
                                 cost=m.program_cost.total, screens=m.screening_tests))
                n_ref += 1
    timing["reference_seconds_per_episode"] = (time.time() - t0) / max(n_ref, 1)
    rng = np.random.default_rng(20261203)
    t0, n_fast = time.time(), 0
    rep = arrays.replicate(r_fast)
    for name, pol in fast_policies(task).items():
        out = simulate(rep, pol, rng)
        for b in range(rep.shape[0]):
            rows.append(dict(engine="fast", policy=name, scenario=int(rep.scenario_index[b]), rep=b % r_fast,
                             infections=int(out.infections[b]), uipd=int(out.uipd[b]),
                             cost=float(out.cost[b]), screens=int(out.screens[b])))
        n_fast += rep.shape[0]
    timing["fast_seconds_per_episode"] = (time.time() - t0) / n_fast
    df = pd.DataFrame(rows)
    panel = pd.read_parquet(PANEL)
    panel = panel[(panel.task_id == task) & (panel.condition_id == "balanced_mean") & (panel.policy_id.isin(names))]
    sid = {s: i for i, s in enumerate(arrays.meta["scenario_ids"])}
    sealed = pd.DataFrame(dict(
        engine="sealed", policy=panel.policy_id.values, scenario=panel.scenario_id.map(sid).values,
        rep=panel.replicate.values, infections=panel.objective_new_infections.values,
        uipd=panel.objective_unisolated_infectious_person_days.values,
        cost=panel.objective_total_cost.values, screens=panel.screening_tests.values))
    df = pd.concat([df, sealed], ignore_index=True)
    report = {"task": task, "timing": timing, "n_scenarios": len(cases), "policies": {}}
    for name in names:
        sub = df[df.policy == name]
        means = sub.groupby(["engine", "scenario"])[ENDPOINTS].mean()
        pol_rep = {}
        for ep in ENDPOINTS:
            m = {e: float(sub[sub.engine == e][ep].mean()) for e in ("reference", "fast", "sealed")}
            sd = {e: float(sub[sub.engine == e].groupby("scenario")[ep].std(ddof=1).mean())
                  for e in ("reference", "fast", "sealed")}
            ref = means.loc["reference"][ep]
            fast = means.loc["fast"][ep].reindex(ref.index)
            var_ref = sub[sub.engine == "reference"].groupby("scenario")[ep].var(ddof=1) / r_ref
            var_fast = sub[sub.engine == "fast"].groupby("scenario")[ep].var(ddof=1) / r_fast
            se = float(np.sqrt((var_ref + var_fast).sum()) / len(ref))
            diff = float((fast - ref).mean())
            pol_rep[ep] = dict(mean=m, within_scenario_sd=sd, fast_minus_reference=diff,
                               se=se, z=(diff / se if se > 0 else 0.0))
        report["policies"][name] = pol_rep
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=1)
    for name, pr in report["policies"].items():
        print(name)
        for ep, v in pr.items():
            print(f"  {ep:11s} ref {v['mean']['reference']:14.1f} fast {v['mean']['fast']:14.1f} "
                  f"sealed {v['mean']['sealed']:14.1f} | z {v['z']:+.2f}")
    print(timing)


if __name__ == "__main__":
    main()
