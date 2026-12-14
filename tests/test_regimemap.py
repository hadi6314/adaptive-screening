"""Regime-map design, the priced objective and one frontier task."""

import dataclasses
import json
import os

import numpy as np
import pytest

from voa import policies as P
from voa.diagnostics import evaluate_policy, scalar_loss
from voa.fastsim import simulate
from voa.levers import Levers
from voa.meanfield import mf_loss, simulate_mf, weekly_calendar
from voa.objective import PricedInfections
from voa.regimemap import (FAMILIES, at_spend, design, frontier_task, lower_hull, point_banks, rule_policy,
                           rule_task, threshold_grid)
from voa.regimes import STAGE1_ZETA, regime_banks

HERE = os.path.dirname(os.path.abspath(__file__))


def test_design_points_and_sweeps():
    points, sweeps = design()
    assert len(points) == 64 and points["p000"] == Levers()
    assert len(sweeps["grid"]) == 42
    for name in ("centre", "spread", "surge_factor", "surge_share", "turnaround", "sensitivity"):
        assert "p000" in [p for _, p in sweeps[name]], name  # every base sweep passes the base point
    surge = dict(sweeps["surge_factor"])[10.0]
    assert dict(sweeps["surge_share"])[1.0] == surge and dict(sweeps["surge_window"])[11] == surge
    assert dict(sweeps["surge_share"])[0.0] == "p000"
    used = {p for v in sweeps.values() for _, p in v}
    assert used == set(points)


def test_threshold_grid_is_the_stage1_grid():
    g = threshold_grid()
    assert len(g) == 1024 and len(set(g)) == 1024
    assert g[0] == (0.0022, 0.003, 0.006, P.NONE, P.EVERY3, "positivity", "weekly")
    assert g[-1] == (0.001, 0.004, 1.0, P.EVERY5, P.EVERY5, "confirmed", "daily")


def test_priced_objective_in_mean_field_and_simulator():
    _, test, _ = regime_banks("base")
    sc = test.take(np.arange(4))
    N = float(sc.population[0, 0])
    obj = PricedInfections(0.001, N)
    cal = np.tile(weekly_calendar(np.full(16, 3), sc.operating), (4, 1))
    o = simulate_mf(sc, cal)
    assert np.allclose(mf_loss(o, obj), (o.infections + 0.001 * o.screens) / N, rtol=1e-14)
    s = simulate(sc, P.ScreeningDays(cal), np.random.default_rng(0))
    assert np.allclose(scalar_loss(s, obj), (s.infections + 0.001 * s.screens) / N, rtol=1e-14)
    loss, _ = evaluate_policy(sc, P.fixed(P.EVERY3), 2, np.random.default_rng(0), obj)
    assert loss.shape == (4, 2)
    with pytest.raises(ValueError):
        PricedInfections(-1.0, N)


def test_stage1_loss_still_reproduces_the_large_population_ceiling():
    """The base regime's static schedules in results/meanfield_bounds.json score as recorded."""
    rec = json.load(open(os.path.join(HERE, "..", "results", "meanfield_bounds.json")))["base"]
    _, test, _ = regime_banks("base")
    S, T = test.shape[0], test.shape[1]
    zeta = STAGE1_ZETA["base"]
    plan = np.array(rec["static_weekly_plan"])
    cal = np.zeros(T, bool)
    cal[rec["static_calendar_days"]] = True
    weekly = mf_loss(simulate_mf(test, np.tile(weekly_calendar(plan, test.operating), (S, 1))), zeta).mean()
    calendar = mf_loss(simulate_mf(test, np.tile(cal, (S, 1))), zeta).mean()
    assert np.isclose(weekly, rec["mf"]["static_weekly"], rtol=1e-12, atol=0)
    assert np.isclose(calendar, rec["mf"]["static_calendar"], rtol=1e-12, atol=0)


def test_point_banks_share_scenarios_across_points():
    a_train, a_test = point_banks(Levers(), 10, 6)
    b_train, b_test = point_banks(Levers(turnaround=2, surge_factor=5.0), 10, 6)
    assert np.array_equal(a_test.S0, b_test.S0) and np.array_equal(a_test.beta, b_test.beta)
    assert b_test.meta["assay"].turnaround == 2 and a_test.meta["assay"].turnaround == 0


def test_frontier_task_on_a_small_bank():
    points, _ = design()
    task = {"point": "p014", "levers": dataclasses.asdict(points["p014"]), "price": 0.0004, "n_train": 6,
            "n_test": 4, "reps": 2, "rule_reps": [1, 1], "seed": 3, "rule_stride": 128}
    r = frontier_task(task)
    assert set(r["classes"]) == {"static", "known", "learn14", "rule"}
    for name, c in r["classes"].items():
        assert len(c["sim_inf"]) == 4 and len(c["sim_tests"]) == 4
        if name != "rule":
            assert len(c["mf_inf"]) == 4
    # every calendar class is scored under mean field with the same objective
    train, test = point_banks(Levers(**task["levers"]), 6, 4)
    obj = PricedInfections(0.0004, float(test.population[0, 0]))
    c = r["classes"]
    loss = {k: obj(np.array(c[k]["mf_inf"]) * obj.population, np.array(c[k]["mf_tests"]) * obj.population)
            for k in ("static", "known", "learn14")}
    tol = 1 + 1e-6  # results are rounded to 7 significant digits
    assert np.all(loss["known"] <= loss["static"] * tol) and np.all(loss["known"] <= loss["learn14"] * tol)
    assert loss["learn14"].mean() <= loss["static"].mean() * tol
    assert np.isclose(loss["static"].mean(), c["static"]["mf_loss"], rtol=1e-6)
    # the static calendar screens on some, but at most all 80, operating days
    assert 0 < len(r["static_calendar_days"]) <= 80
    # the rule-only task reproduces the rule class exactly (same banks, seeds and streams)
    alone = rule_task(task)
    assert alone["rule"]["params"] == r["rule"]["params"]
    assert alone["rule_class"] == r["classes"]["rule"] and alone["n_rules"] == 8


def test_extended_rule_family():
    g = threshold_grid("extended")
    assert len(g) == 3840 and len(set(g)) == 3840
    assert set(threshold_grid()) <= set(g) and threshold_grid() == threshold_grid("stage1")
    assert sorted({x[3] for x in g}) == [0, 5, 10, 15, 20]
    assert sorted({x[7] for x in g if len(x) > 7}) == ["10-5-3", "15-10-5"] and set(FAMILIES) == {"stage1", "extended"}
    # a gentler ladder escalates to its own cadences
    pol = rule_policy((0.0, 1.0, 2.0, 20, 5, "positivity", "weekly", "10-5-3"))
    assert pol.ladder == (10, 5, 3) and rule_policy(g[0]).ladder == (5, 3, 1)
    # a start cadence sparser than every 5th operating day changes nothing (operating day 0 is due
    # under any cadence, and the first review replaces the start cadence)
    train, test = point_banks(Levers(), 2, 6)
    for rule in [(0.0026, 0.004, 0.01, 0, 5, "positivity", "weekly"), (0.0003, 0.001, 0.004, 15, 5, "confirmed", "daily")]:
        a = simulate(test.replicate(2), rule_policy(rule), np.random.default_rng(1))
        b = simulate(test.replicate(2), rule_policy(rule[:4] + (10,) + rule[5:]), np.random.default_rng(1))
        assert np.array_equal(a.infections, b.infections) and np.array_equal(a.screens, b.screens)
    # with no fallback a rule that falls quiet never screens again; with a sparse one it keeps a sentinel
    quiet = (1.0, 1.0 + 1e-9, 1.0 + 2e-9)  # thresholds never reached

    class Count:
        def __init__(self, inner):
            self.inner = inner

        def reset(self, sc):
            self.inner.reset(sc)
            self.days = np.zeros(sc.shape[:2], bool)

        def act(self, d, obs):
            n = self.inner.act(d, obs)
            self.days[:, d] = n.sum(axis=1) > 0
            return n

    none, sparse = (Count(rule_policy(quiet + (f, P.EVERY5, "positivity", "weekly"))) for f in (P.NONE, 20))
    simulate(test, none, np.random.default_rng(2))
    simulate(test, sparse, np.random.default_rng(2))
    assert none.days.sum(axis=1).max() == 1  # operating day 0 only
    assert np.all(sparse.days.sum(axis=1) == 4)  # operating days 0, 20, 40, 60


def test_lower_hull_and_interpolation_at_equal_spend():
    x = np.array([0.0, 10.0, 16.0, 20.0, 40.0, 20.0, 30.0])
    y = np.array([50.0, 20.0, 19.0, 12.0, 5.0, 11.0, 30.0])
    h = lower_hull(x, y)
    assert list(x[h]) == [0.0, 10.0, 20.0, 40.0] and list(y[h]) == [50.0, 20.0, 11.0, 5.0]
    assert np.isclose(at_spend(x, y, 15.0), 20.0 + 0.5 * (11.0 - 20.0))
    assert np.isnan(at_spend(x, y, 45.0)) and np.isnan(at_spend(x, y, -1.0))
    assert np.allclose(at_spend(x, y, [0.0, 40.0]), [50.0, 5.0])
