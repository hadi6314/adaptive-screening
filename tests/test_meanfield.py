"""Mean-field model and schedule search."""

import numpy as np
import pytest

from voa import policies as P
from voa.fastsim import simulate
from voa.meanfield import mf_loss, simulate_mf, weekly_calendar
from voa.mfsearch import best_calendar, best_weekly, search_weekly
from voa.scen import registered_bank, registered_normalizers

ZETA = registered_normalizers("cadence")
PLAN = np.array([3, 5, 1, 0, 3, 3, 5, 1, 1, 0, 5, 3, 3, 1, 5, 0])


@pytest.fixture(scope="module")
def cadence():
    return registered_bank("cadence", "validation").take(np.arange(0, 20, 4))  # one per network regime


def test_weekly_calendar_matches_fastsim_screening_days(cadence):
    plans = np.tile(PLAN, (cadence.shape[0], 1))
    out = simulate(cadence, P.weekly_plan(plans), np.random.default_rng(0), record_daily=True)
    assert np.array_equal(out.daily["screens"][:, :, 0] > 0, weekly_calendar(plans, cadence.operating))


def test_screening_days_policy_screens_on_marked_days_only(cadence):
    days = weekly_calendar(PLAN, cadence.operating)
    out = simulate(cadence, P.ScreeningDays(days), np.random.default_rng(1), record_daily=True)
    assert np.array_equal(out.daily["screens"][:, :, 0] > 0, np.broadcast_to(days, (cadence.shape[0], days.size)))


def test_candidate_axis_matches_separate_runs(cadence):
    S = cadence.shape[0]
    cals = np.stack([weekly_calendar(np.tile(np.full(16, k), (S, 1)), cadence.operating) for k in (0, 5, 3, 1)])
    together = simulate_mf(cadence, cals).objective()
    for c in range(cals.shape[0]):
        assert np.allclose(together[c], simulate_mf(cadence, cals[c]).objective(), rtol=1e-12)


def test_mean_field_matches_stochastic_mean_in_a_large_population(cadence):
    """178,793 people: MF objective within 1.5% of the mean of 64 stochastic replicates."""
    S, R = cadence.shape[0], 64
    plans = np.tile(PLAN, (S, 1))
    mf = simulate_mf(cadence, weekly_calendar(plans, cadence.operating)).objective()
    out = simulate(cadence.replicate(R), P.weekly_plan(np.repeat(plans, R, axis=0)), np.random.default_rng(2))
    stoch = out.objective().reshape(S, R, 3).mean(axis=1)
    assert np.all(np.abs(mf.mean(0) / stoch.mean(0) - 1) < 0.015)


def test_static_search_beats_constant_plans_and_known_scenarios_beat_static(cadence):
    S = cadence.shape[0]
    plan, static = best_weekly(cadence, ZETA, per_scenario=False)
    assert np.all(plan == plan[0])
    for k in (0, 5, 3, 1):
        const = mf_loss(simulate_mf(cadence, weekly_calendar(np.tile(np.full(16, k), (S, 1)), cadence.operating)), ZETA)
        assert static.mean() <= const.mean() + 1e-12
    _, known = search_weekly(cadence, ZETA, per_scenario=True, start=plan[0])
    assert np.all(known <= static + 1e-12)
    cal, known_cal = best_calendar(cadence, ZETA, per_scenario=True,
                                   starts=[weekly_calendar(plan, cadence.operating)])
    assert np.all(known_cal <= static + 1e-12)
    assert not cal[:, ~(np.arange(cadence.shape[1]) % 7 < 5)].any()  # no weekend screening
