"""Result turnaround (``fastsim.Assay.turnaround``) in the simulator and under mean field."""

import dataclasses

import numpy as np
import pytest

from voa import policies as P
from voa.fastsim import Assay, Disease, simulate
from voa.meanfield import simulate_mf, weekly_calendar
from voa.regimes import regime_banks

RULE = P.ThresholdCadence(0.0022, 0.0035, 0.006, P.EVERY5, P.EVERY5, "positivity", "daily")
PLAN = np.array([3, 3, 5, 5, 1, 1, 0, 3, 3, 5, 1, 3, 3, 5, 5, 0])
FIELDS = ("internal_infections", "external_infections", "uipd", "screens", "confirmations",
          "fp_quarantine_days", "deaths", "remaining_kits")


@pytest.fixture(scope="module")
def base():
    return regime_banks("base")[1].take(np.arange(12))


@pytest.fixture(scope="module")
def school():
    return regime_banks("school_1000_wide_surge")[1].take(np.arange(6))


def test_no_turnaround_reproduces_the_kernel(base, school):
    """Totals recorded with the code before the turnaround existed (same seed, NumPy 2.5.1)."""
    sc = school.replicate(2)
    want = {1: [279, 378, 869, 304605, 1126, 596, 1, 655395], 0: [282, 388, 828, 303653, 1156, 0, 0, 656347]}
    for dc, totals in want.items():
        o = simulate(sc, RULE, np.random.default_rng(11), assay=Assay(confirmation_delay=dc))
        assert [int(getattr(o, f).sum()) for f in FIELDS] == totals
    t = base.take(np.arange(5))
    o = simulate_mf(t, np.tile(weekly_calendar(PLAN, t.operating), (5, 1)))
    got = [o.infections.sum(), o.uipd.sum(), o.screens.sum(), o.cost.sum()]
    assert np.allclose(got, [17870.84603161252, 29899.848597548124, 26498879.76115203, 27363993.887172688],
                       rtol=1e-12, atol=0)


@pytest.mark.parametrize("dc", [1, 0])
def test_mean_field_matches_the_simulator_with_a_turnaround(base, dc):
    """Large population: per-scenario MF totals within 3.5 standard errors of 32 replicates."""
    S, R = base.shape[0], 32
    cal = np.tile(weekly_calendar(np.full(16, 3), base.operating), (S, 1))
    a = Assay(turnaround=2, confirmation_delay=dc)
    mf = simulate_mf(base, cal, assay=a)
    out = simulate(base.replicate(R), P.ScreeningDays(np.repeat(cal, R, axis=0)), np.random.default_rng(dc), assay=a)
    for f in ("infections", "uipd", "screens"):
        x = getattr(out, f).reshape(S, R)
        se = np.sqrt((x.var(axis=1, ddof=1) / R).sum()) / S
        assert abs(getattr(mf, f).mean() - x.mean()) < 3.5 * se + 1e-9 * x.mean()


def test_a_longer_turnaround_costs_infections(base):
    cal = np.tile(weekly_calendar(np.full(16, 3), base.operating), (base.shape[0], 1))
    inf = [simulate_mf(base, cal, assay=Assay(turnaround=j)).infections for j in range(4)]
    assert all(np.all(b > a) for a, b in zip(inf, inf[1:]))


class _ScreenOnce:
    """Screens the full roster on one day and records each morning's observation."""

    def __init__(self, day):
        self.day, self.seen = day, []

    def reset(self, sc):
        self.seen = []

    def act(self, d, obs):
        self.seen.append((obs["recent_volume"][:, 0].copy(), obs["recent_positives"][:, 0].copy(),
                          obs["roster"][:, 0].copy()))
        return np.where(d == self.day, obs["roster"], 0)


@pytest.mark.parametrize("j", [0, 1, 3])
def test_results_and_isolation_wait_for_the_turnaround(school, j):
    """Frozen epidemic (no transmission, importation or progression), one screen on day 10: the
    roster keeps its positives until the morning of day 10 + j (false positives return a day
    later, after confirmation), and the screen enters the records on day 10 + j, so the
    decision of day 11 + j sees it."""
    sc = dataclasses.replace(school.replicate(8), beta=np.zeros_like(school.replicate(8).beta),
                             xi=np.zeros_like(school.replicate(8).xi))
    frozen = Disease(exposed_progression=0.0, infectious_symptom=0.0, infectious_recovery=0.0,
                     symptomatic_recovery=0.0, symptomatic_death=0.0)
    pol = _ScreenOnce(10)
    out = simulate(sc, pol, np.random.default_rng(3), disease=frozen, assay=Assay(turnaround=j), record_daily=True)
    vol, pos, roster = (np.stack([s[k] for s in pol.seen]) for k in range(3))
    found = out.daily["positives"][:, 10, 0]
    assert np.all(vol[:11 + j] == 0) and np.array_equal(vol[11 + j], out.screens)
    assert np.all(pos[:11 + j] == 0) and np.array_equal(pos[11 + j], found)
    r0 = roster[0]
    assert np.all(roster[:11 + (j - 1 if j else 0)] == r0)      # nobody leaves before the results
    if j:
        assert np.array_equal(r0 - roster[10 + j], found)         # all positives leave that morning
    assert np.all(r0 - roster[11 + j] <= found) and np.all(roster[11 + j:] == roster[11 + j])
    assert out.infections.sum() == 0


def test_turnaround_conserves_people_in_small_populations(school):
    for dc in (0, 1, 2):
        for j in (1, 2, 4):
            out = simulate(school.replicate(4), RULE, np.random.default_rng(j), assay=Assay(turnaround=j, confirmation_delay=dc))
            assert np.all(out.infections >= 0)  # simulate raises if people are lost or counts go negative
            simulate_mf(school, np.tile(weekly_calendar(PLAN, school.operating), (6, 1)),
                        assay=Assay(turnaround=j, confirmation_delay=dc))


def test_the_bank_assay_is_used_unless_one_is_given(base):
    a = Assay(turnaround=2, sens_infectious=0.6)
    tagged = dataclasses.replace(base, meta=dict(base.meta, assay=a))
    cal = np.tile(weekly_calendar(PLAN, base.operating), (base.shape[0], 1))
    assert np.array_equal(simulate_mf(tagged, cal).infections, simulate_mf(base, cal, assay=a).infections)
    assert np.array_equal(simulate_mf(tagged, cal, assay=Assay()).infections, simulate_mf(base, cal).infections)
    o1 = simulate(tagged, RULE, np.random.default_rng(4))
    o2 = simulate(base, RULE, np.random.default_rng(4), assay=a)
    assert np.array_equal(o1.infections, o2.infections)


def test_mean_field_extras_refuse_a_turnaround():
    with pytest.raises(NotImplementedError):
        simulate_mf(regime_banks("base")[1].take([0]), np.zeros((1, 112), bool), assay=Assay(turnaround=1), states_out={})
