"""The frontier of Equation (2), the fewest infections at an average spend of at most b, against the
registered reading at exactly b (voa.regimemap.FRONTIER)."""

import itertools

import numpy as np
import pytest

from voa import regimemap as rm
from voa.rl import compare as cmp
from voa.rl import frozen as fz


def lp_value(x, y, b):
    """min sum w y subject to sum w = 1, sum w x <= b, w >= 0, by enumeration: with two constraints
    a basic optimal solution mixes at most two policies (NaN when no mixture is within b)."""
    best = np.inf
    for i in range(len(x)):
        if x[i] <= b:
            best = min(best, y[i])
    for i, j in itertools.permutations(range(len(x)), 2):
        if x[i] < b < x[j]:
            t = (b - x[i]) / (x[j] - x[i])
            best = min(best, (1 - t) * y[i] + t * y[j])
    return best if np.isfinite(best) else np.nan


def point_sets(n_sets=300, seed=7):
    rng = np.random.default_rng(seed)
    for _ in range(n_sets):
        n = int(rng.integers(1, 9))
        x = np.sort(rng.uniform(0.0, 2.0, n))
        y = 1.0 - 0.4 * x + rng.normal(0.0, 0.15, n)  # infections that can rise again with spend
        if rng.random() < 0.3:
            x[0] = 0.0  # a policy that never screens
        yield x, y


@pytest.fixture
def budget(monkeypatch):
    monkeypatch.setattr(rm, "FRONTIER", "budget")


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(rm, "FRONTIER", "registered")


def test_registered_reading_is_the_lower_hull_at_exactly_the_spend(registered):
    for x, y in point_sets():
        h = rm.lower_hull(x, y)
        for b in np.linspace(-0.1, 2.1, 23):
            want = np.interp(b, x[h], y[h]) if x[h][0] <= b <= x[h][-1] else np.nan
            np.testing.assert_equal(rm.at_spend(x, y, b), want)


def test_budget_reading_solves_the_linear_programme_of_equation_2(budget):
    for x, y in point_sets():
        bs = np.linspace(-0.1, 2.1, 23)
        got = rm.at_spend(x, y, bs)
        want = np.array([lp_value(x, y, b) for b in bs])
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))


def test_budget_reading_never_rises_and_is_flat_beyond_the_fewest_infections(budget):
    for x, y in point_sets():
        bs = np.linspace(x.min(), 2.5, 50)
        v = rm.at_most(x, y, bs)
        assert np.all(np.diff(v) <= 1e-15)
        h = rm.budget_hull(x, y)
        assert y[h[-1]] == y.min()
        assert np.all(v[bs >= x[h[-1]]] == y.min())


def test_the_two_readings_agree_up_to_the_fewest_infections(budget):
    for x, y in point_sets():
        h = rm.budget_hull(x, y)
        bs = np.linspace(x[h][0], x[h][-1], 17)
        rm.FRONTIER = "registered"
        before = rm.at_spend(x, y, bs)
        rm.FRONTIER = "budget"
        np.testing.assert_array_equal(rm.at_spend(x, y, bs), before)


def test_mixture_plays_the_frontier_and_carries_its_one_sided_slopes(budget):
    eps = 1e-7
    for x, y in point_sets():
        h = rm.budget_hull(x, y)
        bs = np.concatenate([np.linspace(x.min(), 2.3, 19), x[h]])  # vertices too, where the slopes differ
        for b in bs:
            m = fz.mixture(y, x, b)
            assert m is not None
            i, t = fz.play(m, y, x)
            assert abs(float(i) - float(rm.at_most(x, y, b))) < 1e-12
            assert float(t) <= b + 1e-12
            right = (rm.at_most(x, y, b + eps) - rm.at_most(x, y, b)) / eps
            assert abs(m.slope_right - right) < 1e-5
            if b > x.min():  # the slope used to move a fresh score: the left derivative
                left = (rm.at_most(x, y, b) - rm.at_most(x, y, b - eps)) / eps
                assert abs(m.slope - left) < 1e-5
            else:  # at the least spend nothing is left below: the segment above
                assert abs(m.slope - right) < 1e-5


def test_slack_budget_plays_the_fewest_infections_alone_at_price_zero(budget):
    x = np.array([0.0, 0.808551, 0.986198, 0.986594])
    y = np.array([0.602292, 0.513769, 0.500562, 0.510656])
    m = fz.mixture(y, x, 0.986594)
    assert (m.k1, m.k2, m.phi, m.slope, m.slope_right) == (2, 2, 0.0, 0.0, 0.0)


def test_a_rising_endpoint_no_longer_charges_an_underspend(monkeypatch):
    """Part 4a's independent counties at the full budget, from the archived runs: on the fit bank the
    policy at exactly the budget lies on a segment along which infections rise with spend, so the
    registered reading charged its underspend on the fresh scenarios; under Equation (2) the cheaper
    policy, better on both banks, is played and nothing is moved."""
    x = np.array([0.0, 0.808551, 0.986198, 0.986594])
    y = np.array([0.602292, 0.513769, 0.500562, 0.510656])
    fresh_x = np.array([0.0, 0.796123, 0.986128, 0.983140])
    fresh_y = np.array([0.538927, 0.454046, 0.440328, 0.451746])
    fit = {"rl": (y[:, None], x[:, None])}
    score = {"rl": (fresh_y[:, None], fresh_x[:, None])}
    b = 0.986594
    monkeypatch.setattr(rm, "FRONTIER", "registered")
    reg = fz.compare_frozen(fit, score, [b], ref="rl", ceiling="rl", n_boot=5)[0]
    assert reg["mix_rl"].startswith("3,3,0,")
    assert reg["rl_move_per_1000"] == pytest.approx(1000 * (0.510656 - 0.500562) / (0.986594 - 0.986198)
                                                    * (b - 0.983140))
    monkeypatch.setattr(rm, "FRONTIER", "budget")
    new = fz.compare_frozen(fit, score, [b], ref="rl", ceiling="rl", n_boot=5)[0]
    assert new["mix_rl"] == "2,2,0,0"
    assert new["rl_move_per_1000"] == 0.0 and new["rl_move_slope_below_per_1000"] == 0.0
    assert new["rl_infections_per_1000"] == pytest.approx(440.328)


def test_at_a_kink_the_move_takes_the_slope_on_its_side(budget):
    """At the fewest infections the frontier has a kink: a class that spent less than the budget on
    the score bank is not credited (more tests buy nothing there), one that spent more is charged
    along the segment below, the way back to the budget."""
    x = np.array([0.0, 0.5, 1.0])
    y = np.array([1.0, 0.6, 0.5])
    m = fz.mixture(y, x, 1.0)
    assert (m.k1, m.k2, m.slope, m.slope_right) == (2, 2, pytest.approx(-0.2), 0.0)
    fit = {"c": (y[:, None], x[:, None])}
    for T, want in ((0.9, 0.5), (1.1, 0.5 + 0.2 * 0.1)):
        score = {"c": (y[:, None], np.array([0.0, 0.5, T])[:, None])}
        row = fz.compare_frozen(fit, score, [1.0], ref="c", ceiling="c", n_boot=3)[0]
        assert row["c_infections_per_1000"] == pytest.approx(1000 * want)
    rm.FRONTIER = "registered"  # as registered: the slope below, whatever the side
    score = {"c": (y[:, None], np.array([0.0, 0.5, 0.9])[:, None])}
    row = fz.compare_frozen(fit, score, [1.0], ref="c", ceiling="c", n_boot=3)[0]
    assert row["c_infections_per_1000"] == pytest.approx(1000 * (0.5 - 0.2 * 0.1))


def test_hull_gap_is_zero_at_and_beyond_the_fewest_infections(budget):
    x = np.array([0.0, 0.5, 1.0, 1.5])
    y = np.array([1.0, 0.6, 0.5, 0.55])
    assert cmp.hull_gap(y, x, 1.2) == 0.0
    assert cmp.hull_gap(y, x, 0.75) == 0.5
    assert np.isnan(cmp.hull_gap(y, x, -0.1))


def test_compare_reads_full_at_its_registered_value(budget):
    rng = np.random.default_rng(3)
    S = 40
    classes = {}
    for c, top in (("fixed", 1.0), ("known", 1.2), ("rl", 1.1)):
        t = np.sort(rng.uniform(0, top, 5))[:, None] + rng.normal(0, 0.01, (5, S))
        i = 1.0 - 0.3 * t + rng.normal(0, 0.02, (5, S))
        classes[c] = (i, t)
    rows = cmp.compare(classes, ["full"], n_boot=20)
    full = min(float(t.mean(axis=1).max()) for _, t in classes.values())
    assert rows[0]["tests_per_person"] == pytest.approx(full)


def test_an_unknown_setting_is_refused(monkeypatch):
    monkeypatch.setattr(rm, "FRONTIER", "exactly")
    with pytest.raises(ValueError):
        rm.at_spend([0.0, 1.0], [1.0, 0.5], 0.5)
