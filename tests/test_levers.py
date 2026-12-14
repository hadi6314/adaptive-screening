"""Regime-map levers as transforms of one bank."""

import numpy as np
import pytest

from voa.fastsim import Assay
from voa.levers import BASE_LEVEL_RANGE, Levers, apply, surge_uniforms, surge_weeks
from voa.regimes import SURGE_LENGTH, regime_banks
from voa.regimemap import canonical


@pytest.fixture(scope="module")
def bank():
    return regime_banks("base")[1]


def test_default_levers_return_the_bank_unchanged(bank):
    out = apply(bank, Levers(), seed=1)
    for f in ("beta", "xi", "W", "coupling", "population", "S0", "E0", "I0", "R0", "capacity", "kits", "operating"):
        assert np.array_equal(getattr(out, f), getattr(bank, f)), f
    assert out.meta["assay"] == Assay()
    assert out.meta["surge_start_day"] == [-1] * bank.shape[0]


def test_transmission_levers_move_levels_and_keep_shapes(bank):
    level = bank.beta.mean(axis=1)[:, 0]
    lo, hi = BASE_LEVEL_RANGE
    assert level.min() >= lo and level.max() <= hi  # the bank's levels lie in the design range
    u = (level - lo) / (hi - lo)
    for c, w in ((0.35, 0.71), (0.16, 0.9), (0.30, 0.0)):
        out = apply(bank, Levers(centre=c, spread=w), seed=1)
        new = out.beta.mean(axis=1)[:, 0]
        assert np.allclose(new, c * (1 - w) + 2 * c * w * u, rtol=1e-12, atol=1e-15)
        assert np.allclose(out.beta / new[:, None, None], bank.beta / level[:, None, None], rtol=1e-12)
        assert np.array_equal(out.xi, bank.xi)


def test_surges_nest_across_shares_and_windows(bank):
    B, T, _ = bank.shape
    u_share, u_week = surge_uniforms(B, 7)
    has = {}
    for share in (0.25, 0.5, 1.0):
        out = apply(bank, Levers(surge_factor=10.0, surge_share=share), seed=7)
        starts = np.array(out.meta["surge_start_day"])
        has[share] = starts >= 0
        assert np.array_equal(has[share], u_share < share)
        for b in range(B):
            mult = out.xi[b, :, 0] / bank.xi[b, :, 0]
            want = np.ones(T)
            if starts[b] >= 0:
                want[starts[b]:starts[b] + SURGE_LENGTH] = 10.0
            assert np.allclose(mult, want, rtol=1e-12)
    assert np.all(has[0.25] <= has[0.5]) and np.all(has[0.5] <= has[1.0])
    for window in (1, 3, 11):
        weeks = surge_weeks(u_week, window)
        assert weeks.min() >= 7 - window // 2 and weeks.max() <= 7 + window // 2
    assert np.all(surge_weeks(u_week, 1) == 7)
    assert set(surge_weeks(u_week, 11).tolist()) <= set(range(2, 13))


def test_assay_levers_and_canonical_points():
    a = Levers(sensitivity=0.6, turnaround=2).assay()
    assert a.sens_infectious == 0.6 and a.turnaround == 2
    assert np.isclose(a.sens_exposed, 0.35 * 0.6 / 0.8)
    assert a.specificity == Assay().specificity
    assert canonical(Levers(surge_factor=10.0, surge_share=0.0)) == Levers()
    assert canonical(Levers(surge_factor=1.0, surge_window=3)) == Levers()
    with pytest.raises(ValueError):
        Levers(surge_window=4)
    with pytest.raises(ValueError):
        Levers(spread=1.0)
