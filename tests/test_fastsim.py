"""Invariants of the batched simulator and the vectorized policies."""

import numpy as np
import pytest

from voa import policies as P
from voa.fastsim import simulate
from voa.policies import capped_largest_remainder
from voa.scen import registered_bank


@pytest.fixture(scope="module")
def cadence():
    return registered_bank("cadence", "validation").take(np.arange(5))


@pytest.fixture(scope="module")
def allocation():
    return registered_bank("allocation", "validation").take(np.arange(0, 20, 4))


def test_never_screen_uses_no_kits(cadence):
    out = simulate(cadence.replicate(2), P.NeverScreen(), np.random.default_rng(1))
    assert np.all(out.screens == 0)
    assert np.all(out.cost == 0)
    assert np.all(out.remaining_kits == cadence.replicate(2).kits)


def test_same_seed_same_outcome(cadence):
    a = simulate(cadence, P.fixed(P.EVERY3), np.random.default_rng(7))
    b = simulate(cadence, P.fixed(P.EVERY3), np.random.default_rng(7))
    assert np.array_equal(a.objective(), b.objective())


def test_screening_reduces_infections(cadence):
    rng = np.random.default_rng(3)
    never = simulate(cadence.replicate(4), P.NeverScreen(), rng)
    every3 = simulate(cadence.replicate(4), P.fixed(P.EVERY3), rng)
    assert every3.infections.mean() < never.infections.mean()


def test_every_third_day_volume(cadence):
    out = simulate(cadence, P.fixed(P.EVERY3), np.random.default_rng(2))
    # 80 operating days -> 27 rounds; each round screens the (shrinking) roster
    per_person = out.screens / cadence.population[:, 0]
    assert np.all((per_person > 25) & (per_person < 27.01))


def test_tight_kits_are_respected(cadence):
    tight = cadence.take(np.arange(cadence.shape[0]))
    tight.kits = (tight.population[:, 0] * 10).astype(np.int64)
    out = simulate(tight, P.fixed(P.DAILY), np.random.default_rng(4))
    assert np.all(out.remaining_kits >= 0)
    assert np.all(out.screens <= tight.kits)


@pytest.mark.parametrize("policy", [P.StaticShares("raw_in_strength", 1.0), P.Hotspot()])
def test_allocation_spends_capacity_until_kits_run_out(allocation, policy):
    out = simulate(allocation, policy, np.random.default_rng(5))
    assert np.all(out.remaining_kits >= 0)
    assert np.all(out.screens > 0.9 * allocation.kits)


def test_capped_largest_remainder_properties():
    rng = np.random.default_rng(11)
    for _ in range(200):
        B, M = 6, rng.integers(1, 12)
        caps = rng.integers(0, 50, size=(B, M))
        shares = rng.random((B, M)) * (rng.random((B, M)) > 0.3)
        budget = rng.integers(0, 400, size=B)
        alloc = capped_largest_remainder(shares, caps, budget)
        assert np.all(alloc >= 0) and np.all(alloc <= caps)
        assert np.array_equal(alloc.sum(axis=1), np.minimum(budget, caps.sum(axis=1)))
