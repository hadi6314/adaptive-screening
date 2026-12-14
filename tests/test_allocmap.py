"""Allocation map: settings, levers, county-level mean field, schedule search and rules."""

import dataclasses

import numpy as np
import pytest

from voa import allocmap as am
from voa import policies as P
from voa.fastsim import simulate
from voa.meanfield import mf_loss, simulate_mf
from voa.objective import PricedInfections
from voa.regimes import SURGE_LENGTH


@pytest.fixture(scope="module")
def banks():
    return {r: am.regime_banks(r, 20, 10) for r in ("independent", "synchronized", "heterogeneous")}


def test_design():
    d = am.design()
    assert len(d) == 25 and len(set(d.values())) == 25
    assert sum(s.lever == "none" for s in d.values()) == 15
    for lev in ("local_surge", "wide_transmission"):
        assert sorted(s.regime for s in d.values() if s.lever == lev) == sorted(am.REGIMES)
        assert all(s.capacity_scale == 1.0 for s in d.values() if s.lever == lev)


def test_banks_hold_one_regime(banks):
    for r, (train, test) in banks.items():
        assert set(train.meta["regimes"]) == {r} and set(test.meta["regimes"]) == {r}
        assert train.shape[0] == 20 and test.shape[0] == 10 and test.shape[2] == 10
        assert not np.array_equal(train.beta, test.beta)


def test_identity_and_budget(banks):
    train, test = banks["independent"]
    same = am.apply(test, am.AllocSetting("independent"), am.TEST_SEED)
    for f in ("beta", "xi", "capacity", "kits", "W", "population"):
        assert np.array_equal(getattr(same, f), getattr(test, f))
    half = am.apply(test, am.AllocSetting("independent", 0.5), am.TEST_SEED)
    assert np.array_equal(half.capacity, np.rint(test.capacity * 0.5).astype(test.capacity.dtype))
    assert np.array_equal(half.kits, np.rint(test.kits * 0.5).astype(test.kits.dtype))
    assert np.allclose(am.season_capacity(half), am.season_capacity(test) * 0.5, rtol=1e-3)
    with pytest.raises(ValueError):
        am.apply(test, am.AllocSetting("sparse"), am.TEST_SEED)


def test_wide_transmission(banks):
    lo, hi = am.LEVEL_RANGE
    c, w = am.CENTRE, am.WIDE_SPREAD
    for r, (train, test) in banks.items():
        wide = am.apply(test, am.AllocSetting(r, 1.0, "wide_transmission"), am.TEST_SEED)
        old, new = test.beta.mean(axis=1), wide.beta.mean(axis=1)
        if r in am.SHARED_LEVEL:
            old, new = old.mean(axis=1), new.mean(axis=1)
        u = (old - lo) / (hi - lo)
        assert np.allclose(new, c * (1 - w) + 2 * c * w * u)
        ratio = wide.beta / test.beta  # paths rescaled, shape kept
        assert np.allclose(ratio, ratio[:, :1, :])
        if r == "synchronized":
            assert np.allclose(wide.beta, wide.beta[:, :, :1])
        if r == "heterogeneous":  # county multipliers kept
            assert np.allclose(ratio, ratio[:, :1, :1])


def test_local_surge(banks):
    train, test = banks["sparse"] if "sparse" in banks else banks["independent"]
    s = am.apply(test, am.AllocSetting("independent", 1.0, "local_surge"), am.TEST_SEED)
    again = am.apply(test, am.AllocSetting("independent", 1.0, "local_surge"), am.TEST_SEED)
    assert np.array_equal(s.xi, again.xi)
    ratio = s.xi / test.xi
    for b, (site, start) in enumerate(s.meta["surge_site_start"]):
        hit = ~np.isclose(ratio[b], 1.0)
        assert hit.sum() == SURGE_LENGTH and np.all(hit[:, site].sum() == SURGE_LENGTH)
        assert np.allclose(ratio[b, start:start + SURGE_LENGTH, site], am.SURGE_FACTOR)
        assert 14 <= start <= 84 and start % 7 == 0


def test_volumes_daily_and_weekly(banks):
    train, test = banks["independent"]
    rng = np.random.default_rng(3)
    weekly = rng.uniform(0, 400, (test.shape[0], 16, 10))
    daily = weekly[:, np.arange(112) // 7, :]
    a, b = simulate_mf(test, volumes=weekly), simulate_mf(test, volumes=daily)
    assert np.allclose(a.infections, b.infections) and np.allclose(a.screens, b.screens)
    assert np.allclose(a.site_infections.sum(axis=-1), a.infections)
    assert np.allclose(a.site_screens.sum(axis=-1), a.screens)
    with pytest.raises(ValueError):
        simulate_mf(test)
    with pytest.raises(ValueError):
        simulate_mf(test, np.zeros((test.shape[0], 112), bool), volumes=weekly)


def test_site_volumes_policy_matches_mean_field(banks):
    train, test = banks["heterogeneous"]
    unit = am.unit_volumes(test)
    idx = np.random.default_rng(5).integers(0, len(am.LEVELS), (test.shape[0], 16, 10))
    vol = am.schedule_volumes(idx, unit)
    R = 24
    mf = simulate_mf(test, volumes=vol)
    s = simulate(test.replicate(R), P.SiteVolumes(np.repeat(vol, R, axis=0)), np.random.default_rng(9))
    inf = s.infections.reshape(-1, R)
    z = (inf.mean(axis=1) - mf.infections) / (inf.std(axis=1, ddof=1) / np.sqrt(R))
    assert np.max(np.abs(z)) < 5.0
    assert np.allclose(s.screens.reshape(-1, R).mean(axis=1), mf.screens, rtol=2e-3)


def test_search_core_matches_mean_field(banks):
    for r in ("independent", "heterogeneous"):
        train, test = banks[r]
        unit = am.unit_volumes(test)
        idx = np.random.default_rng(8).integers(0, len(am.LEVELS), (test.shape[0], 16, 10))
        ref = simulate_mf(test, volumes=am.schedule_volumes(idx, unit))
        core = am._Core(test)
        full = core.run(core.start(), am.schedule_volumes(idx, unit)[None], 0, 112)
        assert np.allclose(full["inf"][0], ref.infections, rtol=1e-12) and np.allclose(full["scr"][0], ref.screens, rtol=1e-12)
        # resumed at a week boundary, with a candidate axis
        mid = core.run(core.start(), am._suffix_volumes(idx[None], unit, 0)[:, :, :35], 0, 35)
        rest = core.run(mid, am._suffix_volumes(np.repeat(idx[None], 3, axis=0), unit, 5), 35, 112)
        assert rest["inf"].shape == (3, test.shape[0])
        assert np.allclose(rest["inf"], ref.infections[None], rtol=1e-12) and np.allclose(rest["scr"], ref.screens[None], rtol=1e-12)


def test_capacity_limits_volumes(banks):
    train, test = banks["synchronized"]
    huge = np.full((test.shape[0], 16, 10), 1e9)
    out = simulate_mf(test, volumes=huge)
    assert np.allclose(out.screens, np.minimum(test.capacity.sum(axis=1), test.kits))


def test_searches_improve_and_nest(banks):
    train, test = banks["independent"]
    N = float(test.population[0].sum())
    obj = PricedInfections(0.05, N)
    fixed = am.fixed_schedule(train, obj, max_sweeps=1)
    unit = am.unit_volumes(test)
    S = test.shape[0]
    l_f = am._mf_scores(test, obj, np.broadcast_to(fixed, (S,) + fixed.shape)[None], unit)[0]
    known, l_k = am.search_schedules(test, obj, fixed, True, max_sweeps=1, unit=unit)
    assert np.all(l_k <= l_f + 1e-12)
    learn, l_l = am.learn14_schedules(test, obj, fixed, known, max_rounds=1)
    assert np.all(learn[:, :am.LEARN_WEEKS] == learn[:1, :am.LEARN_WEEKS])
    assert l_l.mean() <= l_f.mean() + 1e-12
    vol = am.schedule_volumes(known, unit)
    assert np.allclose(mf_loss(simulate_mf(test, volumes=vol), obj), l_k)


def test_known_schedules_multistart(banks):
    train, test = banks["independent"]
    N = float(test.population[0].sum())
    obj = PricedInfections(0.05, N)
    fixed = am.fixed_schedule(train, obj, max_sweeps=1)
    unit = am.unit_volumes(test)
    S, (W, M) = test.shape[0], fixed.shape
    burden = am.burden_start(test)
    assert burden.shape == (S, W, M) and burden.min() >= 1 and burden.max() < len(am.LEVELS)
    assert np.all(burden == burden[:, :1])  # one level per county for the whole season
    o = simulate_mf(test, volumes=np.zeros((S, W, M)))
    pop = test.population.astype(float)
    ratio = (o.site_infections / o.site_infections.sum(1, keepdims=True)) / (pop / pop.sum(1, keepdims=True))
    lv = burden[:, 0]
    assert np.all((ratio[:, :, None] > ratio[:, None, :]) <= (lv[:, :, None] >= lv[:, None, :]))  # heavier, not lower
    _, l_single = am.search_schedules(test, obj, fixed, True, max_sweeps=1, unit=unit)
    best, l_best, won = am.known_schedules(test, obj, fixed, seed=3, n_random=1, max_sweeps=1)
    assert set(won) == {"fixed", "burden", "random0"} and sum(won.values()) == S
    assert np.all(l_best <= l_single + 1e-12)
    assert np.allclose(mf_loss(simulate_mf(test, volumes=am.schedule_volumes(best, unit)), obj), l_best)
    again = am.known_schedules(test, obj, fixed, seed=3, n_random=1, max_sweeps=1)
    assert np.array_equal(again[0], best) and again[2] == won


def test_hotspot_when(banks):
    train, test = banks["sparse"] if "sparse" in banks else banks["independent"]
    rep = test.replicate(2)
    a = simulate(rep, P.Hotspot(1.0, 2.0, 1.0, 1.0, 0.75), np.random.default_rng(4))
    b = simulate(rep, P.HotspotWhen(1.0, 2.0, 1.0, 1.0, 0.25, 0.75, 0.0), np.random.default_rng(4))
    assert np.array_equal(a.infections, b.infections) and np.array_equal(a.screens, b.screens)
    low = simulate(rep, P.HotspotWhen(1.0, 2.0, 1.0, 1.0, 0.25, 0.75, 2.0), np.random.default_rng(4))
    assert low.screens.sum() < a.screens.sum()
    assert len(am.hotspot_weights()) == 41 and len(am.SWITCHED_SPENDS) == 44


def test_alloc_task_small():
    task = {"setting": "a01", "spec": dataclasses.asdict(am.AllocSetting("independent")), "price": 0.05,
            "n_train": 20, "n_test": 10, "reps": 2, "rule_reps": [1, 2], "seed": 7, "max_sweeps": 1}
    res = am.alloc_task(task)
    assert set(res["classes"]) == {"fixed", "known", "learn14", "hotspot", "hotspot_when"}
    for c in ("fixed", "known", "learn14"):
        assert len(res["classes"][c]["mf_inf"]) == 10 and len(res["classes"][c]["sim_inf"]) == 10
    lf, lk = res["classes"]["fixed"]["mf_loss"], res["classes"]["known"]["mf_loss"]
    assert lk <= lf + 1e-12
