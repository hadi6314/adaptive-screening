"""Allocation classes on the learned policies' weekly menu (Part 3)."""

import numpy as np
import pytest

from voa import allocmap, allocmenu as am
from voa import policies as P
from voa.fastsim import simulate
from voa.meanfield import simulate_mf
from voa.objective import PricedInfections


def _banks(n_train=4, n_test=3, regime="traveling_wave"):
    return allocmap.setting_banks(allocmap.AllocSetting(regime, 1.0), n_train, n_test)


def test_menu_matches_the_learned_policies():
    """Same spends and tilts, the same asks and the same mapping of map schedules as the learned
    policies' (``voa.rl.agent``, ``voa.rl.warmstart``)."""
    pytest.importorskip("torch")
    from voa.rl import agent, warmstart

    assert np.array_equal(am.FRACTIONS, agent.FRACTIONS) and np.array_equal(am.TILTS, agent.TILTS)
    _, test = _banks()
    rng = np.random.default_rng(0)
    S, T, M = test.shape
    W = (T + 6) // 7
    idx = np.empty((S, W, 1 + M), np.int64)
    idx[..., 0] = rng.integers(0, am.N_SPEND, (S, W))
    idx[..., 1:] = rng.integers(0, am.N_TILT, (S, W, M))
    vol = am.menu_daily(idx, test.capacity.astype(float), test.population.astype(float))
    for d in (0, 9, 40, T - 1):
        asks = agent.allocation_asks(idx[:, d // 7, 0], idx[:, d // 7, 1:], test.capacity[:, d].astype(float),
                                     test.population.astype(float))
        assert np.allclose(vol[:, d], asks)
    lv = rng.integers(0, len(allocmap.LEVELS), (W, M))
    assert np.array_equal(am.schedule_to_menu(lv, test.population[0]), warmstart.schedule_actions(lv, test.population[0]))


def test_uniform_schedule_is_the_maps_level_schedule():
    """Full spend with every tilt 1 is the map's schedule with every level 1; a quarter of the
    spend is level 1/4 everywhere."""
    _, test = _banks()
    S, T, M = test.shape
    W = (T + 6) // 7
    unit = allocmap.unit_volumes(test)
    cap, pop = test.capacity.astype(float), test.population.astype(float)
    for spend, level in ((am.FULL, 1.0), (2, 0.25)):
        menu = am.menu_daily(am.uniform_schedule(W, M, spend)[None], cap, pop)
        grid = allocmap.schedule_volumes(np.full((1, W, M), int(np.flatnonzero(allocmap.LEVELS == level)[0])), unit)
        assert np.allclose(menu, grid)


def test_menu_daily_suffix_and_zero_tilts():
    _, test = _banks()
    S, T, M = test.shape
    W = (T + 6) // 7
    cap, pop = test.capacity.astype(float), test.population.astype(float)
    idx = np.tile(am.uniform_schedule(W, M), (S, 1, 1))
    idx[:, 3, 1:] = 0  # every tilt 0 in week 3: nothing screened
    full = am.menu_daily(idx, cap, pop)
    # Week 2 screens (its last day may be a closed day); week 3 screens no one.
    assert np.all(full[:, 21:28] == 0) and np.all(full[:, 14:21].sum(axis=(1, 2)) > 0)
    assert np.allclose(am.menu_daily(idx, cap, pop, 5), full[:, 35:])


def test_search_menu_improves():
    train, test = _banks()
    obj = PricedInfections(0.04, float(test.population[0].sum()))
    S, T, M = test.shape
    W = (T + 6) // 7
    start = am.uniform_schedule(W, M)
    l0 = am.menu_scores(test, obj, start[None])
    sched, loss = am.search_menu(test, obj, start, True, max_sweeps=2)
    assert np.all(loss <= l0 + 1e-12) and loss.mean() < l0.mean()
    assert np.allclose(loss, am.menu_scores(test, obj, sched))
    common, lc = am.search_menu(test, obj, start, False, max_sweeps=2)
    assert np.all(common == common[:1]) and lc.mean() <= l0.mean() + 1e-12
    learn, ll = am.learn14_menu(test, obj, common[0], sched, max_sweeps=2)
    assert np.all(learn[:, :am.LEARN_WEEKS] == learn[:1, :am.LEARN_WEEKS])
    cont, lt = am.learn14_menu_continue(test, obj, learn[0, :am.LEARN_WEEKS], sched, max_sweeps=2)
    assert np.all(cont[:, :am.LEARN_WEEKS] == learn[0, :am.LEARN_WEEKS])
    again, _ = am.learn14_menu_continue(test, obj, learn[0, :am.LEARN_WEEKS], learn, max_sweeps=2)
    assert np.array_equal(again, learn)  # already best given its first weeks


def test_simulator_plays_the_menu_like_mean_field():
    """The simulator's mean over replicates comes close to mean field for a menu schedule (large
    counties), as for the map's schedules."""
    _, test = _banks(n_test=2)
    S, T, M = test.shape
    W = (T + 6) // 7
    vol = am.menu_daily(np.tile(am.uniform_schedule(W, M, 3), (S, 1, 1)), test.capacity.astype(float),
                        test.population.astype(float))
    o = simulate_mf(test, volumes=vol)
    rep = test.replicate(8)
    s = simulate(rep, P.SiteVolumes(np.repeat(vol, 8, axis=0)), np.random.default_rng(1))
    assert np.allclose(s.screens.reshape(S, 8).mean(1), o.screens, rtol=0.02)
    assert np.allclose(s.infections.reshape(S, 8).mean(1), o.infections, rtol=0.1)


class _Watch:
    def __init__(self, inner):
        self.inner, self.vols = inner, []

    def reset(self, sc):
        self.inner.reset(sc)

    def act(self, d, obs):
        v = self.inner.act(d, obs)
        self.vols.append((d, v.copy(), obs["capacity"].copy(), self.inner._f.copy(), self.inner._t.copy()))
        return v


def test_menu_hotspot_rule():
    """Decisions hold for the week; a fixed spend asks that share of each day's capacity; before
    any signal every county is screened in proportion to its population."""
    _, test = _banks(n_test=2)
    rule = _Watch(am.MenuHotspot(1.0, 2.0, 1.0, 0.0, 3, 3, 0.0))
    simulate(test, rule, np.random.default_rng(0))
    for d, v, cap, f, t in rule.vols:
        assert np.all(f == 3)
        assert np.all(v.sum(axis=1) <= np.maximum(cap, 0) + 1e-9)
        if d < 7:
            assert np.all(t == am.ONE)
            if cap.max() > 0:
                pop = test.population.astype(float)
                expect = 0.5 * cap[:, None] * pop / pop.sum(axis=1, keepdims=True)
                assert np.all(np.abs(v - expect) <= 1.0 + 1e-9)
        if d % 7:
            prev = [x for x in rule.vols if x[0] == d - 1][0]
            assert np.array_equal(prev[3], f) and np.array_equal(prev[4], t)
    sw = _Watch(am.MenuHotspot(1.0, 0.0, 1.0, 0.0, 1, 5, 1e-9))
    simulate(test, sw, np.random.default_rng(0))
    assert {int(x) for _, _, _, f, _ in sw.vols for x in f} <= {1, 5}


def test_menu_task_smoke(monkeypatch):
    """One tiny task: every class is scored, the scenario-known class is the best candidate in every
    scenario, and the fresh-bank part scores the fixed schedule and rules as fitted (on a stand-in
    bank, so the real fresh bank stays untouched)."""
    stand_in = allocmap.setting_banks(allocmap.AllocSetting("traveling_wave", 1.0), 2, 2)[1]
    monkeypatch.setattr(am, "alloc_bank", lambda setting, n, seed: stand_in)
    spec = {"regime": "traveling_wave", "capacity_scale": 1.0, "lever": "none"}
    task = {"setting": "a10", "spec": spec, "price": 0.04, "n_train": 3, "n_test": 2, "reps": 2,
            "rule_reps": [1, 1], "seed": 20261206, "max_sweeps": 1, "known_random_starts": 0, "fresh": True}
    monkeypatch.setattr(am, "MENU_FIXED_SPENDS", (3,))
    monkeypatch.setattr(am, "MENU_SWITCHED", [(1, 5, 0.004)])
    monkeypatch.setattr(allocmap, "hotspot_weights", lambda: [(1.0, 2.0, 1.0, 0.0)])
    res = am.menu_task(task)
    assert set(res["classes"]) == {"fixed", "known", "learn14", "learn14_trained", "rule_fixed", "rule"}
    assert set(res["fresh"]) == {"fixed", "known", "learn14_trained", "rule_fixed", "rule"}
    mf = {c: np.array(res["classes"][c]["mf_inf"]) for c in ("fixed", "known", "learn14", "learn14_trained")}
    tests_ = {c: np.array(res["classes"][c]["mf_tests"]) for c in mf}
    loss = {c: mf[c] + 0.04 * tests_[c] for c in mf}
    assert np.all(loss["known"] <= np.minimum.reduce([loss[c] for c in mf]) + 1e-9)
    assert np.array(res["schedules"]["prefix"]).shape == (am.LEARN_WEEKS, 11)
    assert len(res["classes"]["rule"]["sim_inf"]) == 2 and res["seconds"]["total"] > 0
