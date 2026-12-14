"""Stage 2 learned policies: what the agent sees, the policy inside the simulator, PPO's pieces."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from voa import allocmap  # noqa: E402
from voa import policies as P  # noqa: E402
from voa.fastsim import simulate  # noqa: E402
from voa.levers import Levers, apply  # noqa: E402
from voa.regimes import BASE  # noqa: E402
from voa.rl import agent, features, ppo, tasks, warmstart  # noqa: E402
from voa.scen import fresh_bank  # noqa: E402

POP = BASE.populations[0]


def _single(n=6, seed=5, lev=Levers()):
    return apply(fresh_bank(BASE, n, seed, "training", episode_kit_budget=80 * POP), lev, seed)


def _alloc(n=3, seed=5, regime="independent", scale=1.0):
    return tasks._alloc_bank(allocmap.AllocSetting(regime, scale), n, seed)


class _Recorder:
    """A policy that runs ``inner`` and keeps every morning observation (copied)."""

    def __init__(self, inner):
        self.inner, self.obs = inner, []

    def reset(self, sc):
        self.inner.reset(sc)

    def act(self, d, obs):
        self.obs.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()})
        return self.inner.act(d, obs)


def test_features_ignore_roster_and_latent_state():
    sc = _single(4)
    rec = _Recorder(P.fixed(5))
    simulate(sc, rec, np.random.default_rng(1))
    f1, f2 = features.RecordFeatures(sc), features.RecordFeatures(sc)
    for d, obs in enumerate(rec.obs):
        other = dict(obs, roster=obs["roster"] * 0 + 7)  # any roster gives the same features
        a, b = f1(d, obs), f2(d, other)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert np.all(np.isfinite(a[0])) and np.all(np.isfinite(a[1]))
        f1.record(np.zeros((4, 1)))
        f2.record(np.zeros((4, 1)))
    assert a[0].shape == (4, 1, features.N_SITE) and a[1].shape == (4, features.N_GLOBAL)


def test_features_track_results_and_own_screens():
    sc = _single(3)
    rec = _Recorder(P.fixed(5))
    out = simulate(sc, rec, np.random.default_rng(2), record_daily=True)
    f = features.RecordFeatures(sc)
    for d, obs in enumerate(rec.obs):
        site, glob = f(d, obs)
        if d > 0:
            v = out.daily["screens"][:, d - 1, 0]
            assert np.allclose(site[:, 0, 3], (v > 0).astype(float))
            assert np.allclose(site[:, 0, 0], v / POP)
        f.record(out.daily["screens"][:, d, :])
    assert np.allclose(f.own[:, 0], out.screens)


def _fix_gap(net, gap):
    k = int(np.flatnonzero(agent.GAPS == gap)[0])
    with torch.no_grad():
        net.a_out.weight.zero_()
        net.a_out.bias.fill_(-40.0)
        net.a_out.bias[k] = 40.0


def test_learned_policy_reproduces_calendars():
    """An actor that always wants a gap of g operating days screens on operating days g-1, 2g-1, ...,
    bit for bit; with gap 1 every operating day, and with the never gap never. Sampling agrees."""
    sc = _single(5)
    op = np.flatnonzero(sc.operating)
    net = agent.make_net("cadence", 1, False)
    for gap in (1.0, 5.0, 7.0, np.inf):
        _fix_gap(net, gap)
        days = np.zeros(sc.shape[1], bool)
        if np.isfinite(gap):
            days[op[int(gap) - 1::int(gap)]] = True
        a = simulate(sc, agent.LearnedPolicy(net, "greedy"), np.random.default_rng(3))
        b = simulate(sc, P.ScreeningDays(days), np.random.default_rng(3))
        assert np.array_equal(a.infections, b.infections) and np.array_equal(a.screens, b.screens)
        c = simulate(sc, agent.LearnedPolicy(net, "sample", rng=np.random.default_rng(9)), np.random.default_rng(3))
        assert np.array_equal(a.infections, c.infections)
    _fix_gap(net, 1.0)
    a = simulate(sc, agent.LearnedPolicy(net, "greedy"), np.random.default_rng(3))
    b = simulate(sc, P.fixed(1), np.random.default_rng(3))
    assert np.array_equal(a.infections, b.infections)


def test_screen_probability():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, len(agent.GAPS)))
    counter = np.array([0.0, 1.0, 4.0, 9.0, 200.0])
    p = agent.screen_prob(logits, counter)
    pt = agent.screen_prob(torch.as_tensor(logits), torch.as_tensor(counter))
    assert np.allclose(p, pt.numpy())
    prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert np.isclose(p[0], 0.0) and np.isclose(p[1], prob[1, 0]) and np.isclose(p[4], 1.0 - prob[4, -1])
    # the probability rises with the counter for a fixed distribution
    ps = [agent.screen_prob(logits[:1], np.array([c]))[0] for c in range(0, 40)]
    assert np.all(np.diff(ps) >= 0)


def _hold(net, frac, tilts):
    """Make the allocation network choose this spend and these county tilts every week."""
    M = len(tilts)
    f = np.full(agent.N_FRACTIONS, -30.0)
    f[int(np.flatnonzero(agent.FRACTIONS == frac)[0])] = 30.0
    t = np.full((M, agent.N_TILTS), -30.0)
    for m, tl in enumerate(tilts):
        t[m, int(np.flatnonzero(agent.TILTS == tl)[0])] = 30.0

    def step(x, s, h):
        B = x.shape[0]
        return (torch.as_tensor(np.tile(f, (B, 1))), torch.as_tensor(np.tile(t, (B, 1, 1)))), h

    net.actor_step = step
    return net


def test_allocation_policy_reproduces_schedules():
    """Held spend and tilts are a weekly schedule: Stage 1's schedule at level f for spend f and
    equal tilts, bit for bit, and Stage 1's schedule whose levels are the tilts at full spend (its
    asks fill the capacity), up to how tests are rounded."""
    sc = _alloc(3)
    S, T, M = sc.shape
    W = (T + 6) // 7
    unit = allocmap.unit_volumes(sc)

    def stage1(levels):
        idx = np.array([int(np.flatnonzero(allocmap.LEVELS == lv)[0]) for lv in levels])
        vol = allocmap.schedule_volumes(np.broadcast_to(idx, (1, W, M)), unit)
        return simulate(sc, P.SiteVolumes(np.broadcast_to(vol, (S,) + vol.shape[1:])), np.random.default_rng(4))

    for frac, tilt in ((1.0, 1.0), (0.5, 1.0), (0.25, 4.0), (1.0, 8.0)):
        net = _hold(agent.make_net("allocation", M, False), frac, [tilt] * M)
        a = simulate(sc, agent.LearnedPolicy(net, "greedy"), np.random.default_rng(4))
        b = stage1([frac] * M)
        assert np.array_equal(a.infections, b.infections) and np.array_equal(a.site_screens, b.site_screens)
    # mixed levels whose asks overfill the capacity: the same day's volumes, up to rounding (over a
    # season the stochastic epidemics diverge once a single test differs)
    levels = np.array([4.0, 1.0, 0.25] + [1.0] * (M - 3))
    tilt_idx = np.array([int(np.flatnonzero(agent.TILTS == lv)[0]) for lv in levels])
    for d in (0, 3, 50):
        obs = {"roster": np.full((S, M), 10 ** 9), "capacity": sc.capacity[:, d], "kits": np.full(S, 10 ** 9)}
        ours = agent.cap_site_volumes(agent.allocation_asks(np.full(S, 5), np.tile(tilt_idx, (S, 1)), sc.capacity[:, d],
                                                            sc.population.astype(float)), obs)
        theirs = agent.cap_site_volumes(levels * unit[:, d, :], obs)
        # Stage 1 rounds each ask before sharing the capacity, so shares differ by rounding: within 0.1%
        assert agent.FRACTIONS[5] == 1.0 and np.allclose(ours, theirs, rtol=1e-3, atol=1)
        # tests are realized as Stage 1's schedules realize asks (rounded per county), so a full spend
        # can fall short of the capacity by rounding, as Stage 1's level-1 schedule does
        assert np.all(np.abs(ours.sum(1) - theirs.sum(1)) <= M // 2)


def test_allocation_asks():
    pop = np.array([[100.0, 300.0, 600.0], [50.0, 50.0, 0.0]])
    cap = np.array([80.0, 10.0])
    asks = agent.allocation_asks(np.array([5, 3]), np.array([[3, 3, 3], [5, 0, 3]]), cap, pop)
    assert np.allclose(asks[0], [8.0, 24.0, 48.0])  # full spend by population
    assert np.allclose(asks[1], [5.0, 0.0, 0.0])  # half spend, all to the one county with weight
    assert np.allclose(asks.sum(1), cap * agent.FRACTIONS[[5, 3]])
    none = agent.allocation_asks(np.array([5]), np.array([[0, 0, 0]]), cap[:1], pop[:1])
    assert np.all(none == 0.0)


def test_allocation_inputs_name_each_county():
    """Each county's input is its features, the mean over counties, the season's and its one-hot
    code, so counties with the same records can still be told apart."""
    sc = _alloc(2)
    B, M = sc.shape[0], sc.shape[2]
    Fs, Fg = features.N_SITE, features.N_GLOBAL
    torch.manual_seed(0)
    net = agent.make_net("allocation", M, False)
    rng = np.random.default_rng(0)
    site, glob = rng.normal(size=(B, M, Fs)), rng.normal(size=(B, Fg))
    x = net.inputs(site, glob)
    assert x.shape == (B, M, 2 * Fs + Fg + M)
    assert np.array_equal(x[..., :Fs], site)
    assert np.allclose(x[..., Fs:2 * Fs], site.mean(axis=1, keepdims=True))
    assert np.array_equal(x[..., 2 * Fs:2 * Fs + Fg], np.repeat(glob[:, None], M, axis=1))
    assert np.array_equal(x[..., -M:], np.broadcast_to(np.eye(M), (B, M, M)))
    same = net.inputs(np.repeat(site[:, :1], M, axis=1), glob)  # every county with the same records
    with torch.no_grad():
        (_, tilt), _ = net.actor_step(torch.as_tensor(same, dtype=torch.float32), torch.zeros(B, M, 0), None)
    assert not torch.allclose(tilt[:, 0], tilt[:, 1])  # ... still gets choices of its own
    with pytest.raises(ValueError):
        net.inputs(site[:, :3], glob)


def _level_idx(*levels):
    return [int(np.flatnonzero(allocmap.LEVELS == lv)[0]) for lv in levels]


def test_schedule_actions():
    """A Stage 1 schedule's weeks as the network's spend and tilts: the share of the capacity its
    asks fill (capped at 1) to the nearest spend; levels scaled by a power of two to a highest of at
    most 8, with a floor of 1/4 above zero."""
    pop = np.array([100.0, 100.0, 200.0, 600.0])
    sched = np.array([_level_idx(1, 1, 1, 1),  # fills the capacity: full spend, equal tilts
                      _level_idx(32, 0.25, 0, 0),  # fills it: tilts 8 and 1/16 -> 1/4, 0, 0
                      _level_idx(0.5, 0.5, 0.5, 0.5),  # fills half
                      _level_idx(0, 0, 0, 0),  # spends nothing
                      _level_idx(0, 0, 0.25, 0)])  # fills 5%: nearest spend 0
    a = warmstart.schedule_actions(sched, pop)
    assert agent.FRACTIONS[a[:, 0]].tolist() == [1.0, 1.0, 0.5, 0.0, 0.0]
    tilts = agent.TILTS[a[:, 1:]]
    assert tilts[0].tolist() == [1.0] * 4 and tilts[1].tolist() == [8.0, 0.25, 0.0, 0.0]
    assert tilts[2].tolist() == [0.5] * 4 and tilts[3].tolist() == [0.0] * 4


def test_stage1_fixed_schedules_cover_the_allocation_settings():
    for s in tasks.ALLOC:
        for p in tasks.PRICES[s]:
            lv = warmstart.fixed_schedule(s, p)
            assert lv.shape == (16, 10) and lv.min() >= 0 and lv.max() < len(allocmap.LEVELS)
    with pytest.raises(KeyError):
        warmstart.fixed_schedule("wave", 0.03)


def test_played_actions_are_held_actions():
    """Actions played to record demonstrations act as a network holding the same actions, bit for bit."""
    sc = _alloc(3)
    M, W = sc.shape[2], -(-sc.shape[1] // agent.DECIDE_EVERY)
    tilts = [4.0, 1.0, 0.25] + [1.0] * (M - 3)
    held = _hold(agent.make_net("allocation", M, False), 0.75, tilts)
    acts = np.tile([int(np.flatnonzero(agent.FRACTIONS == 0.75)[0])]
                   + [int(np.flatnonzero(agent.TILTS == t)[0]) for t in tilts], (W, 1))
    a = simulate(sc, agent.LearnedPolicy(held, "greedy"), np.random.default_rng(4))
    b = simulate(sc, agent.LearnedPolicy(agent.make_net("allocation", M, False), play=acts), np.random.default_rng(4))
    assert np.array_equal(a.site_screens, b.site_screens) and np.array_equal(a.infections, b.infections)
    with pytest.raises(ValueError):
        agent.LearnedPolicy(agent.make_net("cadence", 1, False), play=acts)
    with pytest.raises(ValueError):
        simulate(sc, agent.LearnedPolicy(held, play=acts[:-1]), np.random.default_rng(4))


def test_imitation_learns_the_fixed_schedule():
    """The warm start fits the actor to Stage 1's fixed schedule: its most likely actions become the
    schedule's, at about 0.9 each (label smoothing 0.12), and the critic its returns."""
    draw = lambda k, n: _alloc(n, seed=300 + k % 7)  # noqa: E731
    torch.manual_seed(0)
    net = agent.make_net("allocation", 10, False, hidden=32)
    cfg = ppo.PPOConfig(hidden=32, minibatch=8, warm_start=True, bc_seasons=8, bc_steps=1000, bc_lr=3e-3)
    res = warmstart.imitate(net, draw, warmstart.fixed_schedule("independent_half", 0.04), 0.04, cfg, seed=0)
    assert res["greedy_match_spend"] == 1.0 and res["greedy_match_tilt"] > 0.95
    assert 0.85 < res["prob_spend"] < 0.95 and res["value_scale"] > 0 and res["value_mse"] < 0.5


def test_cap_site_volumes_matches_site_volumes():
    rng = np.random.default_rng(0)
    for _ in range(20):
        B, M = 4, 10
        roster = rng.integers(0, 50, (B, M))
        obs = {"roster": roster, "capacity": rng.integers(0, 200, B), "kits": rng.integers(0, 300, B)}
        asked = rng.random((B, M)) * 60
        sv = P.SiteVolumes(asked[:, None, :].repeat(7, axis=1))
        sv._v, sv._weekly = asked[:, None, :], True
        assert np.array_equal(agent.cap_site_volumes(asked, obs), sv.act(0, obs))


def test_step_and_sequence_agree():
    """The actor run day by day (as in the simulator) and over the whole season (as in training)
    gives the same logits."""
    for kind, sc in (("cadence", _single(4)), ("allocation", _alloc(2))):
        torch.manual_seed(0)
        net = agent.make_net(kind, sc.shape[2], True)
        pol = agent.LearnedPolicy(net, "sample", rng=np.random.default_rng(1), oracle=True, record=True)
        simulate(sc, pol, np.random.default_rng(2))
        X, S = torch.as_tensor(np.stack(pol.inputs)), torch.as_tensor(pol.static_actor, dtype=torch.float32)
        h, steps = None, []
        with torch.no_grad():
            for t in range(X.shape[0]):
                lg, h = net.actor_step(X[t], S, h)
                steps.append(lg if isinstance(lg, tuple) else (lg,))
            seq = net.actor_seq(X, S)
        seq = seq if isinstance(seq, tuple) else (seq,)
        for j, part in enumerate(seq):
            assert torch.allclose(torch.stack([st[j] for st in steps]), part, atol=1e-5)


def test_masks_and_rewards():
    sc = _single(4)
    net = agent.make_net("cadence", 1, False)
    price = 0.003
    b = ppo.collect(net, sc, price, np.random.default_rng(1), np.random.default_rng(2))
    T = sc.shape[1]
    assert b["x"].shape[:2] == (T, 4) and b["mask"].shape == (T, 4)
    assert np.array_equal(b["mask"], np.broadcast_to(sc.operating[:, None], (T, 4)))
    assert np.all(b["a"][~b["mask"]] == 0)
    assert np.allclose(-b["rew"].sum(0) / 1000.0, b["loss"])
    assert np.allclose(b["loss"], b["inf"] + price * b["tests"])
    sa = _alloc(2)
    ba = ppo.collect(agent.make_net("allocation", sa.shape[2], False), sa, price, np.random.default_rng(1),
                     np.random.default_rng(2))
    W = -(-T // agent.DECIDE_EVERY)  # the allocation network steps once a week
    assert ba["x"].shape[:3] == (W, 2, sa.shape[2]) and ba["mask"].shape == (W, 2) and ba["mask"].all()
    assert ba["a"].shape == (W, 2, 1 + sa.shape[2]) and ba["rew"].shape == (W, 2)  # spend, then tilts
    assert np.allclose(-ba["rew"].sum(0) / 1000.0, ba["loss"])
    assert np.allclose(ba["loss"], ba["inf"] + price * ba["tests"])


def test_gae():
    rew = np.array([[1.0], [2.0], [3.0]])
    val = np.array([[0.5], [0.25], [0.125]])
    adv, ret = ppo.gae(rew, val, gamma=1.0, lam=1.0)  # lam = 1: Monte Carlo returns
    assert np.allclose(ret[:, 0], [6.0, 5.0, 3.0])
    adv0, _ = ppo.gae(rew, val, gamma=1.0, lam=0.0)  # lam = 0: one-step errors
    assert np.allclose(adv0[:, 0], [1.0 + 0.25 - 0.5, 2.0 + 0.125 - 0.25, 3.0 - 0.125])


def test_weights_round_trip():
    net = agent.make_net("allocation", 10, True)
    other = agent.make_net("allocation", 10, True)
    ppo.weights_from_json(other, ppo.weights_to_json(net))
    for (k, v), (_, w) in zip(net.state_dict().items(), other.state_dict().items()):
        assert torch.equal(v, w), k


def test_ppo_learns_to_stop_screening_when_tests_are_dear():
    """With tests far dearer than infections, a few iterations take the screening rate down."""
    lev = Levers()
    draw = lambda k, n: _single(n, seed=100 + k, lev=lev)  # noqa: E731
    valid = _single(8, seed=99, lev=lev)
    net = agent.make_net("cadence", 1, False, hidden=16)
    cfg = ppo.PPOConfig(hidden=16, iterations=12, seasons=32, minibatch=16, lr=3e-3, eval_every=4, eval_reps=1)
    res = ppo.train(net, draw, 1.0, cfg, seed=1, valid=valid)
    rows = [r for r in res["curve"] if "train_tests" in r]
    assert rows[-1]["train_tests"] < 0.5 * rows[0]["train_tests"]
    vals = [r for r in res["curve"] if r.get("valid_tests") is not None]
    inf, tests = ppo.evaluate(net, valid, 1, np.random.default_rng([1, 11]))  # the kept checkpoint
    assert inf.shape == (8,) and np.isclose(np.mean(inf + tests), res["best_valid_loss"])
    assert tests.mean() < 0.25 * vals[0]["valid_tests"]


def test_ppo_allocation_learns_to_cut_spending_when_tests_are_dear():
    """The allocation network's version of the test above: with tests far dearer than infections,
    a few iterations take the deterministic policy's spending down (a summed entropy bonus over
    the counties once kept the levels near uniform, and the spending up, in the pilot)."""
    draw = lambda k, n: _alloc(n, seed=200 + k)  # noqa: E731
    valid = _alloc(6, seed=199)
    net = agent.make_net("allocation", valid.shape[2], False, hidden=16)
    cfg = ppo.PPOConfig(hidden=16, iterations=12, seasons=16, minibatch=8, lr=3e-3, eval_every=4, eval_reps=1)
    res = ppo.train(net, draw, 5.0, cfg, seed=1, valid=valid)
    vals = [r for r in res["curve"] if r.get("valid_tests") is not None]
    inf, tests = ppo.evaluate(net, valid, 1, np.random.default_rng([1, 11]))  # the kept checkpoint
    assert np.isclose(np.mean(inf + 5.0 * tests), res["best_valid_loss"])
    assert tests.mean() < 0.5 * vals[0]["valid_tests"]


def test_settings_resolve_to_stage1_points():
    assert tasks.resolve("base")[2] == Levers()
    assert tasks.resolve("turnaround4")[2] == Levers(turnaround=4)
    assert tasks.resolve("sensitivity05")[2] == Levers(sensitivity=0.5)
    assert tasks.resolve("spread09")[2] == Levers(spread=0.9)
    assert tasks.resolve("independent_half")[2] == allocmap.AllocSetting("independent", 0.5)
    assert tasks.resolve("sparse_half")[2] == allocmap.AllocSetting("sparse", 0.5)
    assert tasks.resolve("wave")[2] == allocmap.AllocSetting("traveling_wave", 1.0)
    assert tasks.resolve("sync")[2] == allocmap.AllocSetting("synchronized", 1.0)


# Stage 1's price grids (scripts/regime_map.py and scripts/allocation_map.py as run on 5-6 December):
# every Stage 2 price is one of them, so each class's own policy at that price can be compared too.
REGIME_MAP_PRICES = [2.5e-5 * 2 ** k for k in range(14)]
ALLOCATION_PRICES = [0.00125 * 2 ** k for k in range(11)]


def _rl_map():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "rl_map.py"
    spec = importlib.util.spec_from_file_location("rl_map", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cluster_task_list():
    m = _rl_map()
    assert set(tasks.PRICES) == set(tasks.SINGLE) | set(tasks.ALLOC)
    for s, prices in tasks.PRICES.items():
        grid = REGIME_MAP_PRICES if s in tasks.SINGLE else ALLOCATION_PRICES
        assert all(any(np.isclose(p, g, rtol=1e-12) for g in grid) for p in prices), s
        assert list(prices) == sorted(set(prices)), s
    for s, p in tasks.ORACLE:
        assert p in tasks.PRICES[s]
    _, o = m.parse(["rl_map.py", "out.json"])
    full = m.task_list(o)
    n = sum(len(v) for v in tasks.PRICES.values()) * len(tasks.SEEDS)
    assert len(full) == n + len(tasks.ORACLE) * len(tasks.SEEDS)
    assert len({m.key(t) for t in full}) == len(full)
    assert all(t["config"] == {} for t in full)
    _, o = m.parse(["rl_map.py", "out.json", "settings=base,wave", "seeds=1", "oracle=only", "iterations=3"])
    some = m.task_list(o)
    assert [(t["setting"], t["price"]) for t in some] == [x for x in tasks.ORACLE if x[0] in ("base", "wave")]
    assert all(t["oracle"] and t["seed"] == 1 and t["config"] == {"iterations": 3} for t in some)
    _, o = m.parse(["rl_map.py", "out.json", "settings=allocation", "oracle=no", "seasons=256"])
    alloc = m.task_list(o)
    assert {t["setting"] for t in alloc} == set(tasks.ALLOC) and not any(t["oracle"] for t in alloc)
    assert all(t["config"] == {"seasons": 256} for t in alloc)
    for bad in (["rl_map.py"], ["rl_map.py", "out.json", "colour=red"], ["rl_map.py", "out.json", "oracle=maybe"],
                ["rl_map.py", "out.json", "settings=nowhere"]):
        with pytest.raises(SystemExit):
            m.task_list(m.parse(bad)[1])


@pytest.mark.parametrize("setting", ["base", "wave"])
def test_rl_task_end_to_end(setting):
    """One tiny task, as the cluster script runs it: the result's key matches the task's (resume),
    and the saved weights are the policy that was scored on the test bank."""
    m = _rl_map()
    price = tasks.PRICES[setting][2]
    cfg = {"iterations": 1, "seasons": 4, "minibatch": 4, "hidden": 8, "eval_every": 1, "eval_reps": 1}
    task = {"setting": setting, "price": price, "seed": 0, "oracle": setting == "wave", "config": cfg, "reps": 1}
    res = tasks.rl_task(task)
    assert m.key(res) == m.key(task)
    _, valid, test, eval_seed, M = tasks.banks(setting, 0)
    assert len(res["valid"]["sim_inf"]) == valid.shape[0] == tasks.N_VALID
    assert len(res["test"]["sim_inf"]) == test.shape[0] == 100
    assert res["best_iteration"] in (0, 1) and res["seconds"]["total"] > 0
    assert json.loads(json.dumps(res))["config"]["iterations"] == 1  # what the script writes
    net = agent.make_net(res["kind"], M, res["oracle"], 8)
    ppo.weights_from_json(net, res["weights"])
    inf, tests_ = ppo.evaluate(net, test, 1, np.random.default_rng([eval_seed, 1]), res["oracle"])
    assert np.allclose(inf, res["test"]["sim_inf"], rtol=1e-6, atol=0)
    assert np.allclose(tests_, res["test"]["sim_tests"], rtol=1e-6, atol=0)


def test_rl_task_is_deterministic_given_its_seed():
    """A task run twice gives the same policy and scores: its starting weights come from its seed
    (PyTorch seeds each new process at random), and so does everything after. Another seed starts
    from other weights."""
    cfg = {"iterations": 1, "seasons": 4, "minibatch": 4, "hidden": 8, "eval_every": 1, "eval_reps": 1}
    task = {"setting": "base", "price": tasks.PRICES["base"][2], "seed": 0, "config": cfg, "reps": 1}
    torch.manual_seed(123)
    a = tasks.rl_task(task)
    torch.manual_seed(456)  # whatever state the process is in
    b = tasks.rl_task(task)
    assert a["weights"] == b["weights"]
    assert a["test"] == b["test"] and a["valid"] == b["valid"] and a["best_valid_loss"] == b["best_valid_loss"]
    c = tasks.rl_task({**task, "seed": 1, "config": {**cfg, "iterations": 0}})
    first = agent.make_net("cadence", 1, False, 8)
    ppo.weights_from_json(first, a["weights"])
    other = agent.make_net("cadence", 1, False, 8)
    ppo.weights_from_json(other, c["weights"])
    assert not torch.equal(first.a_in.weight, other.a_in.weight)


def test_rl_task_warm_start():
    """With the warm start, an allocation task first imitates Stage 1's fixed schedule at its price,
    and PPO keeps the imitation's scale of returns; a cadence task refuses it."""
    cfg = {"iterations": 1, "seasons": 4, "minibatch": 4, "hidden": 8, "eval_every": 1, "eval_reps": 1,
           "warm_start": True, "bc_seasons": 4, "bc_steps": 3}
    res = tasks.rl_task({"setting": "wave", "price": 0.04, "seed": 0, "config": cfg, "reps": 1})
    pop = tasks.banks("wave", 0)[1].population[0]
    assert res["warm_start"]["actions"] == warmstart.schedule_actions(warmstart.fixed_schedule("wave", 0.04), pop).tolist()
    assert res["config"]["warm_start"] and res["value_scale"] == res["warm_start"]["value_scale"]
    with pytest.raises(ValueError):
        tasks.rl_task({"setting": "base", "price": tasks.PRICES["base"][2], "seed": 0, "config": cfg, "reps": 1})


def _stand_in_task(t):
    """A quick stand-in for ``tasks.rl_task`` (module level, so worker processes can load it)."""
    import time

    start = time.time()
    time.sleep(0.4 if t["setting"] in tasks.ALLOC else 0.1)
    if t["setting"] == "base" and t["seed"] == 1:
        raise RuntimeError("a failing task")
    return {**t, "best_iteration": 0, "seconds": {"total": time.time() - start}, "max_rss_mb": 0.0,
            "start": start, "end": time.time()}


def test_cluster_scheduler_bounds_allocation_tasks_and_survives_failures(monkeypatch):
    m = _rl_map()
    monkeypatch.setattr(m, "rl_task", _stand_in_task)
    _, o = m.parse(["rl_map.py", "out.json", "settings=base,wave", "seeds=0,1", "oracle=no"])
    todo = m.task_list(o)
    todo = [t for t in todo if t["price"] in (tasks.PRICES["base"][0], tasks.PRICES["wave"][0], tasks.PRICES["wave"][1])]
    got, failed = [], []
    m.run(todo, 3, 1, got.append, lambda t, tb: failed.append((t, tb)))
    assert sorted(m.key(r) for r in got) == sorted(m.key(t) for t in todo if not (t["setting"] == "base" and t["seed"] == 1))
    assert len(failed) == 1 and "a failing task" in failed[0][1]
    alloc = sorted((r["start"], r["end"]) for r in got if r["setting"] in tasks.ALLOC)
    assert len(alloc) == 4 and all(b[0] >= a[1] - 0.05 for a, b in zip(alloc, alloc[1:]))  # one at a time
    for workers, mem in ((62, 128.0), (62, 256.0), (8, 32.0), (4, 7.0)):
        k = m.default_alloc_workers(workers, mem)
        assert 1 <= k <= workers
        if k > 1:  # the mix fits in 80% of the memory at the per-task peaks
            assert k * m.TASK_GB["allocation"] + (workers - k) * m.TASK_GB["single"] <= 0.8 * mem
