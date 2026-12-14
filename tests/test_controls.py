"""Part 3 controls: actors that see only the calendar, or the calendar and the volumes tested, and
the fresh test banks. No test here scores a policy on a fresh bank: they stay untouched until the
registered runs."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from voa.rl import agent, features, ppo, tasks  # noqa: E402

POSITIVES = ("result_positives", "result_positivity", "confirmations_due", "week_positivity",
             "week_confirmations", "last_positivity")
VOLUMES = ("result_volume", "own_tests")


def _seen(control):
    site, glob = features.feature_masks(control)
    return ({f for f, m in zip(features.SITE_FEATURES, site) if m},
            {f for f, m in zip(features.GLOBAL_FEATURES, glob) if m})


def test_masks_hide_positives_and_volumes():
    """The calendar control sees neither positives nor volumes (own tests and kits track the roster
    on full screens); the volume control sees the volumes but no positives; the registered actor
    sees everything."""
    s_all, g_all = _seen(None)
    assert s_all == set(features.SITE_FEATURES) and g_all == set(features.GLOBAL_FEATURES)
    s_cal, g_cal = _seen("calendar")
    s_vol, g_vol = _seen("volume")
    for f in POSITIVES:
        assert f not in s_cal and f not in s_vol
    for f in VOLUMES:
        assert f not in s_cal and f in s_vol
    assert "kits" not in g_cal and "own_tests_total" not in g_cal
    assert {"kits", "own_tests_total"} <= g_vol
    assert s_cal < s_vol and g_cal < g_vol
    assert {"own_gap", "own_op_gap", "population_share"} <= s_cal and {"day", "operating", "capacity"} <= g_cal
    with pytest.raises(ValueError):
        features.feature_masks("telepathy")


def test_input_mask_layout():
    """The mask follows each network's input layout; the county code is always seen."""
    site, glob = features.feature_masks("calendar")
    m = agent.input_mask("cadence", 1, "calendar")
    assert m.shape == (features.N_SITE + features.N_GLOBAL,) and np.array_equal(m, np.concatenate([site, glob]))
    M = 10
    m = agent.input_mask("allocation", M, "volume")
    s, g = features.feature_masks("volume")
    assert m.shape == (2 * features.N_SITE + features.N_GLOBAL + M,)
    assert np.array_equal(m[:features.N_SITE], s) and np.array_equal(m[features.N_SITE:2 * features.N_SITE], s)
    assert np.array_equal(m[2 * features.N_SITE:2 * features.N_SITE + features.N_GLOBAL], g)
    assert np.all(m[-M:] == 1)
    assert agent.input_mask("cadence", 1, None) is None


def test_registered_networks_unchanged():
    """Without a control the networks hold no mask, so their state and saved weights are as
    registered; a control network starts from the same weights under the same seed."""
    for kind, M in (("cadence", 1), ("allocation", 10)):
        torch.manual_seed(3)
        plain = agent.make_net(kind, M, False, 16)
        torch.manual_seed(3)
        ctrl = agent.make_net(kind, M, False, 16, control="calendar")
        assert plain.obs_mask is None and "obs_mask" not in plain.state_dict()
        assert "obs_mask" in ctrl.state_dict() and ctrl.control == "calendar"
        for k, v in plain.state_dict().items():
            assert torch.equal(v, ctrl.state_dict()[k])
    with pytest.raises(ValueError):
        agent.make_net("cadence", 1, True, 16, control="volume")


@pytest.mark.parametrize("kind,M", [("cadence", 1), ("allocation", 4)])
@pytest.mark.parametrize("control", features.CONTROLS)
def test_actor_ignores_masked_features(kind, M, control):
    """Changing a masked feature changes nothing the actor does; the critic, used only in
    training, still sees it."""
    torch.manual_seed(0)
    net = agent.make_net(kind, M, False, 16, control=control)
    mask = agent.input_mask(kind, M, control)
    shape = (3, 5, mask.size) if kind == "cadence" else (3, 5, M, mask.size)
    rng = np.random.default_rng(1)
    X = torch.as_tensor(rng.normal(size=shape), dtype=torch.float32)
    noise = torch.as_tensor(rng.normal(size=shape) * (1 - mask), dtype=torch.float32)
    S_a = torch.zeros((5, 0)) if kind == "cadence" else torch.zeros((5, M, 0))
    w = agent.scenario_width(M)
    S_c = torch.zeros((5, w)) if kind == "cadence" else torch.zeros((5, M, w))
    a1, a2 = net.actor_seq(X, S_a), net.actor_seq(X + noise, S_a)
    for x, y in zip(a1 if isinstance(a1, tuple) else (a1,), a2 if isinstance(a2, tuple) else (a2,)):
        assert torch.allclose(x, y)
    assert not torch.allclose(net.critic_seq(X, S_c), net.critic_seq(X + noise, S_c))
    seen = torch.as_tensor(rng.normal(size=shape) * mask, dtype=torch.float32)
    b = net.actor_seq(X + seen, S_a)
    assert not torch.allclose(a1[0] if isinstance(a1, tuple) else a1, b[0] if isinstance(b, tuple) else b)


def test_control_weights_round_trip():
    """A control's saved weights carry its mask, and load into a network of the same control."""
    torch.manual_seed(2)
    net = agent.make_net("allocation", 10, False, 8, control="volume")
    w = json.loads(json.dumps(ppo.weights_to_json(net)))
    other = ppo.weights_from_json(agent.make_net("allocation", 10, False, 8, control="volume"), w)
    for k, v in net.state_dict().items():
        assert torch.equal(v, other.state_dict()[k])
    with pytest.raises(RuntimeError):  # a registered network has no mask to load
        ppo.weights_from_json(agent.make_net("allocation", 10, False, 8), w)


def test_control_task_end_to_end(monkeypatch):
    """A control task, as the cluster script runs it: the result names its control and its key
    matches the task's; the saved weights are the policy scored; the fresh-bank score is the
    same policy on the bank ``fresh_test_bank`` returns (here a stand-in, so the real one stays
    untouched)."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("rl_map", pathlib.Path(__file__).parents[1] / "scripts" / "rl_map.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    stand_in = tasks._single_bank(tasks.resolve("base")[2], 5, 424242)
    monkeypatch.setattr(tasks, "fresh_test_bank", lambda setting: stand_in)
    cfg = {"iterations": 1, "seasons": 4, "minibatch": 4, "hidden": 8, "eval_every": 1, "eval_reps": 1}
    task = {"setting": "base", "price": tasks.PRICES["base"][2], "seed": 0, "oracle": False, "control": "calendar",
            "fresh": True, "config": cfg, "reps": 1}
    res = tasks.rl_task(task)
    assert res["control"] == "calendar" and m.key(res) == m.key(task)
    net = ppo.weights_from_json(agent.make_net("cadence", 1, False, 8, control="calendar"), res["weights"])
    inf, tests_ = ppo.evaluate(net, stand_in, 1, np.random.default_rng([tasks.FRESH_EVAL_SEED, 1]))
    assert np.allclose(inf, res["fresh"]["sim_inf"], rtol=1e-6, atol=0)
    assert np.allclose(tests_, res["fresh"]["sim_tests"], rtol=1e-6, atol=0)


def test_controls_task_list():
    """controls= trains each control at every registered price and seed, and nothing else."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("rl_map", pathlib.Path(__file__).parents[1] / "scripts" / "rl_map.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    t = m.task_list(m.parse(["rl_map.py", "out.json", "controls=calendar,volume", "fresh=yes"])[1])
    n = sum(len(p) for p in tasks.PRICES.values()) * len(tasks.SEEDS)
    assert len(t) == 2 * n and len({m.key(x) for x in t}) == 2 * n
    assert all(x["fresh"] and not x["oracle"] and x["control"] in features.CONTROLS for x in t)
    plain = m.task_list(m.parse(["rl_map.py", "out.json"])[1])
    assert all("control" not in x and "fresh" not in x for x in plain)  # the registered run, as it was
    with pytest.raises(SystemExit):
        m.parse(["rl_map.py", "out.json", "controls=calendar,telepathy"])


def test_fresh_banks_are_new_seasons():
    """Each fresh bank holds N_FRESH seasons of its setting, none of them Stage 1's test seasons or
    the validation seasons (built only; nothing is scored on it here)."""
    for setting in ("base", "wave"):
        fresh = tasks.fresh_test_bank(setting)
        _, valid, test, _, _ = tasks.banks(setting, 0)
        assert fresh.shape[0] == tasks.N_FRESH and fresh.shape[1:] == test.shape[1:]
        for other in (test, valid):
            assert not np.array_equal(fresh.beta[:5], other.beta[:5])
        again = tasks.fresh_test_bank(setting)
        assert np.array_equal(again.beta, fresh.beta) and np.array_equal(again.E0, fresh.E0)
