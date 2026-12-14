"""Part 3: scoring on the fresh test banks, and the new settings of the stylized check. No test
scores anything on a real fresh bank: stand-in banks take their place."""

import json

import numpy as np
import pytest

from voa import allocmap, freshbank, freshscores, regimemap
from voa.levers import Levers


def test_fresh_banks_share_the_maps_calendars():
    """A fresh bank is drawn like the Stage 1 banks: same days, operating days, populations (built
    only)."""
    for sid in ("p028", "a10"):
        fresh = freshbank.fresh_test_bank(sid)
        if sid.startswith("p"):
            test = regimemap.point_banks(regimemap.design()[0][sid])[1]
        else:
            test = allocmap.setting_banks(allocmap.design()[sid])[1]
        assert fresh.shape == test.shape
        assert np.array_equal(fresh.operating, test.operating)
        assert np.array_equal(fresh.population[0], test.population[0])
        assert not np.array_equal(fresh.beta, test.beta)


def test_regime_fresh_task(monkeypatch):
    lev = Levers(turnaround=4)
    stand_in = freshbank.single_bank(lev, 4, 99)
    monkeypatch.setattr(freshscores, "single_bank", lambda lev_, n, seed: stand_in)
    task = {"point": "p028", "levers": lev.__dict__, "price": 0.0032, "n_train": 8, "reps": 2, "rule_reps": [1, 1],
            "seed": 20261205, "family": "stage1", "rule_stride": 128}
    res = freshscores.regime_fresh_task(task)
    assert set(res["classes"]) == {"static", "known", "learn14_trained", "rule"}
    c = res["classes"]
    loss = {k: np.array(c[k]["mf_inf"]) + 0.0032 * np.array(c[k]["mf_tests"]) for k in ("static", "known", "learn14_trained")}
    assert np.all(loss["known"] <= np.minimum(loss["static"], loss["learn14_trained"]) + 1e-9)
    assert len(c["rule"]["sim_inf"]) == 4 and len(res["root_days"]) <= regimemap.LEARN_DAYS


def test_alloc_fresh_task(monkeypatch):
    setting = allocmap.AllocSetting("synchronized", 1.0)
    stand_in = allocmap.setting_banks(setting, 3, 2)[1]
    monkeypatch.setattr(freshscores, "alloc_bank", lambda s, n, seed: stand_in)
    monkeypatch.setattr(allocmap, "hotspot_weights", lambda: [(1.0, 2.0, 1.0, 0.0)])
    monkeypatch.setattr(allocmap, "FIXED_SPENDS", (0.5,))
    monkeypatch.setattr(allocmap, "SWITCHED_SPENDS", [(0.25, 1.0, 0.004)])
    task = {"setting": "a13", "spec": {"regime": "synchronized", "capacity_scale": 1.0, "lever": "none"}, "price": 0.04,
            "n_train": 3, "reps": 2, "rule_reps": [1, 1], "seed": 20261206, "max_sweeps": 2, "known_random_starts": 0}
    res = freshscores.alloc_fresh_task(task)
    assert set(res["classes"]) == {"fixed", "known", "learn14_trained", "hotspot", "hotspot_when"}
    c = res["classes"]
    loss = {k: np.array(c[k]["mf_inf"]) + 0.04 * np.array(c[k]["mf_tests"]) for k in ("fixed", "known", "learn14_trained")}
    assert np.all(loss["known"] <= np.minimum(loss["fixed"], loss["learn14_trained"]) + 1e-9)
    assert np.array(res["schedules"]["prefix"]).shape == (allocmap.LEARN_WEEKS, 10)


def test_learned_fresh_task(monkeypatch, tmp_path):
    """Each registered policy of a run file is played on the fresh bank exactly as ``ppo.evaluate``
    plays it; oracle and control policies are left out."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from voa.rl import agent, ppo, tasks

    stand_in = tasks._single_bank(tasks.resolve("base")[2], 3, 77)
    monkeypatch.setattr(tasks, "fresh_test_bank", lambda setting: stand_in)
    cfg = {"iterations": 1, "seasons": 4, "minibatch": 4, "hidden": 8, "eval_every": 1, "eval_reps": 1}
    runs = [tasks.rl_task({"setting": "base", "price": 0.0032, "seed": k, "config": cfg, "reps": 1}) for k in (0, 1)]
    runs.append({**runs[0], "control": "calendar"})
    path = tmp_path / "rl.json"
    path.write_text(json.dumps({"results": runs}))
    res = freshscores.learned_fresh_task({"path": str(path), "setting": "base", "reps": 2})
    assert len(res["policies"]) == 2
    for r, p in zip(runs[:2], res["policies"]):
        net = ppo.weights_from_json(agent.make_net("cadence", 1, False, 8), r["weights"])
        inf, _ = ppo.evaluate(net, stand_in, 2, np.random.default_rng([freshbank.FRESH_EVAL_SEED, 1]))
        assert np.allclose(inf, p["fresh"]["sim_inf"], rtol=1e-6, atol=0) and p["seed"] == r["seed"]


def test_random_points():
    pts = regimemap.random_points(32)
    assert list(pts) == [f"d{i:02d}" for i in range(32)] and regimemap.random_points(32) == pts
    c = np.array([p.centre for p in pts.values()])
    s = np.array([p.spread for p in pts.values()])
    assert c.min() >= 0.16 and c.max() <= 0.40 and s.min() >= 0 and s.max() <= 0.9
    for x, lo, width in ((c, 0.16, 0.24), (s, 0.0, 0.9)):  # one draw per stratum
        assert sorted(np.floor((x - lo) / width * 32).astype(int)) == list(range(32))
    surge = [p for p in pts.values() if p.surge_factor > 1]
    assert 15 <= len(surge) <= 23 and all(2.5 <= p.surge_factor <= 30 for p in surge)
    assert {p.turnaround for p in pts.values()} == {0, 1, 2, 3, 4}
    assert all(0.5 <= p.sensitivity <= 0.95 for p in pts.values())


def test_mf_frontier_task():
    """The draws' task is the mean-field part of the map's task, to the last bit (a point of a
    4-point design, not one of the 32 registered draws; small banks)."""
    lev = regimemap.random_points(4)["d01"]
    task = {"point": "d01", "levers": lev.__dict__, "price": 0.0016, "n_train": 6, "n_test": 3}
    res = regimemap.mf_frontier_task(task)
    ref = regimemap.frontier_task(dict(task, reps=1, rule_reps=[1, 1], seed=5, rule_stride=128))
    for c in ("static", "known", "learn14"):
        for k in ("mf_inf", "mf_tests", "mf_loss"):
            assert res["classes"][c][k] == ref["classes"][c][k], (c, k)
    for k in ("static_weekly_plan", "static_calendar_days", "static_train_mf_loss", "search"):
        assert res[k] == ref[k], k
    st, kn = res["classes"]["static"], res["classes"]["known"]
    ls = np.array(st["mf_inf"]) + 0.0016 * np.array(st["mf_tests"])
    lk = np.array(kn["mf_inf"]) + 0.0016 * np.array(kn["mf_tests"])
    assert np.all(lk <= ls + 1e-12) and res["seconds"]["total"] > 0
