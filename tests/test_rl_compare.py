"""Stage 2's comparison at equal spend (pure NumPy: runs without PyTorch)."""

import numpy as np
import pytest

from voa.regimemap import at_spend
from voa.rl import compare as C


def _class(tests, inf, S=50, noise=0.0, seed=0):
    """A class of policies whose average points are (tests[k], inf[k]), with per-scenario noise."""
    rng = np.random.default_rng(seed)
    t = np.asarray(tests, float)[:, None] + noise * rng.standard_normal((len(tests), S))
    i = np.asarray(inf, float)[:, None] + noise * rng.standard_normal((len(tests), S))
    t -= t.mean(axis=1, keepdims=True) - np.asarray(tests, float)[:, None]  # exact means
    i -= i.mean(axis=1, keepdims=True) - np.asarray(inf, float)[:, None]
    return i, t


def test_known_gains_and_shares():
    tests = [2.0, 6.0, 10.0, 20.0]
    fixed = _class(tests, [0.30, 0.10, 0.05, 0.02], noise=0.01)
    shift = 0.004  # the learned class leaves 4 per 1,000 fewer infections at every spend
    rl = (fixed[0] - shift, fixed[1])
    known = (fixed[0] - 0.01, fixed[1])
    rows = C.compare({"fixed": fixed, "known": known, "rl": rl}, [4.0, 8.0, "full"], pairs=[("rl", "known")], n_boot=200)
    for r in rows:
        assert np.isclose(r["rl_gain_over_fixed_per_1000"], 4.0)
        assert np.isclose(r["rl_share_of_ceiling"], 0.4)
        assert np.isclose(r["rl_ahead_of_known_per_1000"], -6.0)
        assert np.isclose(r["known_share_of_ceiling"], 1.0)
        assert r["rl_gain_over_fixed_per_1000_lo95"] == pytest.approx(4.0) == r["rl_gain_over_fixed_per_1000_hi95"]
    assert np.isclose(rows[2]["tests_per_person"], 20.0)  # every class reaches 20 tests
    assert np.isclose(rows[0]["fixed_infections_per_1000"], 1000 * float(at_spend(tests, [0.30, 0.10, 0.05, 0.02], 4.0)))
    assert np.allclose([r["hull_gap_fixed"] for r in rows], [4.0, 4.0, 0.0])


def test_a_class_against_itself_and_full_spend():
    fixed = _class([1.0, 3.0, 9.0], [0.5, 0.2, 0.1], noise=0.02, seed=3)
    short = _class([1.0, 3.0, 7.5], [0.5, 0.2, 0.12], noise=0.02, seed=4)
    rows = C.compare({"fixed": fixed, "known": fixed, "same": fixed, "short": short}, ["full", 2.0], n_boot=300)
    full = rows[0]
    assert np.isclose(full["tests_per_person"], 7.5)  # the largest spend every class reaches
    assert full["same_gain_over_fixed_per_1000"] == 0.0 == full["same_gain_over_fixed_per_1000_lo95"]
    assert np.isnan(full["same_share_of_ceiling"])  # a ceiling of zero has no share
    assert full["tests_per_person_lo95"] <= 7.5 <= full["tests_per_person_hi95"]


def test_no_interval_where_resamples_miss_the_spend():
    S = 40
    rng = np.random.default_rng(1)
    t = np.vstack([np.full(S, 1.0), 5.0 + rng.standard_normal(S)])  # top point near 5, varies by resample
    i = np.vstack([np.full(S, 0.3), np.full(S, 0.1)])
    cls = {"fixed": (i, t), "known": (i - 0.01, t)}
    edge = float(t[1].mean())
    r = C.compare(cls, [edge, 3.0], n_boot=400)
    assert np.isfinite(r[0]["fixed_infections_per_1000"]) and np.isnan(r[0]["fixed_infections_per_1000_lo95"])
    assert np.isfinite(r[1]["fixed_infections_per_1000_lo95"])
    out = C.compare(cls, [6.0 + float(t[1].max())], n_boot=50)[0]
    assert np.isnan(out["fixed_infections_per_1000"]) and np.isnan(out["fixed_infections_per_1000_lo95"])


def test_mismatched_scenarios_are_refused():
    a = _class([1.0, 2.0], [0.2, 0.1], S=10)
    b = _class([1.0, 2.0], [0.2, 0.1], S=12)
    with pytest.raises(ValueError):
        C.compare({"fixed": a, "known": b}, [1.5])


def _result(setting, price, seed, valid_loss_target, oracle=False, S=5):
    inf = np.full(S, valid_loss_target - price * 2.0)
    return {"setting": setting, "price": price, "seed": seed, "oracle": oracle,
            "valid": {"sim_inf": list(inf), "sim_tests": [2.0] * S},
            "test": {"sim_inf": [0.1 * (seed + 1)] * S, "sim_tests": [2.0] * S}}


def test_selection_by_validation():
    rs = [_result("base", 0.01, 0, 0.30), _result("base", 0.01, 1, 0.25), _result("base", 0.01, 2, 0.25),
          _result("base", 0.02, 0, 0.20), _result("base", 0.02, 1, 0.40), _result("base", 0.02, 0, 0.10, oracle=True),
          _result("wave", 0.01, 0, 0.01)]
    chosen = C.select_by_validation(rs, "base")
    assert [(r["price"], r["seed"]) for r in chosen] == [(0.01, 1), (0.02, 0)]  # tie at 0.25: lowest seed
    assert np.isclose(C.valid_loss(chosen[0]), 0.25)
    assert [(r["price"], r["seed"]) for r in C.select_by_validation(rs, "base", seed=1)] == [(0.01, 1), (0.02, 1)]
    assert [r["seed"] for r in C.select_by_validation(rs, "base", oracle=True)] == [0]
    inf, tests = C.class_arrays(chosen)
    assert inf.shape == tests.shape == (2, 5) and np.allclose(inf[:, 0], [0.2, 0.1])


def test_hull_gap():
    i, t = _class([0.0, 2.0, 5.0], [0.3, 0.1, 0.05])
    assert C.hull_gap(i, t, 1.0) == 2.0 and C.hull_gap(i, t, 2.0) == 0.0 and C.hull_gap(i, t, 4.0) == 3.0
    assert C.hull_gap(i, t, 0.0) == 0.0 and np.isnan(C.hull_gap(i, t, 5.5))


def test_one_policy_at_its_own_spend():
    tests = [2.0, 6.0, 10.0]
    fixed = _class(tests, [0.30, 0.10, 0.05], noise=0.01, seed=7)
    known = (fixed[0] - 0.02, fixed[1])
    point = (fixed[0][1] - 0.005, fixed[1][1])  # 5 per 1,000 below the fixed policy at 6 tests
    out = C.at_own_spend(point, {"fixed": fixed, "known": known}, n_boot=200)
    assert np.isclose(out["tests_per_person"], 6.0)
    assert np.isclose(out["gain_over_ref_per_1000"], 5.0) and np.isclose(out["share_of_ceiling"], 0.25)
    assert np.isclose(out["ahead_of_known_per_1000"], -15.0)
    assert out["gain_over_ref_per_1000_lo95"] <= 5.0 <= out["gain_over_ref_per_1000_hi95"]


def _load_script(name):
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_comparison_script_end_to_end(tmp_path, monkeypatch):
    """Synthetic Stage 1 and Stage 2 files with straight frontiers, so every answer is known: the
    chosen learned class leaves 2 per 1,000 fewer infections than the fixed class at any spend it
    reaches, the other seed 1, the oracle 4; the ceiling is 5; the rule leaves 1 more than fixed."""
    import csv
    import json

    from voa.rl.settings import PRICES

    S = 6
    f = lambda t: 0.45 - 0.01 * t  # noqa: E731  fixed class: infections fall linearly with tests
    g = lambda t: 0.6 - 0.1 * t  # noqa: E731

    def cls(t, inf):
        return {"sim_inf": [inf] * S, "sim_tests": [t] * S}

    rm_prices = [2.5e-5 * 2 ** k for k in range(14)]
    t_single = {p: 40 * 0.75 ** k for k, p in enumerate(rm_prices)}
    rm = {"complete": True, "results": [
        {"point": "p000", "price": p, "classes": {"static": cls(t, f(t)), "known": cls(t, f(t) - 0.005),
                                                  "learn14": cls(t, f(t) - 0.004), "rule": cls(t, f(t) + 0.002)}}
        for p, t in t_single.items()]}
    rr = {"complete": True, "results": [{"point": "p000", "price": p, "rule_class": cls(t, f(t) + 0.001)}
                                        for p, t in t_single.items()]}
    am_prices = [0.00125 * 2 ** k for k in range(11)]
    t_alloc = {p: 0.7 ** k for k, p in enumerate(am_prices)}
    am = {"complete": True, "results": [
        {"setting": "a00", "price": p, "season_capacity": [1.0] * S,
         "classes": {"fixed": cls(t, g(t)), "known": cls(t, g(t) - 0.005), "learn14": cls(t, g(t) - 0.004),
                     "hotspot": cls(t, g(t) + 0.002), "hotspot_when": cls(t, g(t) + 0.001)}}
        for p, t in t_alloc.items()]}

    def rl(setting, price, seed, t, inf, valid, oracle=False):
        return {"setting": setting, "price": price, "seed": seed, "oracle": oracle, "config": {"iterations": 7},
                "best_iteration": 3, "valid": {"sim_inf": [valid - price * 1.0] * S, "sim_tests": [1.0] * S},
                "test": {"sim_inf": [inf] * S, "sim_tests": [t] * S}, "seconds": {"total": 1.0}}

    results = []
    for seed, shift, valid in ((0, 0.002, 0.1), (1, 0.001, 0.2)):
        results += [rl("base", p, seed, t_single[p], f(t_single[p]) - shift, valid) for p in PRICES["base"]]
        for k, p in enumerate(PRICES["independent_half"]):
            t = 0.8 ** k
            results.append(rl("independent_half", p, seed, t, g(t) - 0.003 * (1 + seed), valid))
    results.append(rl("base", 0.0016, 0, t_single[0.0016], f(t_single[0.0016]) - 0.004, 0.1, oracle=True))
    paths = {}
    for name, d in (("rl", {"complete": True, "results": results}), ("rm", rm), ("rr", rr), ("am", am)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(d))
    out = tmp_path / "out"
    m = _load_script("rl_compare")
    monkeypatch.setattr("sys.argv", ["rl_compare.py", str(out), f"rl={paths['rl']}", f"regime_map={paths['rm']}",
                                     f"regime_map_rules={paths['rr']}", f"allocation_map={paths['am']}", "boot=50"])
    m.main()
    read = lambda name: list(csv.DictReader(open(out / name)))  # noqa: E731
    pol = read("rl_map.csv")
    assert len(pol) == len(results)
    assert {(r["setting"], r["seed"]) for r in pol if r["selected"] == "True"} == {("base", "0"), ("independent_half", "0")}
    eq = read("rl_equal_spend.csv")
    main = {(r["setting"], r["spend_level"]): r for r in eq if r["class_rl"] == "validation-selected"}
    rl_t = [t_single[p] for p in PRICES["base"]]
    for s in (4.0, 6.0, 8.0):
        r = main[("base", str(s))]
        assert min(rl_t) <= s <= max(rl_t)
        assert float(r["rl_gain_over_fixed_per_1000"]) == pytest.approx(2.0)
        assert float(r["rl_share_of_ceiling"]) == pytest.approx(0.4)
        assert float(r["rl_ahead_of_rule_per_1000"]) == pytest.approx(3.0)
        assert float(r["rule_stage1_gain_over_fixed_per_1000"]) == pytest.approx(-2.0)
        assert r["primary"] == "True"
    assert main[("base", "16.0")]["rl_gain_over_fixed_per_1000"] == "" and main[("base", "16.0")]["primary"] == "False"
    seed1 = [r for r in eq if r["class_rl"] == "seed 1" and r["setting"] == "base" and r["spend_level"] == "6.0"]
    assert float(seed1[0]["rl_gain_over_fixed_per_1000"]) == pytest.approx(1.0)
    for lab in ("50% of capacity", "75% of capacity", "full budget"):
        r = main[("independent_half", lab)]
        assert float(r["rl_gain_over_fixed_per_1000"]) == pytest.approx(3.0)
        assert float(r["rl_ahead_of_rule_per_1000"]) == pytest.approx(4.0)  # the switching rule: +1
    assert float(main[("independent_half", "50% of capacity")]["tests_per_person"]) == pytest.approx(0.5)
    assert float(main[("independent_half", "full budget")]["tests_per_person"]) == pytest.approx(1.0)
    assert main[("independent_half", "25% of capacity")]["rl_gain_over_fixed_per_1000"] == ""  # below its frontier
    orc = {(r["setting"], r["oracle"]): r for r in read("rl_oracle_check.csv")}
    assert float(orc[("base", "True")]["gain_over_ref_per_1000"]) == pytest.approx(4.0)
    assert float(orc[("base", "True")]["share_of_ceiling"]) == pytest.approx(0.8)
    assert float(orc[("base", "False")]["gain_over_ref_per_1000"]) == pytest.approx(2.0)
