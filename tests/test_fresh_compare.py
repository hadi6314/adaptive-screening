"""Part 3's comparison (``voa.rl.frozen``, ``scripts/fresh_compare.py``) on synthetic data with known
answers. No PyTorch, no simulator."""

import csv
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from voa.regimemap import at_spend
from voa.rl import frozen
from voa.rl.compare import compare
from voa.rl.settings import ALLOC, PRICES, SEEDS, SINGLE

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _class(rng, P=7, S=60, scale=1.0, shift=0.0):
    t = np.linspace(2.0, 30.0, P)[:, None] * (1 + 0.02 * rng.standard_normal((P, S)))
    e = np.exp(0.3 * rng.standard_normal(S))
    i = scale * 0.3 * np.exp(-t / 8.0) * e + shift
    return i, t


def test_mixture_reproduces_the_hull_on_its_own_bank():
    rng = np.random.default_rng(1)
    inf, tests = _class(rng)
    x, y = tests.mean(1), inf.mean(1)
    for b in np.concatenate([np.linspace(x.min(), x.max(), 23), x]):  # hull points included
        m = frozen.mixture(inf, tests, b)
        i_b, T = frozen.read(m, inf, tests)
        assert i_b == pytest.approx(float(at_spend(x, y, b)), rel=1e-12, abs=1e-15)
        assert T == pytest.approx(b, rel=1e-12)
    assert frozen.mixture(inf, tests, x.min() - 0.1) is None and frozen.mixture(inf, tests, x.max() + 0.1) is None
    assert np.isnan(frozen.read(None, inf, tests)[0])


def test_moved_to_the_spend_along_the_fitted_slope():
    """A score bank whose spends are tau higher: the reading moves infections back by slope x tau."""
    rng = np.random.default_rng(2)
    inf, tests = _class(rng)
    b, tau = 9.3, 0.4
    m = frozen.mixture(inf, tests, b)
    assert m.slope < 0 and 0 < m.phi < 1
    i_b, T = frozen.read(m, inf, tests + tau)
    assert T == pytest.approx(b + tau) and i_b == pytest.approx(float(at_spend(tests.mean(1), inf.mean(1), b)) - m.slope * tau)


def test_compare_frozen_on_the_fit_bank_is_the_registered_estimate():
    rng = np.random.default_rng(3)
    base = _class(rng)
    cls = {"fixed": base, "known": (0.8 * base[0], base[1]), "rl": (0.9 * base[0], base[1] * 1.01)}
    spends = [4.0, 6.5, 12.0]
    reg = compare(cls, spends, pairs=(("rl", "known"),), n_boot=50)
    fro = frozen.compare_frozen(cls, cls, spends, pairs=(("rl", "known"),), n_boot=50)
    for a, b in zip(reg, fro):
        for k in ("fixed_infections_per_1000", "rl_gain_over_fixed_per_1000", "rl_share_of_ceiling", "rl_ahead_of_known_per_1000"):
            assert b[k] == pytest.approx(a[k], rel=1e-10)
        assert b["rl_move_per_1000"] == pytest.approx(0.0, abs=1e-9)
    # a class against itself: no lead, in every resample
    same = frozen.compare_frozen({"fixed": base, "known": base, "twin": base}, {"fixed": base, "known": base, "twin": base},
                                 [8.0], pairs=(("twin", "fixed"),), n_boot=30)[0]
    assert same["twin_ahead_of_fixed_per_1000"] == 0 and same["twin_ahead_of_fixed_per_1000_hi95"] == 0


def test_frozen_mixtures_are_not_refitted_on_the_score_bank():
    """On the score bank the fit bank's policies are played, even where another pair would do better
    there."""
    rng = np.random.default_rng(4)
    inf, tests = _class(rng)
    score_inf = inf.copy()
    m = frozen.mixture(inf, tests, 10.0)
    others = [k for k in range(inf.shape[0]) if k not in (m.k1, m.k2)]
    score_inf[others] *= 0.1  # far better there, but not chosen
    i_b, _ = frozen.read(m, score_inf, tests)
    assert i_b == pytest.approx(float(at_spend(tests.mean(1), inf.mean(1), 10.0)))


def test_verdicts():
    assert frozen.verdict(1.0, 0.5, 2.0) == "ahead" and frozen.verdict(-1.0, -2.0, -0.1) == "behind"
    assert frozen.verdict(0.1, -0.2, 0.4) == "no clear difference"
    assert frozen.verdict(float("nan"), 0, 1) == "not made" and frozen.verdict(1.0, float("nan"), float("nan")) == "no interval"


# --- the script, end to end, on synthetic run files -------------------------------------------------

def _tests_of(price, cap=None):
    if cap is None:
        return 2.0 + 38.0 / (1.0 + price / 0.003)
    return cap / (1.0 + (price / 0.04) ** 1.5)


def _scores(price, factor, e, z, cap=None, spend_factor=1.0):
    t = _tests_of(price, cap) * spend_factor * (1 + 0.01 * z)
    scale = 8.0 if cap is None else 0.6 * cap
    i = factor * 0.3 * np.exp(-t / scale) * e
    return {"sim_inf": [float(v) for v in i], "sim_tests": [float(v) for v in t]}


FACTORS = {"fixed": 1.0, "known": 0.8, "day14": 0.9, "rule": 1.05, "rule_fixed_spend": 1.07, "rl": 0.88,
           "calendar": 1.0, "volume": 0.95}


def _write_inputs(tmp, S=100, fresh_spend_factor=1.0):
    rng = np.random.default_rng(7)
    e_old, z_old = np.exp(0.3 * rng.standard_normal(S)), rng.standard_normal(S)
    e_new, z_new = np.exp(0.3 * rng.standard_normal(S)), rng.standard_normal(S)
    reg_s = [2.5e-5 * 2 ** k for k in range(14)]
    half_s = [2.5e-5 * 2 ** (k + 0.5) for k in range(13)]
    reg_a = [0.00125 * 2 ** k for k in range(11)]
    half_a = [0.00125 * 2 ** (k + 0.5) for k in range(10)]
    cap = 2.0
    p7 = lambda q: float(f"{q:.7g}")  # noqa: E731
    files = {}

    def dump(name, payload):
        payload.setdefault("complete", True)
        path = tmp / name
        path.write_text(json.dumps(payload))
        files[name] = str(path)

    def single_classes(q, e, z, sf=1.0):
        return {theirs: _scores(q, FACTORS[ours], e, z, spend_factor=sf)
                for ours, theirs in (("fixed", "static"), ("known", "known"), ("day14", "learn14"))}

    def alloc_classes(q, e, z, sf=1.0):
        return {theirs: _scores(q, FACTORS[ours], e, z, cap, sf)
                for ours, theirs in (("fixed", "fixed"), ("known", "known"), ("day14", "learn14"),
                                     ("rule", "hotspot_when"), ("rule_fixed_spend", "hotspot"))}

    rule = [0.0001, 0.0003, 0.001, 5.0, 3.0, "confirmed", "daily"]
    for name, prices in (("regime_orig.json", reg_s), ("regime_half.json", half_s)):
        dump(name, {"results": [{"point": p, "price": p7(q), "classes": single_classes(q, e_old, z_old),
                                 "static_calendar_days": [0, 7, 14]} for p in SINGLE.values() for q in prices]})
    dump("rules.json", {"results": [{"point": p, "price": p7(q), "rule_class": _scores(q, FACTORS["rule"], e_old, z_old),
                                     "rule": {"params": rule}} for p in SINGLE.values() for q in reg_s]})
    sched = [[0, 1], [1, 0]]
    rules_a = {"hotspot": [0.0, 4.0, 1.0, 1.0, 1.0], "hotspot_when": [0.0, 4.0, 1.0, 1.0, 1.0]}
    for name, prices in (("alloc_orig.json", reg_a), ("alloc_half.json", half_a)):
        dump(name, {"results": [{"setting": s, "price": p7(q), "classes": alloc_classes(q, e_old, z_old),
                                 "season_capacity": [cap] * S, "schedules": {"fixed": sched}, "rules": rules_a}
                                for s in ALLOC.values() for q in prices]})
    reg_runs, ctl_runs, learned = [], [], {}
    for setting, prices in PRICES.items():
        c = None if setting in SINGLE else cap
        for q in prices:
            for seed in SEEDS:
                jitter = 1.0 + 0.002 * seed  # seed 0 is the best on validation
                v = _scores(q, FACTORS["rl"] * jitter, e_old, z_old, c)
                reg_runs.append({"setting": setting, "price": q, "seed": seed, "oracle": False, "valid": v,
                                 "test": _scores(q, FACTORS["rl"] * jitter, e_old, z_old, c)})
                learned.setdefault(setting, []).append(
                    {"price": q, "seed": seed, "fresh": _scores(q, FACTORS["rl"] * jitter, e_new, z_new, c, fresh_spend_factor)})
                for control in ("calendar", "volume"):
                    ctl_runs.append({"setting": setting, "price": q, "seed": seed, "oracle": False, "control": control,
                                     "valid": _scores(q, FACTORS[control] * jitter, e_old, z_old, c),
                                     "test": _scores(q, FACTORS[control] * jitter, e_old, z_old, c),
                                     "fresh": _scores(q, FACTORS[control] * jitter, e_new, z_new, c, fresh_spend_factor)})
    dump("rl.json", {"results": reg_runs})
    dump("controls.json", {"results": ctl_runs})
    fresh = []
    for p in SINGLE.values():
        for q in sorted(reg_s + half_s):
            cl = single_classes(q, e_new, z_new, fresh_spend_factor)
            cl["learn14_trained"] = cl.pop("learn14")
            cl["rule"] = _scores(q, FACTORS["rule"], e_new, z_new, spend_factor=fresh_spend_factor)
            fresh.append({"map": "regime", "point": p, "price": p7(q), "classes": cl, "static_calendar_days": [0, 7, 14],
                          "rule": rule})
    for s in ALLOC.values():
        for q in sorted(reg_a + half_a):
            cl = alloc_classes(q, e_new, z_new, fresh_spend_factor)
            cl["learn14_trained"] = cl.pop("learn14")
            fresh.append({"map": "allocation", "setting": s, "price": p7(q), "classes": cl, "schedules": {"fixed": sched},
                          "rules": rules_a})
    for setting, pol in learned.items():
        fresh.append({"map": "learned", "setting": setting, "price": 0.0, "policies": pol})
    import hashlib
    rl_sha = hashlib.sha256(open(files["rl.json"], "rb").read()).hexdigest()
    dump("fresh.json", {"results": fresh, "fresh_bank": {"master_seed": 8000000}, "inputs": {"rl.json": rl_sha}})
    menu = []
    for s in ALLOC.values():
        for q in sorted(reg_a + half_a):
            old = {k: _scores(q, f, e_old, z_old, cap) for k, f in
                   (("fixed", 0.98), ("known", 0.78), ("learn14", 0.88), ("learn14_trained", 0.89), ("rule", 1.02), ("rule_fixed", 1.04))}
            new = {k: _scores(q, f, e_new, z_new, cap, fresh_spend_factor) for k, f in
                   (("fixed", 0.98), ("known", 0.78), ("learn14_trained", 0.89), ("rule", 1.02), ("rule_fixed", 1.04))}
            menu.append({"setting": s, "price": p7(q), "classes": old, "fresh": new})
    dump("menu.json", {"results": menu})
    return files


def _run(tmp, files, boot=200):
    spec = importlib.util.spec_from_file_location("fresh_compare", ROOT / "scripts" / "fresh_compare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = tmp / "out"
    m.main(["fresh_compare.py", str(out), f"rl={files['rl.json']}", f"controls={files['controls.json']}",
            f"fresh={files['fresh.json']}", f"regime_map={files['regime_orig.json']},{files['regime_half.json']}",
            f"regime_map_rules={files['rules.json']}", f"allocation_map={files['alloc_orig.json']},{files['alloc_half.json']}",
            f"menu={files['menu.json']}", f"boot={boot}"])
    rows = {n: list(csv.DictReader(open(out / n))) for n in ("fresh_primary.csv", "fresh_equal_spend.csv", "menu_equal_spend.csv")}
    return rows, json.load(open(out / "fresh_checks.json"))


def test_fresh_compare_end_to_end(tmp_path):
    files = _write_inputs(tmp_path)
    rows, checks = _run(tmp_path, files)
    prim = rows["fresh_primary.csv"]
    read = [r for r in prim if r["quantity"] != "controls' reading"]
    assert len(read) == 76 and len(prim) == 76 + 19
    assert all(not checks[f"{k}_mismatches"] for k in ("static_calendars", "schedules", "rules"))
    assert checks["learned_inputs_match"]
    by = {(r["setting"], r["spend_level"], r["quantity"]): r for r in prim}
    # the learned class (0.88 of the fixed class's infections at every spend, the calendar-only control
    # 1.0, the volume-only 0.95, on every scenario): ahead of all three, and the reading follows
    for (s, lab, q), r in by.items():
        if q == "controls' reading":
            assert r["wording"] == "information, including the reports' contents", (s, lab)
        elif q != "learned share of the ceiling":
            assert r["wording"] == "ahead", (s, lab, q, r)
    # share of the ceiling: (1 - 0.88) / (1 - 0.8) where every class spends alike
    shares = [float(r["estimate"]) for r in read if r["quantity"] == "learned share of the ceiling"]
    assert np.allclose(shares, 0.6, atol=0.05)
    # the per-seed, refined-grid and Stage 1 test-bank rows are there for every setting
    eq = rows["fresh_equal_spend.csv"]
    for v in ("seed 0", "seed 1", "seed 2", "refined grid"):
        assert {r["setting"] for r in eq if r["variant"] == v} == set(SINGLE) | set(ALLOC)
    assert {r["setting"] for r in eq if r["bank"] == "stage1_test"} == set(SINGLE) | set(ALLOC)
    menu = rows["menu_equal_spend.csv"]
    assert {r["bank"] for r in menu} == {"stage1_test", "fresh"} and {r["setting"] for r in menu} == set(ALLOC)


def test_fresh_compare_reads_a_fresh_bank_like_the_old_one_when_they_agree(tmp_path):
    """Fresh scores drawn like the old ones (other scenarios, same model): the fresh estimates of a
    ratio that does not depend on the scenarios (the share of the ceiling) match the old bank's."""
    files = _write_inputs(tmp_path)
    rows, _ = _run(tmp_path, files, boot=50)
    eq = rows["fresh_equal_spend.csv"]
    old = {(r["setting"], r["spend_level"]): r for r in eq if r["bank"] == "stage1_test"}
    new = {(r["setting"], r["spend_level"]): r for r in eq if r["bank"] == "fresh" and r["variant"] == "validation-selected"}
    for k, r in new.items():
        if r["rl_share_of_ceiling"] and old[k]["rl_share_of_ceiling"]:
            assert float(r["rl_share_of_ceiling"]) == pytest.approx(float(old[k]["rl_share_of_ceiling"]), abs=0.05)


def test_fresh_compare_moves_spends_back(tmp_path):
    """Every class spends 3% more on the fresh bank: each reading is moved back along its own
    slope, so the shares stay close to the old bank's and every move is positive (fewer tests at
    the spend mean more infections)."""
    files = _write_inputs(tmp_path, fresh_spend_factor=1.03)
    rows, _ = _run(tmp_path, files, boot=50)
    eq = [r for r in rows["fresh_equal_spend.csv"] if r["bank"] == "fresh" and r["variant"] == "validation-selected"]
    moves = [float(r["rl_move_per_1000"]) for r in eq if r["rl_move_per_1000"]]
    assert moves and all(m > 0 for m in moves)
    shares = [float(r["rl_share_of_ceiling"]) for r in eq if r["rl_share_of_ceiling"]]
    assert np.allclose(shares, 0.6, atol=0.08)
