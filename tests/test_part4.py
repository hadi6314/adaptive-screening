"""Part 4 of the pre-registration (``voa.part4``, ``voa.rl.part4``, ``scripts/part4_*.py``).

Nothing here scores a class on Part 4's fresh banks: the banks are only built, to check that they are new seasons of
the right design; every task runs on stand-in banks (``part4.STANDIN_SEED``) with tiny budgets.
"""

import csv
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from voa import allocmap, capacity, freshbank, part4
from voa import policies as P
from voa.fastsim import simulate
from voa.meanfield import simulate_mf
from voa.rl.settings import ALLOC, PRICES, SEEDS, SINGLE

ROOT = pathlib.Path(__file__).resolve().parents[1]
SI = part4.STANDIN_SEED
TINY = {"iterations": 1, "seasons": 4, "minibatch": 4, "hidden": 8, "eval_every": 1, "eval_reps": 1,
        "bc_seasons": 4, "bc_steps": 3}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------- banks and budgets


@pytest.mark.parametrize("setting", ["base", "wave"])
def test_part4_fresh_banks_are_new_seasons(setting):
    """Part 4's fresh bank has its setting's design (days, operating days, populations) and none of the seasons of
    Part 3's fresh bank, Stage 1's test bank or the validation bank (built only; nothing is scored on it)."""
    kind, sid, spec = part4.stage2_setting(setting)
    new = part4.fresh_bank(setting, 5)
    assert new.shape[0] == 5 and part4.fresh_bank(setting).shape[0] == part4.N_FRESH4
    others = [freshbank.fresh_test_bank(sid), part4.stage1_banks(setting)[1]]
    make = freshbank.single_bank if kind == "cadence" else freshbank.alloc_bank
    others.append(make(spec, 5, 6_000_000))  # the validation bank's master seed (voa.rl.tasks.VALID_SEED)
    def season(b, i):  # a season's exogenous inputs
        return (b.beta[i], b.xi[i], b.E0[i], b.I0[i], b.capacity[i])

    for old in others:
        assert np.array_equal(new.operating, old.operating)
        assert np.array_equal(new.population[0], old.population[0])
        for i in range(new.shape[0]):
            assert not any(all(np.array_equal(x, y) for x, y in zip(season(new, i), season(old, j)))
                           for j in range(old.shape[0]))
    stand_in = part4.fresh_bank(setting, 5, SI)
    assert not np.allclose(stand_in.beta, new.beta)


def test_hard_budget_is_the_kit_stock():
    bank = part4.fresh_bank("wave", 4, SI)
    N = bank.population.sum(axis=1)
    hb = part4.hard_budget(bank, 0.7)
    assert np.array_equal(hb.kits, np.floor(0.7 * N).astype(hb.kits.dtype)) and hb.meta["hard_budget"] == 0.7
    assert part4.hard_budget(bank, None) is bank
    assert np.array_equal(part4.hard_budget(bank, 50.0).kits, bank.kits)  # never more than its own kits
    assert part4.kits_per_person(hb) <= 0.7


def test_budgets():
    for s in SINGLE:
        assert all(part4.budget(s, lv) == lv for lv in part4.HARD_BUDGETS[s])
    for s in ALLOC:
        test = part4.stage1_banks(s)[1]
        assert part4.budget(s, 0.5) == pytest.approx(0.5 * np.mean(allocmap.season_capacity(test)), rel=1e-12)
        assert part4.budget(s, "full") is None
    assert sum(len(v) for v in part4.HARD_BUDGETS.values()) == 19


def test_no_class_spends_more_than_its_budget():
    """Every kind of policy, asked to screen more than the budget allows, stops at it: in the simulator (in every
    season and replicate) and in mean field."""
    one = part4.hard_budget(part4.fresh_bank("base", 3, SI), 4.0)
    N1 = float(one.population[0].sum())
    rule = P.ThresholdCadence(0.0, 0.0, 0.0, floor=1, start=1)  # screens daily
    for pol in (P.fixed(1), rule, P.ScreeningDays(np.ones(one.shape[1], bool))):
        s = simulate(one.replicate(3), pol, np.random.default_rng(3))
        assert (s.screens / N1).max() <= 4.0 and (s.remaining_kits == 0).all()
    assert float(np.max(simulate_mf(one, np.ones((1, one.shape[1]), bool)).screens / N1)) <= 4.0 + 1e-9  # reals
    many = part4.hard_budget(part4.fresh_bank("wave", 3, SI), 0.6)
    N = float(many.population[0].sum())
    S, T, M = many.shape
    with capacity.scale("preseason"):
        for pol in (P.Hotspot(fraction=1.0), P.HotspotWhen(0.5, 2.0, 1.0, 1.0, 0.5, 1.0, 0.0),
                    P.SiteVolumes(np.full((T, M), 1e9))):
            s = simulate(many.replicate(2), pol, np.random.default_rng(4))
            assert (s.screens / N).max() <= 0.6
    torch = pytest.importorskip("torch")
    from voa.rl.agent import LearnedPolicy, make_net

    torch.manual_seed(0)
    for bank, net in ((one, make_net("cadence", 1, False, 8)), (many, make_net("allocation", M, False, 8))):
        s = simulate(bank.replicate(2), LearnedPolicy(net, mode="greedy"), np.random.default_rng(5))
        assert (s.screens / float(bank.population[0].sum())).max() <= part4.kits_per_person(bank)


# ------------------------------------------------------------------------------------------- the comparison


def test_compare_hard_known_answer():
    rng = np.random.default_rng(2)
    S = 200
    e = np.exp(0.3 * rng.standard_normal(S))
    t = np.full(S, 4.0)
    score = {"fixed": (0.010 * e, t), "known": (0.006 * e, t), "rl": (0.008 * e, t), "rule": (0.0105 * e, t)}
    row = part4.compare_hard(score, pairs=(("rl", "rule"),), n_boot=300)
    assert row["rl_gain_over_fixed_per_1000"] == pytest.approx(2.0 * e.mean(), rel=1e-12)
    assert row["rl_share_of_ceiling"] == pytest.approx(0.5, rel=1e-12)
    assert row["rl_ahead_of_rule_per_1000"] == pytest.approx(2.5 * e.mean(), rel=1e-12)
    assert part4.verdict(row["rl_gain_over_fixed_per_1000"], row["rl_gain_over_fixed_per_1000_lo95"],
                         row["rl_gain_over_fixed_per_1000_hi95"]) == "ahead"
    assert row["rl_tests_per_person"] == 4.0
    same = part4.compare_hard({"fixed": (0.01 * e, t), "known": (0.006 * e, t), "rl": (0.01 * e, t)}, n_boot=100)
    assert part4.verdict(same["rl_gain_over_fixed_per_1000"], same["rl_gain_over_fixed_per_1000_lo95"],
                         same["rl_gain_over_fixed_per_1000_hi95"]) == "no clear difference"
    with pytest.raises(ValueError):
        part4.compare_hard({"fixed": (e, t), "rl": (e[:10], t[:10])})


# ------------------------------------------------------------------------------------------- the job scripts


def test_task_lists():
    pytest.importorskip("torch")
    learned, classes = _script("part4_learned"), _script("part4_classes")
    _, o = learned.parse(["x", "out.json", "part=capacity"])
    cap = learned.task_list(o)
    assert len(cap) == 216 and len({learned.key(t) for t in cap}) == 216
    assert sum(t["control"] is None for t in cap) == 72 and all(t["setting"] in ALLOC for t in cap)
    assert {t["price"] for t in cap if t["setting"] == "wave"} == set(PRICES["wave"])
    assert all("fresh_seed" not in t and "n_fresh" not in t and t["config"] == {} for t in cap)
    _, o = learned.parse(["x", "out.json", "part=capacity", "registered=r.json", "actors=learned"])
    assert len(learned.task_list(o)) == 72 + 4
    _, o = learned.parse(["x", "out.json", "part=hard_budget"])
    hard = learned.task_list(o)
    assert len(hard) == 57 and len({learned.key(t) for t in hard}) == 57
    _, o = learned.parse(["x", "out.json", "part=hard_budget", f"fresh_seed={SI}", "n_fresh=3", "iterations=2"])
    assert all(t["fresh_seed"] == SI and t["n_fresh"] == 3 and t["config"] == {"iterations": 2}
               for t in learned.task_list(o))
    for bad in (["x", "o.json"], ["x", "o.json", "part=other"], ["x", "o.json", "part=capacity", "actors=oracle"],
                ["x", "o.json", "part=hard_budget", "registered=r.json"]):
        with pytest.raises(SystemExit):
            learned.parse(bad)
    _, o = classes.jobs.parse(["x", "out.json", "part=capacity"], "", {"part": "", "settings": "all",
                                                                         "n_fresh": part4.N_FRESH4, "n_train": 200,
                                                                         "rule_stride": 1, "fresh_seed": part4.FRESH4_SEED})
    cc = classes.task_list(o)
    assert len(cc) == 84 and len({classes.key(t) for t in cc}) == 84
    o["part"] = "hard_budget"
    hc = classes.task_list(o)
    assert len(hc) == 19 and len({classes.key(t) for t in hc}) == 19
    assert all(t["seed"] == (part4.ALLOC_SEED if t["setting"] in ALLOC else part4.REGIME_SEED) for t in hc)
    o["settings"] = "base,wave"
    assert {t["setting"] for t in classes.task_list(o)} == {"base", "wave"} and len(classes.task_list(o)) == 5
    _, o = learned.parse(["x", "out.json", "part=capacity", "settings=wave", "registered=r.json"])
    assert {t["setting"] for t in learned.task_list(o)} == {"wave"} and len(learned.task_list(o)) == 54 + 1
    with pytest.raises(SystemExit):
        learned.parse(["x", "out.json", "part=capacity", "settings=base"])


# ------------------------------------------------------------------------------------------- tiny tasks


def test_capacity_classes_task_tiny():
    r = part4.classes_task({"part": "capacity", "setting": "wave", "price": 0.04, "n_train": 8, "reps": 2,
                            "rule_reps": [1, 1], "seed": part4.ALLOC_SEED, "max_sweeps": 1, "known_random_starts": 0,
                            "n_fresh": 3, "fresh_seed": SI})
    assert r["capacity_scale"] == "preseason" and capacity.mode() == "season_max"
    assert set(r["classes"]) == {"fixed", "known", "learn14_trained", "hotspot", "hotspot_when"}
    assert set(r["test_classes"]) == {"hotspot", "hotspot_when"}
    assert len(r["classes"]["fixed"]["sim_inf"]) == 3 and len(r["test_classes"]["hotspot"]["sim_inf"]) == 100
    json.dumps(r)


@pytest.mark.parametrize("setting,level", [("base", 4.0), ("wave", 0.5)])
def test_hard_budget_classes_task_tiny(setting, level):
    r = part4.classes_task({"part": "hard_budget", "setting": setting, "level": level, "n_train": 8, "reps": 2,
                            "rule_reps": [1, 1], "seed": part4.REGIME_SEED, "family": "extended", "rule_stride": 500,
                            "max_sweeps": 1, "known_random_starts": 0, "n_fresh": 3, "fresh_seed": SI})
    b = r["budget_tests_per_person"]
    assert b == pytest.approx(part4.budget(setting, level), abs=1e-5)
    assert all(c["max_tests_per_person"] <= b for c in r["classes"].values())
    assert r["capacity_scale"] == ("preseason" if setting in ALLOC else "season_max")
    assert capacity.mode() == "season_max"
    with pytest.raises(ValueError):
        part4.classes_task({"part": "hard_budget", "setting": setting, "level": 99.0})
    json.dumps(r)


def test_learned_tasks_tiny(tmp_path):
    pytest.importorskip("torch")
    from voa.rl import part4 as rl4

    out = {}
    for control in (None, "volume"):
        r = rl4.learned_task({"part": "capacity", "setting": "wave", "price": 0.04, "seed": 0, "oracle": False,
                              "control": control, "config": TINY, "reps": 1, "n_fresh": 3, "fresh_seed": SI})
        assert r["capacity_scale"] == "preseason" and "fresh" not in r and len(r["fresh4"]["sim_inf"]) == 3
        assert len(r["test"]["sim_inf"]) == 100 and r["control"] == control
        out[control] = r
    assert capacity.mode() == "season_max"
    # the replay reads a run file as the registered one is written; it skips the controls
    run = tmp_path / "registered.json"
    run.write_text(json.dumps({"results": [out[None], out["volume"]]}))
    rep = rl4.learned_task({"part": "replay", "setting": "wave", "path": str(run), "reps": 1, "n_fresh": 2,
                            "fresh_seed": SI})
    assert len(rep["policies"]) == 1 and len(rep["policies"][0]["fresh4"]["sim_inf"]) == 2
    for setting, level in (("base", 4.0), ("wave", 0.5)):
        r = rl4.learned_task({"part": "hard_budget", "setting": setting, "level": level, "seed": 0, "config": TINY,
                              "reps": 1, "n_fresh": 3, "fresh_seed": SI, "n_train": 8})
        b = r["budget_tests_per_person"]
        assert r["price"] == 0.0 and ("warm_start" in r) == (setting in ALLOC)
        for bank in ("valid", "test", "fresh4"):
            assert max(r[bank]["sim_tests"]) <= b + 1e-6
    with pytest.raises(ValueError):
        rl4.learned_task({"part": "capacity", "setting": "base", "price": 0.0016, "seed": 0})
    assert capacity.mode() == "season_max"


# ------------------------------------------------------------------------------------------- the comparison script

ALLOC_REG = [0.00125 * 2 ** k for k in range(11)]
ALLOC_HALF = [0.00125 * 2 ** (k + 0.5) for k in range(10)]
CAP = 2.0
FACTORS = {"fixed": 1.0, "known": 0.8, "day14": 0.9, "rule": 1.05, "rule_fixed_spend": 1.07, "rl": 0.88,
           "calendar": 1.0, "volume": 0.95}


def _scores(price, factor, e, z, spend_factor=1.0):
    t = CAP / (1.0 + (price / 0.04) ** 1.5) * spend_factor * (1 + 0.01 * z)
    i = factor * 0.3 * np.exp(-t / (0.6 * CAP)) * e
    return {"sim_inf": [float(v) for v in i], "sim_tests": [float(v) for v in t]}


def _hard(factor, e, b):
    return {"sim_inf": [float(v) for v in factor * 0.01 * e], "sim_tests": [float(b)] * e.size,
            "max_tests_per_person": float(b)}


def _write_inputs(tmp, S=100, fresh_seed=part4.FRESH4_SEED):
    rng = np.random.default_rng(11)
    e_old, z_old = np.exp(0.3 * rng.standard_normal(S)), rng.standard_normal(S)
    e_new, z_new = np.exp(0.3 * rng.standard_normal(S)), rng.standard_normal(S)
    p7 = lambda q: float(f"{q:.7g}")  # noqa: E731
    files = {}
    head = {"fresh_bank": {"master_seed": fresh_seed, "seasons": part4.N_FRESH4}, "complete": True}

    def dump(name, payload):
        payload = {**head, **payload}
        (tmp / name).write_text(json.dumps(payload))
        files[name] = str(tmp / name)

    sched, rules = [[0, 1], [1, 0]], {"hotspot": [0.0, 4.0, 1.0, 1.0, 1.0], "hotspot_when": [0.0, 4.0, 1.0, 1.0, 1.0]}
    names = (("fixed", "fixed"), ("known", "known"), ("day14", "learn14"))
    for name, prices in (("alloc_orig.json", ALLOC_REG), ("alloc_half.json", ALLOC_HALF)):
        dump(name, {"results": [{"setting": sid, "price": p7(q),
                                 "classes": {th: _scores(q, FACTORS[us], e_old, z_old) for us, th in names},
                                 "season_capacity": [CAP] * S, "schedules": {"fixed": sched}, "rules": rules}
                                for sid in ALLOC.values() for q in prices]})
    cls = []
    for s, sid in ALLOC.items():
        for q in sorted(ALLOC_REG + ALLOC_HALF):
            c = {th: _scores(q, FACTORS[us], e_new, z_new) for us, th in (("fixed", "fixed"), ("known", "known"),
                                                                          ("day14", "learn14_trained"))}
            c.update({th: _scores(q, FACTORS[us], e_new, z_new) for us, th in (("rule", "hotspot_when"),
                                                                              ("rule_fixed_spend", "hotspot"))})
            test = {th: _scores(q, FACTORS[us], e_old, z_old) for us, th in (("rule", "hotspot_when"),
                                                                             ("rule_fixed_spend", "hotspot"))}
            when = rules["hotspot_when"] + ([0.5, 0.0] if q == ALLOC_REG[0] else [])  # a 7-parameter member
            cls.append({"part": "capacity", "setting": s, "stage1_id": sid, "price": p7(q), "classes": c,
                        "test_classes": test, "schedules": {"fixed": sched},
                        "rules": {"hotspot": [0.0, 4.0, 1.0, 1.0, 0.5], "hotspot_when": when}})
    dump("cap_classes.json", {"options": {"part": "capacity"}, "results": cls})
    runs = []
    for s in ALLOC:
        for q in PRICES[s]:
            for seed in SEEDS:
                j = 1.0 + 0.002 * seed  # seed 0 is the best on validation
                for actor in ("rl", "calendar", "volume"):
                    runs.append({"part": "capacity", "setting": s, "price": q, "seed": seed, "oracle": False,
                                 "control": None if actor == "rl" else actor,
                                 "valid": _scores(q, FACTORS[actor] * j, e_old, z_old),
                                 "test": _scores(q, FACTORS[actor] * j, e_old, z_old),
                                 "fresh4": _scores(q, FACTORS[actor] * j, e_new, z_new)})
    dump("cap_learned.json", {"options": {"part": "capacity"}, "results": runs})
    hard_cls, hard_rl = [], []
    for s, levels in part4.HARD_BUDGETS.items():
        for lv in levels:
            b = float(lv) if s in SINGLE else (2.0 if lv == "full" else 1.0)
            rule = {"rule": _hard(1.05, e_new, b)} if s in SINGLE else {
                "hotspot_when": _hard(1.05, e_new, b), "hotspot": _hard(1.07, e_new, b)}
            hard_cls.append({"part": "hard_budget", "setting": s, "stage1_id": (SINGLE | ALLOC)[s], "level": lv,
                             "budget_tests_per_person": b,
                             "classes": {"fixed": _hard(1.0, e_new, b), "known": _hard(0.8, e_new, b),
                                         "learn14_trained": _hard(0.95, e_new, b), **rule}})
            for seed in SEEDS:
                v = _hard(0.9 + 0.01 * seed, e_old, b)
                hard_rl.append({"part": "hard_budget", "setting": s, "level": lv, "seed": seed, "price": 0.0,
                                "oracle": False, "control": None, "valid": v,
                                "fresh4": _hard(0.9 + 0.01 * seed, e_new, b)})
    dump("hard_classes.json", {"options": {"part": "hard_budget"}, "results": hard_cls})
    dump("hard_learned.json", {"options": {"part": "hard_budget"}, "results": hard_rl})
    return files


def _compare(tmp, files, boot=200):
    m = _script("part4_compare")
    out = tmp / "out"
    m.main(["part4_compare.py", str(out), f"learned={files['cap_learned.json']},{files['hard_learned.json']}",
            f"classes={files['cap_classes.json']},{files['hard_classes.json']}",
            f"allocation_map={files['alloc_orig.json']},{files['alloc_half.json']}", f"boot={boot}"])
    rows = {n: list(csv.DictReader(open(out / n)))
            for n in ("part4_capacity_primary.csv", "part4_capacity_equal_spend.csv", "part4_hard_budget.csv")}
    return rows, json.load(open(out / "part4_checks.json"))


def test_part4_compare_end_to_end(tmp_path):
    files = _write_inputs(tmp_path)
    rows, checks = _compare(tmp_path, files)
    prim = rows["part4_capacity_primary.csv"]
    read = [r for r in prim if r["quantity"] != "controls' reading"]
    assert len(read) == 32 and len(prim) == 32 + 8
    for r in prim:  # the learned class: 0.88 of the fixed class, calendar-only 1.0, volume-only 0.95
        if r["quantity"] == "controls' reading":
            assert r["wording"] == "information, including the reports' contents"
        elif r["quantity"] != "learned share of the ceiling":
            assert r["wording"] == "ahead", r
    assert np.allclose([float(r["estimate"]) for r in read if r["quantity"] == "learned share of the ceiling"], 0.6,
                       atol=0.05)
    eq = rows["part4_capacity_equal_spend.csv"]
    for v in ("validation-selected", "seed 0", "seed 1", "seed 2", "fresh hull"):
        assert {r["setting"] for r in eq if r["variant"] == v} == set(ALLOC), v
    assert {r["setting"] for r in eq if r["bank"] == "stage1_test"} == set(ALLOC)
    hard = rows["part4_hard_budget.csv"]
    sel = [r for r in hard if r["variant"] == "validation-selected"]
    assert len(sel) == 19 and len(hard) == 19 * 4
    for r in sel:  # rl 0.9 (seed 0), fixed 1.0, known 0.8, rule 1.05
        assert r["learned_seed"] == "0" and float(r["rl_share_of_ceiling"]) == pytest.approx(0.5, rel=1e-9)
        assert r["rl_gain_over_fixed_per_1000_wording"] == "ahead" and r["rl_ahead_of_rule_per_1000_wording"] == "ahead"
    assert checks["fresh_bank_is_part4s"] and not checks["schedules_mismatches"] and not checks["over_budget"]
    assert all(v["hotspot"] for v in checks["rules_retuned"].values())  # the synthetic retuned rule differs
    when = {k: v["hotspot_when"] for k, v in checks["rules_retuned"].items()}
    assert sum(when.values()) == len(ALLOC) and all(when[f"{sid} {ALLOC_REG[0]:.7g}"] for sid in ALLOC.values())
    assert set(checks["season_capacity"]) == set(ALLOC)


def test_rule_of_another_family_counts_as_retuned():
    m = _script("part4_compare")
    assert m.differs([0.0, 4.0, 1.0, 1.0, 1.0], [0.0, 4.0, 1.0, 1.0, 1.0, 0.5, 0.0])
    assert m.differs([0.0, 4.0, 1.0], [0.0, 4.0, 1.5]) and not m.differs([0.0, 4.0, 1.0], [0.0, 4.0, 1.0])


def test_part4_compare_flags_stand_in_banks_and_overspending(tmp_path):
    files = _write_inputs(tmp_path, fresh_seed=SI)
    d = json.loads(pathlib.Path(files["hard_classes.json"]).read_text())
    d["results"][0]["classes"]["fixed"]["max_tests_per_person"] += 0.5
    pathlib.Path(files["hard_classes.json"]).write_text(json.dumps(d))
    _, checks = _compare(tmp_path, files, boot=50)
    assert not checks["fresh_bank_is_part4s"]
    assert checks["over_budget"] == [f"{d['results'][0]['setting']} {d['results'][0]['level']} fixed"]
