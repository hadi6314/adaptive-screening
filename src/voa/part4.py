"""Part 4 of the pre-registration (``docs/stage2_preregistration.md``): the capacity scale known before the season,
and a hard per-season budget. Pure NumPy: the learned policies' side is ``voa.rl.part4``.

- **Part 4's fresh test banks** (``fresh_bank``): for each Stage 2 setting, ``N_FRESH4`` seasons drawn from the
  setting's design exactly as Part 3's fresh banks (``voa.freshbank``), from master seed ``FRESH4_SEED``, which no
  earlier bank uses (Stage 1's banks have their own seeds; training from 7,000,000, validation 6,000,000, Part 3's
  fresh banks 8,000,000; seeds are hashed from the master seed, ``scenario_factory.derive_seed``). Every class is
  simulated on them with the simulator seed ``FRESH4_EVAL_SEED`` and 16 replicates per scenario.
- **Part 4a, the capacity scale** (``capacity_classes_task``): Stage 1's county classes as Part 3 scored them
  (``freshscores.alloc_fresh_task``), on Part 4's fresh banks and under ``capacity.scale("preseason")``, so the
  hotspot rules are retuned with the scale known before the season; the rules are also scored on Stage 1's test
  bank, where the comparison fixes their mixtures.
- **Part 4b, a hard per-season budget** (``hard_budget``, ``budget``, ``hard_budget_classes_task``): a budget of b
  tests per person in every season is the season's kit stock, floor(b x population). Every class's tests on a day
  are limited by the kits left (``policies``, ``meanfield.simulate_mf``, the learned policies), and the simulator
  stops with an error on any day that would exceed them (``fastsim.simulate``), so no season spends more than b,
  whatever the class does. Every class is fitted at price 0 (infections only): the budget is the constraint.
- **The hard-budget comparison** (``compare_hard``): every class plays one policy, feasible in every season, so no
  mixture between prices is needed; differences are read on the fresh scenarios with a paired resample.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from . import allocmap, capacity, freshbank, regimemap
from . import policies as P
from .fastsim import simulate
from .infosearch import known_calendars
from .meanfield import mf_loss, simulate_mf
from .objective import PricedInfections
from .rl.frozen import _quantities, verdict  # noqa: F401  (verdict re-exported for the comparison script)
from .rl.settings import ALLOC, SINGLE

FRESH4_SEED, N_FRESH4, FRESH4_EVAL_SEED = 9_000_000, 100, 20261214
STANDIN_SEED = 1_234_567  # tests and smoke runs only: a stand-in for FRESH4_SEED
BOOT4_SEED, N_BOOT = 20261215, 2000
REGIME_SEED, ALLOC_SEED = 20261205, 20261206  # the maps' seeds (rule tuning, Stage 1's simulator streams)
EVAL_REPS = 16
# Part 4b's budgets: the registered primary spends, in tests per person per season; the county settings at 50% of
# capacity (``budget``: half the mean season capacity of Stage 1's test bank) and at the full budget (the registered
# kit stock and capacities, unchanged).
HARD_BUDGETS = {
    "base": (4.0, 6.0, 8.0),
    "turnaround4": (8.0, 12.0, 16.0),
    "sensitivity05": (4.0, 6.0, 8.0),
    "spread09": (6.0, 8.0),
    "independent_half": (0.5, "full"),
    "sparse_half": (0.5, "full"),
    "wave": (0.5, "full"),
    "sync": (0.5, "full"),
}


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def stage2_setting(setting: str):
    """(kind, Stage 1 id, the setting's Levers or AllocSetting), as ``voa.rl.tasks.resolve`` (without PyTorch)."""
    if setting in SINGLE:
        return "cadence", SINGLE[setting], regimemap.design()[0][SINGLE[setting]]
    if setting in ALLOC:
        return "allocation", ALLOC[setting], allocmap.design()[ALLOC[setting]]
    raise ValueError(f"unknown setting {setting}")


def fresh_bank(setting: str, n: int = N_FRESH4, master_seed: int = FRESH4_SEED):
    """Part 4's fresh test bank of a Stage 2 setting: the first ``n`` of its ``N_FRESH4`` seasons from
    ``FRESH4_SEED``. Tests and smoke runs use fewer seasons and a stand-in ``master_seed`` (``STANDIN_SEED``), so
    that nothing is scored on Part 4's fresh banks before the registered runs."""
    kind, _, spec = stage2_setting(setting)
    make = freshbank.single_bank if kind == "cadence" else freshbank.alloc_bank
    bank = make(spec, N_FRESH4, int(master_seed))
    return bank if n == N_FRESH4 else bank.take(np.arange(n))


def task_fresh_bank(task: dict, setting: str):
    """The fresh bank of a task: Part 4's, or in tests ``task["fresh_seed"]``'s, with ``task["n_fresh"]`` seasons."""
    return fresh_bank(setting, int(task.get("n_fresh", N_FRESH4)), int(task.get("fresh_seed", FRESH4_SEED)))


def stage1_banks(setting: str, n_train: int = 200, n_test: int = 100):
    """Stage 1's training and test banks of a Stage 2 setting, as the maps draw them."""
    kind, _, spec = stage2_setting(setting)
    if kind == "cadence":
        return regimemap.point_banks(spec, n_train, n_test)
    return allocmap.setting_banks(spec, n_train, n_test)


def budget(setting: str, level) -> float | None:
    """A hard budget in tests per person per season. One site: ``level`` itself. Counties: ``level`` times the mean
    season capacity of Stage 1's test bank (``allocmap.season_capacity``, the base of Part 3's "50% of capacity"),
    or None for ``"full"``: the registered kit stock and capacities, unchanged."""
    kind, _, spec = stage2_setting(setting)
    if kind == "cadence":
        return float(level)
    if level == "full":
        return None
    test = allocmap.setting_banks(spec)[1]
    return float(level) * float(np.mean(allocmap.season_capacity(test)))


def hard_budget(bank, b: float | None):
    """``bank`` with a hard per-season budget of ``b`` tests per person: each season's kit stock is floor(b x its
    population), never more than its own. ``b`` None: the bank unchanged."""
    if b is None:
        return bank
    n = bank.population.sum(axis=1).astype(float)
    kits = np.minimum(np.floor(float(b) * n + 1e-9).astype(bank.kits.dtype), bank.kits)
    return dataclasses.replace(bank, kits=kits, meta=dict(bank.meta, hard_budget=float(b)))


def kits_per_person(bank) -> float:
    """The bank's kit stock in tests per person (its largest over seasons): the budget that the kits enforce."""
    return float(np.max(bank.kits / bank.population.sum(axis=1)))


def _score(bank, policy, R: int, seed: int) -> dict:
    """A policy on every season of ``bank``, ``R`` replicates each, with the simulator seed ``[seed, 1]``: mean
    infections and tests per person per season, the largest tests per person of any season and replicate, and the
    share of season-replicates that used every kit."""
    S = bank.shape[0]
    N = float(bank.population[0].sum())
    s = simulate(bank.replicate(R), policy, np.random.default_rng([seed, 1]))
    tests = s.screens.reshape(S, R) / N
    return {"sim_inf": _r(s.infections.reshape(S, R).mean(1) / N), "sim_tests": _r(tests.mean(1)),
            "max_tests_per_person": float(tests.max()),
            "share_kits_used_up": float(np.mean(s.remaining_kits.reshape(S, R) == 0))}


# ----------------------------------------------------------------------------- Part 4a: the capacity scale


def capacity_classes_task(task: dict) -> dict:
    """Part 4a: Stage 1's classes at one county setting and price, with the capacity scale known before the season.
    task: setting (a key of ``ALLOC``), price, n_train, reps, rule_reps, seed (the map's), max_sweeps,
    known_random_starts, and n_fresh (default ``N_FRESH4``; fewer only in tests).

    As ``freshscores.alloc_fresh_task`` (Part 3), on Part 4's fresh bank, under ``capacity.scale("preseason")``: the
    fixed schedule (which uses only the day's capacity, so it is the map's) and the two hotspot rules refitted on
    Stage 1's training bank, the rules retuned with the pre-season scale; the day-14 class's first weeks fitted on the
    training bank; the scenario-known schedules searched on the fresh scenarios. Every class is scored on the fresh
    bank, and the two rules also on Stage 1's test bank, with the map's simulator streams, where the comparison fixes
    their mixtures."""
    t0 = time.time()
    setting = task["setting"]
    if setting not in ALLOC:
        raise ValueError("Part 4a's classes are the county settings'")
    with capacity.scale("preseason"):
        train, test = stage1_banks(setting, task["n_train"], 100)
        fresh = task_fresh_bank(task, setting)
        S, T, M = fresh.shape
        N = float(fresh.population[0].sum())
        price = float(task["price"])
        obj = PricedInfections(price, N)
        sweeps = int(task.get("max_sweeps", 40))
        n_rand = int(task.get("known_random_starts", 2))
        kseed = int(task["seed"]) + int(round(1e6 * price))
        sec = {}
        fixed = allocmap.fixed_schedule(train, obj, sweeps, starts=(1.0, 0.25))
        best_fixed, best_all, _ = allocmap.tune_rules(train, obj, task["seed"], reps=tuple(task["rule_reps"]))
        sec["fit_training"] = time.time() - t0
        prefix = allocmap.learn14_prefix(train, obj, fixed, kseed, n_rand, sweeps)
        sec["prefix_train"] = time.time() - t0 - sum(sec.values())
        unit = allocmap.unit_volumes(fresh)
        known, l_k, _ = allocmap.known_schedules(fresh, obj, fixed, kseed, n_random=n_rand, max_sweeps=sweeps)
        trained, l_t = allocmap.learn14_continue(fresh, obj, prefix, known, sweeps)
        l_f = allocmap._mf_scores(fresh, obj, np.broadcast_to(fixed, (S,) + fixed.shape)[None], unit)[0]
        pick = np.argmin(np.stack([l_k, l_t, l_f]), axis=0)  # any schedule is a scenario-known candidate
        known = np.stack([known, trained, np.broadcast_to(fixed, (S,) + fixed.shape)])[pick, np.arange(S)]
        sec["fresh_search"] = time.time() - t0 - sum(sec.values())
        R = int(task["reps"])
        res = {"part": "capacity", "map": "allocation", "setting": setting, "stage1_id": ALLOC[setting],
               "price": price, "capacity_scale": capacity.mode(), "classes": {}, "test_classes": {},
               "season_capacity": _r(allocmap.season_capacity(fresh)),
               "known_improved_by": {"learn14_trained": int(np.sum(pick == 1)), "fixed": int(np.sum(pick == 2))}}
        for name, sch in (("fixed", np.broadcast_to(fixed, (S,) + fixed.shape)), ("known", known),
                          ("learn14_trained", trained)):
            vol = allocmap.schedule_volumes(sch, unit)
            o = simulate_mf(fresh, volumes=vol)
            res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                    **_score(fresh, P.SiteVolumes(np.repeat(vol, R, axis=0)), R, FRESH4_EVAL_SEED)}
        for name, g in (("hotspot", best_fixed), ("hotspot_when", best_all)):
            res["classes"][name] = _score(fresh, allocmap.rule_policy(g), R, FRESH4_EVAL_SEED)
            res["test_classes"][name] = _score(test, allocmap.rule_policy(g), R, int(task["seed"]))
        res["schedules"] = {"fixed": fixed.tolist(), "prefix": prefix.tolist()}
        res["rules"] = {"hotspot": [float(x) for x in best_fixed], "hotspot_when": [float(x) for x in best_all]}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


# ----------------------------------------------------------------------------- Part 4b: a hard per-season budget


def hard_budget_fixed_schedule(setting: str, level, n_train: int = 200, max_sweeps: int = 40) -> np.ndarray:
    """The fixed county schedule of Part 4b at one budget: the map's search (``allocmap.fixed_schedule``, from the
    same starts as Part 3's refit) on Stage 1's training bank with the budget's kit stock, at price 0. Level indices
    of ``allocmap.LEVELS``, weeks x counties; the learned county policies of Part 4b imitate it before PPO."""
    train, _ = stage1_banks(setting, n_train, 100)
    train = hard_budget(train, budget(setting, level))
    obj = PricedInfections(0.0, float(train.population[0].sum()))
    return allocmap.fixed_schedule(train, obj, max_sweeps, starts=(1.0, 0.25))


def hard_budget_classes_task(task: dict) -> dict:
    """Part 4b: Stage 1's classes at one Stage 2 setting under one hard budget. task: setting, level (one of
    ``HARD_BUDGETS[setting]``), n_train, reps, rule_reps, seed (the map's); one site: family (the rule family,
    default "extended"); counties: max_sweeps, known_random_starts; tests only: n_fresh, rule_stride.

    Every class is fitted at price 0 with the budget's kit stock in force, by the code that fits it for Part 3
    (``freshscores``): on Stage 1's training bank, the static calendar or fixed schedule, the tuned rule (one site:
    the threshold rule over the extended family; counties: the hotspot rules with switched and with fixed spend),
    and the day-14 class's first two weeks; on each fresh scenario, the scenario-known calendar or schedule (with the
    fixed and day-14 ones as candidates). Every class is then scored on Part 4's fresh bank, with the same kit stock.
    The county classes run under ``capacity.scale("preseason")``."""
    t0 = time.time()
    setting, level = task["setting"], task["level"]
    if level not in HARD_BUDGETS[setting]:
        raise ValueError(f"{setting}: Part 4b's budgets are {HARD_BUDGETS[setting]}")
    kind, sid, _ = stage2_setting(setting)
    b = budget(setting, level)
    scale = "preseason" if kind == "allocation" else "season_max"  # one site: the two scales agree
    with capacity.scale(scale):
        train, test = stage1_banks(setting, task["n_train"], 100)
        train = hard_budget(train, b)
        fresh = hard_budget(task_fresh_bank(task, setting), b)
        S, T, M = fresh.shape
        N = float(fresh.population[0].sum())
        obj = PricedInfections(0.0, N)
        R = int(task["reps"])
        sec = {}
        res = {"part": "hard_budget", "map": "regime" if kind == "cadence" else "allocation", "setting": setting,
               "stage1_id": sid, "level": level, "budget_tests_per_person": kits_per_person(fresh), "price": 0.0,
               "capacity_scale": capacity.mode(), "classes": {}}
        if kind == "cadence":
            plan_w, cal_s = regimemap.static_calendar(train, obj, test.operating)
            grid = regimemap.threshold_grid(task.get("family", "extended"))[::int(task.get("rule_stride", 1))]
            rule, _ = regimemap.tune_rule(train, obj, task["seed"], reps=tuple(task["rule_reps"]), grid=grid)
            sec["fit_training"] = time.time() - t0
            root = regimemap.learn14_root(train, obj, plan_w, cal_s)
            sec["root_train"] = time.time() - t0 - sum(sec.values())
            k_cal, l_k = known_calendars(fresh, obj, plan_w, cal_s)
            cal_t = regimemap.learn14_continue(fresh, obj, root, k_cal)
            l_t = mf_loss(simulate_mf(fresh, cal_t), obj)
            l_s = mf_loss(simulate_mf(fresh, cal_s[None]), obj)
            pick = np.argmin(np.stack([l_k, l_t, l_s]), axis=0)  # any calendar is a scenario-known candidate
            k_cal = np.stack([k_cal, cal_t, np.tile(cal_s, (S, 1))])[pick, np.arange(S)]
            sec["fresh_search"] = time.time() - t0 - sum(sec.values())
            res["known_improved_by"] = {"learn14_trained": int(np.sum(pick == 1)), "fixed": int(np.sum(pick == 2))}
            for name, cal in (("fixed", np.tile(cal_s, (S, 1))), ("known", k_cal), ("learn14_trained", cal_t)):
                o = simulate_mf(fresh, cal)
                res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                        **_score(fresh, P.ScreeningDays(np.repeat(cal, R, axis=0)), R, FRESH4_EVAL_SEED)}
            res["classes"]["rule"] = _score(fresh, regimemap.rule_policy(rule), R, FRESH4_EVAL_SEED)
            res["static_calendar_days"] = [int(x) for x in np.flatnonzero(cal_s)]
            res["rule"] = [x if isinstance(x, str) else float(x) for x in rule]
        else:
            sweeps = int(task.get("max_sweeps", 40))
            n_rand = int(task.get("known_random_starts", 2))
            kseed = int(task["seed"])
            fixed = allocmap.fixed_schedule(train, obj, sweeps, starts=(1.0, 0.25))
            best_fixed, best_all, _ = allocmap.tune_rules(train, obj, task["seed"], reps=tuple(task["rule_reps"]))
            sec["fit_training"] = time.time() - t0
            prefix = allocmap.learn14_prefix(train, obj, fixed, kseed, n_rand, sweeps)
            sec["prefix_train"] = time.time() - t0 - sum(sec.values())
            unit = allocmap.unit_volumes(fresh)
            known, l_k, _ = allocmap.known_schedules(fresh, obj, fixed, kseed, n_random=n_rand, max_sweeps=sweeps)
            trained, l_t = allocmap.learn14_continue(fresh, obj, prefix, known, sweeps)
            l_f = allocmap._mf_scores(fresh, obj, np.broadcast_to(fixed, (S,) + fixed.shape)[None], unit)[0]
            pick = np.argmin(np.stack([l_k, l_t, l_f]), axis=0)
            known = np.stack([known, trained, np.broadcast_to(fixed, (S,) + fixed.shape)])[pick, np.arange(S)]
            sec["fresh_search"] = time.time() - t0 - sum(sec.values())
            res["known_improved_by"] = {"learn14_trained": int(np.sum(pick == 1)), "fixed": int(np.sum(pick == 2))}
            for name, sch in (("fixed", np.broadcast_to(fixed, (S,) + fixed.shape)), ("known", known),
                              ("learn14_trained", trained)):
                vol = allocmap.schedule_volumes(sch, unit)
                o = simulate_mf(fresh, volumes=vol)
                res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                        **_score(fresh, P.SiteVolumes(np.repeat(vol, R, axis=0)), R, FRESH4_EVAL_SEED)}
            for name, g in (("hotspot", best_fixed), ("hotspot_when", best_all)):
                res["classes"][name] = _score(fresh, allocmap.rule_policy(g), R, FRESH4_EVAL_SEED)
            res["season_capacity"] = _r(allocmap.season_capacity(fresh))
            res["schedules"] = {"fixed": fixed.tolist(), "prefix": prefix.tolist()}
            res["rules"] = {"hotspot": [float(x) for x in best_fixed], "hotspot_when": [float(x) for x in best_all]}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


def classes_task(task: dict) -> dict:
    """The worker of ``scripts/part4_classes.py``: ``task["part"]`` is "capacity" or "hard_budget"."""
    if task["part"] == "capacity":
        return capacity_classes_task(task)
    if task["part"] == "hard_budget":
        return hard_budget_classes_task(task)
    raise ValueError(f"unknown part {task['part']!r}")


# ----------------------------------------------------------------------------- the hard-budget comparison


def compare_hard(score: dict, ref: str = "fixed", ceiling: str = "known", pairs=(), n_boot: int = N_BOOT,
                 seed: int = BOOT4_SEED, coverage: float = 0.95) -> dict:
    """Part 4b's reading at one setting and budget. ``score``: {class: (inf, tests)}, arrays (S,) per person on the
    same S fresh scenarios; every class plays one policy, within the budget in every season. Returns each quantity of
    ``voa.rl.frozen._quantities`` (infections per 1,000; gains over ``ref``; shares of the ceiling, ``ref`` minus
    ``ceiling``; each pair's lead) with its 95% interval from ``n_boot`` paired resamples of the scenarios (keys
    ``_lo95``, ``_hi95``; none where fewer than ``coverage`` of the resamples give a finite value), and each class's
    average tests per person."""
    score = {c: (np.asarray(i, float), np.asarray(t, float)) for c, (i, t) in score.items()}
    S = {i.shape for i, _ in score.values()} | {t.shape for _, t in score.values()}
    if len(S) != 1 or len(next(iter(S))) != 1:
        raise ValueError("every class needs (S,) infections and tests on the same S scenarios")
    S = next(iter(S))[0]
    q = _quantities({c: float(i.mean()) for c, (i, _) in score.items()}, ref, ceiling, pairs)
    rng = np.random.default_rng(seed)
    boot = {k: np.empty(n_boot) for k in q}
    for r in range(n_boot):
        ix = rng.integers(0, S, S)
        for k, v in _quantities({c: float(i[ix].mean()) for c, (i, _) in score.items()}, ref, ceiling, pairs).items():
            boot[k][r] = v
    row = {}
    for k, v in q.items():
        ok = np.isfinite(boot[k])
        row[k] = float(v)
        if np.isfinite(v) and ok.mean() >= coverage:
            row[f"{k}_lo95"], row[f"{k}_hi95"] = (float(x) for x in np.quantile(boot[k][ok], [0.025, 0.975]))
        else:
            row[f"{k}_lo95"] = row[f"{k}_hi95"] = float("nan")
    for c, (_, t) in score.items():
        row[f"{c}_tests_per_person"] = float(t.mean())
    return row
