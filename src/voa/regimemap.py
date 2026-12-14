"""Regime map: how the value of adapting changes with the levers (single-site cadence task,
large population), with policies compared at equal average testing.

Every point applies one setting of the levers (``levers.Levers``) to the Stage 1 base bank
(200 training and 100 test scenarios, 178,793 people), so every point holds the same scenarios.
At each point, four policy classes are traced along a frontier of infections against tests by
minimizing infections + price x tests per person (``objective.PricedInfections``), over a grid of
prices:
- static:  one calendar for every scenario, fitted on the training bank under mean field;
- known:   one calendar per test scenario, with the scenario known in advance (mean field). In
           the large-population limit this bounds every report-driven cadence policy
           (``scripts/meanfield_bounds.py``);
- learn14: one calendar common to all scenarios for the first 14 days, then a calendar per
           scenario: a decision maker who learns its scenario within two weeks
           (``infosearch.search_contingent``, as in ``scripts/hidden_scenario_ceilings.py``);
- rule:    the Stage 1 threshold-rule grid, tuned on the training bank by stochastic simulation
           and run on the test bank (``rule_task`` re-tunes this class alone with another rule
           family of ``FAMILIES``).
The calendars are scored under mean field and re-run in the stochastic simulator, which also
runs the rule (replicates per test scenario; common random numbers across classes, prices and
points). Results hold per-scenario infections and tests per person, so classes can be compared
at equal average tests by interpolating along each frontier.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import os
import time

import numpy as np

from . import policies as P
from .diagnostics import evaluate_policy
from .fastsim import simulate
from .infosearch import known_calendars, realize, search_contingent
from .levers import Levers, apply
from .meanfield import mf_loss, simulate_mf, weekly_calendar
from .mfsearch import best_calendar, best_weekly
from .objective import PricedInfections
from .regimes import regime_banks

LEARN_DAYS = 14
TRAIN_SEED, TEST_SEED = 31_101, 31_102  # surge uniforms of the training and test banks

# One-lever sweeps: (lever, values, the other levers). Surge sweeps run around the surge anchor
# (a 10-fold surge in every season, weeks 2-12, as in Stage 1's surge regime).
SURGE_ANCHOR = dict(surge_factor=10.0)
SWEEPS = {
    "centre": ("centre", (0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40), {}),
    "spread": ("spread", (0.0, 0.15, 1.0 / 3.0, 0.5, 0.7, 0.9), {}),
    "surge_factor": ("surge_factor", (1.0, 2.5, 5.0, 10.0, 20.0, 30.0), {}),
    "surge_share": ("surge_share", (0.0, 0.25, 0.5, 0.75, 1.0), SURGE_ANCHOR),
    "surge_window": ("surge_window", (1, 3, 5, 7, 9, 11), SURGE_ANCHOR),
    "turnaround": ("turnaround", (0, 1, 2, 3, 4), {}),
    "sensitivity": ("sensitivity", (0.5, 0.6, 0.7, 0.8, 0.9, 0.95), {}),
}
GRID = ("centre", "spread")  # the two-lever grid over both sweeps' values


def canonical(lev: Levers) -> Levers:
    """One representative of levers that give the same scenarios (no surge in any season)."""
    if lev.surge_factor == 1.0 or lev.surge_share == 0.0:
        return dataclasses.replace(lev, surge_factor=1.0, surge_share=1.0, surge_window=11)
    return lev


def design():
    """Unique points and the sweeps over them: (points {id: Levers}, sweeps {name: [(value, id)]})."""
    ids, points = {}, {}

    def pid(lev):
        lev = canonical(lev)
        if lev not in ids:
            ids[lev] = f"p{len(ids):03d}"
            points[ids[lev]] = lev
        return ids[lev]

    pid(Levers())  # p000: the base point
    sweeps = {}
    for name, (lever, values, other) in SWEEPS.items():
        sweeps[name] = [(v, pid(Levers(**{**other, lever: v}))) for v in values]
    a, b = GRID
    sweeps["grid"] = [((u, v), pid(Levers(**{a: u, b: v}))) for u in SWEEPS[a][1] for v in SWEEPS[b][1]]
    return points, sweeps


# Threshold-rule families. A rule reviews its signal and sets the cadence (every k-th operating day;
# 0 = none) from a ladder: the ladder's cadences at thresholds t1, t2 and t3, the fallback cadence
# below t1. For each ladder: the fallback cadences and the start cadences of the family.
# - stage1: the Stage 1 grid. Its fallbacks are none or every 5th operating day, so a rule can spend
#   fewer than 16 tests per person only by switching screening off, and with no screens there is no
#   signal to switch it on again.
# - extended: sparser fallbacks (every 10th, 15th or 20th operating day), which keep a sentinel, and
#   two gentler ladders (10, 5, 3) and (15, 10, 5) for small budgets. A start cadence sparser than
#   every 5th operating day would add nothing: operating day 0 is due under every cadence, and the
#   first review replaces the start cadence.
STAGE1_LADDER = (P.EVERY5, P.EVERY3, P.DAILY)
FAMILIES = {
    "stage1": {STAGE1_LADDER: {"floors": (P.NONE, P.EVERY5), "starts": (P.EVERY3, P.EVERY5)}},
    "extended": {STAGE1_LADDER: {"floors": (P.NONE, P.EVERY5, 10, 15, 20), "starts": (P.EVERY3, P.EVERY5)},
                 (10, 5, 3): {"floors": (P.NONE, 15, 20), "starts": (P.EVERY5,)},
                 (15, 10, 5): {"floors": (P.NONE, 20), "starts": (P.EVERY5,)}},
}


def threshold_grid(family: str = "stage1"):
    """A threshold-rule family: the Stage 1 grid (``scripts/cadence_regimes.py``, 1,024 rules) or the
    extended family (3,840 rules, the Stage 1 grid among them). A rule is (t1, t2, t3, fallback,
    start, signal, review), followed by its ladder as "c1-c2-c3" unless it is the Stage 1 ladder."""
    out = []
    pos = dict(t1=[0.0022, 0.0026, 0.003, 0.0035], t2=[0.003, 0.0035, 0.004, 0.005, 0.006],
               t3=[0.006, 0.008, 0.01, 0.015, 1.0])
    conf = dict(t1=[0.0001, 0.0003, 0.0006, 0.001], t2=[0.0003, 0.0006, 0.001, 0.002, 0.004],
                t3=[0.001, 0.002, 0.004, 0.008, 1.0])
    for signal, g in (("positivity", pos), ("confirmed", conf)):
        for review in ("weekly", "daily"):
            for t1, t2, t3 in itertools.product(g["t1"], g["t2"], g["t3"]):
                if not (t1 < t2 < t3):
                    continue
                for ladder, spec in FAMILIES[family].items():
                    tail = () if ladder == STAGE1_LADDER else ("-".join(str(c) for c in ladder),)
                    for floor, start in itertools.product(spec["floors"], spec["starts"]):
                        out.append((t1, t2, t3, floor, start, signal, review) + tail)
    return out


def rule_policy(g):
    ladder = tuple(int(c) for c in g[7].split("-")) if len(g) > 7 else STAGE1_LADDER
    return P.ThresholdCadence(*g[:5], signal=g[5], review=g[6], ladder=ladder)


@functools.lru_cache(maxsize=1)
def base_banks():
    train, test, _ = regime_banks("base")
    return train, test


def point_banks(lev: Levers, n_train: int = 200, n_test: int = 100):
    train, test = base_banks()
    return (apply(train.take(np.arange(n_train)), lev, TRAIN_SEED),
            apply(test.take(np.arange(n_test)), lev, TEST_SEED))


def tune_rule(train, obj, seed, reps=(2, 8), top=8, grid=None):
    """Stage 1 tuning on the training bank: every rule of a family at reps[0] replicates, its
    best ``top`` again at reps[1], the best per family; then the best family. Common random
    numbers across rules. Returns the rule and each family's best (rule, training loss)."""
    grid = threshold_grid() if grid is None else grid
    best = {}
    for fam in itertools.product(("positivity", "confirmed"), ("weekly", "daily")):
        cands = [g for g in grid if (g[5], g[6]) == fam]
        first = [evaluate_policy(train, rule_policy(g), reps[0], np.random.default_rng([seed, 2]), obj)[0].mean()
                 for g in cands]
        short = [cands[i] for i in np.argsort(first, kind="stable")[:top]]
        again = [evaluate_policy(train, rule_policy(g), reps[1], np.random.default_rng([seed, 3]), obj)[0].mean()
                 for g in short]
        k = int(np.argmin(again))
        best[fam] = (short[k], float(again[k]))
    fam = min(best, key=lambda f: best[f][1])
    return best[fam][0], best


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def frontier_task(task: dict) -> dict:
    """One point at one price. task: point (id), levers (dict), price, n_train, n_test, reps
    (stochastic replicates per test scenario), rule_reps (tuning replicates, first pass and
    shortlist), seed; rule_stride (default 1) thins the rule grid, for tests only."""
    t0 = time.time()
    lev = Levers(**task["levers"])
    train, test = point_banks(lev, task["n_train"], task["n_test"])
    S, T, _ = test.shape
    N = float(test.population[0, 0])
    obj = PricedInfections(float(task["price"]), N)
    op = test.operating
    sec = {}

    # static: one calendar for all scenarios, fitted on the training bank
    plan_w = best_weekly(train, obj, per_scenario=False)[0][0]
    starts = [weekly_calendar(plan_w, op), weekly_calendar(np.full(plan_w.size, 3), op), np.zeros(T, bool)]
    cal_s = best_calendar(train, obj, per_scenario=False, starts=starts)[0][0]
    sec["static"] = time.time() - t0
    # known: one calendar per test scenario
    k_cal, _ = known_calendars(test, obj, plan_w, cal_s)
    sec["known"] = time.time() - t0 - sum(sec.values())
    # learn14: one common calendar for the first LEARN_DAYS days, then one per scenario
    group, never = np.arange(S), np.full(S, -1)
    root, parent, leaf, _ = search_contingent(test, obj, group, never, cal_s, k_cal, np.zeros((S, T), bool),
                                              d0=LEARN_DAYS, levels=("root", "parent"))
    cal_l, _ = realize(root, parent, leaf, group, never, LEARN_DAYS)
    l_s = mf_loss(simulate_mf(test, cal_s[None]), obj)
    l_l = mf_loss(simulate_mf(test, cal_l), obj)
    if l_l.mean() > l_s.mean():  # the static calendar is a two-week-learning plan too
        cal_l, l_l = np.tile(cal_s, (S, 1)), l_s
    # any calendar is a scenario-known candidate: keep the best of the three for each scenario
    l_k = mf_loss(simulate_mf(test, k_cal), obj)
    stack = np.stack([l_k, l_l, l_s])
    pick = np.argmin(stack, axis=0)  # ties keep the searched calendar
    search = {"known_improved_by_learn14": int(np.sum(pick == 1)), "known_improved_by_static": int(np.sum(pick == 2)),
              "max_known_improvement": float(np.max(l_k - stack.min(axis=0)))}
    k_cal = np.where((pick == 0)[:, None], k_cal, np.where((pick == 1)[:, None], cal_l, cal_s[None]))
    sec["learn14"] = time.time() - t0 - sum(sec.values())
    # rule, tuned on the training bank
    grid = threshold_grid()[::int(task.get("rule_stride", 1))]
    rule, fams = tune_rule(train, obj, task["seed"], reps=tuple(task["rule_reps"]), grid=grid)
    sec["rule_tuning"] = time.time() - t0 - sum(sec.values())

    cals = {"static": np.tile(cal_s, (S, 1)), "known": k_cal, "learn14": cal_l}
    res = {"point": task["point"], "price": float(task["price"]), "classes": {}, "search": search}
    R = int(task["reps"])
    rep = test.replicate(R)
    for name, cal in cals.items():
        o = simulate_mf(test, cal)
        s = simulate(rep, P.ScreeningDays(np.repeat(cal, R, axis=0)), np.random.default_rng([task["seed"], 1]))
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                "mf_loss": float(mf_loss(o, obj).mean()),
                                "sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                                "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    s = simulate(rep, rule_policy(rule), np.random.default_rng([task["seed"], 1]))
    res["classes"]["rule"] = {"sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                              "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    res["static_weekly_plan"] = [int(x) for x in plan_w]
    res["static_calendar_days"] = [int(x) for x in np.flatnonzero(cal_s)]
    res["static_train_mf_loss"] = float(mf_loss(simulate_mf(train, cal_s[None]), obj).mean())
    res["rule"] = {"params": [x if isinstance(x, str) else float(x) for x in rule],
                   "family_best": {f"{f[0]}_{f[1]}": {"params": [x if isinstance(x, str) else float(x) for x in g],
                                                      "train_loss": v} for f, (g, v) in fams.items()}}
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


def static_calendar(train, obj, op):
    """The static class's weekly plan and calendar, fitted on the training bank exactly as
    ``frontier_task`` fits them (its starts laid on the operating days ``op`` of the test bank)."""
    T = train.shape[1]
    plan_w = best_weekly(train, obj, per_scenario=False)[0][0]
    starts = [weekly_calendar(plan_w, op), weekly_calendar(np.full(plan_w.size, 3), op), np.zeros(T, bool)]
    return plan_w, best_calendar(train, obj, per_scenario=False, starts=starts)[0][0]


def learn14_root(train, obj, plan_w, cal_s):
    """The day-14 class's common first ``LEARN_DAYS`` days, fitted on the training scenarios: the
    contingency search of ``frontier_task`` (levels root and parent, from the static calendar and the
    scenario-known calendars) run on the training bank instead of the test bank. Returns a calendar
    (T,) whose days before ``LEARN_DAYS`` are the common part."""
    S, T, _ = train.shape
    k_train, _ = known_calendars(train, obj, plan_w, cal_s)
    root, _, _, _ = search_contingent(train, obj, np.arange(S), np.full(S, -1), cal_s, k_train,
                                      np.zeros((S, T), bool), d0=LEARN_DAYS, levels=("root", "parent"))
    return root


def learn14_continue(sc, obj, root, k_cal):
    """Each scenario's calendar after day ``LEARN_DAYS``, searched with the first days held at
    ``root`` (level parent only), from its scenario-known calendar. Returns calendars (S, T)."""
    S, T, _ = sc.shape
    group, never = np.arange(S), np.full(S, -1)
    r, parent, leaf, _ = search_contingent(sc, obj, group, never, root, k_cal, np.zeros((S, T), bool),
                                           d0=LEARN_DAYS, levels=("parent",))
    return realize(r, parent, leaf, group, never, LEARN_DAYS)[0]


def learn14_trained_task(task: dict) -> dict:
    """The day-14 class with its common first two weeks fitted on the training bank, at one point
    and price (Part 3 of the pre-registration; the first pre-submission review). ``frontier_task`` fits the
    common part on the test scenarios themselves; here it is fitted on the 200 training scenarios
    (``learn14_root``), held fixed, and each test scenario's calendar after day 14 is searched as
    before (``learn14_continue``). The static class and the in-sample day-14 class are recomputed
    beside it with ``frontier_task``'s code and random numbers, so the three line up with the map.
    task: point, levers, price, n_train, n_test, reps, seed."""
    t0 = time.time()
    lev = Levers(**task["levers"])
    train, test = point_banks(lev, task["n_train"], task["n_test"])
    S, T, _ = test.shape
    N = float(test.population[0, 0])
    obj = PricedInfections(float(task["price"]), N)
    sec = {}
    plan_w, cal_s = static_calendar(train, obj, test.operating)
    sec["static"] = time.time() - t0
    root = learn14_root(train, obj, plan_w, cal_s)
    sec["root_train"] = time.time() - t0 - sum(sec.values())
    k_cal, _ = known_calendars(test, obj, plan_w, cal_s)
    sec["known_test"] = time.time() - t0 - sum(sec.values())
    cal_t = learn14_continue(test, obj, root, k_cal)
    # the in-sample class, as frontier_task finds it
    group, never = np.arange(S), np.full(S, -1)
    r_i, p_i, lf_i, _ = search_contingent(test, obj, group, never, cal_s, k_cal, np.zeros((S, T), bool),
                                          d0=LEARN_DAYS, levels=("root", "parent"))
    cal_i, _ = realize(r_i, p_i, lf_i, group, never, LEARN_DAYS)
    l_s = mf_loss(simulate_mf(test, cal_s[None]), obj)
    if mf_loss(simulate_mf(test, cal_i), obj).mean() > l_s.mean():
        cal_i = np.tile(cal_s, (S, 1))
    sec["learn14"] = time.time() - t0 - sum(sec.values())
    cals = {"static": np.tile(cal_s, (S, 1)), "learn14": cal_i, "learn14_trained": cal_t}
    res = {"point": task["point"], "price": float(task["price"]), "classes": {}}
    R = int(task["reps"])
    rep = test.replicate(R)
    for name, cal in cals.items():
        o = simulate_mf(test, cal)
        s = simulate(rep, P.ScreeningDays(np.repeat(cal, R, axis=0)), np.random.default_rng([task["seed"], 1]))
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                "mf_loss": float(mf_loss(o, obj).mean()),
                                "sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                                "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    res["root_days"] = [int(x) for x in np.flatnonzero(root[:LEARN_DAYS])]
    res["insample_root_days"] = [int(x) for x in np.flatnonzero(cal_i[0, :LEARN_DAYS])]
    res["static_calendar_days"] = [int(x) for x in np.flatnonzero(cal_s)]
    res["train_mf_loss"] = {"static": float(mf_loss(simulate_mf(train, cal_s[None]), obj).mean())}
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


DRAW_SEED = 20261212  # the new settings of the stylized model's out-of-sample check


def random_points(n: int = 32, seed: int = DRAW_SEED) -> dict:
    """New settings within the map's lever ranges, by Latin hypercube (Part 3; the review's call to
    test the frozen stylized approximation on new parameter draws): transmission centre 0.16-0.40 and
    spread 0-0.9 (uniform); importation surges in 60% of the settings, 2.5- to 30-fold (log-uniform),
    in 25-100% of seasons, start windows of 1-11 weeks; result turnaround 0-4 days; sensitivity
    0.5-0.95. Ids "d00", "d01", ...; deterministic given ``seed``."""
    rng = np.random.default_rng([seed, n])
    u = (rng.permuted(np.tile(np.arange(n), (7, 1)), axis=1).T + rng.random((n, 7))) / n  # (n, 7) strata
    out = {}
    for i, v in enumerate(u):
        surge = v[2] >= 0.4
        factor = float(np.exp(np.log(2.5) + (v[2] - 0.4) / 0.6 * np.log(30 / 2.5))) if surge else 1.0
        out[f"d{i:02d}"] = Levers(centre=float(0.16 + 0.24 * v[0]), spread=float(0.9 * v[1]),
                                  surge_factor=factor, surge_share=float(0.25 + 0.75 * v[3]) if surge else 1.0,
                                  surge_window=int(2 * min(int(6 * v[4]), 5) + 1) if surge else 11,
                                  turnaround=min(int(5 * v[5]), 4), sensitivity=float(0.5 + 0.45 * v[6]))
    return out


def mf_frontier_task(task: dict) -> dict:
    """The mean-field part of ``frontier_task`` at one point and price, computed exactly as it is
    there: the static calendar (training bank), the scenario-known calendars and the day-14 class
    (test bank), with the same records of the static calendar, so that the map's tables
    (``stage1_maps``, with the nested family) read these points as they read the map's. No
    simulator and no rule: what the stylized model's out-of-sample check needs. task: point, levers,
    price, n_train, n_test."""
    t0 = time.time()
    lev = Levers(**task["levers"])
    train, test = point_banks(lev, task["n_train"], task["n_test"])
    S, T, _ = test.shape
    N = float(test.population[0, 0])
    obj = PricedInfections(float(task["price"]), N)
    sec = {}
    plan_w, cal_s = static_calendar(train, obj, test.operating)
    sec["static"] = time.time() - t0
    k_cal, _ = known_calendars(test, obj, plan_w, cal_s)
    sec["known"] = time.time() - t0 - sum(sec.values())
    group, never = np.arange(S), np.full(S, -1)
    root, parent, leaf, _ = search_contingent(test, obj, group, never, cal_s, k_cal, np.zeros((S, T), bool),
                                              d0=LEARN_DAYS, levels=("root", "parent"))
    cal_l, _ = realize(root, parent, leaf, group, never, LEARN_DAYS)
    l_s = mf_loss(simulate_mf(test, cal_s[None]), obj)
    l_l = mf_loss(simulate_mf(test, cal_l), obj)
    if l_l.mean() > l_s.mean():  # the static calendar is a two-week-learning plan too
        cal_l, l_l = np.tile(cal_s, (S, 1)), l_s
    l_k = mf_loss(simulate_mf(test, k_cal), obj)
    stack = np.stack([l_k, l_l, l_s])
    pick = np.argmin(stack, axis=0)  # any calendar is a scenario-known candidate; ties keep the searched one
    search = {"known_improved_by_learn14": int(np.sum(pick == 1)), "known_improved_by_static": int(np.sum(pick == 2)),
              "max_known_improvement": float(np.max(l_k - stack.min(axis=0)))}
    k_cal = np.where((pick == 0)[:, None], k_cal, np.where((pick == 1)[:, None], cal_l, cal_s[None]))
    sec["learn14"] = time.time() - t0 - sum(sec.values())
    res = {"point": task["point"], "price": float(task["price"]), "classes": {}, "search": search}
    for name, cal in (("static", np.tile(cal_s, (S, 1))), ("known", k_cal), ("learn14", cal_l)):
        o = simulate_mf(test, cal)
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                "mf_loss": float(mf_loss(o, obj).mean())}
    res["static_weekly_plan"] = [int(x) for x in plan_w]
    res["static_calendar_days"] = [int(x) for x in np.flatnonzero(cal_s)]
    res["static_train_mf_loss"] = float(mf_loss(simulate_mf(train, cal_s[None]), obj).mean())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


def rule_task(task: dict) -> dict:
    """The rule class of ``frontier_task`` alone, with a chosen rule family: tuned on the same
    training bank and run on the same test bank with the same random-number streams, so its results
    can replace the rule class of an earlier regime-map run. task: as for ``frontier_task``, plus
    ``family`` (a key of ``FAMILIES``; default "stage1")."""
    t0 = time.time()
    lev = Levers(**task["levers"])
    train, test = point_banks(lev, task["n_train"], task["n_test"])
    S = test.shape[0]
    N = float(test.population[0, 0])
    obj = PricedInfections(float(task["price"]), N)
    family = task.get("family", "stage1")
    grid = threshold_grid(family)[::int(task.get("rule_stride", 1))]
    rule, fams = tune_rule(train, obj, task["seed"], reps=tuple(task["rule_reps"]), grid=grid)
    t_tune = time.time() - t0
    R = int(task["reps"])
    s = simulate(test.replicate(R), rule_policy(rule), np.random.default_rng([task["seed"], 1]))
    return {"point": task["point"], "price": float(task["price"]), "family": family,
            "n_rules": len(grid),
            "rule_class": {"sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                           "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)},
            "rule": {"params": [x if isinstance(x, str) else float(x) for x in rule],
                     "family_best": {f"{f[0]}_{f[1]}": {"params": [x if isinstance(x, str) else float(x) for x in g],
                                                        "train_loss": v} for f, (g, v) in fams.items()}},
            "seconds": {"rule_tuning": t_tune, "total": time.time() - t0}}


# ------------------------------------------------------------------ comparison at equal spend

#: How a frontier is read at a spend b. "registered" (the default): on the lower convex hull at exactly b, as the
#: pre-registered analyses read it, NaN outside the class's range of spends. "budget": as the manuscript's Equation (2)
#: defines the frontier, the fewest infections at an average spend of at most b, that is, on the hull from the least
#: spend to its fewest infections and flat beyond it, NaN only below the least spend. Set by the environment variable
#: VOA_FRONTIER. The readers here and in voa.rl.compare and voa.rl.frozen consult it when they are called, so one setting
#: changes every analysis that reads a frontier.
FRONTIER = os.environ.get("VOA_FRONTIER", "registered")


def budget_frontier() -> bool:
    """Whether frontiers are read as Equation (2) defines them (``FRONTIER == "budget"``)."""
    if FRONTIER not in ("registered", "budget"):
        raise ValueError(f"VOA_FRONTIER must be 'registered' or 'budget', not {FRONTIER!r}")
    return FRONTIER == "budget"


def lower_hull(x, y) -> np.ndarray:
    """Indices of the lower convex hull of the points (x, y), by increasing x. Of points with
    equal x, only the lowest can be on it."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.lexsort((y, x))
    hull = []
    for i in order:
        if hull and x[hull[-1]] == x[i]:
            continue  # same x, higher (or equal) y
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) - (y[b] - y[a]) * (x[i] - x[a]) <= 0:
                hull.pop()  # b lies on or above the chord from a to i
            else:
                break
        hull.append(i)
    return np.array(hull, int)


def budget_hull(x, y) -> np.ndarray:
    """Indices of the frontier of Equation (2): the lower convex hull of (x, y) from the least spend to
    its first point of fewest infections, by increasing x. The hull's points beyond it leave more
    infections for more tests, so no budget buys them."""
    y = np.asarray(y, float)
    h = lower_hull(x, y)
    return h[: int(np.argmin(y[h])) + 1]


def frontier_hull(x, y) -> np.ndarray:
    """The hull that frontiers are read on: ``budget_hull`` when ``budget_frontier()``, else
    ``lower_hull``."""
    return budget_hull(x, y) if budget_frontier() else lower_hull(x, y)


def at_most(x, y, x0):
    """y on the frontier of Equation (2) at budget x0: the fewest infections a class can reach at an
    average spend of at most x0, mixing two of its policies if needed. Beyond its fewest infections
    the budget is slack and the value stays there. NaN only below the least spend."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = budget_hull(x, y)
    x0 = np.asarray(x0, float)
    out = np.interp(np.minimum(x0, x[h][-1]), x[h], y[h])
    return np.where(x0 >= x[h][0], out, np.nan)


def at_spend(x, y, x0):
    """y on the lower convex hull of (x, y) at x0: the best a class can do at average spend x0,
    mixing two of its policies if needed. NaN outside the range of x. With ``budget_frontier()``,
    ``at_most`` instead."""
    if budget_frontier():
        return at_most(x, y, x0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = lower_hull(x, y)
    x0 = np.asarray(x0, float)
    out = np.interp(x0, x[h], y[h])
    return np.where((x0 >= x[h][0]) & (x0 <= x[h][-1]), out, np.nan)
