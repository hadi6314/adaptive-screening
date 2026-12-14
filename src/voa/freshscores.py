"""Part 3 of the pre-registration: every class of the Stage 2 settings scored on fresh test banks.

The registered comparisons scored every class on Stage 1's test banks, the same scenarios on which
the scenario-known and day-14 classes were searched, the pilots were run and the mixtures between
prices are read. Here each class is scored on a fresh test bank of 100 seasons per setting
(``voa.freshbank``), with everything fitted on training held as fitted:
- one site (``regime_fresh_task``, at the regime map's prices): the static calendar and the re-tuned
  threshold rule (extended family), refitted on Stage 1's training bank with the map's code and
  seeds, so they are the map's; the day-14 class with its first two weeks fitted on the training
  bank (``regimemap.learn14_root``); the scenario-known calendars searched on the fresh scenarios;
- counties (``alloc_fresh_task``, at the allocation map's prices): the fixed schedule and the two
  hotspot rules, refitted as the map's; the day-14 class with its first weeks fitted on training;
  the scenario-known schedules searched on the fresh scenarios;
- the learned policies (``learned_fresh_task``): each registered policy, from the cluster run's file,
  played greedily as registered.
Every class is simulated with the fresh banks' own random numbers (``FRESH_EVAL_SEED``), common to
all classes, 16 replicates per scenario.
"""

from __future__ import annotations

import time

import numpy as np

from . import allocmap, regimemap
from . import policies as P
from .fastsim import simulate
from .freshbank import FRESH_EVAL_SEED, FRESH_SEED, N_FRESH, alloc_bank, single_bank
from .infosearch import known_calendars
from .levers import Levers
from .meanfield import mf_loss, simulate_mf
from .objective import PricedInfections


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def _sim(bank, policy, R):
    S = bank.shape[0]
    N = float(bank.population[0].sum())
    s = simulate(bank.replicate(R), policy, np.random.default_rng([FRESH_EVAL_SEED, 1]))
    return {"sim_inf": _r(s.infections.reshape(S, R).mean(1) / N), "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}


def regime_fresh_task(task: dict) -> dict:
    """One regime-map point at one price on its fresh bank. task: point, levers, price, n_train,
    reps, rule_reps, seed (the map's), family (the rule family, as ``regimemap.rule_task``)."""
    t0 = time.time()
    lev = Levers(**task["levers"])
    train, test = regimemap.point_banks(lev, task["n_train"], 100)
    fresh = single_bank(lev, N_FRESH, FRESH_SEED)
    S, T, _ = fresh.shape
    N = float(fresh.population[0, 0])
    obj = PricedInfections(float(task["price"]), N)
    sec = {}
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
    R = int(task["reps"])
    res = {"map": "regime", "point": task["point"], "price": float(task["price"]), "classes": {},
           "known_improved_by": {"learn14_trained": int(np.sum(pick == 1)), "static": int(np.sum(pick == 2))}}
    for name, cal in (("static", np.tile(cal_s, (S, 1))), ("known", k_cal), ("learn14_trained", cal_t)):
        o = simulate_mf(fresh, cal)
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                **_sim(fresh, P.ScreeningDays(np.repeat(cal, R, axis=0)), R)}
    res["classes"]["rule"] = _sim(fresh, regimemap.rule_policy(rule), R)
    res["static_calendar_days"] = [int(x) for x in np.flatnonzero(cal_s)]
    res["root_days"] = [int(x) for x in np.flatnonzero(root[:regimemap.LEARN_DAYS])]
    res["rule"] = [x if isinstance(x, str) else float(x) for x in rule]
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


def alloc_fresh_task(task: dict) -> dict:
    """One allocation setting at one price on its fresh bank. task: setting, spec, price, n_train,
    reps, rule_reps, seed (the map's), max_sweeps, known_random_starts."""
    t0 = time.time()
    setting = allocmap.AllocSetting(**task["spec"])
    train, _ = allocmap.setting_banks(setting, task["n_train"], 100)
    fresh = alloc_bank(setting, N_FRESH, FRESH_SEED)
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
    pick = np.argmin(np.stack([l_k, l_t, l_f]), axis=0)
    known = np.stack([known, trained, np.broadcast_to(fixed, (S,) + fixed.shape)])[pick, np.arange(S)]
    sec["fresh_search"] = time.time() - t0 - sum(sec.values())
    R = int(task["reps"])
    res = {"map": "allocation", "setting": task["setting"], "price": price, "classes": {},
           "season_capacity": _r(allocmap.season_capacity(fresh)),
           "known_improved_by": {"learn14_trained": int(np.sum(pick == 1)), "fixed": int(np.sum(pick == 2))}}
    for name, sch in (("fixed", np.broadcast_to(fixed, (S,) + fixed.shape)), ("known", known), ("learn14_trained", trained)):
        vol = allocmap.schedule_volumes(sch, unit)
        o = simulate_mf(fresh, volumes=vol)
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                **_sim(fresh, P.SiteVolumes(np.repeat(vol, R, axis=0)), R)}
    for name, g in (("hotspot", best_fixed), ("hotspot_when", best_all)):
        res["classes"][name] = _sim(fresh, allocmap.rule_policy(g), R)
    res["schedules"] = {"fixed": fixed.tolist(), "prefix": prefix.tolist()}
    res["rules"] = {"hotspot": [float(x) for x in best_fixed], "hotspot_when": [float(x) for x in best_all]}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


def learned_fresh_task(task: dict) -> dict:
    """The registered learned policies of one setting, from a cluster run's file (``scripts/rl_map.py``
    output), each played greedily on the setting's fresh bank. task: path, setting, reps. Needs
    PyTorch."""
    import json

    import torch

    from .rl import agent, ppo, tasks

    t0 = time.time()
    torch.set_num_threads(1)
    runs = json.load(open(task["path"]))
    fresh = tasks.fresh_test_bank(task["setting"])
    out = []
    for r in runs["results"]:
        if r["setting"] != task["setting"] or r.get("oracle") or r.get("control"):
            continue
        net = ppo.weights_from_json(agent.make_net(r["kind"], fresh.shape[2], False, r["config"]["hidden"]), r["weights"])
        inf, tst = ppo.evaluate(net, fresh, int(task["reps"]), np.random.default_rng([FRESH_EVAL_SEED, 1]))
        out.append({"price": float(r["price"]), "seed": int(r["seed"]), "best_iteration": r["best_iteration"],
                    "best_valid_loss": r["best_valid_loss"], "fresh": {"sim_inf": _r(inf), "sim_tests": _r(tst)}})
    return {"map": "learned", "setting": task["setting"], "price": 0.0, "source": task["path"].split("/")[-1],
            "policies": out, "seconds": {"total": time.time() - t0}}
