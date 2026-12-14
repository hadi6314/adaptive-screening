"""Part 4 of the pre-registration: the learned policies (``docs/stage2_preregistration.md``, Part 4; the classes of
Stage 1 and the hard budget are in ``voa.part4``).

- ``capacity_task`` (Part 4a): one registered county policy or control, retrained exactly as registered
  (``voa.rl.tasks.rl_task``: settings, prices, seeds, budget, warm start, checkpoint) except that its ``capacity``
  input is scaled by the largest daily capacity the design can draw (``voa.capacity.scale("preseason")``), not by
  the season's largest; scored, as registered, on Stage 1's test bank and on Part 4's fresh bank.
- ``hard_budget_task`` (Part 4b): one policy trained under a hard per-season budget, the season's kit stock
  (``voa.part4.hard_budget``), at price 0: the reward is minus the infections, and the budget is the constraint. The
  actor sees what the registered actor sees, among it the share of the season's kits left, now the share of the
  budget left. County policies first imitate Part 4b's fixed schedule (``voa.part4.hard_budget_fixed_schedule``),
  as the registered ones imitate Stage 1's, and run under the pre-season capacity scale.
- ``replay_task`` (a secondary analysis of Part 4a): the registered county policies, frozen, played with the
  pre-season scale on Part 4's fresh bank, beside the retrained ones.
"""

from __future__ import annotations

import contextlib
import json
import time

import numpy as np
import torch

from .. import capacity, part4
from . import tasks
from .agent import make_net
from .ppo import config_dict, evaluate, train, weights_from_json, weights_to_json
from .warmstart import imitate

CAPACITY_KEYS = ("setting", "price", "seed", "oracle", "control", "config", "reps")


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def _net(result: dict, n_sites: int):
    """The network of a result of ``rl_task`` or of this module, with its chosen checkpoint's weights."""
    net = make_net(result["kind"], n_sites, bool(result.get("oracle", False)), result["config"]["hidden"],
                   result.get("control"))
    return weights_from_json(net, result["weights"])


def capacity_task(task: dict) -> dict:
    """Part 4a: one county policy (``control`` None) or control (``"calendar"``, ``"volume"``), retrained with the
    pre-season capacity scale. task: setting (a county setting), price, seed, control, config (overrides of the
    registered budget, for tests only), reps (default 16), n_fresh (default ``part4.N_FRESH4``; fewer only in
    tests). Returns ``rl_task``'s result (its "test" scores on Stage 1's test bank) with "fresh4", the scores on
    Part 4's fresh bank."""
    t0 = time.time()
    if task["setting"] not in tasks.ALLOC:
        raise ValueError("Part 4a retrains the county policies")
    if task.get("oracle"):
        raise ValueError("Part 4a does not retrain the oracle policies")
    with capacity.scale("preseason"):
        out = tasks.rl_task({k: task[k] for k in CAPACITY_KEYS if k in task})
        fresh = part4.task_fresh_bank(task, task["setting"])
        net = _net(out, fresh.shape[2])
        R = int(task.get("reps", tasks.EVAL_REPS))
        f_inf, f_tests = evaluate(net, fresh, R, np.random.default_rng([part4.FRESH4_EVAL_SEED, 1]))
        out.update(part="capacity", capacity_scale=capacity.mode(),
                   fresh4={"sim_inf": _r(f_inf), "sim_tests": _r(f_tests)})
    out["seconds"]["total"] = time.time() - t0
    return out


def hard_budget_task(task: dict) -> dict:
    """Part 4b: one policy trained under a hard per-season budget. task: setting, level (one of
    ``part4.HARD_BUDGETS[setting]``), seed, config (overrides of the registered budget, for tests only), reps
    (default 16), n_fresh and n_train (for tests only).

    As ``rl_task`` (the registered settings' training and validation seasons, PPO budget, checkpoint chosen on the
    validation bank), with every bank under the budget's kit stock and price 0; the checkpoint has the fewest
    validation infections. Scored on the validation bank, Stage 1's test bank and Part 4's fresh bank, each with the
    kit stock."""
    t0 = time.time()
    torch.set_num_threads(1)
    setting, level, seed = task["setting"], task["level"], int(task["seed"])
    if level not in part4.HARD_BUDGETS[setting]:
        raise ValueError(f"{setting}: Part 4b's budgets are {part4.HARD_BUDGETS[setting]}")
    kind, sid, _ = tasks.resolve(setting)
    b = part4.budget(setting, level)
    ctx = capacity.scale("preseason") if kind == "allocation" else contextlib.nullcontext()
    with ctx:
        cfg = tasks.task_config(kind, task.get("config", {}))
        draw0, valid, test, eval_seed, M = tasks.banks(setting, seed)

        def draw(k, n):
            return part4.hard_budget(draw0(k, n), b)

        valid, test = part4.hard_budget(valid, b), part4.hard_budget(test, b)
        torch.manual_seed(seed)  # the starting weights, as rl_task
        net = make_net(kind, M, False, cfg.hidden)
        warm, schedule = None, None
        if cfg.warm_start:
            schedule = part4.hard_budget_fixed_schedule(setting, level, int(task.get("n_train", 200)))
            warm = imitate(net, draw, schedule, 0.0, cfg, seed)
        res = train(net, draw, 0.0, cfg, seed, valid, value_scale=None if warm is None else warm["value_scale"])
        R = int(task.get("reps", tasks.EVAL_REPS))
        v_inf, v_tests = evaluate(net, valid, R, np.random.default_rng([seed, 12]))
        t_inf, t_tests = evaluate(net, test, R, np.random.default_rng([eval_seed, 1]))
        fresh = part4.hard_budget(part4.task_fresh_bank(task, setting), b)
        f_inf, f_tests = evaluate(net, fresh, R, np.random.default_rng([part4.FRESH4_EVAL_SEED, 1]))
        scale = capacity.mode()
    out = {"part": "hard_budget", "setting": setting, "stage1_id": sid, "kind": kind, "level": level,
           "budget_tests_per_person": part4.kits_per_person(fresh), "price": 0.0, "seed": seed, "oracle": False,
           "control": None, "capacity_scale": scale, "config": config_dict(cfg),
           "best_iteration": res["best_iteration"], "best_valid_loss": res["best_valid_loss"],
           "value_scale": res["value_scale"], "curve": res["curve"],
           "valid": {"sim_inf": _r(v_inf), "sim_tests": _r(v_tests)},
           "test": {"sim_inf": _r(t_inf), "sim_tests": _r(t_tests)},
           "fresh4": {"sim_inf": _r(f_inf), "sim_tests": _r(f_tests)},
           "weights": weights_to_json(net), "seconds": {"training": res["seconds"], "total": time.time() - t0},
           "max_rss_mb": tasks._max_rss_mb()}
    if warm is not None:
        out["warm_start"] = dict(warm, schedule=np.asarray(schedule).tolist())
    return out


def learned_task(task: dict) -> dict:
    """The worker of ``scripts/part4_learned.py``: ``task["part"]`` is "capacity", "hard_budget" or "replay"."""
    if task["part"] == "capacity":
        return capacity_task(task)
    if task["part"] == "hard_budget":
        return hard_budget_task(task)
    if task["part"] == "replay":
        return replay_task(task)
    raise ValueError(f"unknown part {task['part']!r}")


def replay_task(task: dict) -> dict:
    """The registered policies of one county setting (from the registered run file, ``scripts/rl_map.py`` of
    7 December), frozen, each played greedily with the pre-season capacity scale on Part 4's fresh bank. task: path,
    setting, reps, n_fresh (tests only)."""
    t0 = time.time()
    torch.set_num_threads(1)
    runs = json.load(open(task["path"]))
    out = []
    with capacity.scale("preseason"):
        fresh = part4.task_fresh_bank(task, task["setting"])
        for r in runs["results"]:
            if r["setting"] != task["setting"] or r.get("oracle") or r.get("control"):
                continue
            inf, tst = evaluate(_net(r, fresh.shape[2]), fresh, int(task["reps"]),
                                np.random.default_rng([part4.FRESH4_EVAL_SEED, 1]))
            out.append({"price": float(r["price"]), "seed": int(r["seed"]), "best_iteration": r["best_iteration"],
                        "best_valid_loss": r["best_valid_loss"], "fresh4": {"sim_inf": _r(inf), "sim_tests": _r(tst)}})
    return {"part": "replay", "setting": task["setting"], "capacity_scale": "preseason",
            "source": str(task["path"]).split("/")[-1], "policies": out, "seconds": {"total": time.time() - t0}}
