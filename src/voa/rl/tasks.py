"""Stage 2 settings, their scenario banks, and the worker that trains and scores one policy.

Settings are points of Stage 1's two maps, so the learned policies are scored on Stage 1's test
banks, with Stage 1's simulator seeds and replicates, and compare directly with every Stage 1
class:
- single site (``regimemap``): the base point (for low spend), a 4-day result turnaround,
  sensitivity 0.5, and transmission uncertainty +-0.9 (a control, where tuned rules already gain);
- allocation (``allocmap``): the independent and sparse regimes at half the registered budget
  (about 1 test per person), and the travelling-wave and synchronized regimes at the registered
  budget.
Training draws fresh seasons from each setting's design at every iteration (master seeds from
``POOL_SEED``, distinct from Stage 1's). Checkpoints are chosen on a validation bank of 200 fresh
seasons (``VALID_SEED``), the same for every run of a setting.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .. import allocmap, freshbank, regimemap
from .agent import make_net
from .ppo import PPOConfig, config_dict, evaluate, train, weights_to_json
from .settings import ALLOC, ORACLE, PRICES, SEEDS, SINGLE  # noqa: F401 (re-exported)
from .warmstart import fixed_schedule, imitate

POOL_SEED, VALID_SEED = 7_000_000, 6_000_000
N_VALID = 200
SINGLE_EVAL_SEED, ALLOC_EVAL_SEED = 20261205, 20261206  # Stage 1's simulator seeds
# The fresh test banks (Part 3 of the pre-registration; ``voa.freshbank``): seasons drawn from each
# setting's design as the training and validation seasons are, from a master seed none of them uses,
# scored with a simulator seed of their own. No result on them is looked at before the registered runs.
FRESH_SEED, N_FRESH, FRESH_EVAL_SEED = freshbank.FRESH_SEED, freshbank.N_FRESH, freshbank.FRESH_EVAL_SEED
EVAL_REPS = 16
# The training budget of each kind of task, set on the pilot; a task's "config" overrides it.
# Cadence: registered (docs/stage2_preregistration.md, part 1). Allocation: registered in part 2,
# with the warm start from Stage 1's fixed schedule (``warmstart``).
BUDGET = {"cadence": {"iterations": 500, "seasons": 512, "eval_every": 10},
          "allocation": {"iterations": 1000, "seasons": 256, "eval_every": 10, "warm_start": True}}


def task_config(kind: str, overrides: dict | None = None) -> PPOConfig:
    """PPO settings of a task of this kind: PPOConfig's defaults, the registered budget, then ``overrides``."""
    return PPOConfig(**{**BUDGET[kind], **(overrides or {})})


def resolve(setting: str):
    """(kind, Stage 1 id, the setting's Levers or AllocSetting)."""
    if setting in SINGLE:
        pid = SINGLE[setting]
        return "cadence", pid, regimemap.design()[0][pid]
    if setting in ALLOC:
        aid = ALLOC[setting]
        return "allocation", aid, allocmap.design()[aid]
    raise ValueError(f"unknown setting {setting}")


_single_bank, _alloc_bank = freshbank.single_bank, freshbank.alloc_bank  # moved to ``voa.freshbank`` (no PyTorch)


def banks(setting: str, seed: int):
    """(draw(k, n): n fresh training seasons for iteration k, validation bank, Stage 1 test bank,
    the Stage 1 simulator seed, sites)."""
    kind, _, spec = resolve(setting)
    make = _single_bank if kind == "cadence" else _alloc_bank

    def draw(k, n):
        if not 0 <= k < 10_000:
            raise ValueError("iteration out of range")
        return make(spec, n, POOL_SEED + 10_000 * int(seed) + k)

    valid = make(spec, N_VALID, VALID_SEED)
    if kind == "cadence":
        test, eval_seed = regimemap.point_banks(spec)[1], SINGLE_EVAL_SEED
    else:
        test, eval_seed = allocmap.setting_banks(spec)[1], ALLOC_EVAL_SEED
    return draw, valid, test, eval_seed, test.shape[2]


def fresh_test_bank(setting: str):
    """The setting's fresh test bank (Part 3): ``N_FRESH`` seasons from ``FRESH_SEED``."""
    return freshbank.fresh_test_bank(resolve(setting)[1])


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def rl_task(task: dict) -> dict:
    """Train one policy and score it. task: setting (a key of SINGLE or ALLOC), price, seed,
    oracle (bool, default False), control (``features.CONTROLS``, default None: the registered
    actor), config (overrides of the registered budget, ``BUDGET``), reps (default 16), fresh
    (bool, default False: also score the policy on the setting's fresh test bank,
    ``fresh_test_bank``).
    With ``warm_start`` (allocation), the network first imitates Stage 1's fixed schedule at the
    task's price (``warmstart``)."""
    t0 = time.time()
    torch.set_num_threads(1)
    setting, price, seed = task["setting"], float(task["price"]), int(task["seed"])
    oracle = bool(task.get("oracle", False))
    control = task.get("control")
    kind, sid, _ = resolve(setting)
    cfg = task_config(kind, task.get("config", {}))
    if cfg.warm_start and kind != "allocation":
        raise ValueError("the warm start is for allocation tasks")
    draw, valid, test, eval_seed, M = banks(setting, seed)
    torch.manual_seed(seed)  # the starting weights: PyTorch seeds each new process at random
    net = make_net(kind, M, oracle, cfg.hidden, control)
    warm = None
    if cfg.warm_start:
        warm = imitate(net, draw, fixed_schedule(setting, price), price, cfg, seed, oracle)
    res = train(net, draw, price, cfg, seed, valid, oracle, value_scale=None if warm is None else warm["value_scale"])
    R = int(task.get("reps", EVAL_REPS))
    v_inf, v_tests = evaluate(net, valid, R, np.random.default_rng([seed, 12]), oracle)
    t_inf, t_tests = evaluate(net, test, R, np.random.default_rng([eval_seed, 1]), oracle)
    out = {"setting": setting, "stage1_id": sid, "kind": kind, "price": price, "seed": seed, "oracle": oracle,
           "control": control, "config": config_dict(cfg), "best_iteration": res["best_iteration"],
           "best_valid_loss": res["best_valid_loss"], "value_scale": res["value_scale"],
           "curve": res["curve"],
           "valid": {"sim_inf": _r(v_inf), "sim_tests": _r(v_tests)},
           "test": {"sim_inf": _r(t_inf), "sim_tests": _r(t_tests)},
           "weights": weights_to_json(net),
           "seconds": {"training": res["seconds"], "total": time.time() - t0},
           "max_rss_mb": _max_rss_mb()}
    if warm is not None:
        out["warm_start"] = warm
    if task.get("fresh"):
        f_inf, f_tests = evaluate(net, fresh_test_bank(setting), R, np.random.default_rng([FRESH_EVAL_SEED, 1]), oracle)
        out["fresh"] = {"sim_inf": _r(f_inf), "sim_tests": _r(f_tests)}
        out["seconds"]["total"] = time.time() - t0
    return out


def _max_rss_mb() -> float:
    """The process's peak memory so far, in MB (a worker that ran several tasks: their maximum)."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux
    except (ImportError, AttributeError):  # not on every platform
        return float("nan")
