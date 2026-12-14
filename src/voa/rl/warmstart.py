"""Warm start of the allocation policy: imitate Stage 1's fixed schedule before PPO.

Stage 1's fixed schedule at a price (one weekly level per county, fitted under mean field on Stage
1's training scenarios at that price; ``allocmap``; copied into ``data/stage1_fixed_schedules.json``
by ``scripts/stage1_fixed_schedules.py``) uses no report. ``schedule_actions`` turns it into the
allocation network's actions: each week's spend is the share of the day's capacity that the
schedule's asks fill (levels times population shares, summed; capped at 1), to the nearest of
``FRACTIONS``, and each county's tilt is its level scaled by the power of two that brings the
week's highest level to at most 8, to the nearest of ``TILTS`` (a level that scales below 1/4
counts as 1/4; zero stays zero). Asks that fill the capacity are then shared as the schedule
shares them, up to that floor.

``imitate`` plays those actions on fresh training seasons, records what the network sees, and fits
the actor to the actions by cross-entropy with label smoothing, and the critic to the
demonstrations' returns. The smoothing (``PPOConfig.bc_smoothing``, 0.12) leaves about 0.9 on each
demonstrated action, so PPO's sampled policy explores near the schedule; with about the default
start's spread (0.5 in the pilot: ~0.57 on each action, so most weeks changed several counties'
tilts), the sampled policy strayed far from the schedule and the greedy policy lost it. PPO then
starts from the fixed schedule rather than from screening every county in proportion to its
population, and the validation check at iteration 0 scores the imitating policy, so the kept
checkpoint is never worse than it on the validation bank.
"""

from __future__ import annotations

import functools
import json
from importlib import resources

import numpy as np
import torch
import torch.nn.functional as F

from .. import allocmap
from .agent import DECIDE_EVERY, FRACTIONS, TILTS
from .ppo import PPOConfig, collect
from .settings import ALLOC

DATA = "data/stage1_fixed_schedules.json"
DEMO_DRAW = 9_999  # the training draw of the demonstrations: PPO's iterations draw 0, 1, ...


@functools.lru_cache(maxsize=None)
def _table() -> dict:
    return json.loads(resources.files("voa").joinpath(DATA).read_text())


def fixed_schedule(setting: str, price: float) -> np.ndarray:
    """Stage 1's fixed schedule at an allocation setting (a key of ``settings.ALLOC``) and price:
    level indices of ``allocmap.LEVELS``, weeks x counties."""
    table = _table()
    if not np.array_equal(table["levels"], allocmap.LEVELS):
        raise ValueError("the schedules' levels differ from allocmap.LEVELS")
    for p, lv in table["schedules"][ALLOC[setting]].items():
        if np.isclose(float(p), price, rtol=1e-9, atol=0.0):
            return np.asarray(lv, int)
    raise KeyError(f"no Stage 1 fixed schedule for {setting} at {price}")


def schedule_actions(level_idx: np.ndarray, population: np.ndarray) -> np.ndarray:
    """The allocation network's actions closest to a weekly schedule: (W, 1 + M) indices, the
    spend (``FRACTIONS``) then each county's tilt (``TILTS``). ``level_idx`` (W, M) indexes
    ``allocmap.LEVELS``; ``population`` (M,)."""
    lv = allocmap.LEVELS[np.asarray(level_idx)]
    pop = np.asarray(population, float)
    fill = np.minimum((lv * (pop / pop.sum())).sum(axis=-1), 1.0)
    spend = np.abs(fill[:, None] - FRACTIONS[None, :]).argmin(axis=-1)
    top = lv.max(axis=-1, keepdims=True)
    t = lv / np.where(top > TILTS[-1], top / TILTS[-1], 1.0)  # levels are powers of two: exact
    pos = TILTS[1:]
    near = 1 + np.abs(np.log2(np.where(t > 0, np.maximum(t, pos[0]), 1.0))[..., None] - np.log2(pos)).argmin(axis=-1)
    tilt = np.where(t > 0, near, 0)
    return np.concatenate([spend[:, None], tilt], axis=1).astype(int)


def imitate(net, draw, schedule: np.ndarray, price: float, cfg: PPOConfig, seed: int, oracle: bool = False) -> dict:
    """Fit ``net`` (an allocation network, in place) to Stage 1's fixed ``schedule`` (level
    indices, weeks x counties) on ``cfg.bc_seasons`` fresh training seasons (``draw(DEMO_DRAW, n)``).
    Returns the scale of returns for PPO and what the imitation reached."""
    if net.kind != "allocation":
        raise ValueError("the warm start is for the allocation network")
    sc = draw(DEMO_DRAW, cfg.bc_seasons)
    if not (sc.population == sc.population[:1]).all():
        raise ValueError("county populations differ across seasons")
    acts = schedule_actions(schedule, sc.population[0])
    demo = collect(net, sc, price, np.random.default_rng([seed, 3]), None, oracle, play=acts)
    X = torch.as_tensor(demo["x"])
    A = torch.as_tensor(demo["a"]).long()  # (W, B, 1 + M)
    Sa = torch.as_tensor(demo["static_actor"])
    Sc = torch.as_tensor(demo["static_critic"])
    rew = demo["rew"]  # (W, B)
    value_scale = float(max(np.std(rew.sum(0)), 1.0))
    ret = torch.as_tensor(np.cumsum(rew[::-1], axis=0)[::-1].copy() / value_scale, dtype=torch.float32)
    spending = FRACTIONS[A[..., 0].numpy()] > 0  # (W, B): tilts matter only in weeks that spend
    tilt_on = torch.as_tensor(np.broadcast_to(spending[..., None], A[..., 1:].shape).copy(), dtype=torch.float32)
    rng = np.random.default_rng([seed, 4])
    opt = torch.optim.Adam(net.parameters(), lr=cfg.bc_lr)
    B = X.shape[1]
    mb = min(cfg.minibatch, B)
    eps = cfg.bc_smoothing
    for _ in range(cfg.bc_steps):
        idx = torch.as_tensor(rng.choice(B, mb, replace=False))
        frac, tilt = net.actor_seq(X[:, idx], Sa[idx])
        a = A[:, idx]
        l_spend = F.cross_entropy(frac.reshape(-1, frac.shape[-1]), a[..., 0].reshape(-1), label_smoothing=eps)
        lt = F.cross_entropy(tilt.reshape(-1, tilt.shape[-1]), a[..., 1:].reshape(-1), label_smoothing=eps,
                             reduction="none")
        w = tilt_on[:, idx].reshape(-1)
        l_tilt = (lt * w).sum() / w.sum().clamp(min=1.0)
        l_value = ((net.critic_seq(X[:, idx], Sc[idx]) - ret[:, idx]) ** 2).mean()
        loss = l_spend + l_tilt + cfg.vf_coef * l_value
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        opt.step()
    with torch.no_grad():
        frac, tilt = net.actor_seq(X, Sa)
        on = tilt_on.bool()
        spend_ok = (frac.argmax(-1) == A[..., 0]).float().mean()
        tilt_ok = (tilt.argmax(-1) == A[..., 1:])[on].float().mean() if on.any() else torch.tensor(1.0)
        p_spend = torch.softmax(frac, -1).gather(-1, A[..., :1])[..., 0].mean()
        v_mse = ((net.critic_seq(X, Sc) - ret) ** 2).mean()
    return {"value_scale": value_scale, "actions": acts.tolist(), "steps": cfg.bc_steps,
            "greedy_match_spend": float(spend_ok), "greedy_match_tilt": float(tilt_ok),
            "prob_spend": float(p_spend), "value_mse": float(v_mse),
            "demo_loss": float(np.mean(demo["loss"])), "decide_every": DECIDE_EVERY}
