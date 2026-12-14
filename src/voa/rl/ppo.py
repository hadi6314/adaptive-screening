"""Proximal policy optimization (PPO) for the recurrent actor-critics of ``agent``.

Each iteration simulates a batch of fresh seasons with the actor sampling its actions, then
updates actor and critic on whole seasons (backpropagation through the season). A step of the
networks' memory is a day for the cadence task and a week for the allocation task. The reward of a
step is -(infections + price x tests) in that day or week per 1,000 people, so a season's return is
-1,000 x the priced loss of ``objective.PricedInfections``. Advantages come from generalized
advantage estimation (GAE) over steps, undiscounted by default; the policy terms count only
decision steps (operating days for the cadence task; every week for the allocation task). Every
``eval_every`` iterations the deterministic actor is scored on a fixed validation bank, and the
best weights so far are kept: they, not the last ones, are the result.
"""

from __future__ import annotations

import base64
import dataclasses
import time
from dataclasses import dataclass

import numpy as np
import torch

from ..fastsim import Scenarios, simulate
from .agent import DECIDE_EVERY, LearnedPolicy


@dataclass(frozen=True)
class PPOConfig:
    hidden: int = 64
    iterations: int = 300
    seasons: int = 512  # parallel seasons per iteration
    epochs: int = 4
    minibatch: int = 128  # seasons per gradient step
    lr: float = 3e-4
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    ent_coef_final: float = 0.001  # linear decay over the run
    max_grad_norm: float = 0.5
    gamma: float = 1.0
    lam: float = 0.95
    target_kl: float = 0.03  # stop an iteration's epochs once the approximate KL passes this
    eval_every: int = 20
    eval_reps: int = 4
    # Allocation only: before PPO, imitate Stage 1's fixed schedule at the task's price (``warmstart``)
    warm_start: bool = False
    bc_seasons: int = 256  # demonstration seasons
    bc_steps: int = 1500  # gradient steps of imitation
    bc_lr: float = 1e-3
    bc_smoothing: float = 0.12  # label smoothing: ~0.9 on each demonstrated action, so PPO explores near it


def collect(net, sc: Scenarios, price: float, rng_sim, rng_act, oracle: bool = False, play=None) -> dict:
    """Simulate the seasons of ``sc`` with the actor sampling; the arrays PPO needs. With ``play``
    (allocation), the given weekly actions are played instead (``LearnedPolicy``): demonstrations."""
    pol = (LearnedPolicy(net, mode="sample", rng=rng_act, oracle=oracle, record=True) if play is None
           else LearnedPolicy(net, oracle=oracle, record=True, play=play))
    out = simulate(sc, pol, rng_sim, record_daily=True)
    N = sc.population.sum(axis=1).astype(float)
    inf = out.daily["infections"].sum(-1).astype(float)  # (B, T)
    scr = out.daily["screens"].sum(-1).astype(float)
    rew = -1000.0 * (inf + price * scr) / N[:, None]
    if net.kind == "allocation":  # the network steps weekly: each step's reward is its week's
        rew = np.add.reduceat(rew, np.arange(0, rew.shape[1], DECIDE_EVERY), axis=1)
    return {"x": np.stack(pol.inputs), "a": np.stack(pol.actions), "mask": np.stack(pol.masks),
            "counter": np.stack(pol.counters), "rew": rew.T.copy(), "static_actor": pol.static_actor.astype(np.float32),
            "static_critic": pol.static_critic.astype(np.float32),
            "loss": (inf.sum(1) + price * scr.sum(1)) / N, "inf": inf.sum(1) / N, "tests": scr.sum(1) / N}


def gae(rew: np.ndarray, val: np.ndarray, gamma: float = 1.0, lam: float = 0.95):
    """Advantages and returns (T, B) from rewards and values (T, B); the season ends after day T-1."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    last = np.zeros(rew.shape[1:])
    for t in range(T - 1, -1, -1):
        nxt = val[t + 1] if t + 1 < T else 0.0
        delta = rew[t] + gamma * nxt - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + val


def _t(a, dtype=torch.float32):
    return torch.as_tensor(a, dtype=dtype)


def update(net, opt, batch: dict, cfg: PPOConfig, ent_coef: float, value_scale: float, rng) -> dict:
    """One PPO update on a collected batch; returns diagnostics."""
    X, A, Mk, C = _t(batch["x"]), _t(batch["a"]), _t(batch["mask"]), _t(batch["counter"])
    Sa, Sc = _t(batch["static_actor"]), _t(batch["static_critic"])
    with torch.no_grad():
        logits = net.actor_seq(X, Sa)
        logp_old = net.log_prob(logits, A, C)
        val = net.critic_seq(X, Sc).numpy().astype(float) * value_scale
    adv, ret = gae(batch["rew"], val, cfg.gamma, cfg.lam)
    m = batch["mask"]
    mu, sd = adv[m].mean(), adv[m].std() + 1e-8
    advn = _t((adv - mu) / sd)
    ret_s = _t(ret / value_scale)
    B = X.shape[1]
    stats = {"approx_kl": 0.0, "clipfrac": 0.0, "entropy": 0.0, "value_loss": 0.0, "epochs": 0}
    n_steps = 0
    for epoch in range(cfg.epochs):
        order = rng.permutation(B)
        kls = []
        for k in range(0, B, cfg.minibatch):
            idx = torch.as_tensor(order[k:k + cfg.minibatch])
            x, a, mk, c = X[:, idx], A[:, idx], Mk[:, idx], C[:, idx]
            lg = net.actor_seq(x, Sa[idx])
            lp = net.log_prob(lg, a, c)
            ratio = torch.exp(lp - logp_old[:, idx])
            adv_mb = advn[:, idx]
            surr = torch.minimum(ratio * adv_mb, torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv_mb)
            n_dec = mk.sum().clamp(min=1.0)
            pol_loss = -(surr * mk).sum() / n_dec
            ent = (net.entropy(lg, c) * mk).sum() / n_dec
            v = net.critic_seq(x, Sc[idx])
            v_loss = ((v - ret_s[:, idx]) ** 2).mean()
            loss = pol_loss + cfg.vf_coef * v_loss - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                lr_ = lp - logp_old[:, idx]
                kl = (((torch.exp(lr_) - 1.0) - lr_) * mk).sum() / n_dec
                kls.append(float(kl))
                stats["clipfrac"] += float((((ratio - 1.0).abs() > cfg.clip).float() * mk).sum() / n_dec)
                stats["entropy"] += float(ent)
                stats["value_loss"] += float(v_loss)
            n_steps += 1
        stats["approx_kl"] = float(np.mean(kls))
        stats["epochs"] = epoch + 1
        if stats["approx_kl"] > cfg.target_kl:
            break
    for k in ("clipfrac", "entropy", "value_loss"):
        stats[k] /= max(n_steps, 1)
    return stats


def evaluate(net, bank: Scenarios, reps: int, rng, oracle: bool = False):
    """The deterministic actor on every scenario of ``bank``, ``reps`` replicates each: mean
    infections and tests per person per scenario (S,), as Stage 1 scored its classes."""
    S = bank.shape[0]
    out = simulate(bank.replicate(reps), LearnedPolicy(net, mode="greedy", oracle=oracle), rng)
    N = bank.population.sum(axis=1).astype(float)
    return out.infections.reshape(S, reps).mean(1) / N, out.screens.reshape(S, reps).mean(1) / N


def train(net, draw, price: float, cfg: PPOConfig, seed: int, valid: Scenarios, oracle: bool = False,
          log=None, value_scale: float | None = None) -> dict:
    """Train ``net`` in place. ``draw(k, n)`` returns n fresh training seasons for iteration k.
    Returns the learning curve and the best validation checkpoint (its weights are loaded into
    ``net`` at the end). Returns are scaled by ``value_scale``, by default the spread of the first
    batch's season returns (a warm-started critic brings its own)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 7])
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    curve, best = [], {"loss": np.inf, "iteration": -1, "state": None}
    t0 = time.time()

    def validate(it):
        inf, tests = evaluate(net, valid, cfg.eval_reps, np.random.default_rng([seed, 11]), oracle)
        loss = float(np.mean(inf + price * tests))
        if loss < best["loss"]:
            best.update(loss=loss, iteration=it, state={k: v.detach().clone() for k, v in net.state_dict().items()})
        return loss, float(np.mean(inf)), float(np.mean(tests))

    for it in range(cfg.iterations):
        frac = it / max(cfg.iterations - 1, 1)
        ent_coef = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * frac
        if it % cfg.eval_every == 0:
            v_loss, v_inf, v_tests = validate(it)
        else:
            v_loss = v_inf = v_tests = None
        sc = draw(it, cfg.seasons)
        batch = collect(net, sc, price, np.random.default_rng([seed, 1, it]), np.random.default_rng([seed, 2, it]), oracle)
        if value_scale is None:
            value_scale = float(max(np.std(batch["rew"].sum(0)), 1.0))
        st = update(net, opt, batch, cfg, ent_coef, value_scale, rng)
        row = {"iteration": it, "train_loss": float(batch["loss"].mean()), "train_inf": float(batch["inf"].mean()),
               "train_tests": float(batch["tests"].mean()), "valid_loss": v_loss, "valid_inf": v_inf,
               "valid_tests": v_tests, "seconds": round(time.time() - t0, 2), **st}
        curve.append(row)
        if log is not None:
            log(row)
    v_loss, v_inf, v_tests = validate(cfg.iterations)
    curve.append({"iteration": cfg.iterations, "valid_loss": v_loss, "valid_inf": v_inf, "valid_tests": v_tests,
                  "seconds": round(time.time() - t0, 2)})
    net.load_state_dict(best["state"])
    return {"curve": curve, "best_iteration": best["iteration"], "best_valid_loss": best["loss"],
            "value_scale": value_scale, "seconds": time.time() - t0}


def weights_to_json(net) -> dict:
    """The network's weights as JSON-able base64 float32 arrays."""
    return {k: {"shape": list(v.shape), "data": base64.b64encode(v.detach().numpy().astype("<f4").tobytes()).decode()}
            for k, v in net.state_dict().items()}


def weights_from_json(net, w: dict):
    state = {k: torch.from_numpy(np.frombuffer(base64.b64decode(e["data"]), dtype="<f4").reshape(e["shape"]).copy())
             for k, e in w.items()}
    net.load_state_dict(state)
    return net


def config_dict(cfg: PPOConfig) -> dict:
    return dataclasses.asdict(cfg)
