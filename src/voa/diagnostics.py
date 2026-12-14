"""Value-of-adaptivity diagnostics.

Quantities (lower loss is better):
  V_static   best open-loop weekly plan for the scenario distribution
  V_scen     scenario-clairvoyant open-loop: best weekly plan chosen per scenario
             (knows the scenario's parameters and hazard path, not the epidemic
             noise); cross-fitted so selection noise cannot flatter it
  V_rule     realizable adaptive rules tuned on training scenarios only
V_static - V_scen is the value of knowing the scenario in advance; in large
populations it approximately bounds what any adaptive policy can gain by learning
the scenario from reports.
"""

from __future__ import annotations

import numpy as np

from .fastsim import INT, Scenarios, simulate
from .objective import PricedInfections
from .policies import CADENCES, CalendarCadence

N_WEEKS = 16


def scalar_loss(out, zeta, weights=(0.4, 0.3, 0.3)) -> np.ndarray:
    """Balanced loss per episode; ``zeta`` may instead be an ``objective.PricedInfections``."""
    if isinstance(zeta, PricedInfections):
        return zeta(out.infections, out.screens)
    g = out.objective()
    return (g / np.asarray(zeta)[None, :]) @ np.asarray(weights)


def plan_to_day_interval(plans: np.ndarray, T: int = 112) -> np.ndarray:
    weeks = np.arange(T) // 7
    return plans[:, weeks].astype(INT)


def evaluate_plans(sc: Scenarios, plans: np.ndarray, rng, zeta, weights=(0.4, 0.3, 0.3)):
    """plans: (B, N_WEEKS) aligned with the rows of sc."""
    pol = CalendarCadence(plan_to_day_interval(plans, sc.shape[1]))
    out = simulate(sc, pol, rng)
    return scalar_loss(out, zeta, weights), out


def optimize_plans(
    sc: Scenarios,
    reps: int,
    rng,
    zeta,
    per_scenario: bool,
    init_plan: np.ndarray | None = None,
    sweeps: int = 3,
    weights=(0.4, 0.3, 0.3),
    options=CADENCES,
):
    """Coordinate descent over weekly cadences.

    per_scenario=False: one common plan minimizing the scenario-average loss.
    per_scenario=True: a separate plan for every scenario row of ``sc``.
    Each candidate is evaluated on ``reps`` replicates per scenario; within one
    week-step all candidates share the same scenarios, so scenario effects cancel
    in the comparison.
    """
    S = sc.shape[0]
    n_opt = len(options)
    if init_plan is None:
        init_plan = np.full(N_WEEKS, 3, INT)
    plans = np.broadcast_to(np.asarray(init_plan, INT), (S, N_WEEKS)).copy()
    # batch rows: option-major, then scenario, then replicate
    base_idx = np.repeat(np.arange(S), reps)
    big = sc.take(np.tile(base_idx, n_opt))
    history = []
    for sweep in range(sweeps):
        changed = 0
        for w in range(N_WEEKS):
            cand = np.repeat(plans[None, :, :], n_opt, axis=0)  # (n_opt, S, W)
            for o, k in enumerate(options):
                cand[o, :, w] = k
            rows = np.repeat(cand, reps, axis=1).reshape(n_opt * S * reps, N_WEEKS)
            loss, _ = evaluate_plans(big, rows, rng, zeta, weights)
            loss = loss.reshape(n_opt, S, reps).mean(axis=2)  # (n_opt, S)
            if per_scenario:
                best = np.argmin(loss, axis=0)
                new = np.asarray(options)[best]
            else:
                best = int(np.argmin(loss.mean(axis=1)))
                new = np.full(S, options[best])
            changed += int(np.sum(new != plans[:, w]))
            plans[:, w] = new
        history.append(changed)
        if changed == 0:
            break
    return plans, history


def block_plans(n_blocks: int = 4, options=CADENCES) -> np.ndarray:
    """All plans that are piecewise constant over equal blocks of weeks."""
    grids = np.array(np.meshgrid(*[options] * n_blocks, indexing="ij")).reshape(n_blocks, -1).T
    per = N_WEEKS // n_blocks
    return np.repeat(grids, per, axis=1).astype(INT)


def evaluate_policy(sc: Scenarios, policy, reps: int, rng, zeta, weights=(0.4, 0.3, 0.3)):
    rep = sc.replicate(reps)
    out = simulate(rep, policy, rng)
    loss = scalar_loss(out, zeta, weights)
    return loss.reshape(sc.shape[0], reps), out


def summarize(loss_by_scenario: np.ndarray) -> dict:
    """Mean over scenarios of replicate means, with a scenario-bootstrap CI."""
    m = loss_by_scenario.mean(axis=1)
    rng = np.random.default_rng(0)
    boots = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(m.mean()), "ci95": [float(lo), float(hi)]}


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0) -> dict:
    """Scenario-paired difference of per-scenario means (a - b) with bootstrap CI."""
    d = a.mean(axis=1) - b.mean(axis=1)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)]}
