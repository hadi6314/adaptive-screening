"""Deterministic schedule search under the mean-field model.

Two action classes:
- weekly cadence plans: one interval per week from (0, 5, 3, 1), as the Stage 1 static plans;
- daily calendars: any set of operating days on which the full roster is screened. This class
  contains every schedule an adaptive cadence rule can produce, including rules that review
  daily.

For each class the search finds either one common schedule for all scenarios (static) or one
schedule per scenario (scenario known in advance). Evaluations are exact under the mean-field
model, with no Monte Carlo noise, but the search is local:
- coordinate sweeps (one week, or one day, at a time);
- steepest moves over all pairs of changes;
- several starting points.
``random_restart_gap`` estimates how far from the best schedule the search stops.
"""

from __future__ import annotations

import itertools

import numpy as np

from .fastsim import Scenarios, operating_index
from .meanfield import mf_loss, simulate_mf, weekly_calendar
from .policies import CADENCES

TOL = 1e-12


def _evaluate(sc: Scenarios, days: np.ndarray, zeta) -> np.ndarray:
    """MF loss of candidate calendars days (C, S or 1, T): returns (C, S)."""
    return mf_loss(simulate_mf(sc, days), zeta)


def _accept(scores: np.ndarray, current: np.ndarray, per_scenario: bool):
    """Index of the best candidate for each scenario (or overall) and whether it improves."""
    if per_scenario:
        best = np.argmin(scores, axis=0)
        new = scores[best, np.arange(scores.shape[1])]
        return best, new < current - TOL, new
    mean = scores.mean(axis=1)
    best = int(np.argmin(mean))
    better = mean[best] < current.mean() - TOL
    return np.full(scores.shape[1], best), np.full(scores.shape[1], better), scores[best]


# ------------------------------------------------------------------ weekly cadence plans


def search_weekly(sc: Scenarios, zeta, per_scenario: bool, start: np.ndarray, options=CADENCES,
                  pairs: bool = True, max_rounds: int = 100):
    """Local search over weekly plans from ``start`` ((n_weeks,) or (S, n_weeks)).

    Returns plans (S, n_weeks) and their MF losses (S,). Static plans are identical rows.
    """
    S = sc.shape[0]
    n_weeks = (sc.shape[1] + 6) // 7
    plans = np.broadcast_to(np.asarray(start, np.int64), (S, n_weeks)).copy()
    rows = S if per_scenario else 1
    current = _evaluate(sc, weekly_calendar(plans[None, :rows], sc.operating), zeta)[0]
    current = np.broadcast_to(current, (S,)).copy()
    opts = np.asarray(options, np.int64)
    for _ in range(max_rounds):
        improved = False
        # coordinate sweep: one week at a time, all options at once
        for w in range(n_weeks):
            cand = np.repeat(plans[None, :rows], len(opts), axis=0)
            cand[:, :, w] = opts[:, None]
            scores = _evaluate(sc, weekly_calendar(cand, sc.operating), zeta)
            best, ok, new = _accept(scores, current, per_scenario)
            if ok.any():
                idx = np.flatnonzero(ok)
                plans[idx, w] = opts[best[idx]]
                current[idx] = new[idx]
                improved = True
        if improved or not pairs:
            if not improved:
                break
            continue
        # steepest move over all pairs of weeks and option pairs
        combos = [(w1, w2, o1, o2) for w1, w2 in itertools.combinations(range(n_weeks), 2)
                  for o1 in opts for o2 in opts]
        cand = np.repeat(plans[None, :rows], len(combos), axis=0)
        for c, (w1, w2, o1, o2) in enumerate(combos):
            cand[c, :, w1] = o1
            cand[c, :, w2] = o2
        scores = _evaluate(sc, weekly_calendar(cand, sc.operating), zeta)
        best, ok, new = _accept(scores, current, per_scenario)
        if not ok.any():
            break
        idx = np.flatnonzero(ok)
        plans[idx] = cand[best[idx], np.minimum(idx, rows - 1)]
        current[idx] = new[idx]
    return plans, current


def block_plans(n_blocks: int = 4, n_weeks: int = 16, options=CADENCES) -> np.ndarray:
    """All plans that are constant over ``n_blocks`` equal blocks of weeks."""
    grid = np.array(list(itertools.product(options, repeat=n_blocks)), np.int64)
    return np.repeat(grid, n_weeks // n_blocks, axis=1)


def best_block_plan(sc: Scenarios, zeta, per_scenario: bool, n_blocks: int = 4) -> np.ndarray:
    """Best block plan per scenario (S, n_weeks) or overall (n_weeks,), by exhaustive search."""
    blocks = block_plans(n_blocks, (sc.shape[1] + 6) // 7)
    scores = _evaluate(sc, weekly_calendar(blocks[:, None, :], sc.operating), zeta)  # (C, S)
    if per_scenario:
        return blocks[np.argmin(scores, axis=0)]
    return blocks[int(np.argmin(scores.mean(axis=1)))]


def best_weekly(sc: Scenarios, zeta, per_scenario: bool, extra_starts=(), options=CADENCES):
    """Multi-start weekly search: constant plans, the best block plan and ``extra_starts``."""
    n_weeks = (sc.shape[1] + 6) // 7
    starts = [np.full(n_weeks, k, np.int64) for k in (3, 5, 1)]
    starts.append(best_block_plan(sc, zeta, per_scenario))
    starts.extend(np.asarray(s, np.int64) for s in extra_starts)
    best_plans, best_loss = None, None
    for s in starts:
        plans, loss = search_weekly(sc, zeta, per_scenario, s, options)
        if best_loss is None:
            best_plans, best_loss = plans, loss
            continue
        if per_scenario:
            better = loss < best_loss - TOL
            best_plans[better], best_loss[better] = plans[better], loss[better]
        elif loss.mean() < best_loss.mean() - TOL:
            best_plans, best_loss = plans, loss
    return best_plans, best_loss


# ------------------------------------------------------------------ daily calendars


def search_calendar(sc: Scenarios, zeta, per_scenario: bool, start: np.ndarray, pairs: bool = True,
                    max_rounds: int = 200):
    """Local search over daily calendars (screening days on operating days only).

    Moves: switch one operating day on or off; move a screening day to the next operating day;
    and, once those stall, the best switch of any two operating days. start: (T,) or (S, T) bool.
    """
    S, T, _ = sc.shape
    opdays = np.flatnonzero(operating_index(sc.operating) >= 0)
    rows = S if per_scenario else 1
    cal = np.broadcast_to(np.asarray(start, bool), (S, T)).copy()
    cal[:, operating_index(sc.operating) < 0] = False
    current = np.broadcast_to(_evaluate(sc, cal[None, :rows], zeta)[0], (S,)).copy()
    for _ in range(max_rounds):
        improved = False
        for i, j in enumerate(opdays):
            cand = np.repeat(cal[None, :rows], 2, axis=0)
            cand[0, :, j] = ~cand[0, :, j]  # switch day j
            if i + 1 < len(opdays):  # exchange day j with the next operating day
                k = opdays[i + 1]
                cand[1, :, j], cand[1, :, k] = cal[:rows, k], cal[:rows, j]
            scores = _evaluate(sc, cand, zeta)
            best, ok, new = _accept(scores, current, per_scenario)
            if ok.any():
                idx = np.flatnonzero(ok)
                cal[idx] = cand[best[idx], np.minimum(idx, rows - 1)]
                current[idx] = new[idx]
                improved = True
        if improved or not pairs:
            if not improved:
                break
            continue
        combos = list(itertools.combinations(opdays, 2))
        cand = np.repeat(cal[None, :rows], len(combos), axis=0)
        for c, (j, k) in enumerate(combos):
            cand[c, :, j] = ~cand[c, :, j]
            cand[c, :, k] = ~cand[c, :, k]
        scores = _evaluate(sc, cand, zeta)
        best, ok, new = _accept(scores, current, per_scenario)
        if not ok.any():
            break
        idx = np.flatnonzero(ok)
        cal[idx] = cand[best[idx], np.minimum(idx, rows - 1)]
        current[idx] = new[idx]
    return cal, current


def best_calendar(sc: Scenarios, zeta, per_scenario: bool, starts):
    """Multi-start calendar search from the given calendars ((T,) or (S, T) each)."""
    best_cal, best_loss = None, None
    for s in starts:
        cal, loss = search_calendar(sc, zeta, per_scenario, s)
        if best_loss is None:
            best_cal, best_loss = cal, loss
            continue
        if per_scenario:
            better = loss < best_loss - TOL
            best_cal[better], best_loss[better] = cal[better], loss[better]
        elif loss.mean() < best_loss.mean() - TOL:
            best_cal, best_loss = cal, loss
    return best_cal, best_loss


# ------------------------------------------------------------------ search quality


def random_restart_gap(sc: Scenarios, zeta, found_loss: np.ndarray, n_starts: int, rng,
                       options=CADENCES) -> dict:
    """Per-scenario weekly search from random plans; how often and by how much they beat
    ``found_loss`` (the multi-start result for the same scenarios)."""
    n_weeks = (sc.shape[1] + 6) // 7
    best = np.full(sc.shape[0], np.inf)
    for _ in range(n_starts):
        start = rng.choice(np.asarray(options), size=(sc.shape[0], n_weeks))
        _, loss = search_weekly(sc, zeta, True, start, options)
        best = np.minimum(best, loss)
    gap = found_loss - best
    return {"n_scenarios": int(sc.shape[0]), "n_random_starts": n_starts,
            "share_improved": float(np.mean(gap > 1e-9)), "mean_improvement": float(np.mean(np.maximum(gap, 0))),
            "max_improvement": float(np.max(np.maximum(gap, 0)))}
