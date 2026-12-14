"""Large-population ceilings when part of the scenario is revealed only as the episode unfolds.

The scenario-known ceiling (``mfsearch``) lets the decision maker see the whole scenario at the
start, including the week an importation surge will begin. No report-driven policy knows that in
advance. In the large-population limit, reports reveal the rest of the scenario within days:
the epidemic is nearly deterministic, and the roster and screening results measure it. A surge,
however, shows only after it starts (see ``reveal_day``):
- its first exposures appear in screening results the next day, so a screen on the day after
  the surge starts reveals it to the decision two days after the start;
- without that screen, departures of the newly infectious change the roster, which the decision
  three days after the start sees.

A report-driven policy is then a contingency plan: one calendar until the surge is revealed, and
from then on a calendar that may depend on when it started. The best such plan, found by local
search under mean field, is the large-population optimum with the surge timing hidden, and
``static - optimum`` is the ceiling on the value of adaptivity without foresight of the surge.

``search_contingent`` handles a general information tree over rows (scenario variants):
- before day ``d0`` every row follows one root calendar (nothing is known yet);
- from ``d0`` until its surge is revealed, a row follows its group's calendar (the group's
  scenario is known, but not when its surge starts);
- afterwards it follows its own calendar.
``surge_variants`` builds the rows: each base scenario with its surge starting in each possible
week, equally likely, as in ``regimes.add_surges``.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .fastsim import Scenarios, operating_index
from .meanfield import mf_loss, simulate_mf
from .regimes import STAGE1_ZETA, SURGE_FACTOR, SURGE_LENGTH, SURGE_WEEKS

TOL = 1e-12


def surge_variants(base: Scenarios, weeks=SURGE_WEEKS, factor=SURGE_FACTOR, length=SURGE_LENGTH):
    """Every base scenario with its surge starting at each week start (rows scenario-major).

    Returns the variants, the base scenario of each row and the surge start day of each row.
    The surge multiplies the external hazard exactly as ``regimes.add_surges`` does.
    """
    S = base.shape[0]
    group = np.repeat(np.arange(S), len(weeks))
    starts = np.tile(7 * np.asarray(weeks, np.int64), S)
    rows = base.take(group)
    xi = rows.xi.copy()
    for r, s in enumerate(starts):
        xi[r, s:s + length, :] *= factor
    meta = dict(rows.meta, surge_start_day=starts.tolist())
    return dataclasses.replace(rows, xi=xi, meta=meta), group, starts


def reveal_day(pre: np.ndarray, starts: np.ndarray, d0: int = 0) -> np.ndarray:
    """Decision day from which each row's surge is known, in the large-population limit.

    pre: (..., R, T) calendars followed before the reveal; starts: (R,) surge start days, or -1
    for rows without a surge (never revealed: T). A surge starting on day s first changes the
    exposed count at the start of day s + 1. A screen that day measures it, and the decision of
    day s + 2 sees the result. Otherwise the roster first changes at the start of day s + 3,
    when the first newly infectious have left it. Days before d0 belong to the root, so the
    reveal is never earlier than d0.
    """
    starts = np.asarray(starts, np.int64)
    T = pre.shape[-1]
    has = starts >= 0
    nxt = np.where(has, np.minimum(starts + 1, T - 1), 0)
    screened = pre[..., np.arange(starts.size), nxt].astype(np.int64)
    d = np.where(has, starts + 3 - screened, T)
    return np.maximum(np.minimum(d, T), d0)


def realize(root, parent, leaf, group, starts, d0: int = 0):
    """Calendar each row follows, and its reveal day.

    root (..., T): before d0; parent (..., G, T): from d0 until the row's surge is revealed;
    leaf (..., R, T): afterwards. Leading candidate axes broadcast.
    """
    root, parent, leaf = (np.asarray(a, bool) for a in (root, parent, leaf))
    t = np.arange(leaf.shape[-1])
    pre = np.where(t < d0, root[..., None, :], parent[..., group, :])
    d = reveal_day(pre, starts, d0)
    return np.where(t < d[..., None], pre, leaf), d


def _losses(sc: Scenarios, cals: np.ndarray, zeta) -> np.ndarray:
    """Mean-field loss of each row under (C, R, T) calendars: (C, R)."""
    return mf_loss(simulate_mf(sc, cals), zeta)


def _swap_next(a: np.ndarray, j: int, k: int | None) -> np.ndarray:
    """Copies of a (..., T): day j switched, and days j and k exchanged (axis 0 of the result)."""
    out = np.repeat(a[None], 2, axis=0)
    out[0, ..., j] = ~out[0, ..., j]
    if k is not None:
        out[1, ..., j], out[1, ..., k] = a[..., k], a[..., j]
    return out


def search_contingent(sc: Scenarios, zeta, group, starts, root, parent, leaf, d0: int = 0,
                      levels=("parent", "leaf", "root"), max_rounds: int = 200, verbose: bool = False):
    """Local search over contingency plans, minimizing the mean loss over rows.

    sc: R rows; group (R,): contiguous blocks of equal size, one per information group (every row
    of a group is equally likely); starts (R,): surge start days (-1: no surge); root (T,),
    parent (G, T), leaf (R, T): starting calendars. Moves, as in ``mfsearch.search_calendar``:
    switch one operating day on or off, or exchange it with the next operating day.
    - leaf: per row (only days on or after the row's reveal day matter);
    - parent: per group, scored by the group's mean loss;
    - root: one calendar for all rows (days before d0), scored by the overall mean.
    Rounds repeat until none of the levels improves. Returns the three calendars and the loss
    of every row (R,).
    """
    group = np.asarray(group)
    starts = np.asarray(starts, np.int64)
    R, T = sc.shape[0], sc.shape[1]
    G = int(group.max()) + 1
    K = R // G
    if G * K != R or np.any(group != np.repeat(np.arange(G), K)):
        raise ValueError("groups must be contiguous blocks of equal size")
    op = operating_index(sc.operating) >= 0
    opdays = np.flatnonzero(op)
    root = np.array(np.broadcast_to(root, (T,)), bool) & op
    parent = np.array(np.broadcast_to(parent, (G, T)), bool) & op
    leaf = np.array(np.broadcast_to(leaf, (R, T)), bool) & op
    cal, _ = realize(root, parent, leaf, group, starts, d0)
    loss = _losses(sc, cal[None], zeta)[0]
    for rnd in range(max_rounds):
        improved = False
        for level in levels:
            for i, j in enumerate(opdays):
                if level == "root" and j >= d0:
                    break
                k = opdays[i + 1] if i + 1 < len(opdays) else None
                if level == "leaf":
                    cand = _swap_next(leaf, j, k)                                     # (2, R, T)
                    cals, _ = realize(root, parent, cand, group, starts, d0)
                    sc_ = _losses(sc, cals, zeta)
                    best = np.argmin(sc_, axis=0)
                    new = sc_[best, np.arange(R)]
                    ok = new < loss - TOL
                    if ok.any():
                        leaf[ok] = cand[best[ok], np.flatnonzero(ok)]
                        loss[ok] = new[ok]
                        improved = True
                elif level == "parent":
                    cand = _swap_next(parent, j, k)                                   # (2, G, T)
                    cals, _ = realize(root, cand, leaf, group, starts, d0)
                    sc_ = _losses(sc, cals, zeta)                                     # (2, R)
                    gm = sc_.reshape(2, G, K).mean(axis=2)
                    cur = loss.reshape(G, K).mean(axis=1)
                    best = np.argmin(gm, axis=0)
                    ok = gm[best, np.arange(G)] < cur - TOL
                    if ok.any():
                        parent[ok] = cand[best[ok], np.flatnonzero(ok)]
                        rows = ok[group]
                        loss[rows] = sc_[best[group], np.arange(R)][rows]
                        improved = True
                else:
                    cand = _swap_next(root, j, k)                                     # (2, T)
                    cals, _ = realize(cand, parent, leaf, group, starts, d0)
                    sc_ = _losses(sc, cals, zeta)
                    means = sc_.mean(axis=1)
                    b = int(np.argmin(means))
                    if means[b] < loss.mean() - TOL:
                        root = cand[b].copy()
                        loss = sc_[b].copy()
                        improved = True
        if verbose:
            print(f"  round {rnd + 1}: mean loss {loss.mean():.6f}", flush=True)
        if not improved:
            break
    return root, parent, leaf, loss


def group_mean(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Mean of x (..., R) over the rows of each contiguous, equal-size group: (..., G)."""
    G = int(np.asarray(group).max()) + 1
    return x.reshape(x.shape[:-1] + (G, -1)).mean(axis=-1)


def known_calendars(sc: Scenarios, zeta, plan_w, cal_d):
    """Scenario-known calendars as ``scripts/meanfield_bounds.py`` finds them: a per-scenario
    weekly search (extra start: the static weekly plan), then a per-scenario calendar search from
    its result and from the static calendar. Each row is searched on its own, so the result does
    not depend on which rows are searched together. Returns calendars (S, T) and MF losses (S,).
    """
    from .meanfield import weekly_calendar
    from .mfsearch import best_calendar, best_weekly
    kw, _ = best_weekly(sc, zeta, per_scenario=True, extra_starts=[plan_w])
    return best_calendar(sc, zeta, per_scenario=True, starts=[weekly_calendar(kw, sc.operating), cal_d])


def known_task(task: dict):
    """Worker for ``known_calendars`` on a slice of rows. task: regime, n_scenarios, variants
    (bool: the surge-week variants of the surge-free bank, else the test bank), rows (indices),
    plan_w, cal_d (static weekly plan and static calendar)."""
    from .regimes import regime_banks
    regime = task["regime"]
    if task["variants"]:
        _, base, _ = regime_banks(regime, surges=False)
        sc = surge_variants(base.take(np.arange(task["n_scenarios"])))[0]
    else:
        sc = regime_banks(regime)[1].take(np.arange(task["n_scenarios"]))
    idx = np.asarray(task["rows"])
    cal, loss = known_calendars(sc.take(idx), STAGE1_ZETA[regime], np.asarray(task["plan_w"]),
                                np.asarray(task["cal_d"], bool))
    return idx, cal, loss
