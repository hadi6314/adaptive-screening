"""Information-relaxation lower bounds on the loss of report-driven screening policies.

For one sample path, fix all of its randomness (``crnsim.PathBank``). With hindsight, the
best calendar for that path cannot be worse than what any policy achieves on it, since a
policy's schedule is itself a calendar. Averaging the hindsight optimum over paths gives a
lower bound on the expected loss of every non-anticipative policy (Brown, Smith and Sun, 2010).

The plain hindsight bound is loose, because hindsight exploits luck. A penalty fixes that.
It subtracts, along the replayed path, realized minus conditionally expected quantities:
the day's costs, plus value-weighted changes in the state counts. Every penalty term has
conditional mean zero given everything known when the day's decision was made, which includes
the scenario. So any non-anticipative policy has zero expected penalty, and the penalized
hindsight optimum is still a valid lower bound. Good value weights make it much tighter.

The search over calendars for each path is local (coordinate moves from several starts), so
the computed bound is an estimate from above of the exact relaxation bound; starting from the
policy's own realized calendar guarantees the estimate never exceeds the policy's loss on that
path.
"""

from __future__ import annotations

import numpy as np

from .crnsim import STATES, PathBank, crn_loss, run
from .fastsim import operating_index

TOL = 1e-12


def penalty_from_luck(luck: dict, zeta, weights=(0.4, 0.3, 0.3), value_mid=None, value_end=None,
                      cost_luck: bool = True) -> np.ndarray:
    """Penalty (C, P) from the realized-minus-expected pieces of ``crnsim.run(..., luck=True)``.

    cost_luck: include the day's cost surprises (weights / normalizers).
    value_mid, value_end: value weights (P, T, 9) for state counts after screening and at the
    end of the day; None leaves those terms out.
    """
    z = np.zeros(luck["mid_real"].shape[:2])
    w_inf, w_uipd, w_cost = (w / zz for w, zz in zip(weights, zeta))
    if cost_luck:
        r, e = luck["realized"], luck["expected"]
        z += w_inf * (r["infections"] - e["infections"]).sum(axis=-1)
        z += w_uipd * (r["uipd"] - e["uipd"]).sum(axis=-1)
        z += w_cost * 5.0 * (r["confirmations"] - e["confirmations"]).sum(axis=-1)
        z += w_cost * 10.0 * (r["fpq"] - e["fpq"]).sum(axis=-1)
    if value_mid is not None:
        z += np.einsum("cptk,ptk->cp", luck["mid_real"] - luck["mid_exp"], value_mid)
    if value_end is not None:
        z += np.einsum("cptk,ptk->cp", luck["end_real"] - luck["end_exp"], value_end)
    return z


def objective(bank: PathBank, calendars, zeta, penalty: dict | None = None):
    """Penalized loss (C, P) of calendars on the paths; penalty holds penalty_from_luck kwargs."""
    out = run(bank, calendars=calendars, luck=penalty is not None)
    loss = crn_loss(out, zeta)
    if penalty is not None:
        loss = loss - penalty_from_luck(out.luck, zeta, **penalty)
    return loss


def search(bank: PathBank, zeta, start: np.ndarray, penalty: dict | None = None, max_rounds: int = 60):
    """Hindsight search: one calendar per path, coordinate moves over operating days.

    Moves: switch a day on or off, or exchange it with the next operating day.
    start: (P, T) or (T,) bool. Returns calendars (P, T) and their penalized losses (P,).
    """
    P, T, _ = bank.shape
    opdays = np.flatnonzero(operating_index(bank.sc.operating) >= 0)
    cal = np.broadcast_to(np.asarray(start, bool), (P, T)).copy()
    cal[:, operating_index(bank.sc.operating) < 0] = False
    current = objective(bank, cal[None], zeta, penalty)[0]
    for _ in range(max_rounds):
        improved = False
        for i, j in enumerate(opdays):
            cand = np.repeat(cal[None], 2, axis=0)
            cand[0, :, j] = ~cand[0, :, j]
            if i + 1 < len(opdays):
                k = opdays[i + 1]
                cand[1, :, j], cand[1, :, k] = cal[:, k], cal[:, j]
            scores = objective(bank, cand, zeta, penalty)
            best = np.argmin(scores, axis=0)
            new = scores[best, np.arange(P)]
            ok = new < current - TOL
            if ok.any():
                cal[ok] = cand[best[ok], np.flatnonzero(ok)]
                current[ok] = new[ok]
                improved = True
        if not improved:
            break
    return cal, current


def best_hindsight(bank: PathBank, zeta, starts, penalty: dict | None = None):
    """Multi-start hindsight search; returns the best calendar and value per path."""
    best_cal, best = None, None
    for s in starts:
        cal, val = search(bank, zeta, s, penalty)
        if best is None:
            best_cal, best = cal, val
        else:
            better = val < best - TOL
            best_cal[better], best[better] = cal[better], val[better]
    return best_cal, best
