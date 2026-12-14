"""Hindsight (information-relaxation) bounds in the belief MDP, for school-size populations.

At school size the full-state relaxations of ``irbounds`` are uninformative: a decision maker
who sees the hidden epidemic gains far more than any report-driven policy could. Here the
relaxation is applied to the belief MDP instead (Haugh and Lacedelli, IEEE TAC 2020). The
state is the posterior over the hidden (E, I) counts given everything a report-driven policy
sees, with the scenario revealed; the stage cost is the conditional expected loss, so every
policy has the same expected loss as in the simulator. The only randomness left is the
observation noise: the true-positive, false-positive and departure counts, drawn by inverse
CDF from fixed uniforms (``belief.make_belief_paths``).

Revealing those uniforms in advance relaxes non-anticipativity. For each path, the best
calendar in hindsight costs no more than what any policy achieves on that path, so the mean
over paths bounds the expected loss of every report-driven full-roster policy from below. A
penalty with conditional mean zero (subtracted along the path) can tighten the bound without
breaking it.

The search over calendars is local (single-day flips and short moves of a screening day,
started from the policy's own realized calendar and other calendars), so the computed value
estimates the exact relaxation bound from above. Starting from a policy's realized calendar
guarantees that the estimate never exceeds that policy's cost on the path.
"""

from __future__ import annotations

import numpy as np

from .belief import BeliefModel, BeliefPaths, BeliefState
from .fastsim import Scenarios, operating_index
from .meanfield import mf_loss, simulate_mf

TOL = 1e-12


def run_suffixes(model: BeliefModel, paths: BeliefPaths, elem_path, calendars, start_days,
                 start_B, start_R, start_K, penalty=None, chunk: int = 256, value_fn=None):
    """Run element i under calendars[i] from day start_days[i] (state given) to the end.

    Elements join the batch on their start day, so candidates that differ from an incumbent
    from various days on cost sum(T - start_day) element-days in all.
    penalty: optional callable (day, terms, path_ids) -> (n,) subtracted from the day's cost.
    chunk: largest batch handed to one ``model.step`` call, in belief rows (bounds memory).
    Returns the suffix cost (n,), the maximum overflow (n,) and the kits left (n,).
    """
    sc = paths.sc
    T = sc.shape[1]
    elem_path = np.asarray(elem_path)
    start_days = np.asarray(start_days)
    order = np.argsort(start_days, kind="stable")
    first = start_days[order]
    ep = elem_path[order]
    cal = np.asarray(calendars, bool)[order]
    B = np.array(start_B[order], dtype=float, copy=True)
    R = np.array(start_R[order], dtype=np.int64, copy=True)
    K = np.array(start_K[order], dtype=np.int64, copy=True)
    opidx = operating_index(sc.operating)
    beta, xi = sc.beta[ep, :, 0], sc.xi[ep, :, 0]
    cpl, wself = sc.coupling[ep, 0], sc.W[ep, 0, 0]
    U = paths.u[ep]
    n = len(order)
    cost = np.zeros(n)
    over = np.zeros(n)
    ce = max(1, chunk // model.rows_per_element)
    for d in range(int(first.min()) if n else T, T):
        na = int(np.searchsorted(first, d, side="right"))
        for lo in range(0, na, ce):
            sl = slice(lo, min(na, lo + ce))
            st = BeliefState(B[sl], R[sl], K[sl])
            screen = cal[sl, d] & (opidx[d] >= 0)
            vt = value_fn(d + 1, ep[sl]) if value_fn is not None else None
            new, terms, ob = model.step(st, screen, beta[sl, d], xi[sl, d], cpl[sl], wself[sl], U[sl, d],
                                        value_tables=vt, elem_path=ep[sl], day=d)
            c = terms["cost"]
            if penalty is not None:
                c = c - penalty(d, terms, ep[sl])
            cost[sl] += c
            over[sl] = np.maximum(over[sl], terms["overflow"])
            B[sl], R[sl], K[sl] = new.B, new.R, new.K
    out_cost, out_over, out_K = np.empty(n), np.empty(n), np.empty(n, np.int64)
    out_cost[order], out_over[order], out_K[order] = cost, over, K
    return out_cost, out_over, out_K


def neighbours(cal: np.ndarray, opdays: np.ndarray, shifts=(1, 2)):
    """Single-day flips on operating days, and moves of one screening day by +-s operating days.

    Returns candidate calendars (C, T) and the first day on which each differs from ``cal``.
    """
    cands, t0 = [], []
    for t in opdays:
        c = cal.copy()
        c[t] = not c[t]
        cands.append(c)
        t0.append(t)
    screened = cal[opdays]
    for i in np.flatnonzero(screened):
        for s in shifts:
            for j in (i - s, i + s):
                if 0 <= j < len(opdays) and not screened[j]:
                    c = cal.copy()
                    c[opdays[i]] = False
                    c[opdays[j]] = True
                    cands.append(c)
                    t0.append(min(opdays[i], opdays[j]))
    return np.array(cands, bool).reshape(-1, len(cal)), np.array(t0, int)


def _incumbent(model, paths, path, cal, start=None, start_day=0, prior=None, penalty=None):
    """Run one calendar with kept states; splice onto ``prior`` before ``start_day``.

    "daily" and "cost" are penalized when a penalty is given (the search objective)."""
    res = model.run(paths, np.array([path]), calendars=cal[None], start=start, start_day=start_day,
                    keep_states=True, penalty=penalty)
    T = cal.shape[0]
    daily = res["daily"][0].copy()
    states = res["states"]
    if prior is not None:
        daily[:start_day] = prior["daily"][:start_day]
        states = prior["states"][:start_day] + states[start_day:]
    return {"cal": cal.copy(), "daily": daily, "states": states, "cost": float(daily.sum()),
            "overflow": float(res["overflow"][0]), "kits": int(res["kits"][0])}


def hindsight_search(model: BeliefModel, paths: BeliefPaths, path_ids, start_calendars,
                     max_rounds: int = 200, shifts=(1, 2), overflow_tol: float = 1e-6,
                     penalty=None, verbose: bool = False):
    """Local search over calendars, per path, from each start calendar.

    start_calendars: bool (P, S, T): S start calendars for each of the P paths.
    penalty: optional callable (day, terms, path_ids) -> (n,); the search then minimizes cost
    minus penalty, and all returned costs are of that objective.
    Returns best cost (P,), best calendar (P, T), the per-start final costs (P, S), the
    per-start starting costs (P, S) and the number of rounds used (P, S).
    """
    sc = paths.sc
    opdays = np.flatnonzero(operating_index(sc.operating) >= 0)
    path_ids = np.asarray(path_ids)
    P, S, T = start_calendars.shape
    model.strict = False
    inc = {}
    start_cost = np.zeros((P, S))
    for p in range(P):
        for s in range(S):
            inc[p, s] = _incumbent(model, paths, path_ids[p], np.asarray(start_calendars[p, s], bool),
                                   penalty=penalty)
            start_cost[p, s] = inc[p, s]["cost"]
    active = set(inc)
    rounds = np.zeros((P, S), int)
    nE, nI = model.nE, model.nI
    while active:
        keys = sorted(active)
        all_c, all_t0, owner = [], [], []
        for key in keys:
            c, t0 = neighbours(inc[key]["cal"], opdays, shifts)
            all_c.append(c)
            all_t0.append(t0)
            owner += [key] * len(t0)
        C = np.concatenate(all_c)
        t0 = np.concatenate(all_t0)
        n = len(t0)
        elem_path = np.array([path_ids[k[0]] for k in owner])
        sB = np.empty((n, nE, nI))
        sR = np.empty(n, np.int64)
        sK = np.empty(n, np.int64)
        prefix = np.empty(n)
        for i, (key, t) in enumerate(zip(owner, t0)):
            stt = inc[key]["states"][t]
            sB[i], sR[i], sK[i] = stt.B[0], stt.R[0], stt.K[0]
            prefix[i] = inc[key]["daily"][:t].sum()
        suffix, over, kits = run_suffixes(model, paths, elem_path, C, t0, sB, sR, sK, penalty=penalty)
        total = prefix + suffix
        total[(over > overflow_tol) | (kits < 0)] = np.inf
        pos = 0
        for key, c in zip(keys, all_c):
            m = len(c)
            j = int(np.argmin(total[pos:pos + m]))
            best = total[pos + j]
            if best < inc[key]["cost"] - TOL:
                tj = int(t0[pos + j])
                inc[key] = _incumbent(model, paths, path_ids[key[0]], C[pos + j],
                                      start=inc[key]["states"][tj], start_day=tj, prior=inc[key],
                                      penalty=penalty)
                rounds[key] += 1
                if rounds[key] >= max_rounds:
                    active.discard(key)
            else:
                active.discard(key)
            pos += m
        if verbose:
            print(f"  round: {len(keys)} incumbents, {n} candidates, {len(active)} still improving", flush=True)
    final = np.array([[inc[p, s]["cost"] for s in range(S)] for p in range(P)])
    best_s = final.argmin(axis=1)
    best_cal = np.array([inc[p, best_s[p]]["cal"] for p in range(P)])
    return {"cost": final.min(axis=1), "calendar": best_cal, "final": final, "start": start_cost,
            "rounds": rounds}


# ---------------------------------------------------------------------------------- penalties

def hat_basis(T: int, step: int = 14) -> np.ndarray:
    """Piecewise-linear hat functions on days 0..T-1 with knots every ``step`` days: (T, J)."""
    knots = np.arange(0, T - 1 + step, step).astype(float)
    knots[-1] = min(knots[-1], T - 1)
    knots = np.unique(knots)
    t = np.arange(T, dtype=float)[:, None]
    H = np.zeros((T, len(knots)))
    for j, k in enumerate(knots):
        left = knots[j - 1] if j > 0 else None
        right = knots[j + 1] if j + 1 < len(knots) else None
        h = np.zeros(T)
        if left is not None:
            m = (t[:, 0] >= left) & (t[:, 0] <= k)
            h[m] = (t[m, 0] - left) / (k - left)
        if right is not None:
            m = (t[:, 0] >= k) & (t[:, 0] <= right)
            h[m] = (right - t[m, 0]) / (right - k)
        h[int(k)] = 1.0
        H[:, j] = h
    return H


def _fit_slopes(Y, X, H, w, ridge):
    """Least squares Y ~ sum_j H_j(t) (a_j + b_j . X) over the rows with weight w; returns b(t)."""
    n, T, F = X.shape
    J = H.shape[1]
    Hb = np.broadcast_to(H[None], (n, T, J))
    D = np.concatenate([Hb, (Hb[..., :, None] * X[..., None, :]).reshape(n, T, J * F)], axis=2)
    D = D[w].reshape(-1, J * (F + 1))
    y = Y[w].ravel()
    A = D.T @ D + ridge * np.eye(D.shape[1])
    coef = np.linalg.solve(A, D.T @ y)
    b = coef[J:].reshape(J, F)
    return H @ b                                                       # (T, F)


def fit_value_weights(model: BeliefModel, paths: BeliefPaths, policy, knot_step: int = 14,
                      ridge: float = 1e-6):
    """Per-scenario weights on the posterior means for the linear belief penalty.

    Runs ``policy`` on ``paths`` (training paths, independent of those the bound is computed
    on) and regresses its realized cost-to-go on the posterior means, separately for each
    scenario, with coefficients that vary smoothly over the days (hat basis):
      after the screen observation: w_inf * expected infections today + later costs,
        on the means of E and I left and the roster (screening days only);
      after the departure observation: later costs, on the means of E and I and the roster.
    Returns {"scenario": ids, "post": (n_scen, T, 3), "dep": (n_scen, T, 3)}; the weights are
    fixed functions of scenario and day, so the penalty built from them stays valid.
    """
    T = paths.sc.shape[1]
    H = hat_basis(T, knot_step)
    res = model.run(paths, np.arange(len(paths.scenario)), policy=policy, record=True)
    rec = res["records"]
    later = np.cumsum(rec["cost"][:, ::-1], axis=1)[:, ::-1] - rec["cost"]      # sum over days > t
    Y_dep = later
    Y_post = model.w_inf * rec["infections"] + later
    means = rec["means"].copy()
    scen_ids = np.unique(paths.scenario)
    post_w = np.zeros((len(scen_ids), T, 3))
    dep_w = np.zeros((len(scen_ids), T, 3))
    for i, sid in enumerate(scen_ids):
        rows = paths.scenario == sid
        X_post, X_dep = means[rows][..., 0:3].copy(), means[rows][..., 3:6].copy()
        X_post[..., 2] -= X_post[..., 2].mean()
        X_dep[..., 2] -= X_dep[..., 2].mean()
        dep_w[i] = _fit_slopes(Y_dep[rows], X_dep, H, np.ones(X_dep.shape[:2], bool), ridge)
        scr = rec["screen"][rows]
        if scr.sum() > 4 * H.shape[1]:
            post_w[i] = _fit_slopes(Y_post[rows], X_post, H, scr, ridge)
        else:
            post_w[i] = dep_w[i]
    return {"scenario": scen_ids, "post": post_w, "dep": dep_w}


class LinearBeliefPenalty:
    """z_t = w_post(s, t) . (E1, I1, R1) + w_dep(s, t) . (E2, I2, R2) from the step's surprises.

    Kept for comparison: in the school pilot, penalties linear in the posterior means (weights
    from ``fit_value_weights`` or ``mf_value_weights``) did not tighten the bound, because their
    fixed marginal values undercharge the luck of sparse calendars. ``ContinuationValue`` does.

    The surprises have conditional mean zero given what was known before each observation and
    the weights depend only on the scenario and the day, so E[sum_t z_t] = 0 under every
    non-anticipative policy: subtracting z keeps the hindsight bound valid.
    """

    def __init__(self, weights: dict, paths: BeliefPaths, scale: float = 1.0):
        index = {int(s): i for i, s in enumerate(weights["scenario"])}
        self.row = np.array([index[int(s)] for s in paths.scenario])   # path -> weight row
        self.post = weights["post"] * scale
        self.dep = weights["dep"] * scale

    def __call__(self, day: int, terms: dict, path_ids) -> np.ndarray:
        r = self.row[np.asarray(path_ids)]
        L = terms["luck"]
        return (self.post[r, day] * L[:, 0:3]).sum(axis=1) + (self.dep[r, day] * L[:, 4:7]).sum(axis=1)


# ------------------------------------------------------------------------- backward sweeps

def _incumbents(model, paths, path_list, cals, penalty=None, value_fn=None, keep=None):
    """Run calendars (n, T); keep the start-of-day states of the days in ``keep`` (default all).

    Returns the per-day states (a list over days, None where not kept) and the objectives."""
    ks = True if keep is None else np.asarray(sorted(keep))
    res = model.run(paths, np.asarray(path_list), calendars=cals, keep_states=ks, penalty=penalty,
                    value_fn=value_fn)
    return {"S": res["states"], "daily": res["daily"], "cost": res["daily"].sum(axis=1),
            "overflow": res["overflow"], "kits": res["kits"]}


def hindsight_sweep(model: BeliefModel, paths: BeliefPaths, path_ids, start_calendars,
                    max_passes: int = 50, shifts=(1, 2), overflow_tol: float = 1e-6, penalty=None,
                    value_fn=None, verbose: bool = False, checkpoint: int = 0):
    """Local search by backward passes over the operating days, per path and start calendar.

    At day t (from the last day back) the candidates are the flip of day t and the moves of a
    screening day between t and t +- s that first change the calendar at t. They need only the
    state at the start of day t, which later accepted changes leave intact, so one pass can
    accept many moves. Passes repeat until one accepts nothing: the result is a local optimum
    for the same flip-and-move neighbourhood as ``hindsight_search``.
    checkpoint k > 0: keep the incumbents' states only every k days, and recompute the k days
    of a block from its first day when the pass reaches it (memory / about T / 2k, one extra
    run per pass; results are identical).
    Returns the same fields as ``hindsight_search`` (rounds = passes that changed something).
    """
    sc = paths.sc
    opdays = np.flatnonzero(operating_index(sc.operating) >= 0)
    path_ids = np.asarray(path_ids)
    P, S, T = start_calendars.shape
    model.strict = False
    ck = int(checkpoint)
    keep = None if ck <= 0 else range(0, T, ck)
    keys = [(p, s) for p in range(P) for s in range(S)]
    cal = np.array([np.asarray(start_calendars[p, s], bool) for p, s in keys])
    kpath = np.array([path_ids[p] for p, s in keys])
    inc = _incumbents(model, paths, kpath, cal, penalty, value_fn, keep)
    start_cost = inc["cost"].copy()
    # a start whose own run overflows the grid is not searched
    active = np.flatnonzero((inc["overflow"] <= overflow_tol) & (inc["kits"] >= 0))
    dead = np.setdiff1d(np.arange(len(keys)), active)
    total = inc["cost"].copy()
    total[dead] = np.inf
    passes = np.zeros(len(keys), int)
    for _ in range(max_passes):
        if active.size == 0:
            break
        changed = np.zeros(len(keys), bool)
        block, pos = {}, np.full(len(keys), -1)
        pos[active] = np.arange(active.size)
        for t in opdays[::-1]:
            j = int(np.searchsorted(opdays, t))
            elems, cands = [], []
            for k in active:
                c0 = cal[k]
                c = c0.copy(); c[t] = not c[t]
                elems.append(k); cands.append(c)
                for s_ in shifts:
                    if j + s_ < len(opdays):
                        t2 = opdays[j + s_]
                        if c0[t] != c0[t2]:
                            c = c0.copy(); c[t], c[t2] = c0[t2], c0[t]
                            elems.append(k); cands.append(c)
            elems = np.array(elems)
            C = np.array(cands)
            n = len(elems)
            if ck > 0:
                if t not in block:
                    # days of t's block: calendar days before the block's end are unchanged in this pass
                    b0 = (t // ck) * ck
                    s0 = inc["S"][b0]
                    r = model.run(paths, kpath[active], calendars=cal[active],
                                  start=BeliefState(s0.B[active], s0.R[active], s0.K[active]), start_day=b0,
                                  end_day=min(b0 + ck, T), keep_states=True)
                    block = {d: r["states"][d] for d in range(b0, min(b0 + ck, T))}
                st, ix = block[t], pos[elems]
            else:
                st, ix = inc["S"][t], elems
            suffix, over, kits = run_suffixes(model, paths, kpath[elems], C, np.full(n, t),
                                              st.B[ix], st.R[ix], st.K[ix], penalty=penalty, value_fn=value_fn)
            suffix[(over > overflow_tol) | (kits < 0)] = np.inf
            prefix = inc["daily"][elems, :t].sum(axis=1)
            for k in np.unique(elems):
                m = np.flatnonzero(elems == k)
                b = m[np.argmin(suffix[m])]
                if prefix[b] + suffix[b] < total[k] - TOL:
                    cal[k] = C[b]
                    total[k] = prefix[b] + suffix[b]
                    changed[k] = True
        block = None
        upd = np.flatnonzero(changed)
        if upd.size:
            new = _incumbents(model, paths, kpath[upd], cal[upd], penalty, value_fn, keep)
            for d, s_new in enumerate(new["S"]):
                if s_new is not None:
                    s_old = inc["S"][d]
                    s_old.B[upd], s_old.R[upd], s_old.K[upd] = s_new.B, s_new.R, s_new.K
            for f in ("daily", "cost", "overflow", "kits"):
                inc[f][upd] = new[f]
            total[upd] = new["cost"]
            passes[upd] += 1
        if verbose:
            print(f"  pass: {active.size} incumbents, {upd.size} changed, mean objective "
                  f"{np.mean(total[np.isfinite(total)]):.4f}", flush=True)
        active = upd
    final = total.reshape(P, S)
    best_s = final.argmin(axis=1)
    best_cal = np.array([cal[p * S + best_s[p]] for p in range(P)])
    return {"cost": final.min(axis=1), "calendar": best_cal, "final": final,
            "start": start_cost.reshape(P, S), "rounds": passes.reshape(P, S)}


def mf_value_weights(sc: Scenarios, scen_ids, calendars, zeta, weights=(0.4, 0.3, 0.3),
                     knot_step: int = 7, q_dep: float | None = None) -> dict:
    """Penalty weights from mean-field marginal values under reference calendars.

    For each scenario (rows of ``sc`` picked by ``scen_ids``) and knot day t, the change in
    mean-field loss from one more exposed or infectious person in place of a susceptible, and
    from one more susceptible, right after day t's screening, with ``calendars`` (n, T) held
    fixed. Interpolated linearly between knots. The departure-surprise weights reuse them, with
    the infectious weight divided by the chance of not departing (that person stayed).
    Returns the same layout as ``fit_value_weights``.
    """
    from .belief import BeliefModel  # q_dep default from the disease model
    scen_ids = np.asarray(scen_ids)
    sub = sc.take(scen_ids)
    n, T, _ = sub.shape
    knots = np.unique(np.append(np.arange(0, T, knot_step), T - 1))
    J = len(knots)
    C = 1 + 3 * J
    bump = np.zeros((C, n, T, 3))
    for j, t in enumerate(knots):
        bump[1 + 3 * j, :, t] = (-1.0, 1.0, 0.0)     # S -> E
        bump[2 + 3 * j, :, t] = (-1.0, 0.0, 1.0)     # S -> I
        bump[3 + 3 * j, :, t] = (1.0, 0.0, 0.0)      # one more susceptible
    days = np.broadcast_to(np.asarray(calendars, bool)[None], (C, n, T))
    loss = mf_loss(simulate_mf(sub, days, bump_post=bump), zeta, weights)   # (C, n)
    d = (loss[1:] - loss[0][None]).reshape(J, 3, n)                         # (knot, field, scen)
    post = np.empty((n, T, 3))
    for f in range(3):
        for i in range(n):
            post[i, :, f] = np.interp(np.arange(T), knots, d[:, f, i])
    if q_dep is None:
        q_dep = BeliefModel(GE=1, GI=1).q_dep
    dep = post.copy()
    dep[..., 1] /= (1.0 - q_dep)
    return {"scenario": scen_ids, "post": post, "dep": dep}


# ------------------------------------------------------------ concave (continuation) penalty

def mf_continuation_tables(sc: Scenarios, scen_ids, ref_calendars, zeta, weights=(0.4, 0.3, 0.3),
                           horizon_opdays: int = 15) -> dict:
    """Mean-field values of "next full screen on the j-th operating day from t, then the reference".

    For each scenario, day t (0..T) and j = 0..horizon_opdays-1, the continuation calendar keeps
    the reference calendar before t, screens on no day from t until the j-th operating day on or
    after t, screens that day, and follows the reference calendar afterwards. Its mean-field loss
    is linearized at the start of day t around the reference trajectory: one more exposed or
    infectious person in place of a susceptible, and one more susceptible (finite differences).
    Intercepts are total losses, which differ from costs-to-go by a constant per (scenario, t);
    the penalty is unaffected by such constants. Day T is all zeros (nothing left).
    Returns {"scenario", "A": (n, T+1, J), "theta": (n, T+1, J, 3) per (E, I, R), "ref": (n, T+1, 3)
    reference (E, I, roster) at the start of each day}. The value of a belief with means (E, I)
    and roster R at the start of day t is then approximated by
    min_j A[t, j] + theta[t, j] . ((E, I, R) - ref[t]).
    """
    scen_ids = np.asarray(scen_ids)
    sub = sc.take(scen_ids)
    n, T, _ = sub.shape
    J = int(horizon_opdays)
    op = operating_index(sub.operating) >= 0
    opdays = np.flatnonzero(op)
    ref = np.asarray(ref_calendars, bool)
    # reference trajectory: exposed, infectious and roster at the start of each day
    st = {}
    simulate_mf(sub, ref[None], states_out=st)
    refstate = st["start"][0]                                   # (n, T + 1, 3)
    A = np.zeros((n, T + 1, J))
    theta = np.zeros((n, T + 1, J, 3))
    for t in range(T):
        later = opdays[opdays >= t]
        C0 = []
        for j in range(J):
            cal = ref.copy()
            cal[:, t:] = False
            if j < len(later):
                cal[:, later[j]] = True
                cal[:, later[j] + 1:] = ref[:, later[j] + 1:]
            C0.append(cal)
        C0 = np.stack(C0)                                       # (J, n, T)
        days = np.concatenate([C0] * 4)                         # base, E, I, R bumps
        bump = np.zeros((4 * J, n, T, 3))
        bump[J:2 * J, :, t] = (-1.0, 1.0, 0.0)
        bump[2 * J:3 * J, :, t] = (-1.0, 0.0, 1.0)
        bump[3 * J:, :, t] = (1.0, 0.0, 0.0)
        loss = mf_loss(simulate_mf(sub, days, bump_pre=bump), zeta, weights)   # (4J, n)
        base = loss[:J]
        A[:, t] = base.T
        for f in range(3):
            theta[:, t, :, f] = (loss[(f + 1) * J:(f + 2) * J] - base).T
    return {"scenario": scen_ids, "A": A, "theta": theta, "ref": refstate}


class ContinuationValue:
    """value_fn for ``BeliefModel.run``/``step`` from ``mf_continuation_tables`` output, with the
    matching penalty callable (the step's terms["penalty"], times ``scale``)."""

    def __init__(self, tables: dict, paths: BeliefPaths, scale: float = 1.0):
        index = {int(s): i for i, s in enumerate(tables["scenario"])}
        self.row = np.array([index[int(s)] for s in paths.scenario])
        self.A, self.theta, self.ref = tables["A"], tables["theta"], tables["ref"]
        self.scale = scale

    def __call__(self, day: int, path_ids):
        r = self.row[np.asarray(path_ids)]
        return self.A[r, day], self.theta[r, day], self.ref[r, day]

    def penalty(self, day: int, terms: dict, path_ids) -> np.ndarray:
        return self.scale * terms["penalty"]


# ------------------------------------------------------------------- batch runs (workers)

# Settings of the school-size regimes, from the Stage 1 tuning (scripts/cadence_regimes.py on the
# school banks): the best static weekly plan and the selected threshold rule (confirmed
# positives, reviewed daily), a belief grid large enough for each regime's outbreaks, and the
# search's start calendars. With wide transmission and surges, never screening lets outbreaks
# outgrow the grid, so that start would be discarded after an expensive full-grid run.
SCHOOL_SETTINGS = {
    "school_1000": {"static_plan": [3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 3, 3, 3, 5, 3, 5],
                    "rule": (0.001, 0.002, 0.004, 5, 3), "grid": (60, 40),
                    "starts": ("rule", "static", "empty")},
    "school_1000_wide_surge": {"static_plan": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 3, 3, 0],
                               "rule": (0.0001, 0.004, 0.008, 5, 5), "grid": (120, 80),
                               "starts": ("rule", "static")},
}
START_NAMES = ("rule", "static", "empty")

_WORKER_CACHE: dict = {}


def _worker_bank(regime: str):
    if regime not in _WORKER_CACHE:
        from .regimes import regime_banks
        _WORKER_CACHE[regime] = regime_banks(regime)[1]
    return _WORKER_CACHE[regime]


def bound_task(task: dict) -> list[dict]:
    """Hindsight bounds for a few paths (one worker task).

    task: regime, zeta, scenarios and replicates (lists), master_seed, penalty ("none" or
    "continuation"), scale, tables (continuation tables restricted to these scenarios, or None),
    and optionally starts (names from START_NAMES; default: the regime's) and mem_budget.
    Returns one row per path.
    """
    import time as _time
    from . import policies as P
    from .belief import make_belief_paths
    from .meanfield import weekly_calendar
    t0 = _time.time()
    regime = task["regime"]
    cfg = SCHOOL_SETTINGS[regime]
    test = _worker_bank(regime)
    bm = BeliefModel(GE=cfg["grid"][0], GI=cfg["grid"][1], zeta=tuple(task["zeta"]))
    if task.get("mem_budget"):
        bm.mem_budget = int(task["mem_budget"])
    scen = np.asarray(task["scenarios"])
    reps = np.asarray(task["replicates"])
    paths = make_belief_paths(test, scen, reps, master_seed=int(task["master_seed"]))
    pid = np.arange(len(scen))
    static = weekly_calendar(np.array(cfg["static_plan"]), test.operating)
    rule = P.ThresholdCadence(*cfg["rule"], signal="confirmed", review="daily")
    rr = bm.run(paths, pid, policy=rule)
    st = bm.run(paths, pid, calendars=np.tile(static, (len(pid), 1)))
    names = tuple(task.get("starts") or cfg["starts"])
    if not names or any(nm not in START_NAMES for nm in names):
        raise ValueError(f"starts must be names from {START_NAMES}")
    cal_of = {"rule": rr["days"], "static": np.tile(static, (len(pid), 1)),
              "empty": np.zeros((len(pid), static.size), bool)}
    starts = np.stack([cal_of[nm] for nm in names], axis=1)
    kw = {}
    if task["penalty"] == "continuation":
        cv = ContinuationValue(task["tables"], paths, scale=float(task.get("scale", 1.0)))
        kw = {"penalty": cv.penalty, "value_fn": cv}
    res = hindsight_sweep(bm, paths, pid, starts, **kw)
    rows = []
    for i in range(len(pid)):
        rows.append({
            "scenario": int(scen[i]), "replicate": int(reps[i]),
            "rule": float(rr["cost"][i]), "rule_screens": int(rr["days"][i].sum()),
            "static": float(st["cost"][i]),
            "starts": list(names),
            **{f"{nm}_objective": float(res["start"][i, j]) for j, nm in enumerate(names)},
            "bound": float(res["cost"][i]), "bound_by_start": [float(v) for v in res["final"][i]],
            "passes_by_start": [int(v) for v in res["rounds"][i]],
            "bound_screens": int(res["calendar"][i].sum()),
            "rule_overflow": float(rr["overflow"][i]), "static_overflow": float(st["overflow"][i]),
        })
    for r in rows:
        r["seconds_task"] = _time.time() - t0
    return rows
