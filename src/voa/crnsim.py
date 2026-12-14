"""Individual-level simulator with common random numbers, for small single-site populations.

Every person is tracked. All randomness of a sample path is fixed in advance as three uniforms
per person and day, so the same path can be replayed under any screening calendar or policy:

- ``u_sel``: selection key when only part of the roster can be screened (lowest keys first);
- ``u_test``: test outcome for a screened person;
- ``u_trans``: the person's transition that day. Its meaning depends on the person's state:
  infection if susceptible; otherwise progression, symptom onset, recovery or death.

Given the current state, every transition has the same conditional law as in
``fastsim.simulate``, which draws binomial and hypergeometric counts. Expected outcomes
therefore agree; this module only couples sample paths across schedules. The daily event order
and accounting are those of ``fastsim.simulate``. Only one site (M = 1) is supported.

``run`` also returns the realized and conditionally expected day costs and state changes. The
information-relaxation bounds in ``irbounds`` use them for their penalties.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fastsim import Assay, Disease, Observation, Scenarios, _competing, operating_index

S_, E_, I_, P_, QE_, QI_, R_, D_, F_ = range(9)
STATES = ("S", "E", "I", "P", "QE", "QI", "R", "D", "F")


@dataclass
class PathBank:
    """Sample paths: scenario rows (one per path) and their fixed uniforms (P, T, N)."""

    sc: Scenarios
    u_sel: np.ndarray
    u_test: np.ndarray
    u_trans: np.ndarray
    scenario: np.ndarray  # (P,) index of the scenario row each path came from
    replicate: np.ndarray  # (P,) replicate number within the scenario

    @property
    def shape(self):
        return self.u_test.shape  # P, T, N

    def take(self, idx) -> "PathBank":
        idx = np.asarray(idx)
        return PathBank(self.sc.take(idx), self.u_sel[idx], self.u_test[idx], self.u_trans[idx],
                        self.scenario[idx], self.replicate[idx])


def path_uniforms(master_seed: int, scenario: int, replicate: int, T: int, N: int) -> np.ndarray:
    """(3, T, N) uniforms of one path, from its own Philox stream."""
    ss = np.random.SeedSequence([int(master_seed), int(scenario), int(replicate)])
    return np.random.Generator(np.random.Philox(ss)).random((3, T, N))


def make_paths(sc: Scenarios, scenarios, replicates, master_seed: int) -> PathBank:
    """Paths for (scenario row, replicate) pairs of ``sc``; uniforms depend only on the seed,
    the scenario row and the replicate number, so any subset can be rebuilt on its own."""
    scenarios = np.asarray(scenarios, np.int64)
    replicates = np.asarray(replicates, np.int64)
    B, T, M = sc.shape
    if M != 1:
        raise ValueError("crnsim supports one site only")
    N = int(sc.population[scenarios[0], 0])
    if np.any(sc.population[scenarios, 0] != N):
        raise ValueError("all paths must have the same population")
    u = np.stack([path_uniforms(master_seed, s, r, T, N) for s, r in zip(scenarios, replicates)])
    return PathBank(sc.take(scenarios), u[:, 0], u[:, 1], u[:, 2], scenarios, replicates)


@dataclass
class CRNOutcome:
    """Episode totals, arrays (C, P)."""

    internal_infections: np.ndarray
    external_infections: np.ndarray
    uipd: np.ndarray
    screens: np.ndarray
    confirmations: np.ndarray
    fp_quarantine_days: np.ndarray
    deaths: np.ndarray
    cost: np.ndarray
    screen_days: np.ndarray | None = None  # (C, P, T) days with screening, if recorded
    luck: dict | None = None  # realized minus expected pieces, if requested
    observed: dict | None = None  # per-day roster, true E and I, true/false positives, departures

    @property
    def infections(self):
        return self.internal_infections + self.external_infections

    def objective(self):
        return np.stack([self.infections, self.uipd, self.cost], axis=-1)


def crn_loss(out: CRNOutcome, zeta, weights=(0.4, 0.3, 0.3)) -> np.ndarray:
    return (out.objective() / np.asarray(zeta, float)) @ np.asarray(weights, float)


def run(bank: PathBank, calendars=None, policy=None, disease: Disease = Disease(), assay: Assay = Assay(),
        lookback: int = 7, record_days: bool = False, luck: bool = False, state_policy=None,
        record_obs: bool = False) -> CRNOutcome:
    """Replay every path under C calendars (bool (C, P or 1, T) or (P, T)) or one policy.

    ``state_policy(d, counts)`` is an alternative for analysis only: it sees the true state
    counts (C, P, 9) each morning and returns which paths screen the full roster (C, P) bool.

    With ``luck=True`` the outcome also holds, for every day, the realized and conditionally
    expected stage costs and state counts (see ``irbounds``).
    """
    sc = bank.sc
    P, T, N = bank.shape
    if sum(x is not None for x in (calendars, policy, state_policy)) != 1:
        raise ValueError("give exactly one of calendars, policy or state_policy")
    if calendars is not None:
        cal = np.asarray(calendars, bool)
        if cal.ndim == 2:
            cal = cal[None]
        C = cal.shape[0]
        cal = np.broadcast_to(cal, (C, P, T))
    else:
        C = 1
        if policy is not None:
            policy.reset(sc)
    dc = int(assay.confirmation_delay)
    opidx = operating_index(sc.operating)

    idx = np.arange(N)
    s0, e0, i0 = sc.S0[:, 0, None], sc.E0[:, 0, None], sc.I0[:, 0, None]
    init = np.where(idx < s0, S_, np.where(idx < s0 + e0, E_, np.where(idx < s0 + e0 + i0, I_, R_)))
    st = np.broadcast_to(init.astype(np.int8), (C, P, N)).copy()
    qcd = np.zeros((C, P, N), np.int8)  # days left in false-positive quarantine
    K = np.broadcast_to(sc.kits.astype(np.int64), (C, P)).copy()

    pE = -np.expm1(-disease.exposed_progression)
    pI_sym, pI_rec = (float(v) for v in _competing(np.array(disease.infectious_symptom),
                                                   np.array(disease.infectious_recovery)))
    pP_rec, pP_death = (float(v) for v in _competing(np.array(disease.symptomatic_recovery),
                                                     np.array(disease.symptomatic_death)))
    p_fp = 1.0 - assay.specificity
    beta, xi, cpl = sc.beta[:, :, 0], sc.xi[:, :, 0], sc.coupling[:, 0]
    w_self = sc.W[:, 0, 0]

    keys = ("internal", "external", "uipd", "screens", "confirmations", "fpq", "deaths")
    tot = {k: np.zeros((C, P), np.int64) for k in keys}
    days = np.zeros((C, P, T), bool) if record_days else None
    rec = {k: np.zeros((C, P, T), np.int64) for k in ("roster", "E", "I", "tp", "fp", "dep")} if record_obs else None
    if policy is not None:
        H_vol = np.zeros((C * P, T, 1), np.int64)
        H_pos = np.zeros((C * P, T, 1), np.int64)
        H_conf = np.zeros((C * P, T, 1), np.int64)
        Cp = np.zeros((C, P, max(dc, 1)), np.int64)
    if luck:
        lk = {k: np.zeros((C, P, T)) for k in ("uipd", "confirmations", "fpq", "infections")}
        lk_exp = {k: np.zeros((C, P, T)) for k in lk}
        mid_real = np.zeros((C, P, T, 9))
        mid_exp = np.zeros((C, P, T, 9))
        end_real = np.zeros((C, P, T, 9))
        end_exp = np.zeros((C, P, T, 9))

    for d in range(T):
        # (a) morning release of false positives (and confirmations, for the records)
        if dc > 0:
            inF = st == F_
            if inF.any():
                qcd = np.where(inF, qcd - 1, qcd).astype(np.int8)
                np.putmask(st, inF & (qcd <= 0), S_)
            if policy is not None:
                pos_due = Cp[:, :, 0].copy()
                Cp[:, :, :-1] = Cp[:, :, 1:]
                Cp[:, :, -1] = 0
        elif policy is not None:
            pos_due = np.zeros((C, P), np.int64)
        isS, isE, isI = st == S_, st == E_, st == I_
        rosterm = isS | isE | isI
        roster = rosterm.sum(axis=-1)
        cnt0 = np.stack([(st == k).sum(axis=-1) for k in range(9)], axis=-1) if luck else None

        # (b, c) action
        limit = np.minimum(sc.capacity[:, d][None, :], K)
        if policy is not None:
            lo = max(0, d - lookback)
            plo, phi = max(0, d - 2 * lookback), lo
            rec_vol, rec_pos = H_vol[:, lo:d].sum(axis=1), H_pos[:, lo:d].sum(axis=1)
            prev_vol, prev_pos = H_vol[:, plo:phi].sum(axis=1), H_pos[:, plo:phi].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rec_posit = np.where(rec_vol > 0, rec_pos / np.maximum(rec_vol, 1), np.nan)
                prev_posit = np.where(prev_vol > 0, prev_pos / np.maximum(prev_vol, 1), np.nan)
            obs = Observation(
                day=d, opday=int(opidx[d]), roster=roster.reshape(C * P, 1),
                population=np.tile(sc.population, (C, 1)), confirmed_due=pos_due.reshape(C * P, 1),
                recent_volume=rec_vol, recent_positives=rec_pos, recent_confirmed=H_conf[:, lo:d].sum(axis=1),
                recent_positivity=rec_posit, previous_positivity=prev_posit,
                capacity=np.tile(sc.capacity[:, d], C), kits=K.reshape(C * P),
                history_volume=H_vol[:, :d], history_positives=H_pos[:, :d])
            n = np.asarray(policy.act(d, obs), np.int64).reshape(C, P)
            if np.any(n > roster) or np.any(n > limit) or np.any(n < 0):
                raise ValueError(f"infeasible screening volume on day {d}")
        elif state_policy is not None:
            counts = np.stack([(st == k).sum(axis=-1) for k in range(9)], axis=-1)
            due = np.asarray(state_policy(d, counts), bool) & (opidx[d] >= 0)
            n = np.minimum(np.where(due, roster, 0), limit)
        else:
            n = np.minimum(np.where(cal[:, :, d], roster, 0), limit)

        # selection: the whole roster, or the n persons with the lowest keys
        screened = rosterm & (n > 0)[..., None]
        partial = (n > 0) & (n < roster)
        if partial.any():
            keyd = np.where(rosterm, bank.u_sel[None, :, d, :], 2.0)
            kth = np.take_along_axis(np.sort(keyd, axis=-1), np.maximum(n - 1, 0)[..., None], axis=-1)
            screened = np.where(partial[..., None], rosterm & (keyd <= kth), screened)

        # (d) tests and (e) isolation
        ut = bank.u_test[None, :, d, :]
        fp = screened & isS & (ut < p_fp)
        pe = screened & isE & (ut < assay.sens_exposed)
        pi = screened & isI & (ut < assay.sens_infectious)
        ypos = fp.sum(axis=-1) + pe.sum(axis=-1) + pi.sum(axis=-1)
        if luck:
            frac = np.where(roster > 0, n / np.maximum(roster, 1), 0.0)
            e_fp, e_pe, e_pi = frac * cnt0[..., S_] * p_fp, frac * cnt0[..., E_] * assay.sens_exposed, \
                frac * cnt0[..., I_] * assay.sens_infectious
        if dc > 0:
            np.putmask(st, fp, F_)
            qcd = np.where(fp, dc, qcd).astype(np.int8)
            isS = isS & ~fp
        np.putmask(st, pe, QE_)
        np.putmask(st, pi, QI_)
        isE, isI = isE & ~pe, isI & ~pi
        act_S, act_E, act_I = isS.sum(axis=-1), isE.sum(axis=-1), isI.sum(axis=-1)
        fpq = (st == F_).sum(axis=-1)
        if luck:
            mid = np.stack([(st == k).sum(axis=-1) for k in range(9)], axis=-1)
            mid_real[:, :, d] = mid
            ex = cnt0.astype(float)
            moved_S = e_fp if dc > 0 else 0.0
            ex[..., S_] -= moved_S
            ex[..., F_] += moved_S
            ex[..., E_] -= e_pe
            ex[..., QE_] += e_pe
            ex[..., I_] -= e_pi
            ex[..., QI_] += e_pi
            mid_exp[:, :, d] = ex
            lk["uipd"][:, :, d], lk_exp["uipd"][:, :, d] = act_I, cnt0[..., I_] - e_pi
            lk["confirmations"][:, :, d], lk_exp["confirmations"][:, :, d] = ypos, e_fp + e_pe + e_pi
            lk["fpq"][:, :, d] = fpq
            lk_exp["fpq"][:, :, d] = cnt0[..., F_] + (e_fp if dc > 0 else 0.0)

        # (f) transmission with competing internal and external causes
        pool = act_S + act_E + act_I
        prev = np.where(pool > 0, act_I / np.maximum(pool, 1), 0.0)
        lam = beta[:, d] * ((1.0 - cpl) * prev + cpl * w_self * prev)
        p_int, p_ext = _competing(lam, np.broadcast_to(xi[:, d], lam.shape))
        u = bank.u_trans[None, :, d, :]
        inf_int = isS & (u < p_int[..., None])
        inf_ext = isS & ~inf_int & (u < (p_int + p_ext)[..., None])

        # (g) progression of disjoint cohorts (same uniform; each person has one state)
        isQE, isQI, isP = st == QE_, st == QI_, st == P_
        e_to_i = isE & (u < pE)
        qe_to_qi = isQE & (u < pE)
        ii = isI | isQI
        to_sym = ii & (u < pI_sym)
        to_rec = ii & ~to_sym & (u < pI_sym + pI_rec)
        p_rec = isP & (u < pP_rec)
        p_die = isP & ~p_rec & (u < pP_rec + pP_death)
        n_int, n_ext = inf_int.sum(axis=-1), inf_ext.sum(axis=-1)
        n_die = p_die.sum(axis=-1)
        if record_obs:
            rec["roster"][:, :, d] = roster
            rec["E"][:, :, d] = act_E + pe.sum(axis=-1)
            rec["I"][:, :, d] = act_I + pi.sum(axis=-1)
            rec["tp"][:, :, d] = pe.sum(axis=-1) + pi.sum(axis=-1)
            rec["fp"][:, :, d] = fp.sum(axis=-1)
            rec["dep"][:, :, d] = ((to_sym | to_rec) & isI).sum(axis=-1)
        np.putmask(st, inf_int | inf_ext, E_)
        np.putmask(st, e_to_i, I_)
        np.putmask(st, qe_to_qi, QI_)
        np.putmask(st, to_sym, P_)
        np.putmask(st, to_rec | p_rec, R_)
        np.putmask(st, p_die, D_)
        K = K - n

        if luck:
            end_real[:, :, d] = np.stack([(st == k).sum(axis=-1) for k in range(9)], axis=-1)
            m = mid.astype(float)
            ex = m.copy()
            qe, qi, pp = m[..., QE_], m[..., QI_], m[..., P_]
            ex[..., S_] = act_S * (1.0 - p_int - p_ext)
            ex[..., E_] = act_E * (1.0 - pE) + act_S * (p_int + p_ext)
            ex[..., I_] = act_I * (1.0 - pI_sym - pI_rec) + act_E * pE
            ex[..., P_] = pp * (1.0 - pP_rec - pP_death) + (act_I + qi) * pI_sym
            ex[..., QE_] = qe * (1.0 - pE)
            ex[..., QI_] = qi * (1.0 - pI_sym - pI_rec) + qe * pE
            ex[..., R_] = m[..., R_] + (act_I + qi) * pI_rec + pp * pP_rec
            ex[..., D_] = m[..., D_] + pp * pP_death
            end_exp[:, :, d] = ex
            lk["infections"][:, :, d] = n_int + n_ext
            lk_exp["infections"][:, :, d] = act_S * (p_int + p_ext)

        # (h) records and accounting
        if policy is not None:
            flat = (C * P,)
            H_vol[:, d, 0] = n.reshape(flat)
            H_pos[:, d, 0] = ypos.reshape(flat)
            H_conf[:, d, 0] = (pos_due if dc > 0 else pe.sum(-1) + pi.sum(-1)).reshape(flat)
            if dc > 0:
                Cp[:, :, -1] += pe.sum(axis=-1) + pi.sum(axis=-1)
        if record_days:
            days[:, :, d] = n > 0
        tot["internal"] += n_int
        tot["external"] += n_ext
        tot["uipd"] += act_I
        tot["screens"] += n
        tot["confirmations"] += ypos
        tot["fpq"] += fpq
        tot["deaths"] += n_die

    if np.any(K < 0):
        raise RuntimeError("negative kit stock")
    cost = (assay.cost_screen * tot["screens"] + assay.cost_confirmation * tot["confirmations"]
            + assay.cost_fp_quarantine_day * tot["fpq"])
    out = CRNOutcome(tot["internal"], tot["external"], tot["uipd"], tot["screens"], tot["confirmations"],
                     tot["fpq"], tot["deaths"], cost, screen_days=days)
    if luck:
        out.luck = {"realized": lk, "expected": lk_exp, "mid_real": mid_real, "mid_exp": mid_exp,
                    "end_real": end_real, "end_exp": end_exp}
    if record_obs:
        out.observed = rec
    return out
