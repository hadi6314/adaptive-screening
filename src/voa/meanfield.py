"""Mean-field (expected-value) version of the batched simulator for screening calendars and county
schedules.

``simulate_mf`` follows ``fastsim.simulate`` step by step, in the same daily event order, but
replaces every random draw by its expectation given the current (expected) state:
- screening without replacement takes each compartment in proportion to its share of the roster;
- assay results, infections, progressions, recoveries and deaths are count × probability.

For a fixed scenario and screening calendar the run is deterministic. As the population grows
with fixed proportions, per-capita stochastic trajectories converge to this one (the law of
large numbers for density-dependent population processes). That makes it the large-population
limit used for the scenario-known ceiling on the value of adaptivity (see ``mfsearch``).

A calendar says on which days the full roster is screened, limited by daily capacity and
remaining kits, as in ``policies.CalendarCadence``. Calendars may carry a leading candidate
axis, so many calendars per scenario run in one vectorized pass without copying the scenarios.
Instead of a calendar, each site may ask for its own number of tests per day or week
(``volumes``), as in ``policies.SiteVolumes``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fastsim import Assay, Disease, Scenarios, _competing, operating_index, resolve_assay
from .objective import PricedInfections


def weekly_calendar(plans: np.ndarray, operating: np.ndarray) -> np.ndarray:
    """Screening days (..., T) of weekly cadence plans (..., n_weeks).

    Plan entries are intervals in operating days (0 = no screening, 5, 3, 1) on the global
    operating-day clock, exactly as in ``policies.weekly_plan``.
    """
    plans = np.asarray(plans)
    T = operating.shape[0]
    k = plans[..., np.arange(T) // 7]
    opidx = operating_index(operating)
    return (k > 0) & (opidx >= 0) & (opidx % np.where(k > 0, k, 1) == 0)


@dataclass
class MFOutcome:
    """Expected episode totals; arrays have shape (S,) or (C, S), and (S, M) or (C, S, M) for the
    per-site infections and screens."""

    internal_infections: np.ndarray
    external_infections: np.ndarray
    uipd: np.ndarray
    screens: np.ndarray
    confirmations: np.ndarray
    fp_quarantine_days: np.ndarray
    deaths: np.ndarray
    remaining_kits: np.ndarray
    cost: np.ndarray
    site_infections: np.ndarray | None = None
    site_screens: np.ndarray | None = None

    @property
    def infections(self) -> np.ndarray:
        return self.internal_infections + self.external_infections

    def objective(self) -> np.ndarray:
        """(..., 3) objective vector: infections, UIPD, accounting total."""
        return np.stack([self.infections, self.uipd, self.cost], axis=-1)


def mf_loss(out: MFOutcome, zeta, weights=(0.4, 0.3, 0.3)) -> np.ndarray:
    """Balanced scalar loss, as ``diagnostics.scalar_loss``; ``zeta`` may instead be an
    ``objective.PricedInfections``."""
    if isinstance(zeta, PricedInfections):
        return zeta(out.infections, out.screens)
    return (out.objective() / np.asarray(zeta, float)) @ np.asarray(weights, float)


def simulate_mf(sc: Scenarios, screen_days: np.ndarray | None = None, disease: Disease = Disease(),
                assay: Assay | None = None, bump_post: np.ndarray | None = None,
                bump_pre: np.ndarray | None = None, states_out: dict | None = None,
                volumes: np.ndarray | None = None) -> MFOutcome:
    """Expected outcomes when the full roster is screened on ``screen_days``, or when each site
    asks for its own number of tests (``volumes``).

    screen_days: bool array (S, T), or (C, S, T) for C candidate calendars per scenario; the
    scenario axis may be 1 to give every scenario the same calendars.
    volumes: instead of screen_days, tests asked for per site and day, (S, L, M) or (C, S, L, M)
    with L = T (daily) or L = ceil(T / 7) (one value per week, used on each of its days); the
    scenario axis may be 1. Each day a site gets at most its roster, and if the sites together ask
    for more than the day's capacity or the remaining kits, every site is scaled down in
    proportion, as ``policies.SiteVolumes`` does in the simulator (up to integer rounding).
    assay: None uses the bank's own (``fastsim.resolve_assay``). A turnaround j > 0 follows
    ``fastsim.simulate``: screen-positives wait j days in pending cohorts that stay on the
    roster, mix, progress and can be infected, and are isolated (false positives quarantined)
    on the morning their results return. Screens of people awaiting results use kits and change
    nothing else.
    bump_post: optional (C, S, T, 3) additions to the active (not isolated) susceptible, exposed
    and infectious counts of the first site right after each day's screening, for finite-
    difference marginal values (population conservation is then not checked).
    bump_pre: the same, applied to the susceptible, exposed and infectious counts at the start
    of each day, before the morning release and the screening decision.
    states_out: if a dict is given, it receives "start" (C, S, T + 1, 3): exposed, infectious and
    roster (after the morning release) of the first site at the start of each day.
    bump_post, bump_pre and states_out need turnaround 0.
    """
    assay = resolve_assay(sc, assay)
    n_sc, T, M = sc.shape
    if (screen_days is None) == (volumes is None):
        raise ValueError("give exactly one of screen_days and volumes")
    if volumes is not None:
        vol = np.asarray(volumes, dtype=float)
        squeeze = vol.ndim == 3
        if squeeze:
            vol = vol[None]
        if vol.ndim != 4 or vol.shape[-1] != M or vol.shape[2] not in (T, (T + 6) // 7):
            raise ValueError(f"volumes must be (C, S, L, {M}) with L = {T} or {(T + 6) // 7}")
        if np.any(vol < 0):
            raise ValueError("volumes must be non-negative")
        C = vol.shape[0]
        vol = np.broadcast_to(vol, (C, n_sc) + vol.shape[2:])
        per_week = vol.shape[2] != T
        days = None
    else:
        days = np.asarray(screen_days, dtype=bool)
        squeeze = days.ndim == 2
        if squeeze:
            days = days[None]
        C = days.shape[0]
        days = np.broadcast_to(days, (C, n_sc, T))
    shape = (C, n_sc, M)
    dc = int(assay.confirmation_delay)
    j = int(assay.turnaround)
    if j < 0:
        raise ValueError("turnaround must be non-negative")
    if j > 0 and (bump_post is not None or bump_pre is not None or states_out is not None):
        raise NotImplementedError("bump_post, bump_pre and states_out need turnaround 0")

    def start(a):
        return np.broadcast_to(np.asarray(a, float), shape).copy()

    Ss, Es, Is, Rs = start(sc.S0), start(sc.E0), start(sc.I0), start(sc.R0)
    Ps, QEs, QIs, Ds = (np.zeros(shape) for _ in range(4))
    F = np.zeros(shape + (max(dc, 1),))  # false-positive quarantine queue
    if j > 0:  # screen-positives awaiting results; slot 0 returns next morning
        PS, PE, PI = (np.zeros(shape + (j,)) for _ in range(3))
    K = np.broadcast_to(sc.kits.astype(float), (C, n_sc)).copy()
    xi_full = np.broadcast_to(sc.xi[None], (C,) + sc.xi.shape)

    pE = -np.expm1(-disease.exposed_progression)
    pI_sym, pI_rec = _competing(np.array(disease.infectious_symptom), np.array(disease.infectious_recovery))
    pP_rec, pP_death = _competing(np.array(disease.symptomatic_recovery), np.array(disease.symptomatic_death))
    p_fp = 1.0 - assay.specificity

    tot = {k: np.zeros((C, n_sc)) for k in ("internal", "external", "uipd", "screens", "confirmations",
                                             "fpq", "deaths")}
    site_inf, site_scr = np.zeros(shape), np.zeros(shape)
    for d in range(T):
        if bump_pre is not None:  # the state arrays are fresh each day, so in-place is safe
            Ss[..., 0] += bump_pre[:, :, d, 0]
            Es[..., 0] += bump_pre[:, :, d, 1]
            Is[..., 0] += bump_pre[:, :, d, 2]
        if states_out is not None:
            if d == 0:
                states_out["start"] = np.zeros((C, n_sc, T + 1, 3))
            rel0 = F[..., 0] if dc > 0 else 0.0
            states_out["start"][:, :, d] = np.stack([Es[..., 0], Is[..., 0], (Ss + rel0 + Es + Is)[..., 0]], axis=-1)
        # (a) morning release of false positives
        if dc > 0:
            release = F[..., 0].copy()
            F[..., :-1] = F[..., 1:]
            F[..., -1] = 0.0
        else:
            release = 0.0
        if j > 0:  # results of the screen j days ago come back
            rS, rE, rI = PS[..., 0].copy(), PE[..., 0].copy(), PI[..., 0].copy()
            for q in (PS, PE, PI):
                q[..., :-1] = q[..., 1:]
                q[..., -1] = 0.0
            QEs = QEs + rE
            QIs = QIs + rI
            if dc > 0:
                F[..., -1] += rS
            else:
                Ss = Ss + rS
        S_ar = Ss + release
        roster = S_ar + Es + Is
        if j > 0:
            roster = roster + PS.sum(axis=-1) + PE.sum(axis=-1) + PI.sum(axis=-1)

        # (c) full roster on screening days (or each site's own volume), limited by capacity and kits
        if days is not None:
            want = np.where(days[:, :, d, None], roster, 0.0)
        else:
            want = np.minimum(vol[:, :, d // 7 if per_week else d, :], roster)
        limit = np.minimum(sc.capacity[:, d].astype(float), K)
        total = want.sum(axis=2)
        scale = np.where(total > limit, limit / np.where(total > 0, total, 1.0), 1.0)
        n = want * scale[..., None]

        # (d) proportional sampling and expected assay results
        frac = np.where(roster > 0, n / np.where(roster > 0, roster, 1.0), 0.0)
        yS = frac * S_ar * p_fp
        yE = frac * Es * assay.sens_exposed
        yI = frac * Is * assay.sens_infectious
        if j > 0:  # repeat positives of people awaiting results (counted, nothing else)
            rep = frac * (PS.sum(axis=-1) * p_fp + PE.sum(axis=-1) * assay.sens_exposed
                          + PI.sum(axis=-1) * assay.sens_infectious)

        # (e) isolation and false-positive quarantine
        if j > 0:  # screen-positives wait for their results
            PS[..., -1] += yS
            PE[..., -1] += yE
            PI[..., -1] += yI
            act_S = S_ar - yS
            fpq = F.sum(axis=-1) if dc > 0 else np.zeros(shape)
            iso_new_E = iso_new_I = 0.0
        elif dc > 0:
            F[..., -1] += yS
            act_S = S_ar - yS
            fpq = F.sum(axis=-1)
            iso_new_E, iso_new_I = yE, yI
        else:
            act_S = S_ar
            fpq = np.zeros(shape)
            iso_new_E, iso_new_I = yE, yI
        act_E = Es - yE
        act_I = Is - yI
        if bump_post is not None:
            act_S = act_S.copy()
            act_S[..., 0] += bump_post[:, :, d, 0]
            act_E[..., 0] += bump_post[:, :, d, 1]
            act_I[..., 0] += bump_post[:, :, d, 2]

        # (f) transmission with competing internal and external causes
        if j > 0:
            pS, pE_, pI = PS.sum(axis=-1), PE.sum(axis=-1), PI.sum(axis=-1)
            pool = act_S + act_E + act_I + pS + pE_ + pI
            infectious = act_I + pI
        else:
            pool = act_S + act_E + act_I
            infectious = act_I
        prev = np.where(pool > 0, infectious / np.where(pool > 0, pool, 1.0), 0.0)
        neigh = np.einsum("sij,csj->csi", sc.W, prev)
        lam = sc.beta[:, d, :] * ((1.0 - sc.coupling) * prev + sc.coupling * neigh)
        p_int, p_ext = _competing(lam, xi_full[:, :, d, :])
        internal = act_S * p_int
        external = act_S * p_ext

        # (g) progression of disjoint cohorts
        e_prog = act_E * pE
        isoE = QEs + iso_new_E
        iso_e_prog = isoE * pE
        a_sym, a_rec = act_I * pI_sym, act_I * pI_rec
        isoI = QIs + iso_new_I
        i_sym, i_rec = isoI * pI_sym, isoI * pI_rec
        p_rec, p_die = Ps * pP_rec, Ps * pP_death

        Ss = act_S - internal - external
        Es = act_E - e_prog + internal + external
        Is = act_I - a_sym - a_rec + e_prog
        Ps = Ps - p_rec - p_die + a_sym + i_sym
        QEs = isoE - iso_e_prog
        QIs = isoI - i_sym - i_rec + iso_e_prog
        Rs = Rs + a_rec + i_rec + p_rec
        Ds = Ds + p_die
        K = K - n.sum(axis=2)
        if j > 0:  # pending cohorts: infection, progression, symptoms and recovery
            q_int, q_ext = PS * p_int[..., None], PS * p_ext[..., None]
            q_prog = PE * pE
            q_sym, q_rec = PI * pI_sym, PI * pI_rec
            PS = PS - q_int - q_ext
            PE = PE - q_prog + q_int + q_ext
            PI = PI - q_sym - q_rec + q_prog
            Ps = Ps + q_sym.sum(axis=-1)
            Rs = Rs + q_rec.sum(axis=-1)
            internal = internal + q_int.sum(axis=-1)
            external = external + q_ext.sum(axis=-1)

        # (h) accounting
        tot["internal"] += internal.sum(axis=2)
        tot["external"] += external.sum(axis=2)
        site_inf += internal + external
        site_scr += n
        tot["uipd"] += infectious.sum(axis=2)
        tot["screens"] += n.sum(axis=2)
        tot["confirmations"] += (yS + yE + yI + (rep if j > 0 else 0.0)).sum(axis=2)
        tot["fpq"] += fpq.sum(axis=2)
        tot["deaths"] += p_die.sum(axis=2)

    if states_out is not None:
        rel0 = F[..., 0] if dc > 0 else 0.0
        states_out["start"][:, :, T] = np.stack([Es[..., 0], Is[..., 0], (Ss + rel0 + Es + Is)[..., 0]], axis=-1)
    alive = Ss + Es + Is + Ps + QEs + QIs + Rs + Ds + F.sum(axis=-1)
    if j > 0:
        alive = alive + PS.sum(axis=-1) + PE.sum(axis=-1) + PI.sum(axis=-1)
    if bump_post is None and bump_pre is None and not np.allclose(alive, sc.population[None].astype(float),
                                                                     rtol=1e-9, atol=1e-6):
        raise RuntimeError("population not conserved")
    if np.any(K < -1e-6):
        raise RuntimeError("negative kit stock")

    cost = (assay.cost_screen * tot["screens"] + assay.cost_confirmation * tot["confirmations"]
            + assay.cost_fp_quarantine_day * tot["fpq"])
    out = MFOutcome(
        internal_infections=tot["internal"], external_infections=tot["external"], uipd=tot["uipd"],
        screens=tot["screens"], confirmations=tot["confirmations"], fp_quarantine_days=tot["fpq"],
        deaths=tot["deaths"], remaining_kits=K, cost=cost, site_infections=site_inf, site_screens=site_scr,
    )
    if squeeze:
        out = MFOutcome(**{k: v[0] for k, v in out.__dict__.items()})
    return out
