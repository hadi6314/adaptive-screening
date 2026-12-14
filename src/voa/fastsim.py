"""Batched (vectorized) re-implementation of the rebuilt screening simulator.

The daily event order, compartments, competing-risk conventions, queue timing and
accounting follow ``covid_rl.simulator.kernel.SimulationKernel`` exactly; the only
difference is that many episodes (and sites) advance together as NumPy arrays and
random draws come from one batch generator instead of per-process named streams.
Multinomial draws are taken as exact sequential binomial / hypergeometric
decompositions, so each episode has the same law as under the reference kernel.
Equivalence in distribution is checked in ``validate_against_reference.py``.

Shapes: B episodes, M sites, T days.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

INT = np.int64


@dataclass(frozen=True)
class Disease:
    exposed_progression: float = 0.28
    infectious_symptom: float = 0.10
    infectious_recovery: float = 0.10
    symptomatic_recovery: float = 0.14
    symptomatic_death: float = 0.0001


@dataclass(frozen=True)
class Assay:
    """Screening assay. ``turnaround`` (days, default 0) delays everything that follows a screen:
    screen-positives stay on the roster, infectious and exposed to infection, until their results
    come back; then they are isolated (false positives quarantined), confirmations are queued, and
    the screen enters the operational records. With 0 this happens on the screening day, as in
    the rebuilt kernel. Only ``simulate`` and ``meanfield.simulate_mf`` implement it; the
    individual-level simulator and the belief model do not."""

    sens_exposed: float = 0.35
    sens_infectious: float = 0.80
    specificity: float = 0.998
    confirmation_delay: int = 1
    cost_screen: float = 1.0
    cost_confirmation: float = 5.0
    cost_fp_quarantine_day: float = 10.0
    turnaround: int = 0


def resolve_assay(sc, assay):
    """The assay to simulate with: the one given, else the bank's own (``sc.meta["assay"]``, set
    by ``levers.apply``), else the default."""
    if assay is not None:
        return assay
    return sc.meta.get("assay", Assay())


@dataclass
class Scenarios:
    """Exogenous inputs for a batch of B episodes (each row may be a different
    scenario; replicate a scenario by repeating its row)."""

    beta: np.ndarray  # (B, T, M) within-site transmission rate
    xi: np.ndarray  # (B, T, M) external per-susceptible hazard
    W: np.ndarray  # (B, M, M) row-normalized influence matrix
    coupling: np.ndarray  # (B, M)
    population: np.ndarray  # (B, M) int
    S0: np.ndarray  # (B, M) int
    E0: np.ndarray  # (B, M) int
    I0: np.ndarray  # (B, M) int
    R0: np.ndarray  # (B, M) int
    capacity: np.ndarray  # (B, T) int, shared daily screening capacity (0 = closed)
    kits: np.ndarray  # (B,) int initial kit stock
    operating: np.ndarray  # (T,) bool
    scenario_index: np.ndarray  # (B,) int label of the underlying scenario
    raw_influence: np.ndarray | None = None  # (B, M, M) raw weights, for share rules
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        B, T, M = self.beta.shape
        return B, T, M

    def take(self, idx: np.ndarray) -> "Scenarios":
        idx = np.asarray(idx)
        return Scenarios(
            beta=self.beta[idx],
            xi=self.xi[idx],
            W=self.W[idx],
            coupling=self.coupling[idx],
            population=self.population[idx],
            S0=self.S0[idx],
            E0=self.E0[idx],
            I0=self.I0[idx],
            R0=self.R0[idx],
            capacity=self.capacity[idx],
            kits=self.kits[idx],
            operating=self.operating,
            scenario_index=self.scenario_index[idx],
            raw_influence=None if self.raw_influence is None else self.raw_influence[idx],
            meta=dict(self.meta),
        )

    def replicate(self, reps: int) -> "Scenarios":
        """Repeat every row ``reps`` times (row-major: scenario-major ordering)."""
        idx = np.repeat(np.arange(self.shape[0]), reps)
        return self.take(idx)


def operating_index(operating: np.ndarray) -> np.ndarray:
    """Global zero-based operating-day index per calendar day (-1 when closed)."""
    out = np.full(operating.shape[0], -1, dtype=INT)
    out[operating] = np.arange(int(operating.sum()), dtype=INT)
    return out


def _competing(h1: np.ndarray, h2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact one-day cause probabilities for two competing constant hazards."""
    total = h1 + h2
    p_exit = -np.expm1(-total)
    with np.errstate(invalid="ignore", divide="ignore"):
        p1 = np.where(total > 0, h1 / total * p_exit, 0.0)
        p2 = np.where(total > 0, h2 / total * p_exit, 0.0)
    return p1, p2


def _binom(rng: np.random.Generator, n: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.0, 1.0)
    return rng.binomial(n, p).astype(INT)


def _two_cause(rng, n, p1, p2):
    """Exact multinomial(n, [p1, p2, rest]) via sequential binomials."""
    x1 = _binom(rng, n, p1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = np.where(p1 < 1.0, p2 / (1.0 - p1), 0.0)
    x2 = _binom(rng, n - x1, cond)
    return x1, x2


@dataclass
class Outcome:
    internal_infections: np.ndarray
    external_infections: np.ndarray
    uipd: np.ndarray
    screens: np.ndarray
    confirmations: np.ndarray
    fp_quarantine_days: np.ndarray
    deaths: np.ndarray
    remaining_kits: np.ndarray
    cost: np.ndarray
    site_screens: np.ndarray  # (B, M)
    site_infections: np.ndarray  # (B, M)
    daily: dict | None = None

    @property
    def infections(self) -> np.ndarray:
        return self.internal_infections + self.external_infections

    def objective(self) -> np.ndarray:
        """(B, 3) raw objective vector: infections, UIPD, accounting total."""
        return np.stack([self.infections, self.uipd, self.cost], axis=1).astype(float)


class Observation(dict):
    """Morning observation; only operational records (no latent compartments)."""


def simulate(
    sc: Scenarios,
    policy,
    rng: np.random.Generator,
    disease: Disease = Disease(),
    assay: Assay | None = None,
    record_daily: bool = False,
    lookback: int = 7,
) -> Outcome:
    """Simulate a batch of episodes under ``policy``.

    assay=None uses the bank's own assay (``resolve_assay``). With ``assay.turnaround`` j > 0,
    screen-positives wait j days for their results in pending cohorts (susceptible false
    positives, exposed, infectious), indexed by the days left: they stay on the roster, mix,
    progress and can be infected; they may be screened again (a repeat positive changes nothing
    but the records). On the morning their results return they are isolated (false positives
    enter quarantine), their confirmations are queued, and their screen's volume and positives
    enter the operational records. With j = 0 the code path, and so every draw, is the rebuilt
    kernel's.
    """
    assay = resolve_assay(sc, assay)
    B, T, M = sc.shape
    dc = int(assay.confirmation_delay)
    j = int(assay.turnaround)
    if j < 0:
        raise ValueError("turnaround must be non-negative")
    opidx = operating_index(sc.operating)

    S = sc.S0.astype(INT).copy()
    E = sc.E0.astype(INT).copy()
    I = sc.I0.astype(INT).copy()
    R = sc.R0.astype(INT).copy()
    P = np.zeros((B, M), INT)  # symptomatic isolation
    QE = np.zeros((B, M), INT)  # screen-positive exposed (isolated)
    QI = np.zeros((B, M), INT)  # screen-positive infectious (isolated)
    D = np.zeros((B, M), INT)
    F = np.zeros((B, M, max(dc, 1)), INT)  # false-positive quarantine queue
    Cp = np.zeros((B, M, max(dc, 1)), INT)  # positive confirmation queue
    K = sc.kits.astype(INT).copy()
    if j > 0:
        # screen-positives awaiting results (slot 0 returns next morning) and their screen's records
        PS, PE, PI = (np.zeros((B, M, j), INT) for _ in range(3))
        RV, RP, RT = (np.zeros((B, M, j), INT) for _ in range(3))  # volume, positives, new true positives

    pE = -np.expm1(-disease.exposed_progression)
    pI_sym, pI_rec = _competing(
        np.array(disease.infectious_symptom), np.array(disease.infectious_recovery)
    )
    pP_rec, pP_death = _competing(
        np.array(disease.symptomatic_recovery), np.array(disease.symptomatic_death)
    )

    # operational history (rows = record day)
    H_vol = np.zeros((B, T, M), INT)
    H_pos = np.zeros((B, T, M), INT)
    H_conf = np.zeros((B, T, M), INT)

    tot = {k: np.zeros((B, M), INT) for k in (
        "internal", "external", "uipd", "screens", "confirmations", "fpq", "deaths")}
    daily = None
    if record_daily:
        daily = {k: np.zeros((B, T, M), INT) for k in (
            "screens", "positives", "infections", "active_I", "prevalent_EI")}

    policy.reset(sc)

    for d in range(T):
        # (a) morning release and confirmation returns
        if dc > 0:
            release = F[:, :, 0].copy()
            pos_due = Cp[:, :, 0].copy()
            F[:, :, :-1] = F[:, :, 1:]
            F[:, :, -1] = 0
            Cp[:, :, :-1] = Cp[:, :, 1:]
            Cp[:, :, -1] = 0
        else:
            release = np.zeros((B, M), INT)
            pos_due = np.zeros((B, M), INT)
        if j > 0:  # results of the screen j days ago come back
            rS, rE, rI = PS[:, :, 0].copy(), PE[:, :, 0].copy(), PI[:, :, 0].copy()
            r_vol, r_pos, r_tp = RV[:, :, 0].copy(), RP[:, :, 0].copy(), RT[:, :, 0].copy()
            for q in (PS, PE, PI, RV, RP, RT):
                q[:, :, :-1] = q[:, :, 1:]
                q[:, :, -1] = 0
            QE = QE + rE
            QI = QI + rI
            if dc > 0:
                F[:, :, -1] += rS
                Cp[:, :, -1] += r_tp
            else:
                S = S + rS
        S_ar = S + release
        roster = S_ar + E + I
        if j > 0:
            roster = roster + PS.sum(axis=2) + PE.sum(axis=2) + PI.sum(axis=2)

        # (b) observation from operational records only
        lo = max(0, d - lookback)
        plo, phi = max(0, d - 2 * lookback), lo
        rec_vol = H_vol[:, lo:d].sum(axis=1)
        rec_pos = H_pos[:, lo:d].sum(axis=1)
        rec_conf = H_conf[:, lo:d].sum(axis=1)
        prev_vol = H_vol[:, plo:phi].sum(axis=1)
        prev_pos = H_pos[:, plo:phi].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rec_posit = np.where(rec_vol > 0, rec_pos / np.maximum(rec_vol, 1), np.nan)
            prev_posit = np.where(prev_vol > 0, prev_pos / np.maximum(prev_vol, 1), np.nan)
        obs = Observation(
            day=d,
            opday=int(opidx[d]),
            roster=roster,
            population=sc.population,
            confirmed_due=pos_due,
            recent_volume=rec_vol,
            recent_positives=rec_pos,
            recent_confirmed=rec_conf,
            recent_positivity=rec_posit,
            previous_positivity=prev_posit,
            capacity=sc.capacity[:, d],
            kits=K,
            history_volume=H_vol[:, :d],
            history_positives=H_pos[:, :d],
        )

        # (c) action
        n = np.asarray(policy.act(d, obs), dtype=INT)
        if n.shape != (B, M):
            raise ValueError(f"policy returned shape {n.shape}, expected {(B, M)}")
        if np.any(n < 0) or np.any(n > roster):
            raise ValueError("infeasible site volume")
        tot_n = n.sum(axis=1)
        if np.any(tot_n > np.minimum(sc.capacity[:, d], K)):
            raise ValueError(f"capacity or kit violation on day {d}")

        # (d) without-replacement screening of (S_ar, E, I) and any pending cohorts, then assay
        if j > 0:
            pS, pE_, pI = PS.sum(axis=2), PE.sum(axis=2), PI.sum(axis=2)
            aP = rng.hypergeometric(pS + pE_ + pI, S_ar + E + I, n).astype(INT)
            n_new = n - aP
        else:
            n_new = n
        aI = rng.hypergeometric(I, S_ar + E, n_new).astype(INT)
        aE = rng.hypergeometric(E, S_ar, n_new - aI).astype(INT)
        aS = n_new - aI - aE
        yS = _binom(rng, aS, np.full((B, M), 1.0 - assay.specificity))
        yE = _binom(rng, aE, np.full((B, M), assay.sens_exposed))
        yI = _binom(rng, aI, np.full((B, M), assay.sens_infectious))
        ypos = yS + yE + yI
        if j > 0:  # repeat screens of people awaiting results: records only
            bI = rng.hypergeometric(pI, pE_ + pS, aP).astype(INT)
            bE = rng.hypergeometric(pE_, pS, aP - bI).astype(INT)
            ypos = ypos + (_binom(rng, aP - bI - bE, np.full((B, M), 1.0 - assay.specificity))
                           + _binom(rng, bE, np.full((B, M), assay.sens_exposed))
                           + _binom(rng, bI, np.full((B, M), assay.sens_infectious)))

        # (e) isolation and confirmation queues
        if j > 0:  # screen-positives wait for their results
            PS[:, :, -1] += yS
            PE[:, :, -1] += yE
            PI[:, :, -1] += yI
            RV[:, :, -1] = n
            RP[:, :, -1] = ypos
            RT[:, :, -1] = yE + yI
            act_S = S_ar - yS
            conf_record = pos_due if dc > 0 else r_tp
            iso_new_E = iso_new_I = 0
        elif dc > 0:
            F[:, :, -1] += yS
            Cp[:, :, -1] += yE + yI
            act_S = S_ar - yS
            conf_record = pos_due
            iso_new_E, iso_new_I = yE, yI
        else:
            act_S = S_ar
            conf_record = yE + yI  # immediate positive confirmations
            iso_new_E, iso_new_I = yE, yI
        act_E = E - yE
        act_I = I - yI
        fpq = F.sum(axis=2) if dc > 0 else np.zeros((B, M), INT)

        # (f) transmission: post-screen prevalence, network force, competing causes
        if j > 0:
            pS, pE_, pI = PS.sum(axis=2), PE.sum(axis=2), PI.sum(axis=2)
            pool = (act_S + act_E + act_I + pS + pE_ + pI).astype(float)
            infectious = act_I + pI
        else:
            pool = (act_S + act_E + act_I).astype(float)
            infectious = act_I
        with np.errstate(invalid="ignore", divide="ignore"):
            prev = np.where(pool > 0, infectious / np.maximum(pool, 1.0), 0.0)
        neigh = np.einsum("bij,bj->bi", sc.W, prev)
        lam = sc.beta[:, d, :] * ((1.0 - sc.coupling) * prev + sc.coupling * neigh)
        p_int, p_ext = _competing(lam, sc.xi[:, d, :])
        internal, external = _two_cause(rng, act_S, p_int, p_ext)

        # (g) disjoint-cohort progression
        e_prog = _binom(rng, act_E, np.full((B, M), pE))
        isoE = QE + iso_new_E
        iso_e_prog = _binom(rng, isoE, np.full((B, M), pE))
        a_sym, a_rec = _two_cause(rng, act_I, np.full((B, M), pI_sym), np.full((B, M), pI_rec))
        isoI = QI + iso_new_I
        i_sym, i_rec = _two_cause(rng, isoI, np.full((B, M), pI_sym), np.full((B, M), pI_rec))
        p_rec, p_die = _two_cause(rng, P, np.full((B, M), pP_rec), np.full((B, M), pP_death))

        S = act_S - internal - external
        E = act_E - e_prog + internal + external
        I = act_I - a_sym - a_rec + e_prog
        P = P - p_rec - p_die + a_sym + i_sym
        QE = isoE - iso_e_prog
        QI = isoI - i_sym - i_rec + iso_e_prog
        R = R + a_rec + i_rec + p_rec
        D = D + p_die
        K = K - tot_n
        if j > 0:  # pending cohorts: infection, progression, symptoms and recovery
            q_int, q_ext = _two_cause(rng, PS, p_int[:, :, None], p_ext[:, :, None])
            q_prog = _binom(rng, PE, np.full(PE.shape, pE))
            q_sym, q_rec = _two_cause(rng, PI, np.full(PI.shape, pI_sym), np.full(PI.shape, pI_rec))
            PS = PS - q_int - q_ext
            PE = PE - q_prog + q_int + q_ext
            PI = PI - q_sym - q_rec + q_prog
            P = P + q_sym.sum(axis=2)
            R = R + q_rec.sum(axis=2)
            internal = internal + q_int.sum(axis=2)
            external = external + q_ext.sum(axis=2)

        # (h) records and accounting
        H_vol[:, d] = r_vol if j > 0 else n
        H_pos[:, d] = r_pos if j > 0 else ypos
        H_conf[:, d] = conf_record
        tot["internal"] += internal
        tot["external"] += external
        tot["uipd"] += infectious
        tot["screens"] += n
        tot["confirmations"] += ypos
        tot["fpq"] += fpq
        tot["deaths"] += p_die
        if daily is not None:
            daily["screens"][:, d] = n
            daily["positives"][:, d] = ypos
            daily["infections"][:, d] = internal + external
            daily["active_I"][:, d] = infectious
            daily["prevalent_EI"][:, d] = act_E + act_I + ((pE_ + pI) if j > 0 else 0)

    pend = (PS.sum(axis=2) + PE.sum(axis=2) + PI.sum(axis=2)) if j > 0 else 0
    if np.any(S < 0) or np.any(E < 0) or np.any(I < 0) or np.any(K < 0) or (
            j > 0 and (np.any(PS < 0) or np.any(PE < 0) or np.any(PI < 0))):
        raise RuntimeError("negative state")
    pop_now = S + E + I + P + QE + QI + R + D + (F.sum(axis=2) if dc > 0 else 0) + pend
    if not np.array_equal(pop_now, sc.population):
        raise RuntimeError("population not conserved")

    cost = (
        assay.cost_screen * tot["screens"].sum(axis=1)
        + assay.cost_confirmation * tot["confirmations"].sum(axis=1)
        + assay.cost_fp_quarantine_day * tot["fpq"].sum(axis=1)
    )
    return Outcome(
        internal_infections=tot["internal"].sum(axis=1),
        external_infections=tot["external"].sum(axis=1),
        uipd=tot["uipd"].sum(axis=1),
        screens=tot["screens"].sum(axis=1),
        confirmations=tot["confirmations"].sum(axis=1),
        fp_quarantine_days=tot["fpq"].sum(axis=1),
        deaths=tot["deaths"].sum(axis=1),
        remaining_kits=K,
        cost=cost,
        site_screens=tot["screens"],
        site_infections=tot["internal"] + tot["external"],
        daily=daily,
    )
