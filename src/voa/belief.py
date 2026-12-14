"""Belief-state (partially observed) model of single-site screening at small population size.

What the policy sees each morning:
- the roster count;
- its own screening history: volumes, positives and, a day later, confirmed (true) positives.

Isolated people and the day's departures from the roster (symptom onset or recovery of
unisolated infectious people) follow from these. So the only hidden quantity is how the roster
splits into susceptible, exposed and infectious people.

The scenario is revealed, which is a relaxation: more information than any policy has. Given the
scenario, ``BeliefModel`` computes the posterior over the hidden exposed and infectious counts
(E, I) exactly, on a grid. Each day:
- observations are drawn from their predictive distribution by inverse CDF of fixed uniforms;
- the belief is updated.

This turns the partially observed problem into a fully observed one on beliefs (Haugh and
Lacedelli, IEEE TAC 2020). A path of uniforms can then be replayed under any calendar, and the
hindsight optimum over calendars bounds every report-driven policy from below.

Stage costs are conditional expectations of the day's loss terms:
- given the information at decision time;
- for infections, also given the day's screening result.

By the tower property, the expected sum of these costs under any policy equals the policy's true
expected loss. The daily event order is that of ``fastsim.simulate``, with one site, full-roster
screening and a one-day confirmation delay.

Grid truncation is tracked as overflow mass. A run whose overflow exceeds the tolerance is
flagged, because its belief is no longer exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fastsim import Assay, Disease, Observation, Scenarios, _competing, operating_index

F_MAX = 24  # false positives per screening day: Bin(<=1000, 0.002) has negligible mass above this

# Columns of terms["luck"] from BeliefModel.step: posterior minus predicted value, given what was
# known just before the observation. E1, I1: means of the hidden E and I left after the screen;
# R1: roster after removing true positives; F1: false positives; E2, I2: means after departures;
# R2: next day's roster. Each has conditional mean zero, so any weighted sum with weights fixed
# before the observation is a valid information-relaxation penalty.
LUCK_FIELDS = ("E1", "I1", "R1", "F1", "E2", "I2", "R2")
MEAN_FIELDS = ("E_post", "I_post", "R_post", "E_dep", "I_dep", "R_next")


def binom_table(nmax: int, p: float) -> np.ndarray:
    """t[n, k] = Bin(k; n, p) for 0 <= k <= n <= nmax (Pascal recursion)."""
    t = np.zeros((nmax + 1, nmax + 1))
    t[0, 0] = 1.0
    for n in range(1, nmax + 1):
        t[n, 0] = t[n - 1, 0] * (1.0 - p)
        t[n, 1:n + 1] = t[n - 1, 1:n + 1] * (1.0 - p) + t[n - 1, 0:n] * p
    return t


def binom_pmf(n: np.ndarray, p: np.ndarray, kmax: int) -> np.ndarray:
    """Bin(k; n, p) for k = 0..kmax, elementwise over broadcast arrays n and p: (..., kmax + 1)."""
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    shape = np.broadcast_shapes(n.shape, p.shape)
    n = np.broadcast_to(n, shape)
    p = np.broadcast_to(p, shape)
    out = np.empty(shape + (kmax + 1,))
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        out[..., 0] = np.where(n > 0, q ** n, 1.0)
        ratio = np.where(q > 0, p / q, 0.0)
        for k in range(kmax):
            out[..., k + 1] = out[..., k] * (np.maximum(n - k, 0.0) / (k + 1)) * ratio
    return out


def binom_pmf_kfirst(n: np.ndarray, p: np.ndarray, kmax: int) -> np.ndarray:
    """Bin(k; n, p) for k = 0..kmax with k on the first axis: (kmax + 1, ...)."""
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    shape = np.broadcast_shapes(n.shape, p.shape)
    n = np.broadcast_to(n, shape)
    p = np.broadcast_to(p, shape)
    out = np.empty((kmax + 1,) + shape)
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        out[0] = np.where(n > 0, q ** n, 1.0)
        ratio = np.where(q > 0, p / q, 0.0)
        for k in range(kmax):
            np.multiply(out[k], np.maximum(n - k, 0.0) * (ratio / (k + 1)), out=out[k + 1])
    return out


def inverse_cdf(pmf: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Index k with CDF(k-1) < u <= CDF(k) for each row of a (possibly unnormalized) pmf."""
    c = np.cumsum(pmf, axis=1)
    c = c / c[:, -1:]
    k = (c < u[:, None]).sum(axis=1)
    return np.minimum(k, pmf.shape[1] - 1)


@dataclass
class BeliefPaths:
    """Uniform paths for the belief model: one scenario row per path and (P, T, 3) uniforms
    for the true-positive, false-positive and departure observations."""

    sc: Scenarios
    u: np.ndarray
    scenario: np.ndarray
    replicate: np.ndarray

    @property
    def shape(self):
        return self.u.shape[:2]

    def take(self, idx):
        idx = np.asarray(idx)
        return BeliefPaths(self.sc.take(idx), self.u[idx], self.scenario[idx], self.replicate[idx])


def make_belief_paths(sc: Scenarios, scenarios, replicates, master_seed: int) -> BeliefPaths:
    scenarios = np.asarray(scenarios, np.int64)
    replicates = np.asarray(replicates, np.int64)
    T = sc.shape[1]
    if sc.shape[2] != 1:
        raise ValueError("one site only")
    u = np.stack([np.random.Generator(np.random.Philox(np.random.SeedSequence(
        [int(master_seed), 7, int(s), int(r)]))).random((T, 3)) for s, r in zip(scenarios, replicates)])
    return BeliefPaths(sc.take(scenarios), u, scenarios, replicates)


@dataclass
class BeliefState:
    """Batch of beliefs at the start of a day: B (n, nE, nI), roster R (n,), kits K (n,)."""

    B: np.ndarray
    R: np.ndarray
    K: np.ndarray

    def take(self, idx):
        return BeliefState(self.B[idx].copy(), self.R[idx].copy(), self.K[idx].copy())


@dataclass
class BeliefModel:
    GE: int = 60
    GI: int = 40
    disease: Disease = field(default_factory=Disease)
    assay: Assay = field(default_factory=Assay)
    zeta: tuple = (1.0, 1.0, 1.0)
    weights: tuple = (0.4, 0.3, 0.3)
    overflow_tol: float = 1e-9
    cell_tol: float = 1e-15
    strict: bool = True        # raise when a screen needs more kits than are left
    mem_budget: int = 4_000_000  # largest transition intermediate, in float64 numbers (32 MB)
    prune_tol: float = 0.0       # grouped mode: drop hypotheses whose weight falls below this

    def __post_init__(self):
        a, dz = self.assay, self.disease
        if int(a.confirmation_delay) != 1:
            raise ValueError("the belief model assumes a one-day confirmation delay")
        self.nE, self.nI = self.GE + 1, self.GI + 1
        self.BE = binom_table(self.GE, a.sens_exposed)        # [E, j]: j of E exposed detected
        self.BI = binom_table(self.GI, a.sens_infectious)     # [I, m]: m of I infectious detected
        self.pE = float(-np.expm1(-dz.exposed_progression))
        p_sym, p_rec = _competing(np.array(dz.infectious_symptom), np.array(dz.infectious_recovery))
        self.q_dep = float(p_sym + p_rec)
        self.PROG = binom_table(self.GE, self.pE)            # [E, e]: e of E become infectious
        self.DEP = binom_table(self.GI, self.q_dep)          # [I, d]: d of I leave the roster
        w = np.asarray(self.weights, float) / np.asarray(self.zeta, float)
        self.w_inf, self.w_uipd, self.w_cost = w
        self._prog_cache = {}                                # one matrix per box height, at most nE

    # ------------------------------------------------------------------ helpers

    @property
    def rows_per_element(self) -> int:
        """Belief rows per batch element (mixtures hold one row per hypothesis)."""
        return 1

    def initial(self, sc: Scenarios) -> BeliefState:
        """Point-mass beliefs at the scenarios' initial (E, I); the scenario is revealed."""
        n = sc.shape[0]
        E0, I0 = sc.E0[:, 0], sc.I0[:, 0]
        if np.any(E0 > self.GE) or np.any(I0 > self.GI):
            raise ValueError("initial state outside the grid")
        B = np.zeros((n, self.nE, self.nI))
        B[np.arange(n), E0, I0] = 1.0
        R = (sc.S0[:, 0] + E0 + I0).astype(np.int64)
        return BeliefState(B, R, sc.kits.astype(np.int64).copy())

    # ------------------------------------------------------------------ one day

    def _progm(self, eb: int) -> np.ndarray:
        """M[a, b] = P(a - b of a exposed people become infectious), b <= a."""
        if eb not in self._prog_cache:
            m = np.zeros((eb, eb))
            for a_ in range(eb):
                m[a_, :a_ + 1] = self.PROG[a_, a_::-1]
            self._prog_cache[eb] = m
        return self._prog_cache[eb]

    def step(self, st: BeliefState, screen: np.ndarray, beta, xi, coupling, w_self, u, forced=None,
             value_tables=None, group_size: int = 1, elem_path=None, day=None):
        """Advance every belief in the batch by one day.

        screen (n,) bool: full-roster screen today. beta, xi, coupling, w_self (n,): the day's
        scenario values. u (n, 3): uniforms for the TP, FP and departure observations.
        forced: optional dict of observed arrays "tp", "fp", "dep" (n,) to condition on instead
        of drawing them (used to check the filter against simulated truth).
        value_tables: optional (A (n, J), theta (n, J, 3), ref (n, 3)) defining a value for the
        next day, min_j A_j + theta_j . ((E, I, R) - ref), at the next-day means of E and I and
        the next roster. terms["penalty"] is then that value at the observed (true positives,
        departures) minus its exact conditional expectation over all possible observations
        (see ``_continuation_penalty``).
        Returns the new state, the day's cost terms and the observations.

        group_size H > 1 (grouped mode, used by ``hiddenbelief``): consecutive blocks of H rows
        are the hypotheses of one decision maker about a hidden part of the scenario. Each row
        holds the joint mass of its hypothesis (weight times belief), so the masses of a block sum
        to one. Observations are drawn once per block from the block's mixture prediction, every
        row is conditioned on them, and normalizing per block yields the posterior weights. Cost
        terms are mass-weighted, so they sum over a block to the decision maker's expected cost;
        the penalty and the overflow are the block's (repeated on its rows). "means" and "luck"
        are then per-row quantities without a block meaning. elem_path and day are unused here.

        All work is done on the bounding box of the belief mass, which is small at school size.
        """
        B, R, K = st.B, st.R, st.K
        n = B.shape[0]
        nE, nI = self.nE, self.nI
        a = self.assay
        rows = np.flatnonzero(B.sum(axis=2).max(axis=0) > 0)
        cols = np.flatnonzero(B.sum(axis=1).max(axis=0) > 0)
        eb = int(rows.max()) + 1 if rows.size else 1
        ib = int(cols.max()) + 1 if cols.size else 1
        Bb = B[:, :eb, :ib]
        Eg = np.arange(eb)[None, :, None]
        Ig = np.arange(ib)[None, None, :]
        mE = (Bb * Eg).sum(axis=(1, 2))
        mI = (Bb * Ig).sum(axis=(1, 2))
        H = int(group_size)
        grouped = H > 1
        if grouped and n % H:
            raise ValueError("the batch must consist of whole groups")
        wm = Bb.sum(axis=(1, 2)) if grouped else 1.0                         # row masses (weights)

        def draw(pmf, uu):
            """Inverse-CDF draw per row, or per group from the group's summed (mixture) pmf."""
            if not grouped:
                return inverse_cdf(pmf, uu)
            g = pmf.reshape(-1, H, pmf.shape[1]).sum(axis=1)
            return np.repeat(inverse_cdf(g, uu[::H]), H)

        sf = screen.astype(float)
        exp_tp = sf * (a.sens_exposed * mE + a.sens_infectious * mI)
        exp_fp = sf * (1.0 - a.specificity) * (R * wm - mE - mI)
        exp_uipd = mI - sf * a.sens_infectious * mI
        vol = np.where(screen, R, 0)
        if self.strict and np.any(vol > K):
            raise ValueError("kits exhausted: partial screening is not modelled in the belief model")
        TP = np.zeros(n, np.int64)
        FP = np.zeros(n, np.int64)
        post = Bb.copy()
        if screen.any():
            ia = np.flatnonzero(screen)
            Ba = Bb[ia]
            na = len(ia)
            BE, BI = self.BE[:eb, :eb], self.BI[:ib, :ib]
            # predictive pmf of true positives: P(j exposed and m infectious detected)
            AB = np.einsum("bei,ej,im->bjm", Ba, BE, BI, optimize=True)
            ptp = np.zeros((na, eb + ib - 1))
            for j in range(eb):
                ptp[:, j:j + ib] += AB[:, j, :]
            k = draw(ptp, u[ia, 0]) if forced is None else np.asarray(forced["tp"])[ia]
            # joint weight of each pre-screen cell with k true positives: W = Ba * Q(k | E, I)
            W = np.zeros_like(Ba)
            for j in range(min(int(k.max()), eb - 1) + 1):
                m = k - j
                ok = (m >= 0) & (m < ib)
                bi = np.where(ok[:, None], BI[:, np.clip(m, 0, ib - 1)].T, 0.0)   # (na, ib)
                W += Ba * BE[:, j][None, :, None] * bi[:, None, :]
            # false positives given k: S = R - E - I susceptibles each test falsely positive
            Ws = np.zeros((na, eb + ib - 1))                                     # by E + I
            for j in range(eb):
                Ws[:, j:j + ib] += W[:, j, :]
            s = np.arange(eb + ib - 1)[None, :]
            fpm = binom_pmf(np.maximum(R[ia, None] - s, 0), 1.0 - a.specificity, F_MAX)  # (na, nS, F)
            pfp = np.einsum("bs,bsf->bf", Ws, fpm)
            f = draw(pfp, u[ia, 1]) if forced is None else np.asarray(forced["fp"])[ia]
            lik_fp = fpm[np.arange(na), :, f]                                    # (na, nS)
            # post-screen belief over (aE, aI) given (k, f)
            P_ = np.zeros_like(Ba)
            for j in range(min(int(k.max()), eb - 1) + 1):
                m = k - j
                ok = m >= 0
                if not ok.any():
                    continue
                src = Ba[:, j:, :]                                               # E = aE + j
                aIi = np.arange(ib)[None, :] + np.clip(m, 0, None)[:, None]      # I = aI + m
                inside = ok[:, None] & (aIi < ib)
                idx = np.clip(aIi, 0, ib - 1)
                srcI = np.where(inside[:, None, :], np.take_along_axis(src, idx[:, None, :], axis=2), 0.0)
                wE = BE[j:, j][None, :, None]                                    # Bin(j; E, sE)
                wI = np.where(inside, BI[idx, np.clip(m, 0, ib - 1)[:, None]], 0.0)
                sidx = (np.arange(eb - j)[None, :, None] + j) + idx[:, None, :]  # E + I of source
                wF = np.take_along_axis(lik_fp, sidx.reshape(na, -1), axis=1).reshape(sidx.shape)
                P_[:, :eb - j, :] += srcI * wE * wI[:, None, :] * wF
            tot = P_.sum(axis=(1, 2))
            if grouped:
                tot = np.repeat(tot.reshape(-1, H).sum(axis=1), H)
            P_ /= np.where(tot > 0, tot, 1.0)[:, None, None]
            post[ia] = P_
            TP[ia], FP[ia] = k, f

        # surprises of the screen observation: posterior minus predicted means of the remaining
        # E and I, the roster and the false positives (each has conditional mean zero)
        mpE = (post * Eg).sum(axis=(1, 2))
        mpI = (post * Ig).sum(axis=(1, 2))
        luck_E1 = mpE - (mE - sf * a.sens_exposed * mE)
        luck_I1 = mpI - (mI - sf * a.sens_infectious * mI)
        luck_R1 = exp_tp - TP
        luck_F1 = FP - exp_fp

        # transmission: the pool after screening is known
        pool = (R - TP - FP).astype(float)
        aIg = np.arange(ib, dtype=float)[None, :]
        prev = aIg / np.maximum(pool[:, None], 1.0)
        lam = beta[:, None] * ((1.0 - coupling[:, None]) * prev + coupling[:, None] * w_self[:, None] * prev)
        p_int, p_ext = _competing(lam, np.broadcast_to(xi[:, None], lam.shape))
        p_inf = p_int + p_ext                                                    # (n, ib) per aI
        aS = pool[:, None, None] - Eg - Ig
        exp_inf = (post * np.maximum(aS, 0.0) * p_inf[:, None, :]).sum(axis=(1, 2))

        # departures of unisolated infectious people are observed through the roster
        DEP = self.DEP[:ib, :ib]
        pdep = post.sum(axis=1) @ DEP                                            # (n, ib)
        d = draw(pdep, u[:, 2]) if forced is None else np.asarray(forced["dep"])
        X = post * DEP[:, np.clip(d, 0, ib - 1)].T[:, None, :]
        X = np.where((d < ib)[:, None, None], X, 0.0)
        # shift I by -d: Xs(aE, i) = X(aE, i + d); infections use the source (pre-departure) cell
        src_i = np.arange(ib)[None, :] + d[:, None]
        Xs = np.where((src_i < ib)[:, None, :],
                      np.take_along_axis(X, np.clip(src_i, 0, ib - 1)[:, None, :], axis=2), 0.0)
        mass_in = Xs.sum(axis=(1, 2))
        # surprises of the departure observation (conditional on the post-screen belief)
        mass_safe = np.where(mass_in > 0, mass_in, 1.0)
        mdE = (Xs * Eg).sum(axis=(1, 2)) / mass_safe
        mdI = (Xs * Ig).sum(axis=(1, 2)) / mass_safe
        luck_E2 = mdE - mpE
        luck_I2 = mdI - mpI * (1.0 - self.q_dep)
        luck_R2 = self.q_dep * mpI - d
        dest, overflow = self._transmit(Xs, src_i, p_inf, pool, mass_in, ib)
        if grouped:
            # posterior weights after the departure observation; each row's belief is normalized
            wp = mass_in.reshape(-1, H)
            tw = wp.sum(axis=1, keepdims=True)
            wp = np.where(tw > 0, wp / np.where(tw > 0, tw, 1.0), 0.0)
            over_g = (wp * overflow.reshape(-1, H)).sum(axis=1)
            if self.prune_tol > 0:
                small = (wp > 0) & (wp < self.prune_tol)
                over_g = over_g + np.where(small, wp, 0.0).sum(axis=1)
                wp = np.where(small, 0.0, wp)
                tw = wp.sum(axis=1, keepdims=True)
                wp = wp / np.where(tw > 0, tw, 1.0)
            dest *= wp.reshape(-1)[:, None, None]
            overflow = np.repeat(over_g, H)

        penalty = None
        if value_tables is not None:
            fp_row = np.where(wm > 0, exp_fp / np.where(wm > 0, wm, 1.0), 0.0) if grouped else exp_fp
            penalty = self._continuation_penalty(Bb, screen, R, TP, d, beta, xi, coupling, w_self, fp_row,
                                                 value_tables, eb, ib, group_size=H)
        new = BeliefState(dest, R - TP - d, K - vol)
        cost = (self.w_inf * exp_inf + self.w_uipd * exp_uipd
                + self.w_cost * (vol * wm + a.cost_confirmation * (exp_tp + exp_fp)
                                 + a.cost_fp_quarantine_day * exp_fp))
        terms = {"infections": exp_inf, "uipd": exp_uipd, "screens": vol.astype(float),
                 "confirmations": exp_tp + exp_fp, "fpq": exp_fp, "cost": cost, "overflow": overflow,
                 # posterior means after the screen and after departures, and the observation
                 # surprises (conditional mean zero; see LUCK_FIELDS)
                 "means": np.stack([mpE, mpI, (R - TP).astype(float), mdE, mdI, (R - TP - d).astype(float)], axis=1),
                 "luck": np.stack([luck_E1, luck_I1, luck_R1, luck_F1, luck_E2, luck_I2, luck_R2], axis=1)}
        if penalty is not None:
            terms["penalty"] = penalty
        obs = {"tp": TP, "fp": FP, "dep": d, "volume": vol}
        return new, terms, obs

    def _transmit(self, Xs, src_i, p_inf, pool, mass_in, ib):
        """New infections and progression from the departure-conditioned beliefs Xs (n, eb, ib).

        Cells carrying less than cell_tol of an element's mass are dropped (counted in overflow).
        The work is done on the bounding box of the mass. A batch whose largest intermediate
        array would exceed ``mem_budget`` numbers is processed in groups of elements with similar
        extent, each within the budget (a single element always forms a group); a batch within
        the budget is processed in one block. Returns the normalized next-day beliefs (n, nE, nI)
        and the overflow (n,).
        """
        Xs = np.where(Xs >= self.cell_tol * mass_in[:, None, None], Xs, 0.0)
        n = Xs.shape[0]
        if n <= 1:
            return self._transmit_block(Xs, src_i, p_inf, pool, mass_in, ib)
        eb_i, ib_i, k_i = self._extent(Xs, src_i, p_inf, pool, mass_in, ib)

        def size(idx):
            e, i, k = eb_i[idx].max(), ib_i[idx].max(), k_i[idx].max()
            return (k + 1) * len(idx) * (e + i - 1) * e

        if size(np.arange(n)) <= self.mem_budget:
            return self._transmit_block(Xs, src_i, p_inf, pool, mass_in, ib)
        order = np.argsort(-((k_i + 1) * (eb_i + ib_i - 1) * eb_i), kind="stable")
        dest = np.empty((n, self.nE, self.nI))
        over = np.empty(n)
        lo = 0
        while lo < n:
            hi = lo + 1
            while hi < n and size(order[lo:hi + 1]) <= self.mem_budget:
                hi += 1
            g = order[lo:hi]
            dest[g], over[g] = self._transmit_block(Xs[g], src_i[g], p_inf[g], pool[g], mass_in[g], ib)
            lo = hi
        return dest, over

    def _extent(self, Xs, src_i, p_inf, pool, mass_in, ib):
        """Per element: rows and columns of the mass box, and the largest number of new infections
        a day that the transition keeps (the same rule as ``_transmit_block``)."""
        eb = Xs.shape[1]
        rows = Xs.sum(axis=2) > 0
        cols = Xs.sum(axis=1) > 0
        eb_i = np.where(rows.any(axis=1), eb - np.argmax(rows[:, ::-1], axis=1), 1)
        ib_i = np.where(cols.any(axis=1), ib - np.argmax(cols[:, ::-1], axis=1), 1)
        p_src = np.take_along_axis(p_inf, np.clip(src_i, 0, ib - 1), axis=1)
        aS_src = np.maximum(pool[:, None, None] - np.arange(eb)[None, :, None] - src_i[:, None, :], 0.0)
        heavy = Xs > 1e-9 * mass_in[:, None, None]
        lam = np.where(heavy, aS_src * p_src[:, None, :], 0.0).max(axis=(1, 2), initial=0.0)
        k_i = np.minimum(np.ceil(lam + 7.0 * np.sqrt(lam) + 7.0).astype(np.int64), self.nE - 1)
        return eb_i, ib_i, k_i

    def _transmit_block(self, Xs, src_i, p_inf, pool, mass_in, ib):
        """One block of ``_transmit`` (Xs already thresholded)."""
        n = Xs.shape[0]
        nE, nI = self.nE, self.nI
        rows2 = np.flatnonzero(Xs.sum(axis=2).max(axis=0) > 0)
        cols2 = np.flatnonzero(Xs.sum(axis=1).max(axis=0) > 0)
        eb2 = int(rows2.max()) + 1 if rows2.size else 1
        ib2 = int(cols2.max()) + 1 if cols2.size else 1
        X2 = Xs[:, :eb2, :ib2]
        p_src = np.take_along_axis(p_inf, np.clip(src_i[:, :ib2], 0, ib - 1), axis=1)   # (n, ib2)
        aS_src = np.maximum(pool[:, None, None] - np.arange(eb2)[None, :, None] - src_i[:, None, :ib2], 0.0)
        # new infections Bin(k; aS, p) from each source cell. kmax covers the cells that carry
        # non-negligible mass; the tail beyond it from the others is counted in overflow
        lam = aS_src * p_src[:, None, :]
        heavy = X2 > 1e-9 * mass_in[:, None, None]
        lam_max = float(np.where(heavy, lam, 0.0).max(initial=0.0))
        kmax = min(int(np.ceil(lam_max + 7.0 * np.sqrt(lam_max) + 7.0)), nE - 1)
        Z = binom_pmf_kfirst(aS_src, p_src[:, None, :], kmax)                  # (K, n, eb2, ib2)
        Z *= X2[None]
        # progression keeps s = E + I and moves e of E to I: a matrix product along E on the
        # (s, E) layout, Zs[k, n, s, a] = Z[k, n, a, s - a]
        nk, S = kmax + 1, eb2 + ib2 - 1
        Zs = np.zeros((nk, n, S, eb2))
        a_idx = np.repeat(np.arange(eb2), ib2)
        s_idx = (np.arange(eb2)[:, None] + np.arange(ib2)[None, :]).ravel()
        Zs[:, :, s_idx, a_idx] = Z.reshape(nk, n, eb2 * ib2)
        del Z
        Tm = (Zs.reshape(-1, eb2) @ self._progm(eb2)).reshape(nk, n, S, eb2)   # [k, n, s, b]
        del Zs
        # destination: E = b + k (b still exposed, k newly exposed), I = s - b
        dest = np.zeros((n, nE, nI))
        for b in range(eb2):
            ilen, klen = min(S - b, nI), min(nk, nE - b)
            if ilen <= 0 or klen <= 0:
                break
            dest[:, b:b + klen, :ilen] += Tm[:klen, :, b:b + ilen, b].transpose(1, 0, 2)
        mass_out = dest.sum(axis=(1, 2))
        overflow = np.where(mass_in > 0, 1.0 - mass_out / np.where(mass_in > 0, mass_in, 1.0), 0.0)
        dest /= np.where(mass_out > 0, mass_out, 1.0)[:, None, None]
        return dest, overflow

    def _continuation_penalty(self, Bb, screen, R, TP, d, beta, xi, coupling, w_self, exp_fp, vt, eb, ib,
                              group_size: int = 1):
        """Value at the observed outcome minus its exact expectation over outcomes (k, d).

        The outcome is the pair (true positives k, departures d); false positives are summed
        out, which needs no false-positive term because their likelihoods sum to one. For each
        outcome the next-day means are computed from the post-screen belief: E' = (1 - pE) E +
        expected new infections, I' = I - d + pE E, R' = R - k - d. Expected new infections use
        the pool R - k - (expected false positives); the value is a fixed function of the outcome
        and of what was known before it, so the difference has conditional mean zero exactly.

        Outcome probabilities come from each pre-screen cell's detection distribution: with
        G[I, j] = sum_E B[E, I] Bin(j; E, sE), the probability of k positives leaving aI
        infectious is sum_m G[aI + m, k - m] Bin(m; aI + m, sI), and likewise, weighted by the
        exposed left (E - j), for the post-screen mean of E. Outcomes with probability below
        1e-16 (summed over the batch's largest) are left out of the expectation.

        Grouped mode (group_size H > 1): rows are hypotheses holding joint masses, and vt gives
        each row its hypothesis' tables. The value of a group's belief after outcome (k, d) is
        min_j of the mass-weighted average over its rows of A_j + theta_j . (means - ref), which
        is again concave in the joint belief; exp_fp must then be per row conditional.
        """
        n = Bb.shape[0]
        A, theta, ref = vt
        Eg = np.arange(eb, dtype=float)
        Ig = np.arange(ib, dtype=float)
        screened = screen.astype(bool)
        K = eb + ib - 1 if screened.any() else 1
        marg = np.zeros((n, K, ib))          # P(k positives and aI infectious left)
        emom = np.zeros((n, K, ib))          # the same, times the expected exposed left
        quiet = np.flatnonzero(~screened)
        if quiet.size:
            marg[quiet, 0] = Bb[quiet].sum(axis=1)
            emom[quiet, 0] = (Bb[quiet] * Eg[None, :, None]).sum(axis=1)
        ia = np.flatnonzero(screened)
        if ia.size:
            BE, BI = self.BE[:eb, :eb], self.BI[:ib, :ib]
            G = np.einsum("nei,ej->nij", Bb[ia], BE)                                   # (na, I, j)
            G2 = np.einsum("nei,ej->nij", Bb[ia], BE * (Eg[:, None] - Eg[None, :]))   # times E - j
            mS = np.zeros((ia.size, K, ib))
            eS = np.zeros((ia.size, K, ib))
            for m in range(ib):
                w = BI[m:, m][None, :, None]                                            # Bin(m; aI + m, sI)
                mS[:, m:m + eb, :ib - m] += (G[:, m:, :] * w).transpose(0, 2, 1)
                eS[:, m:m + eb, :ib - m] += (G2[:, m:, :] * w).transpose(0, 2, 1)
            marg[ia], emom[ia] = mS, eS
        kobs = np.where(screened, TP, 0)
        live = np.flatnonzero(marg.sum(axis=2).max(axis=0) > 1e-16)
        K = max(int(live.max()) + 1 if live.size else 1, int(kobs.max()) + 1)
        marg, emom = marg[:, :K], emom[:, :K]
        Dw = self.DEP[:ib, :ib]                                                         # [aI, d]
        mass = marg @ Dw                                                                # (n, K, ib)
        live = np.flatnonzero(mass.sum(axis=1).max(axis=0) > 1e-16)
        Dn = min(ib, max(int(live.max()) + 1 if live.size else 1, int(d.max()) + 1))
        Dw = Dw[:, :Dn]
        mass = mass[:, :, :Dn]
        SE = emom @ Dw
        SI = (marg * Ig[None, None, :]) @ Dw
        kk = np.arange(K, dtype=float)
        pool = np.maximum(R[:, None] - kk[None, :] - np.where(screened, exp_fp, 0.0)[:, None], 1.0)  # (n, K)
        cw = (1.0 - coupling) + coupling * w_self
        lam = (beta * cw)[:, None, None] * Ig[None, None, :] / pool[:, :, None]
        p_int, p_ext = _competing(lam, np.broadcast_to(xi[:, None, None], lam.shape))
        # summed over the exposed left: (pool - aE - aI) p = p ((pool - aI) marg - emom)
        INF = ((p_int + p_ext) * ((pool[:, :, None] - Ig[None, None, :]) * marg - emom)) @ Dw
        dd = np.arange(Dn, dtype=float)[None, None, :]
        H = int(group_size)
        if H > 1:
            # mass-weighted value numerators per row, summed over each group before the minimum
            xu = np.stack([(1.0 - self.pE) * SE + INF - ref[:, 0, None, None] * mass,
                           SI - dd * mass + self.pE * SE - ref[:, 1, None, None] * mass,
                           (R[:, None, None] - kk[None, :, None] - dd - ref[:, 2, None, None]) * mass],
                          axis=-1)                                                            # (n, K, D, 3)
            num = A[:, None, None, :] * mass[..., None] + np.einsum("nkdf,njf->nkdj", xu, theta)
            G = n // H
            num = num.reshape((G, H) + num.shape[1:]).sum(axis=1)                             # (G, K, D, J)
            mg = mass.reshape(G, H, K, Dn).sum(axis=1)
            phi = (num / np.where(mg > 0, mg, 1.0)[..., None]).min(axis=-1)
            expected = (mg * phi).sum(axis=(1, 2)) / mg.sum(axis=(1, 2))
            realized = phi[np.arange(G), kobs[::H], d[::H]]
            return np.repeat(realized - expected, H)
        tot = mass.sum(axis=(1, 2))
        safe = np.where(mass > 0, mass, 1.0)
        mdE, mdI, new = SE / safe, SI / safe, INF / safe
        nE_ = (1.0 - self.pE) * mdE + new
        nI_ = mdI - dd + self.pE * mdE
        nR_ = R[:, None, None] - kk[None, :, None] - dd
        x = np.stack([nE_ - ref[:, 0, None, None], nI_ - ref[:, 1, None, None],
                      nR_ - ref[:, 2, None, None]], axis=-1)                                  # (n, K, D, 3)
        vals = A[:, None, None, :] + np.einsum("nkdf,njf->nkdj", x, theta)                    # (n, K, D, J)
        phi = vals.min(axis=-1)
        expected = (mass * phi).sum(axis=(1, 2)) / tot
        realized = phi[np.arange(n), kobs, d]
        return realized - expected

    # ------------------------------------------------------------------ whole episodes

    def run(self, paths: BeliefPaths, elem_path: np.ndarray, calendars=None, policy=None,
            start: BeliefState | None = None, start_day: int = 0, keep_states=False,
            penalty=None, record: bool = False, chunk: int = 256, value_fn=None, end_day: int | None = None):
        """Run elements (each tied to a path by ``elem_path``) from ``start_day`` to the end.

        calendars: bool (n, T) screening days, or a report-driven policy (from ``start_day`` 0).
        Returns total cost (n,), per-term totals, per-day costs (n, T), realized screening days
        (n, T), the maximum overflow (n,), the kits left (n,) and, with keep_states, the state at
        the start of every day (entries before ``start_day`` are None). keep_states may also be
        a collection of days: only those states are kept (the others are None).
        end_day: stop before this day (default T); the returned kits and totals are then those
        reached by it.
        penalty: optional callable (day, terms, elem_path) -> (n,); "objective" is then the
        total of cost minus penalty and "daily" holds the penalized per-day values.
        value_fn: optional callable (next_day, elem_path) -> value tables for ``step`` (the
        continuation penalty is then in terms["penalty"]).
        record: also return per-day expected infections, posterior means and surprises.
        chunk: larger batches are split (results are identical, memory is bounded); counted in
        belief rows, so a mixture splits into batches of chunk // rows_per_element elements.
        """
        elem_path = np.asarray(elem_path)
        ce = max(1, chunk // self.rows_per_element)
        keeping = not (keep_states is False or keep_states is None)
        if len(elem_path) > ce and start is None and not keeping and end_day is None:
            parts = [self.run(paths, elem_path[lo:lo + ce],
                              calendars=None if calendars is None else np.asarray(calendars)[lo:lo + ce],
                              policy=policy, start_day=start_day, penalty=penalty, record=record, chunk=chunk,
                              value_fn=value_fn)
                     for lo in range(0, len(elem_path), ce)]
            out = {}
            for k, v in parts[0].items():
                if v is None:
                    out[k] = None
                elif isinstance(v, dict):
                    out[k] = {kk: np.concatenate([p[k][kk] for p in parts]) for kk in v}
                else:
                    out[k] = np.concatenate([p[k] for p in parts])
            return out
        sc = paths.sc
        T = sc.shape[1]
        n = len(elem_path)
        st = start if start is not None else self.initial(sc.take(elem_path))
        opidx = operating_index(sc.operating)
        beta = sc.beta[elem_path, :, 0]
        xi = sc.xi[elem_path, :, 0]
        cpl = sc.coupling[elem_path, 0]
        wself = sc.W[elem_path, 0, 0]
        U = paths.u[elem_path]
        totals = {k: np.zeros(n) for k in ("cost", "infections", "uipd", "screens", "confirmations", "fpq",
                                           "objective")}
        daily = np.zeros((n, T))
        if record:
            rec = {"cost": np.zeros((n, T)), "infections": np.zeros((n, T)), "means": np.zeros((n, T, 6)),
                   "luck": np.zeros((n, T, 7)), "screen": np.zeros((n, T), bool)}
        days = np.zeros((n, T), bool)
        over = np.zeros(n)
        if keep_states is True:
            keep = set(range(T))
        elif keeping:
            keep = {int(x) for x in np.asarray(keep_states).ravel()}
        else:
            keep = set()
        states = [None] * T if keeping else None
        stop = T if end_day is None else int(end_day)
        if policy is not None:
            if start_day != 0:
                raise ValueError("policies run from day 0")
            sub = sc.take(elem_path)
            policy.reset(sub)
            H_vol = np.zeros((n, T, 1), np.int64)
            H_pos = np.zeros((n, T, 1), np.int64)
            H_conf = np.zeros((n, T, 1), np.int64)
            due_conf = np.zeros(n, np.int64)
        for d in range(start_day, stop):
            if d in keep:
                states[d] = BeliefState(st.B.copy(), st.R.copy(), st.K.copy())
            if policy is not None:
                lo = max(0, d - 7)
                plo, phi = max(0, d - 14), lo
                rv, rp = H_vol[:, lo:d].sum(axis=1), H_pos[:, lo:d].sum(axis=1)
                pv, pp = H_vol[:, plo:phi].sum(axis=1), H_pos[:, plo:phi].sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rpos = np.where(rv > 0, rp / np.maximum(rv, 1), np.nan)
                    ppos = np.where(pv > 0, pp / np.maximum(pv, 1), np.nan)
                obs = Observation(day=d, opday=int(opidx[d]), roster=st.R[:, None], population=sub.population,
                                  confirmed_due=due_conf[:, None], recent_volume=rv, recent_positives=rp,
                                  recent_confirmed=H_conf[:, lo:d].sum(axis=1), recent_positivity=rpos,
                                  previous_positivity=ppos, capacity=sub.capacity[:, d], kits=st.K,
                                  history_volume=H_vol[:, :d], history_positives=H_pos[:, :d])
                vol = np.asarray(policy.act(d, obs), np.int64)[:, 0]
                if np.any((vol > 0) & (vol != st.R)):
                    raise ValueError("the belief model supports full-roster screening only")
                screen = vol > 0
            else:
                screen = np.asarray(calendars, bool)[:, d] & (opidx[d] >= 0)
            vt = value_fn(d + 1, elem_path) if value_fn is not None else None
            st, terms, ob = self.step(st, screen, beta[:, d], xi[:, d], cpl, wself, U[:, d], value_tables=vt,
                                      elem_path=elem_path, day=d)
            obj = terms["cost"] if penalty is None else terms["cost"] - penalty(d, terms, elem_path)
            for k in totals:
                if k != "objective":
                    totals[k] += terms[k]
            totals["objective"] += obj
            daily[:, d] = obj
            if record:
                rec["cost"][:, d], rec["infections"][:, d] = terms["cost"], terms["infections"]
                rec["means"][:, d], rec["luck"][:, d], rec["screen"][:, d] = terms["means"], terms["luck"], screen
            over = np.maximum(over, terms["overflow"])
            days[:, d] = screen
            if policy is not None:
                H_vol[:, d, 0] = ob["volume"]
                H_pos[:, d, 0] = ob["tp"] + ob["fp"]
                H_conf[:, d, 0] = due_conf
                due_conf = ob["tp"].copy()
        return {"cost": totals["cost"], "objective": totals["objective"], "totals": totals, "daily": daily,
                "days": days, "overflow": over, "states": states, "kits": st.K,
                "records": rec if record else None}
