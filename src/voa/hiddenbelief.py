"""Belief-state bound with part of the scenario hidden: a mixture over hypotheses.

``belief.BeliefModel`` reveals the whole scenario, so its hindsight bound (``beliefbound``)
grants the decision maker the transmission level and the week a surge will start. Here either
or both stay hidden (``hide_setup``). They are drawn independently of the rest of the scenario,
so they keep their design distributions given what is revealed (the season's shape, the
importation level, the starting counts):
- the transmission level, uniform on the regime's range, on a grid of bin midpoints;
- in surge regimes, the surge week, uniform on ``regimes.SURGE_WEEKS``.

Each path's belief is a mixture: for every hypothesis h, the joint mass of h and the hidden
exposed and infectious counts. Reports are drawn from the mixture's prediction and reweight the
hypotheses (``BeliefModel.step`` in grouped mode). A state's B has shape (n, H, nE, nI), and
the search code of ``beliefbound`` runs on it unchanged.

The bound targets the design with the hidden part uniform on its hypotheses, averaged over the
revealed parts of the test scenarios. Policies are evaluated in the same model, so every
comparison is within one design. Hiding only one part gives the decision maker more information
than hiding both, so such a bound is also a lower bound for the version that hides both.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from .belief import BeliefModel, BeliefPaths, BeliefState
from .fastsim import Scenarios
from .regimes import SURGE_FACTOR, SURGE_LENGTH


def level_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """Midpoints of n equal bins of [lo, hi]."""
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


def hypotheses(sc: Scenarios, levels, surge_weeks=None):
    """Transmission and importation paths of every hypothesis for every scenario (single site).

    sc: the scenarios' revealed parts (surge-free when the surge week is hidden). The
    transmission path is level x seasonal shape, and its mean over the episode (a full seasonal
    period) is the level, so each hypothesis rescales the path to its level; levels=None keeps
    each scenario's own path (level revealed). A surge multiplies importations by
    ``SURGE_FACTOR`` for ``SURGE_LENGTH`` days from the start of its week; surge_weeks=None
    keeps the scenario's own importations.
    Returns beta_h, xi_h (S, H, T), hypothesis rows (level index or -1 for the scenario's own,
    surge week or -1) and the uniform prior (H,). Hypotheses are level-major.
    """
    if sc.shape[2] != 1:
        raise ValueError("single site only")
    beta = sc.beta[:, :, 0]
    shape = beta / beta.mean(axis=1, keepdims=True)
    weeks = [-1] if surge_weeks is None else [int(w) for w in surge_weeks]
    lv = [-1] if levels is None else list(range(len(levels)))
    rows = [(i, w) for i in lv for w in weeks]
    S, T = beta.shape
    beta_h = np.empty((S, len(rows), T))
    xi_h = np.empty((S, len(rows), T))
    for h, (i, w) in enumerate(rows):
        beta_h[:, h] = beta if i < 0 else levels[i] * shape
        x = sc.xi[:, :, 0].copy()
        if w >= 0:
            x[:, 7 * w:7 * w + SURGE_LENGTH] *= SURGE_FACTOR
        xi_h[:, h] = x
    return beta_h, xi_h, np.array(rows), np.full(len(rows), 1.0 / len(rows))


def hypothesis_scenarios(sc: Scenarios, beta_h, xi_h) -> Scenarios:
    """Scenario variants, one row per (scenario, hypothesis), scenario-major."""
    S, H, T = beta_h.shape
    v = sc.take(np.repeat(np.arange(S), H))
    return dataclasses.replace(v, beta=beta_h.reshape(S * H, T)[:, :, None].copy(),
                               xi=xi_h.reshape(S * H, T)[:, :, None].copy())


@dataclass
class MixtureBeliefModel(BeliefModel):
    """``BeliefModel`` over a mixture of hypotheses about a hidden part of the scenario.

    beta_h, xi_h: (P, H, T) per path of the ``BeliefPaths`` the model runs on; prior (H,).
    The transmission and importation arguments of ``step`` are ignored: each hypothesis uses
    its own, looked up by elem_path and day (``run`` and ``beliefbound.run_suffixes`` pass
    them). Value tables, when given, are per hypothesis: (n, H, ...).
    """

    beta_h: np.ndarray | None = None
    xi_h: np.ndarray | None = None
    prior: np.ndarray | None = None

    @property
    def H(self) -> int:
        return int(np.asarray(self.prior).size)

    @property
    def rows_per_element(self) -> int:
        return self.H

    def initial(self, sc: Scenarios) -> BeliefState:
        st = super().initial(sc)
        return BeliefState(st.B[:, None] * np.asarray(self.prior)[None, :, None, None], st.R, st.K)

    def step(self, st: BeliefState, screen, beta, xi, coupling, w_self, u, forced=None, value_tables=None,
             group_size: int = 1, elem_path=None, day=None):
        H, n = self.H, st.B.shape[0]
        nE, nI = self.nE, self.nI
        if elem_path is None or day is None:
            raise ValueError("the mixture model needs elem_path and day")

        def rep(a):
            return np.repeat(np.asarray(a), H, axis=0)

        flat = BeliefState(st.B.reshape(n * H, nE, nI), rep(st.R), rep(st.K))
        b = self.beta_h[np.asarray(elem_path), :, day].reshape(-1)
        x = self.xi_h[np.asarray(elem_path), :, day].reshape(-1)
        vt = None
        if value_tables is not None:
            vt = tuple(np.asarray(v).reshape((n * H,) + np.shape(v)[2:]) for v in value_tables)
        fz = None if forced is None else {k: rep(v) for k, v in forced.items()}
        new, terms, ob = super().step(flat, rep(screen), b, x, rep(coupling), rep(w_self), rep(u), forced=fz,
                                      value_tables=vt, group_size=H)
        out = {k: np.asarray(terms[k]).reshape(n, H).sum(axis=1)
               for k in ("infections", "uipd", "confirmations", "fpq", "cost")}
        out["screens"] = terms["screens"][::H]
        out["overflow"] = terms["overflow"][::H]
        if "penalty" in terms:
            out["penalty"] = terms["penalty"][::H]
        return (BeliefState(new.B.reshape(n, H, nE, nI), new.R[::H], new.K[::H]), out,
                {k: v[::H] for k, v in ob.items()})

    def weights(self, st: BeliefState) -> np.ndarray:
        """Hypothesis weights (n, H) of a mixture state."""
        return st.B.sum(axis=(2, 3))


class MixtureContinuationValue:
    """value_fn for the mixture model: per-hypothesis continuation tables, and the penalty.

    tables: ``hidden_tables`` output (or its rows for some scenarios): "scenario" (S,) ids matched
    against ``paths.scenario``, "A" (S, H, T+1, J), "theta" (S, H, T+1, J, 3), "ref" (S, H, T+1, 3).
    """

    def __init__(self, tables: dict, paths: BeliefPaths, scale: float = 1.0):
        index = {int(s): i for i, s in enumerate(np.asarray(tables["scenario"]))}
        self.row = np.array([index[int(s)] for s in paths.scenario])
        self.A, self.theta, self.ref = tables["A"], tables["theta"], tables["ref"]
        self.scale = scale

    def __call__(self, day: int, path_ids):
        r = self.row[np.asarray(path_ids)]
        return self.A[r, :, day], self.theta[r, :, day], self.ref[r, :, day]

    def penalty(self, day: int, terms: dict, path_ids) -> np.ndarray:
        return self.scale * terms["penalty"]


# ------------------------------------------------------------------- school regimes, workers

def hidden_spec(regime: str):
    """The hidden part of a school regime: its transmission range and, with surges, the weeks."""
    from .regimes import BASE, REGIMES, SURGE_WEEKS
    spec = REGIMES[regime]
    lo, hi = spec["overrides"].get("beta_level_range", BASE.beta_level_range)
    return (float(lo), float(hi)), (list(SURGE_WEEKS) if spec["surge"] else None)


HIDE_MODES = ("level", "week", "both")
HIDDEN_STARTS = ("rule", "static")


def hide_setup(regime: str, hide: str | None = None, n_levels: int = 6):
    """What a bound hides: "level" (transmission level; the surge week, if any, stays revealed),
    "week" (surge week; the level stays revealed) or "both" (default with surges, else "level").
    Returns the mode, the transmission levels (None: revealed), the surge weeks (None: revealed)
    and whether the bank keeps its own surges."""
    (lo, hi), weeks = hidden_spec(regime)
    hide = hide or ("both" if weeks else "level")
    if hide not in HIDE_MODES:
        raise ValueError(f"hide must be one of {HIDE_MODES}")
    if hide != "level" and not weeks:
        raise ValueError(f"{regime} has no surges to hide")
    levels = level_grid(lo, hi, n_levels) if hide in ("level", "both") else None
    return hide, levels, (weeks if hide in ("week", "both") else None), hide == "level"


def hidden_tables(sc: Scenarios, scen_ids, levels, surge_weeks, zeta, start_calendars,
                  horizon_opdays: int = 15) -> dict:
    """Per-hypothesis reference calendars and continuation tables, and level-hidden calendars.

    sc: the bank's revealed parts; scen_ids: the scenarios (S,). For each scenario and hypothesis,
    the reference is the best mean-field calendar for that hypothesis (searched from
    start_calendars), and the tables are ``beliefbound.mf_continuation_tables`` around it. The
    hidden calendar is one calendar per scenario minimizing the mean-field loss averaged over
    the hypotheses (the best open-loop plan of a planner who sees the revealed parts only).
    Returns "scenario", "A" (S, H, T+1, J), "theta" (S, H, T+1, J, 3), "ref" (S, H, T+1, 3),
    "ref_cal" (S, H, T), "hidden_cal" (S, T), "hidden_mf" (S,) and "known_mf" (S, H) losses.
    """
    from .beliefbound import mf_continuation_tables
    from .infosearch import search_contingent
    from .mfsearch import best_calendar
    scen_ids = np.asarray(scen_ids)
    sub = sc.take(scen_ids)
    beta_h, xi_h, _, prior = hypotheses(sub, levels, surge_weeks)
    S, H, T = beta_h.shape
    hs = hypothesis_scenarios(sub, beta_h, xi_h)
    ref, known = best_calendar(hs, zeta, True, list(start_calendars))
    tab = mf_continuation_tables(hs, np.arange(S * H), ref, zeta, horizon_opdays=horizon_opdays)
    group = np.repeat(np.arange(S), H)
    none = np.full(S * H, -1)
    best_p, best_l = None, None
    for c in start_calendars:
        c = np.asarray(c, bool)
        _, par, _, loss = search_contingent(hs, zeta, group, none, c, np.broadcast_to(c, (S, T)),
                                            np.broadcast_to(c, (S * H, T)), levels=("parent",))
        gl = loss.reshape(S, H) @ prior
        if best_p is None:
            best_p, best_l = par, gl
        else:
            better = gl < best_l - 1e-12
            best_p[better], best_l[better] = par[better], gl[better]
    J = tab["A"].shape[-1]
    return {"scenario": scen_ids, "levels": None if levels is None else np.asarray(levels),
            "surge_weeks": None if surge_weeks is None else [int(w) for w in surge_weeks],
            "A": tab["A"].reshape(S, H, T + 1, J), "theta": tab["theta"].reshape(S, H, T + 1, J, 3),
            "ref": tab["ref"].reshape(S, H, T + 1, 3), "ref_cal": np.asarray(ref, bool).reshape(S, H, T),
            "hidden_cal": best_p, "hidden_mf": best_l, "known_mf": np.asarray(known).reshape(S, H)}


def table_rows(tables: dict, scen) -> dict:
    """The tables of some scenarios (a worker task's share)."""
    index = {int(s): i for i, s in enumerate(np.asarray(tables["scenario"]))}
    u = sorted({int(s) for s in scen})
    r = np.array([index[s] for s in u])
    per_scenario = ("A", "theta", "ref", "ref_cal", "hidden_cal", "hidden_mf", "known_mf")
    out = {k: (np.asarray(v)[r] if k in per_scenario else v) for k, v in tables.items()}
    out["scenario"] = np.array(u)
    return out


_BANKS: dict = {}


def _bank(regime: str, surges: bool = False) -> Scenarios:
    """The test bank (surge regimes: with their surges, or as drawn before them)."""
    if (regime, surges) not in _BANKS:
        from .regimes import regime_banks
        _BANKS[regime, surges] = regime_banks(regime, surges=surges)[1]
    return _BANKS[regime, surges]


def hidden_bound_task(task: dict) -> list[dict]:
    """Hindsight bounds with the hidden part of the scenario kept hidden, for a few paths.

    task: regime, zeta, scenarios and replicates (lists), master_seed, scale, and optionally:
    - hide ("level", "week" or "both"; see ``hide_setup``), levels (number of transmission
      levels, default 6), surge_weeks (override of the hidden weeks), horizon (continuation
      family, default 15), or tables (``hidden_tables`` rows for the hide mode) instead;
    - starts (names from ``beliefbound.START_NAMES``; default "rule" and "static": with the highest
      transmission hypotheses, never screening outgrows the belief grid, so that start would be
      discarded after an expensive run), mem_budget, prune_tol, checkpoint and max_passes;
    - revealed: also run hypotheses as revealed scenarios (their bound, the rule, the static plan
      and their own reference calendar): -1 all of them, k > 0 a seeded sample of k, 0 none.
    Every path is a draw from the design with the hidden part uniform on the hypotheses.
    Returns one row per path.
    """
    import time as _time
    from . import policies as Pol
    from .beliefbound import SCHOOL_SETTINGS, START_NAMES, ContinuationValue, hindsight_sweep
    from .belief import make_belief_paths
    from .meanfield import weekly_calendar
    t0 = _time.time()
    regime = task["regime"]
    cfg = SCHOOL_SETTINGS[regime]
    zeta = tuple(task["zeta"])
    hide, levels, weeks, own_surges = hide_setup(regime, task.get("hide"), int(task.get("levels", 6)))
    if task.get("surge_weeks") is not None and weeks is not None:
        weeks = list(task["surge_weeks"])
    bank = _bank(regime, own_surges)
    ck = int(task.get("checkpoint", 0))
    mp = int(task.get("max_passes", 50))
    scen = np.asarray(task["scenarios"])
    reps = np.asarray(task["replicates"])
    seed = int(task["master_seed"])
    static = weekly_calendar(np.array(cfg["static_plan"]), bank.operating)
    tables = task.get("tables")
    if tables is None:
        starts_mf = [static, weekly_calendar(np.full(16, 1), bank.operating),
                     weekly_calendar(np.full(16, 5), bank.operating)]
        tables = hidden_tables(bank, np.unique(scen), levels, weeks, zeta, starts_mf,
                               horizon_opdays=int(task.get("horizon", 15)))
    t_tab = _time.time() - t0
    paths = make_belief_paths(bank, scen, reps, master_seed=seed)
    P = len(scen)
    pid = np.arange(P)
    beta_h, xi_h, hyp, prior = hypotheses(paths.sc, tables["levels"], tables["surge_weeks"])
    H = prior.size
    grid = dict(GE=cfg["grid"][0], GI=cfg["grid"][1], zeta=zeta)
    mix = MixtureBeliefModel(**grid, beta_h=beta_h, xi_h=xi_h, prior=prior)
    if task.get("mem_budget"):
        mix.mem_budget = int(task["mem_budget"])
    mix.prune_tol = float(task.get("prune_tol", 0.0))
    rule = Pol.ThresholdCadence(*cfg["rule"], signal="confirmed", review="daily")
    row_of = {int(s): i for i, s in enumerate(np.asarray(tables["scenario"]))}
    r_of = np.array([row_of[int(s)] for s in scen])
    rr = mix.run(paths, pid, policy=rule)
    st = mix.run(paths, pid, calendars=np.tile(static, (P, 1)))
    hc = mix.run(paths, pid, calendars=np.asarray(tables["hidden_cal"])[r_of])
    names = tuple(task.get("starts") or HIDDEN_STARTS)
    if not names or any(nm not in START_NAMES for nm in names):
        raise ValueError(f"starts must be names from {START_NAMES}")
    cal_of = {"rule": rr["days"], "static": np.tile(static, (P, 1)), "empty": np.zeros((P, static.size), bool)}
    starts = np.stack([cal_of[nm] for nm in names], axis=1)
    scale = float(task.get("scale", 1.0))
    cv = MixtureContinuationValue(tables, paths, scale=scale)
    res = hindsight_sweep(mix, paths, pid, starts, penalty=cv.penalty, value_fn=cv, checkpoint=ck, max_passes=mp)
    rows = []
    for i in range(P):
        rows.append({
            "scenario": int(scen[i]), "replicate": int(reps[i]), "hide": hide, "hypotheses": int(H),
            "rule": float(rr["cost"][i]), "rule_screens": int(rr["days"][i].sum()),
            "static": float(st["cost"][i]), "hidden_calendar": float(hc["cost"][i]),
            "hidden_calendar_screens": int(hc["days"][i].sum()),
            "hidden_calendar_mf": float(np.asarray(tables["hidden_mf"])[r_of[i]]),
            "known_calendar_mf": float(np.asarray(tables["known_mf"])[r_of[i]] @ prior),
            "starts": list(names),
            **{f"{nm}_objective": float(res["start"][i, j]) for j, nm in enumerate(names)},
            "bound": float(res["cost"][i]), "bound_by_start": [float(v) for v in res["final"][i]],
            "passes_by_start": [int(v) for v in res["rounds"][i]],
            "bound_screens": int(res["calendar"][i].sum()),
            "rule_overflow": float(rr["overflow"][i]), "static_overflow": float(st["overflow"][i]),
            "hidden_calendar_overflow": float(hc["overflow"][i]),
        })
    t1 = _time.time()
    rv = int(task.get("revealed", 0))
    if rv:
        if not np.allclose(prior, prior[0]):
            raise ValueError("sampled revealed runs assume a uniform prior")
        if rv < 0 or rv >= H:
            hs = np.arange(H)
        else:
            rng = np.random.default_rng([seed, 99, int(scen[0]), int(reps[0])])
            hs = np.sort(rng.choice(H, size=rv, replace=False))
        bm = BeliefModel(**grid)
        if task.get("mem_budget"):
            bm.mem_budget = int(task["mem_budget"])
        per = {k: np.zeros((P, hs.size)) for k in ("rule", "static", "known", "bound", "rule_objective", "overflow")}
        for c, h in enumerate(hs):
            sc_h = dataclasses.replace(paths.sc, beta=beta_h[:, h, :, None].copy(), xi=xi_h[:, h, :, None].copy())
            ph = BeliefPaths(sc_h, paths.u, paths.scenario, paths.replicate)
            rh = bm.run(ph, pid, policy=rule)
            sh = bm.run(ph, pid, calendars=np.tile(static, (P, 1)))
            kh = bm.run(ph, pid, calendars=np.asarray(tables["ref_cal"])[r_of, h])
            tab_h = {"scenario": tables["scenario"], "A": tables["A"][:, h], "theta": tables["theta"][:, h],
                     "ref": tables["ref"][:, h]}
            cvh = ContinuationValue(tab_h, ph, scale=scale)
            cal_h = {"rule": rh["days"], "static": np.tile(static, (P, 1)), "empty": np.zeros((P, static.size), bool)}
            resh = hindsight_sweep(bm, ph, pid, np.stack([cal_h[nm] for nm in names], axis=1),
                                   penalty=cvh.penalty, value_fn=cvh, checkpoint=ck, max_passes=mp)
            per["rule"][:, c], per["static"][:, c], per["known"][:, c] = rh["cost"], sh["cost"], kh["cost"]
            per["bound"][:, c] = resh["cost"]
            if "rule" in names:
                per["rule_objective"][:, c] = resh["start"][:, names.index("rule")]
            per["overflow"][:, c] = np.maximum.reduce([rh["overflow"], sh["overflow"], kh["overflow"]])
        for i, r in enumerate(rows):
            r["revealed_hypotheses"] = [int(h) for h in hs]
            for k in ("rule", "static", "known", "bound", "rule_objective"):
                r[f"revealed_{k}"] = float(per[k][i].mean())
                r[f"revealed_{k}_by_hypothesis"] = [float(v) for v in per[k][i]]
            r["revealed_max_overflow"] = float(per["overflow"][i].max())
    for r in rows:
        r["seconds_tables"] = t_tab
        r["seconds_hidden"] = t1 - t0 - t_tab
        r["seconds_task"] = _time.time() - t0
    return rows
