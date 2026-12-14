"""Allocation map: when adapting where (and when) to screen pays, for the ten-county allocation task
of the registered design, with policies compared at equal average testing.

Settings (``design``): the five network regimes of the registered design, each at three budgets
(daily capacity and kits scaled by 0.5, 1 or 2: about 1, 2 or 4 tests per person per season), and
at the registered budget with one of two levers (``AllocSetting``):
- ``local_surge``: a ten-fold importation surge in one county for 21 days; the county is uniform
  over the ten, the start week uniform over weeks 2-12 (both fixed per scenario);
- ``wide_transmission``: transmission levels spread to +-90% of their centre (the registered
  design draws them within +-1/3). Regimes whose counties share one level (synchronized, travelling
  wave, heterogeneous) move that level; independent and sparse ones move each county's level.
Each regime holds 200 training and 100 test scenarios drawn fresh from the registered design; the
settings of a regime transform those banks, so they hold the same scenarios.

At each setting, five policy classes are traced along a frontier of infections against tests by
minimizing infections + price x tests per person (``objective.PricedInfections``) over prices:
- fixed:   one weekly schedule of tests per county for every season, fitted on the training bank
           under mean field. A schedule gives each county and week a level, a multiple of the
           county's population share of the day's capacity (``LEVELS``);
- known:   one weekly schedule per test scenario, with the scenario known in advance (mean field):
           the best of coordinate searches from several starts (``known_schedules``). In large
           populations a schedule free to move tests across counties and weeks bounds report-driven
           allocation policies, up to the weekly resolution of the schedules and the search's gap;
- learn14: one schedule common to all scenarios for the first two weeks, then one per scenario;
- hotspot: the Stage 1 hotspot rule (shares from reported positivity, confirmed cases and trend)
           with a fixed daily spend, tuned on the training bank by stochastic simulation;
- hotspot_when: the hotspot shares with a daily spend that switches between a low and a high
           level on the region's reported positivity (``policies.HotspotWhen``); it contains the
           fixed-spend rules, so it is the best tuned rule overall.
Schedules are scored under mean field and re-run in the stochastic simulator, which also runs the
rules (replicates per test scenario, common random numbers across classes).
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import time
from dataclasses import dataclass

import numpy as np

from . import policies as P
from .diagnostics import evaluate_policy
from .fastsim import Disease, Scenarios, _competing, resolve_assay, simulate
from .meanfield import mf_loss, simulate_mf
from .objective import PricedInfections
from .regimes import SURGE_LENGTH
from .scen import registered_design
from .scenario_factory import build_bank

REGIMES = ("independent", "sparse", "heterogeneous", "traveling_wave", "synchronized")
SHARED_LEVEL = ("synchronized", "traveling_wave", "heterogeneous")  # one transmission level per season
LEVEL_RANGE = (0.16, 0.32)  # the registered allocation design's beta_level_range
CAPACITY_SCALES = (0.5, 1.0, 2.0)
LEVERS = ("none", "local_surge", "wide_transmission")
MASTER_SEED = 2026_1206  # banks drawn fresh from the registered design
TRAIN_SEED, TEST_SEED = 41_101, 41_102  # lever uniforms of the training and test banks
SURGE_FACTOR, SURGE_WEEKS = 10.0, (2, 12)
WIDE_SPREAD, CENTRE = 0.9, 0.24
LEARN_WEEKS = 2
# schedule levels: multiples of a county's population share of the day's capacity
LEVELS = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])


@dataclass(frozen=True)
class AllocSetting:
    regime: str
    capacity_scale: float = 1.0
    lever: str = "none"

    def __post_init__(self):
        if self.regime not in REGIMES or self.lever not in LEVERS or not self.capacity_scale > 0:
            raise ValueError(f"bad setting {self}")


def design():
    """Settings {id: AllocSetting}: each regime at three budgets, then the two levers at the
    registered budget (25)."""
    settings = [AllocSetting(r, s) for r in REGIMES for s in CAPACITY_SCALES]
    settings += [AllocSetting(r, 1.0, lev) for lev in LEVERS[1:] for r in REGIMES]
    return {f"a{i:02d}": s for i, s in enumerate(settings)}


@functools.lru_cache(maxsize=None)
def regime_banks(regime: str, n_train: int = 200, n_test: int = 100):
    """Training and test banks of one network regime, drawn fresh from the registered design."""
    d = registered_design("allocation").replace(
        regimes=(regime,), master_seed=MASTER_SEED, training_cases_per_regime=n_train,
        validation_cases_per_regime=1, test_cases_per_regime=n_test)
    return build_bank(d, "training"), build_bank(d, "test")


def lever_uniforms(n: int, seed: int):
    """Fixed uniforms per scenario: the surge county and the surge week."""
    rng = np.random.default_rng([seed, 5_311])
    return rng.random(n), rng.random(n)


def apply(bank: Scenarios, setting: AllocSetting, seed: int) -> Scenarios:
    """The bank of ``setting.regime`` with the setting's budget and lever applied. ``seed`` fixes
    the lever uniforms; use one seed per bank and the same seed at every setting."""
    B, T, M = bank.shape
    if set(bank.meta["regimes"]) != {setting.regime}:
        raise ValueError("bank and setting regimes differ")
    s = float(setting.capacity_scale)
    capacity = np.rint(bank.capacity * s).astype(bank.capacity.dtype)
    kits = np.rint(bank.kits * s).astype(bank.kits.dtype)
    beta, xi, surge = bank.beta, bank.xi, np.full((B, 2), -1, np.int64)
    if setting.lever == "wide_transmission":
        level = beta.mean(axis=1)  # (B, M): one full seasonal period
        if setting.regime in SHARED_LEVEL:
            level = np.repeat(level.mean(axis=1, keepdims=True), M, axis=1)
        lo, hi = LEVEL_RANGE
        u = (level - lo) / (hi - lo)
        if np.any(u < -1e-6) or np.any(u > 1.0 + 1e-6):
            raise ValueError("bank levels lie outside the design's level range")
        new = CENTRE * (1.0 - WIDE_SPREAD) + 2.0 * CENTRE * WIDE_SPREAD * u
        beta = beta * (new / level)[:, None, :]
    elif setting.lever == "local_surge":
        u_site, u_week = lever_uniforms(B, seed)
        first, last = SURGE_WEEKS
        site = np.minimum((u_site * M).astype(np.int64), M - 1)
        week = first + np.minimum((u_week * (last - first + 1)).astype(np.int64), last - first)
        start = 7 * week
        if np.any(start + SURGE_LENGTH > T):
            raise ValueError("a surge runs past the horizon")
        xi = xi.copy()
        for b in range(B):
            xi[b, start[b]:start[b] + SURGE_LENGTH, site[b]] *= SURGE_FACTOR
        surge = np.stack([site, start], axis=1)
    meta = dict(bank.meta, setting=dataclasses.asdict(setting), surge_site_start=surge.tolist())
    if "capacity_ceiling" in bank.meta:  # scaled with the capacity (voa.capacity)
        meta["capacity_ceiling"] = float(np.rint(bank.meta["capacity_ceiling"] * s))
    return dataclasses.replace(bank, beta=beta, xi=xi, capacity=capacity, kits=kits, meta=meta)


def setting_banks(setting: AllocSetting, n_train: int = 200, n_test: int = 100):
    train, test = regime_banks(setting.regime, n_train, n_test)
    return apply(train, setting, TRAIN_SEED), apply(test, setting, TEST_SEED)


def season_capacity(sc: Scenarios) -> np.ndarray:
    """Tests per person each scenario could do in a season at full capacity, within its kits."""
    return np.minimum(sc.capacity.sum(axis=1), sc.kits) / sc.population.sum(axis=1)


# ------------------------------------------------------------------ schedules under mean field


def unit_volumes(sc: Scenarios) -> np.ndarray:
    """(S, T, M): each county's population share of each day's capacity (level 1)."""
    pop = sc.population.astype(float)
    return sc.capacity.astype(float)[:, :, None] * (pop / pop.sum(axis=1, keepdims=True))[:, None, :]


def schedule_volumes(level_idx: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Daily volumes (..., S, T, M) of level indices (..., S or 1, W, M) per week and county."""
    T = unit.shape[1]
    lv = LEVELS[np.asarray(level_idx)][..., np.arange(T) // 7, :]
    return lv * unit


def _mf_scores(sc, obj, cand, unit):
    """MF priced losses (C, S) of candidate level-index schedules cand (C, S or 1, W, M)."""
    return mf_loss(simulate_mf(sc, volumes=schedule_volumes(cand, unit)), obj)


class _Core:
    """The part of ``meanfield.simulate_mf`` (county volumes, turnaround 0) that infections and tests
    depend on, run from a saved state over a range of days, for the schedule search: the candidates
    of one week share the state at the start of that week. Isolated and recovered people do not
    feed back into transmission or screening, so the state is the active susceptible, exposed and
    infectious counts, the false-positive queue, the kits and the running totals."""

    def __init__(self, sc: Scenarios):
        a = resolve_assay(sc, None)
        if a.turnaround != 0:
            raise NotImplementedError("the schedule search needs turnaround 0")
        dis = Disease()
        self.sc, self.dc = sc, int(a.confirmation_delay)
        self.p_fp, self.se, self.si = 1.0 - a.specificity, a.sens_exposed, a.sens_infectious
        self.pE = -np.expm1(-dis.exposed_progression)
        self.pI_sym, self.pI_rec = _competing(np.array(dis.infectious_symptom), np.array(dis.infectious_recovery))
        self.cap = sc.capacity.astype(float)

    def start(self):
        sc = self.sc
        z = lambda a: np.asarray(a, float)[None].copy()  # noqa: E731
        return {"S": z(sc.S0), "E": z(sc.E0), "I": z(sc.I0), "F": np.zeros((1,) + sc.S0.shape + (max(self.dc, 1),)),
                "K": sc.kits.astype(float)[None].copy(), "inf": np.zeros((1, sc.shape[0])), "scr": np.zeros((1, sc.shape[0]))}

    def run(self, st, vol, d0, d1):
        """Advance state st (arrays with a leading candidate axis C or 1) over days d0..d1-1 with daily
        volumes vol (C or 1, S, d1 - d0, M); returns the new state (broadcast to C)."""
        sc = self.sc
        C = max(vol.shape[0], st["S"].shape[0])
        S, E, I = (np.broadcast_to(st[k], (C,) + st[k].shape[1:]) for k in ("S", "E", "I"))
        F = np.broadcast_to(st["F"], (C,) + st["F"].shape[1:]).copy()
        K, inf, scr = (np.broadcast_to(st[k], (C,) + st[k].shape[1:]).copy() for k in ("K", "inf", "scr"))
        for d in range(d0, d1):
            if self.dc > 0:
                release = F[..., 0].copy()
                F[..., :-1] = F[..., 1:]
                F[..., -1] = 0.0
            else:
                release = 0.0
            S_ar = S + release
            roster = S_ar + E + I
            want = np.minimum(vol[:, :, d - d0, :], roster)
            limit = np.minimum(self.cap[:, d], K)
            total = want.sum(axis=2)
            scale = np.where(total > limit, limit / np.where(total > 0, total, 1.0), 1.0)
            n = want * scale[..., None]
            frac = np.where(roster > 0, n / np.where(roster > 0, roster, 1.0), 0.0)
            yS = frac * S_ar * self.p_fp
            yE = frac * E * self.se
            yI = frac * I * self.si
            if self.dc > 0:
                F[..., -1] += yS
                act_S = S_ar - yS
            else:
                act_S = S_ar
            act_E, act_I = E - yE, I - yI
            pool = act_S + act_E + act_I
            prev = np.where(pool > 0, act_I / np.where(pool > 0, pool, 1.0), 0.0)
            neigh = np.einsum("sij,csj->csi", sc.W, prev)
            lam = sc.beta[:, d, :] * ((1.0 - sc.coupling) * prev + sc.coupling * neigh)
            p_int, p_ext = _competing(lam, np.broadcast_to(sc.xi[:, d, :], lam.shape))
            new = act_S * (p_int + p_ext)
            e_prog = act_E * self.pE
            S = act_S - new
            E = act_E - e_prog + new
            I = act_I - act_I * self.pI_sym - act_I * self.pI_rec + e_prog
            K = K - n.sum(axis=2)
            inf = inf + new.sum(axis=2)
            scr = scr + n.sum(axis=2)
        return {"S": S, "E": E, "I": I, "F": F, "K": K, "inf": inf, "scr": scr}


def _suffix_volumes(level_idx, unit, w):
    """Daily volumes from the start of week w: level_idx (C, S or 1, W, M) -> (C, S, T - 7w, M)."""
    T = unit.shape[1]
    days = np.arange(7 * w, T)
    return LEVELS[np.asarray(level_idx)][..., days // 7, :] * unit[:, 7 * w:]


def search_schedules(sc: Scenarios, obj, start: np.ndarray, per_scenario: bool, weeks=None,
                     max_sweeps: int = 40, unit: np.ndarray | None = None, tol: float = 1e-6):
    """Coordinate search over level indices, one (week, county) at a time with every level tried; the
    candidates of a week run from the state at the start of that week (``_Core``).

    start: (W, M) or (S, W, M) level indices. per_scenario: each scenario takes its own best move;
    otherwise a move is made for every scenario at once, by the mean loss (a common schedule, or the
    common weeks of the learn14 class). weeks: the weeks searched (default all). The search stops
    after a sweep that lowers the mean loss by less than ``tol`` per person, or after max_sweeps; a
    per-scenario search drops the scenarios that a whole sweep left unchanged (they cannot move
    again). Returns schedules (S, W, M) and their MF losses (S,)."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    unit = unit_volumes(sc) if unit is None else unit
    sched = np.broadcast_to(np.asarray(start, np.int64), (S, W, M)).copy()
    weeks = set(range(W) if weeks is None else weeks)
    n_lv = len(LEVELS)
    core = _Core(sc)
    st = core.run(core.start(), schedule_volumes(sched, unit)[None], 0, T)
    loss = obj(st["inf"][0], st["scr"][0])
    active = np.arange(S)
    for _ in range(max_sweeps):
        before = loss.mean()
        part = sc if len(active) == S else sc.take(active)
        core = _Core(part)
        u, sch = unit[active], sched[active]
        st = core.start()
        moved = np.zeros(len(active), bool)
        for w in range(W):
            if w in weeks:
                for m in range(M):
                    cand = np.repeat(sch[None], n_lv, axis=0)
                    cand[:, :, w, m] = np.arange(n_lv)[:, None]
                    out = core.run(st, _suffix_volumes(cand, u, w), 7 * w, T)
                    scores = obj(out["inf"], out["scr"])  # (n_lv, rows)
                    cur = scores[sch[:, w, m], np.arange(len(active))]
                    if per_scenario:
                        best = np.argmin(scores, axis=0)
                        ok = scores[best, np.arange(len(active))] < cur - 1e-12
                        sch[ok, w, m] = best[ok]
                        moved |= ok
                    else:
                        k = int(np.argmin(scores.mean(axis=1)))
                        if scores[k].mean() < cur.mean() - 1e-12:
                            sch[:, w, m] = k
                            moved[:] = True
            d1 = min(7 * w + 7, T)
            st = core.run(st, _suffix_volumes(sch[None], u, w)[:, :, :d1 - 7 * w], 7 * w, d1)
        sched[active] = sch
        loss[active] = obj(st["inf"][0], st["scr"][0])
        if per_scenario:
            active = active[moved]
        if loss.mean() > before - tol or len(active) == 0 or not moved.any():
            break
    return sched, loss


def fixed_schedule(train: Scenarios, obj, max_sweeps: int = 40, starts=(1.0,)):
    """One schedule for all scenarios (training bank), searched from each start (a level for every
    county and week; default the population share of full capacity); the best is kept."""
    W, M = (train.shape[1] + 6) // 7, train.shape[2]
    unit = unit_volumes(train)
    best = None
    for lv in starts:
        start = np.full((W, M), int(np.flatnonzero(LEVELS == lv)[0]))
        sched, loss = search_schedules(train, obj, start, False, max_sweeps=max_sweeps, unit=unit)
        if best is None or loss.mean() < best[1].mean():
            best = (sched[0], loss)
    return best[0]


def burden_start(sc: Scenarios) -> np.ndarray:
    """Per scenario, the level of each county closest (on a log scale) to its share of the scenario's
    infections without screening over its share of the population: capacity in proportion to the
    burden, as Stage 1's clairvoyant shares. Returns (S, W, M) level indices."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    o = simulate_mf(sc, volumes=np.zeros((S, W, M)))
    pop = sc.population.astype(float)
    ratio = (o.site_infections / o.site_infections.sum(axis=1, keepdims=True)) / (pop / pop.sum(axis=1, keepdims=True))
    pos = LEVELS[1:]
    k = 1 + np.argmin(np.abs(np.log(np.maximum(ratio, 1e-9))[..., None] - np.log(pos)), axis=-1)
    return np.repeat(k[:, None, :], W, axis=1)


def known_schedules(test: Scenarios, obj, fixed: np.ndarray, seed: int, n_random: int = 2,
                    max_sweeps: int = 40):
    """Per test scenario, the best of searches from several starts: the fixed schedule, the burden
    start, and ``n_random`` random schedules. The coordinate search stops at local optima that
    depend on the start, so several starts give a tighter ceiling. Returns schedules (S, W, M), MF
    losses (S,) and how often each start won."""
    S, T, M = test.shape
    W = (T + 6) // 7
    unit = unit_volumes(test)
    rng = np.random.default_rng([seed, 4_221])
    starts = {"fixed": np.broadcast_to(fixed, (S, W, M)), "burden": burden_start(test)}
    for i in range(n_random):
        starts[f"random{i}"] = rng.integers(0, len(LEVELS), (S, W, M))
    best, best_loss, won = None, None, {}
    for name, st in starts.items():
        sched, loss = search_schedules(test, obj, st, True, max_sweeps=max_sweeps, unit=unit)
        if best is None:
            best, best_loss, pick = sched, loss, np.zeros(S, bool)
        else:
            pick = loss < best_loss - 1e-12
            best = np.where(pick[:, None, None], sched, best)
            best_loss = np.where(pick, loss, best_loss)
        won[name] = pick
    names = list(starts)
    final = np.zeros(S, int)
    for i, n in enumerate(names):
        final[won[n]] = i
    return best, best_loss, {n: int(np.sum(final == i)) for i, n in enumerate(names)}


def learn14_schedules(test: Scenarios, obj, fixed: np.ndarray, known: np.ndarray, max_rounds: int = 10,
                      max_sweeps: int = 40):
    """A schedule common to all scenarios for the first ``LEARN_WEEKS`` weeks, then one per
    scenario: alternate a per-scenario search of the later weeks and a common search of the first."""
    S, T, M = test.shape
    W = (T + 6) // 7
    unit = unit_volumes(test)
    sched = known.copy()
    sched[:, :LEARN_WEEKS] = fixed[None, :LEARN_WEEKS]
    loss = _mf_scores(test, obj, sched[None], unit)[0]
    for _ in range(max_rounds):
        before = loss.mean()
        sched, loss = search_schedules(test, obj, sched, True, weeks=range(LEARN_WEEKS, W),
                                       max_sweeps=max_sweeps, unit=unit)
        sched, loss = search_schedules(test, obj, sched, False, weeks=range(LEARN_WEEKS),
                                       max_sweeps=max_sweeps, unit=unit)
        if loss.mean() >= before - 1e-6:
            break
    return sched, loss


def learn14_prefix(train: Scenarios, obj, fixed: np.ndarray, seed: int, n_random: int = 2, max_sweeps: int = 40):
    """The day-14 class's common first ``LEARN_WEEKS`` weeks fitted on the training scenarios:
    ``learn14_schedules`` run on the training bank, from its scenario-known schedules. Returns the
    common weeks' levels (LEARN_WEEKS, M)."""
    known, _, _ = known_schedules(train, obj, fixed, seed, n_random=n_random, max_sweeps=max_sweeps)
    sched, _ = learn14_schedules(train, obj, fixed, known, max_sweeps=max_sweeps)
    return sched[0, :LEARN_WEEKS].copy()


def learn14_continue(sc: Scenarios, obj, prefix: np.ndarray, known: np.ndarray, max_sweeps: int = 40):
    """Each scenario's schedule after the first ``LEARN_WEEKS`` weeks, searched with those weeks
    held at ``prefix``, from its scenario-known schedule. Returns schedules (S, W, M) and MF losses."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    start = known.copy()
    start[:, :LEARN_WEEKS] = prefix[None]
    return search_schedules(sc, obj, start, True, weeks=range(LEARN_WEEKS, W), max_sweeps=max_sweeps,
                            unit=unit_volumes(sc))


def learn14_trained_task(task: dict) -> dict:
    """The day-14 class with its common first two weeks fitted on the training bank, at one setting
    and price (Part 3 of the pre-registration; the first pre-submission review). ``alloc_task`` fits the
    common weeks on the test scenarios themselves; here they are fitted on the 200 training
    scenarios (``learn14_prefix``), held fixed, and each test scenario's later weeks are searched as
    before (``learn14_continue``). The fixed schedule and the in-sample day-14 class are recomputed
    beside it with ``alloc_task``'s code and random numbers. task: as ``alloc_task``'s (setting,
    spec, price, n_train, n_test, reps, seed, max_sweeps, known_random_starts)."""
    t0 = time.time()
    setting = AllocSetting(**task["spec"])
    train, test = setting_banks(setting, task["n_train"], task["n_test"])
    S, T, M = test.shape
    N = float(test.population[0].sum())
    obj = PricedInfections(float(task["price"]), N)
    sweeps = int(task.get("max_sweeps", 40))
    n_rand = int(task.get("known_random_starts", 2))
    kseed = int(task["seed"]) + int(round(1e6 * float(task["price"])))
    sec = {}
    fixed = fixed_schedule(train, obj, sweeps, starts=(1.0, 0.25))
    sec["fixed"] = time.time() - t0
    prefix = learn14_prefix(train, obj, fixed, kseed, n_rand, sweeps)
    sec["prefix_train"] = time.time() - t0 - sum(sec.values())
    unit = unit_volumes(test)
    known, _, _ = known_schedules(test, obj, fixed, kseed, n_random=n_rand, max_sweeps=sweeps)
    sec["known_test"] = time.time() - t0 - sum(sec.values())
    trained, _ = learn14_continue(test, obj, prefix, known, sweeps)
    learn, l_l = learn14_schedules(test, obj, fixed, known, max_sweeps=sweeps)  # in sample, as alloc_task
    l_f = _mf_scores(test, obj, np.broadcast_to(fixed, (S,) + fixed.shape)[None], unit)[0]
    if l_l.mean() > l_f.mean():
        learn = np.broadcast_to(fixed, (S,) + fixed.shape).copy()
    sec["learn14"] = time.time() - t0 - sum(sec.values())
    res = {"setting": task["setting"], "price": float(task["price"]), "classes": {},
           "season_capacity": _r(season_capacity(test))}
    R = int(task["reps"])
    rep = test.replicate(R)
    scheds = {"fixed": np.broadcast_to(fixed, (S,) + fixed.shape), "learn14": learn, "learn14_trained": trained}
    for name, sch in scheds.items():
        vol = schedule_volumes(sch, unit)
        o = simulate_mf(test, volumes=vol)
        s = simulate(rep, P.SiteVolumes(np.repeat(vol, R, axis=0)), np.random.default_rng([task["seed"], 1]))
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                "mf_loss": float(mf_loss(o, obj).mean()),
                                "sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                                "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    res["schedules"] = {"fixed": fixed.tolist(), "prefix": prefix.tolist(),
                        "insample_prefix": np.asarray(learn[0, :LEARN_WEEKS]).tolist()}
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res


# ------------------------------------------------------------------ rules


def hotspot_weights():
    """Share weights (pw, cw, exponent, tw) of the hotspot rules: 41 sets."""
    out = []
    for pw, cw, tw in itertools.product((0.0, 1.0, 2.0), (0.0, 2.0, 4.0), (0.0, 1.0)):
        if pw == cw == tw == 0.0:
            continue
        for ex in ((1.0,) if pw == 0.0 else (0.5, 1.0, 2.0)):
            out.append((pw, cw, ex, tw))
    return out


FIXED_SPENDS = (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)
SWITCHED_SPENDS = [(lo, hi, t) for lo in (0.0625, 0.125, 0.25, 0.5) for hi in (0.5, 0.75, 1.0) if lo < hi
                   for t in (0.0025, 0.003, 0.004, 0.006)]


def rule_policy(g):
    """g = (pw, cw, exponent, tw, f) for a fixed spend, or (pw, cw, exponent, tw, f_low, f_high, t)."""
    if len(g) == 5:
        return P.Hotspot(*g)
    return P.HotspotWhen(*g)


def tune_rules(train: Scenarios, obj, seed: int, reps=(2, 8), top_weights: int = 4, top: int = 8):
    """Tune the hotspot rules on the training bank (common random numbers across rules):
    every share weight set with every fixed spend; the best ``top_weights`` weight sets with every
    switched spend; the best ``top`` of all again at reps[1]. Returns the best fixed-spend rule and
    the best rule overall, with their training losses."""
    def score(cands, r, stream):
        return np.array([evaluate_policy(train, rule_policy(g), r, np.random.default_rng([seed, stream]), obj)[0].mean()
                         for g in cands])
    fixed = [w + (f,) for w in hotspot_weights() for f in FIXED_SPENDS]
    s_fixed = score(fixed, reps[0], 2)
    order = np.argsort(s_fixed, kind="stable")
    weights = []
    for i in order:
        if fixed[i][:4] not in weights:
            weights.append(fixed[i][:4])
        if len(weights) == top_weights:
            break
    switched = [w + sp for w in weights for sp in SWITCHED_SPENDS]
    s_switched = score(switched, reps[0], 2)
    pool = fixed + switched
    s_pool = np.concatenate([s_fixed, s_switched])
    short = [pool[i] for i in np.argsort(s_pool, kind="stable")[:top]]
    short_fixed = [fixed[i] for i in order[:top]]
    cands = list(dict.fromkeys(short + short_fixed))
    again = score(cands, reps[1], 3)
    best_all = cands[int(np.argmin(again))]
    i_fixed = [k for k, g in enumerate(cands) if len(g) == 5]
    best_fixed = cands[i_fixed[int(np.argmin(again[i_fixed]))]]
    loss = dict(zip(cands, again))
    return best_fixed, best_all, {"fixed": float(loss[best_fixed]), "all": float(loss[best_all]),
                                  "n_rules": len(fixed) + len(switched)}


# ------------------------------------------------------------------ one setting at one price


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def alloc_task(task: dict) -> dict:
    """One setting at one price. task: setting (id), spec (AllocSetting as a dict), price, n_train,
    n_test, reps (stochastic replicates per test scenario), rule_reps, seed; optional max_sweeps
    (search, default 40), known_random_starts (default 2) and skip_rules (for tests)."""
    t0 = time.time()
    setting = AllocSetting(**task["spec"])
    train, test = setting_banks(setting, task["n_train"], task["n_test"])
    S, T, M = test.shape
    N = float(test.population[0].sum())
    obj = PricedInfections(float(task["price"]), N)
    sweeps = int(task.get("max_sweeps", 40))
    sec = {}
    fixed = fixed_schedule(train, obj, sweeps, starts=(1.0, 0.25))
    sec["fixed"] = time.time() - t0
    unit = unit_volumes(test)
    known, l_k, known_starts = known_schedules(test, obj, fixed, int(task["seed"]) + int(round(1e6 * float(task["price"]))),
                                               n_random=int(task.get("known_random_starts", 2)), max_sweeps=sweeps)
    sec["known"] = time.time() - t0 - sum(sec.values())
    learn, l_l = learn14_schedules(test, obj, fixed, known, max_sweeps=sweeps)
    l_f = _mf_scores(test, obj, np.broadcast_to(fixed, (S,) + fixed.shape)[None], unit)[0]
    if l_l.mean() > l_f.mean():  # the fixed schedule is a two-week-learning schedule too
        learn, l_l = np.broadcast_to(fixed, (S,) + fixed.shape).copy(), l_f
    stack = np.stack([l_k, l_l, l_f])
    pick = np.argmin(stack, axis=0)  # any schedule is a scenario-known candidate
    search = {"known_improved_by_learn14": int(np.sum(pick == 1)), "known_improved_by_fixed": int(np.sum(pick == 2)),
              "max_known_improvement": float(np.max(l_k - stack.min(axis=0))), "known_start_won": known_starts}
    known = np.where((pick == 0)[:, None, None], known, np.where((pick == 1)[:, None, None], learn, fixed[None]))
    sec["learn14"] = time.time() - t0 - sum(sec.values())
    res = {"setting": task["setting"], "price": float(task["price"]), "classes": {}, "search": search,
           "season_capacity": _r(season_capacity(test))}
    R = int(task["reps"])
    rep = test.replicate(R)
    scheds = {"fixed": np.broadcast_to(fixed, (S,) + fixed.shape), "known": known, "learn14": learn}
    for name, sch in scheds.items():
        vol = schedule_volumes(sch, unit)
        o = simulate_mf(test, volumes=vol)
        s = simulate(rep, P.SiteVolumes(np.repeat(vol, R, axis=0)), np.random.default_rng([task["seed"], 1]))
        res["classes"][name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N),
                                "mf_loss": float(mf_loss(o, obj).mean()),
                                "sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                                "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    sec["evaluation_schedules"] = time.time() - t0 - sum(sec.values())
    res["schedules"] = {"fixed": fixed.tolist()}
    if not task.get("skip_rules", False):
        best_fixed, best_all, info = tune_rules(train, obj, task["seed"], reps=tuple(task["rule_reps"]))
        sec["rule_tuning"] = time.time() - t0 - sum(sec.values())
        for name, g in (("hotspot", best_fixed), ("hotspot_when", best_all)):
            s = simulate(rep, rule_policy(g), np.random.default_rng([task["seed"], 1]))
            res["classes"][name] = {"sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                                    "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
        res["rules"] = {"hotspot": [float(x) for x in best_fixed], "hotspot_when": [float(x) for x in best_all], **info}
        sec["evaluation_rules"] = time.time() - t0 - sum(sec.values())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res
