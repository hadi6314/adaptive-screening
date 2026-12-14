"""Allocation classes on the learned policies' weekly menu (Part 3 of the pre-registration; the
first pre-submission review).

The learned allocation policies (``voa.rl.agent``) choose at the start of each week a spend, one of
``FRACTIONS`` of each day's capacity, and a tilt for every county, one of ``TILTS``, and share the
spend in proportion to tilt x population. The allocation map's classes (``allocmap``) choose instead a
level per county and week on ``allocmap.LEVELS``, and its hotspot rules reallocate daily, so the menus
are not nested and the map's ceiling does not bound the learned policies. Here every class chooses
from the learned policies' menu:
- fixed:   one menu schedule for every season, fitted on the training bank under mean field;
- known:   one menu schedule per scenario, with the scenario known (the best of several starts;
           any schedule of the other classes is a candidate too);
- learn14: the first two weeks common to all scenarios, then one schedule per scenario: the common
           weeks fitted on the test scenarios (in sample, as the map) or on the training scenarios
           (``learn14_trained``);
- rule:    a weekly hotspot rule on the menu (``MenuHotspot``), tuned on the training bank, with a
           fixed spend (``rule_fixed``) or one switched on the region's positivity (``rule``).
Schedules are scored under mean field and in the simulator, as the map's, and (``fresh``) on the
setting's fresh test bank (``voa.freshbank``) with the fixed schedule and the rules held as fitted.
This module needs no PyTorch; ``FRACTIONS`` and ``TILTS`` are the learned policies' (a test checks).
"""

from __future__ import annotations

import time

import numpy as np

from . import allocmap
from . import policies as P
from .diagnostics import evaluate_policy
from .fastsim import INT, Scenarios, simulate
from .freshbank import FRESH_EVAL_SEED, FRESH_SEED, N_FRESH, alloc_bank
from .meanfield import mf_loss, simulate_mf
from .objective import PricedInfections

FRACTIONS = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0])  # as voa.rl.agent.FRACTIONS
TILTS = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])  # as voa.rl.agent.TILTS
N_SPEND, N_TILT = len(FRACTIONS), len(TILTS)
FULL, ONE = 5, 3  # indices of the full spend and of tilt 1
LEARN_WEEKS = allocmap.LEARN_WEEKS


# ------------------------------------------------------------------ menu schedules


def menu_daily(idx, cap: np.ndarray, pop: np.ndarray, w0: int = 0) -> np.ndarray:
    """Daily county volumes (..., S, T - 7 w0, M) of menu schedules ``idx`` (..., S or 1, W, 1 + M):
    per week the spend index, then each county's tilt index. ``cap`` (S, T) daily capacities,
    ``pop`` (S, M) county populations. As ``voa.rl.agent.allocation_asks``: the week's spend share of
    each day's capacity, shared in proportion to tilt x population (nothing if every tilt is 0)."""
    idx = np.asarray(idx)
    T = cap.shape[1]
    days = np.arange(7 * w0, T)
    wk = days // 7
    f = FRACTIONS[idx[..., wk, 0]]
    t = TILTS[idx[..., wk, 1:]] * pop[:, None, :]
    tot = t.sum(axis=-1, keepdims=True)
    share = np.divide(t, tot, out=np.zeros(np.broadcast_shapes(t.shape, tot.shape)), where=tot > 0)
    return f[..., None] * cap[:, days][..., None] * share


def schedule_to_menu(level_idx: np.ndarray, population: np.ndarray) -> np.ndarray:
    """The menu schedule closest to a map schedule (``allocmap.LEVELS`` indices, (..., W, M)), as
    ``voa.rl.warmstart.schedule_actions`` maps it for the warm start: each week's spend is the
    share of the day's capacity its asks fill (capped at 1), to the nearest of ``FRACTIONS``; each
    county's tilt is its level scaled by the power of two that brings the week's highest level to
    at most 8, to the nearest of ``TILTS`` on a log scale (zero stays zero)."""
    lv = allocmap.LEVELS[np.asarray(level_idx)]
    pop = np.asarray(population, float)  # (M,), or (S, M) with level_idx (S, W, M)
    share = pop / pop.sum(axis=-1, keepdims=True)
    fill = np.minimum((lv * share[..., None, :]).sum(axis=-1), 1.0)
    spend = np.abs(fill[..., None] - FRACTIONS).argmin(axis=-1)
    top = lv.max(axis=-1, keepdims=True)
    t = lv / np.where(top > TILTS[-1], top / TILTS[-1], 1.0)
    pos = TILTS[1:]
    near = 1 + np.abs(np.log2(np.where(t > 0, np.maximum(t, pos[0]), 1.0))[..., None] - np.log2(pos)).argmin(axis=-1)
    tilt = np.where(t > 0, near, 0)
    return np.concatenate([spend[..., None], tilt], axis=-1).astype(np.int64)


def uniform_schedule(W: int, M: int, spend: int = FULL) -> np.ndarray:
    """Every week the given spend (index), shared by population (tilt 1 everywhere): the map's
    schedule with every level at that spend's fraction."""
    s = np.full((W, 1 + M), ONE, np.int64)
    s[:, 0] = spend
    return s


def menu_scores(sc: Scenarios, obj, sched: np.ndarray) -> np.ndarray:
    """MF priced losses (S,) of menu schedules (S or 1, W, 1 + M)."""
    vol = menu_daily(np.broadcast_to(sched, (sc.shape[0],) + sched.shape[-2:]), sc.capacity.astype(float),
                     sc.population.astype(float))
    return mf_loss(simulate_mf(sc, volumes=vol), obj)


def search_menu(sc: Scenarios, obj, start: np.ndarray, per_scenario: bool, weeks=None, max_sweeps: int = 40,
                tol: float = 1e-6):
    """Coordinate search over menu schedules, as ``allocmap.search_schedules`` searches levels: one
    (week, coordinate) at a time, the coordinates being the week's spend and each county's tilt,
    every value tried; the candidates of a week run from the state at the start of that week
    (``allocmap._Core``). start: (W, 1 + M) or (S, W, 1 + M) indices. per_scenario: each scenario
    takes its own best move; otherwise one move for all at once, by the mean loss. Returns schedules
    (S, W, 1 + M) and MF losses (S,)."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    cap, pop = sc.capacity.astype(float), sc.population.astype(float)
    sched = np.broadcast_to(np.asarray(start, np.int64), (S, W, 1 + M)).copy()
    weeks = set(range(W) if weeks is None else weeks)
    core = allocmap._Core(sc)
    st = core.run(core.start(), menu_daily(sched, cap, pop)[None], 0, T)
    loss = obj(st["inf"][0], st["scr"][0])
    active = np.arange(S)
    for _ in range(max_sweeps):
        before = loss.mean()
        part = sc if len(active) == S else sc.take(active)
        core = allocmap._Core(part)
        cp, pp, sch = cap[active], pop[active], sched[active]
        st = core.start()
        moved = np.zeros(len(active), bool)
        rows = np.arange(len(active))
        for w in range(W):
            if w in weeks:
                for m in range(1 + M):
                    n_val = N_SPEND if m == 0 else N_TILT
                    cand = np.repeat(sch[None], n_val, axis=0)
                    cand[:, :, w, m] = np.arange(n_val)[:, None]
                    out = core.run(st, menu_daily(cand, cp, pp, w), 7 * w, T)
                    scores = obj(out["inf"], out["scr"])  # (n_val, rows)
                    cur = scores[sch[:, w, m], rows]
                    if per_scenario:
                        best = np.argmin(scores, axis=0)
                        ok = scores[best, rows] < cur - 1e-12
                        sch[ok, w, m] = best[ok]
                        moved |= ok
                    else:
                        k = int(np.argmin(scores.mean(axis=1)))
                        if scores[k].mean() < cur.mean() - 1e-12:
                            sch[:, w, m] = k
                            moved[:] = True
            d1 = min(7 * w + 7, T)
            st = core.run(st, menu_daily(sch[None], cp, pp, w)[:, :, :d1 - 7 * w], 7 * w, d1)
        sched[active] = sch
        loss[active] = obj(st["inf"][0], st["scr"][0])
        if per_scenario:
            active = active[moved]
        if loss.mean() > before - tol or len(active) == 0 or not moved.any():
            break
    return sched, loss


def fixed_menu(train: Scenarios, obj, starts, max_sweeps: int = 40) -> np.ndarray:
    """One menu schedule (W, 1 + M) for all scenarios, fitted on the training bank from each start;
    the best by mean loss is kept."""
    best = None
    for s0 in starts:
        sched, loss = search_menu(train, obj, s0, False, max_sweeps=max_sweeps)
        if best is None or loss.mean() < best[1].mean():
            best = (sched[0], loss)
    return best[0]


def known_menu(sc: Scenarios, obj, fixed: np.ndarray, seed: int, n_random: int = 2, max_sweeps: int = 40):
    """Per scenario, the best of searches from several starts (``allocmap.known_schedules`` on the
    menu): the fixed schedule, the burden start (``allocmap.burden_start`` mapped to the menu) and
    ``n_random`` random schedules. Returns schedules (S, W, 1 + M), MF losses and the starts' wins."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    rng = np.random.default_rng([seed, 4_222])
    starts = {"fixed": np.broadcast_to(fixed, (S, W, 1 + M)),
              "burden": schedule_to_menu(allocmap.burden_start(sc), sc.population.astype(float))}
    for i in range(n_random):
        r = np.empty((S, W, 1 + M), np.int64)
        r[..., 0] = rng.integers(0, N_SPEND, (S, W))
        r[..., 1:] = rng.integers(0, N_TILT, (S, W, M))
        starts[f"random{i}"] = r
    best, best_loss, won = None, None, {}
    for name, s0 in starts.items():
        sched, loss = search_menu(sc, obj, s0, True, max_sweeps=max_sweeps)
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


def learn14_menu(sc: Scenarios, obj, fixed: np.ndarray, known: np.ndarray, max_rounds: int = 10,
                 max_sweeps: int = 40):
    """Common first ``LEARN_WEEKS`` weeks, then one schedule per scenario, fitted on ``sc`` itself
    (``allocmap.learn14_schedules`` on the menu): alternate a per-scenario search of the later weeks
    and a common search of the first. Returns schedules (S, W, 1 + M) and MF losses."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    sched = np.array(known, np.int64)
    sched[:, :LEARN_WEEKS] = fixed[None, :LEARN_WEEKS]
    loss = menu_scores(sc, obj, sched)
    for _ in range(max_rounds):
        before = loss.mean()
        sched, loss = search_menu(sc, obj, sched, True, weeks=range(LEARN_WEEKS, W), max_sweeps=max_sweeps)
        sched, loss = search_menu(sc, obj, sched, False, weeks=range(LEARN_WEEKS), max_sweeps=max_sweeps)
        if loss.mean() >= before - 1e-6:
            break
    return sched, loss


def learn14_menu_continue(sc: Scenarios, obj, prefix: np.ndarray, known: np.ndarray, max_sweeps: int = 40):
    """Each scenario's later weeks searched with the first ``LEARN_WEEKS`` weeks held at ``prefix``,
    from its scenario-known schedule. Returns schedules and MF losses."""
    S, T, M = sc.shape
    W = (T + 6) // 7
    start = np.array(known, np.int64)
    start[:, :LEARN_WEEKS] = prefix[None]
    return search_menu(sc, obj, start, True, weeks=range(LEARN_WEEKS, W), max_sweeps=max_sweeps)


# ------------------------------------------------------------------ the weekly hotspot rule


class MenuHotspot:
    """A hotspot rule on the learned policies' weekly menu. At the start of each week it chooses a
    spend (indices into ``FRACTIONS``): ``f_high`` while the region's reported positivity of the last
    seven days is at least ``threshold``, ``f_low`` below it (a missing signal keeps the current
    spend; it starts high; ``f_low == f_high`` is a fixed spend). It gives each county a tilt from
    its hotspot score, as ``policies.Hotspot`` scores counties (pw x positivity ^ exponent + cw x
    confirmations per person + tw x rising positivity): the score per person, over the population-
    weighted mean, to the nearest of ``TILTS`` on a log scale (below 1/8: tilt 0), so the shares
    follow the scores as the daily rule's do; with no signal every tilt is 1. Both are held for the
    week; each day's asks are the spend's share of the day's capacity, shared as tilt x population,
    then capped by roster, capacity and kits as the learned policies' are."""

    def __init__(self, pw, cw, exponent, tw, f_low, f_high, threshold, name="menu_hotspot"):
        self.pw, self.cw, self.exponent, self.tw = pw, cw, exponent, tw
        self.f_low, self.f_high, self.threshold = int(f_low), int(f_high), threshold
        self.name = name

    def reset(self, sc: Scenarios):
        B, T, M = sc.shape
        self._pop = sc.population.astype(float)
        self._high = np.ones(B, bool)
        self._f = np.full(B, self.f_high, INT)
        self._t = np.full((B, M), ONE, INT)

    def _decide(self, obs):
        vol = obs["recent_volume"].sum(axis=1).astype(float)
        pos = obs["recent_positives"].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(vol > 0, pos / np.maximum(vol, 1.0), np.nan)
        self._high = np.where(np.isnan(p), self._high, p >= self.threshold)
        self._f = np.where(self._high, self.f_high, self.f_low).astype(INT)
        rp = obs["recent_positivity"]
        change = rp - obs["previous_positivity"]
        trend = np.where(np.isnan(change), 0.0, np.maximum(change, 0.0))
        score = (self.pw * np.where(np.isnan(rp), 0.0, rp) ** self.exponent
                 + self.cw * obs["recent_confirmed"] / self._pop + self.tw * trend)
        missing = np.isnan(rp).any(axis=1) | (score.sum(axis=1) == 0)
        per = score / self._pop
        mean = score.sum(axis=1, keepdims=True) / self._pop.sum(axis=1, keepdims=True)
        r = np.divide(per, mean, out=np.zeros_like(per), where=mean > 0)
        pos_t = TILTS[1:]
        near = 1 + np.abs(np.log2(np.maximum(r, pos_t[0]))[..., None] - np.log2(pos_t)).argmin(axis=-1)
        t = np.where(r >= pos_t[0] / 2, near, 0)
        self._t = np.where(missing[:, None], ONE, t).astype(INT)

    def act(self, d, obs):
        if d % 7 == 0:
            self._decide(obs)
        w = TILTS[self._t] * self._pop
        tot = w.sum(axis=1, keepdims=True)
        share = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
        asked = (FRACTIONS[self._f] * obs["capacity"])[:, None] * share
        want = np.minimum(np.rint(asked).astype(INT), obs["roster"])
        limit = np.minimum(obs["capacity"], obs["kits"])
        over = want.sum(axis=1) > limit
        if over.any():
            want = want.copy()
            want[over] = P.capped_largest_remainder(want[over].astype(float), want[over], limit[over])
        return want


MENU_FIXED_SPENDS = (1, 2, 3, 4, 5)  # FRACTIONS indices: 1/8 to all of the capacity
MENU_SWITCHED = [(lo, hi, t) for lo in (1, 2, 3) for hi in (3, 4, 5) if lo < hi for t in (0.0025, 0.003, 0.004, 0.006)]


def tune_menu_rules(train: Scenarios, obj, seed: int, reps=(2, 8), top_weights: int = 4, top: int = 8):
    """``allocmap.tune_rules`` for ``MenuHotspot``: every share weight set (``allocmap.hotspot_weights``)
    with every fixed spend; the best ``top_weights`` weight sets with every switched spend; the best
    ``top`` of all again at reps[1]. Returns the best fixed-spend rule, the best rule overall and
    their training losses. A rule is (pw, cw, exponent, tw, f_low, f_high, threshold)."""
    def score(cands, r, stream):
        return np.array([evaluate_policy(train, MenuHotspot(*g), r, np.random.default_rng([seed, stream]), obj)[0].mean()
                         for g in cands])
    fixed = [w + (f, f, 0.0) for w in allocmap.hotspot_weights() for f in MENU_FIXED_SPENDS]
    s_fixed = score(fixed, reps[0], 2)
    order = np.argsort(s_fixed, kind="stable")
    weights = []
    for i in order:
        if fixed[i][:4] not in weights:
            weights.append(fixed[i][:4])
        if len(weights) == top_weights:
            break
    switched = [w + sp for w in weights for sp in MENU_SWITCHED]
    s_switched = score(switched, reps[0], 2)
    pool = fixed + switched
    s_pool = np.concatenate([s_fixed, s_switched])
    short = [pool[i] for i in np.argsort(s_pool, kind="stable")[:top]]
    short_fixed = [fixed[i] for i in order[:top]]
    cands = list(dict.fromkeys(short + short_fixed))
    again = score(cands, reps[1], 3)
    best_all = cands[int(np.argmin(again))]
    i_fixed = [k for k, g in enumerate(cands) if g[4] == g[5]]
    best_fixed = cands[i_fixed[int(np.argmin(again[i_fixed]))]]
    loss = dict(zip(cands, again))
    return best_fixed, best_all, {"fixed": float(loss[best_fixed]), "all": float(loss[best_all]),
                                  "n_rules": len(fixed) + len(switched)}


# ------------------------------------------------------------------ one setting at one price


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def _score(bank: Scenarios, scheds: dict, rules: dict, obj, R: int, seed: int) -> dict:
    """Mean field and simulator (R replicates, common random numbers from ``seed``) for each menu
    schedule (S or 1, W, 1 + M), and the simulator for each rule."""
    S = bank.shape[0]
    N = float(bank.population[0].sum())
    cap, pop = bank.capacity.astype(float), bank.population.astype(float)
    rep = bank.replicate(R)
    out = {}
    for name, sch in scheds.items():
        vol = menu_daily(np.broadcast_to(sch, (S,) + sch.shape[-2:]), cap, pop)
        o = simulate_mf(bank, volumes=vol)
        s = simulate(rep, P.SiteVolumes(np.repeat(vol, R, axis=0)), np.random.default_rng([seed, 1]))
        out[name] = {"mf_inf": _r(o.infections / N), "mf_tests": _r(o.screens / N), "mf_loss": float(mf_loss(o, obj).mean()),
                     "sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                     "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    for name, g in rules.items():
        s = simulate(rep, MenuHotspot(*g), np.random.default_rng([seed, 1]))
        out[name] = {"sim_inf": _r(s.infections.reshape(S, R).mean(1) / N),
                     "sim_tests": _r(s.screens.reshape(S, R).mean(1) / N)}
    return out


def menu_task(task: dict) -> dict:
    """Every class on the learned menu at one allocation setting and price. task: setting (id),
    spec (AllocSetting as a dict), price, n_train, n_test, reps, rule_reps, seed; optional
    max_sweeps (default 40), known_random_starts (default 2), fresh (bool: also score on the fresh
    test bank), skip_rules (tests)."""
    t0 = time.time()
    setting = allocmap.AllocSetting(**task["spec"])
    train, test = allocmap.setting_banks(setting, task["n_train"], task["n_test"])
    S, T, M = test.shape
    W = (T + 6) // 7
    N = float(test.population[0].sum())
    price = float(task["price"])
    obj = PricedInfections(price, N)
    sweeps = int(task.get("max_sweeps", 40))
    n_rand = int(task.get("known_random_starts", 2))
    kseed = int(task["seed"]) + int(round(1e6 * price))
    sec = {}
    grid = allocmap.fixed_schedule(train, obj, sweeps, starts=(1.0, 0.25))  # the map's fixed schedule: a start
    starts = [uniform_schedule(W, M, FULL), uniform_schedule(W, M, 2), schedule_to_menu(grid, train.population[0])]
    fixed = fixed_menu(train, obj, starts, sweeps)
    sec["fixed"] = time.time() - t0
    known, l_k, won = known_menu(test, obj, fixed, kseed, n_rand, sweeps)
    sec["known"] = time.time() - t0 - sum(sec.values())
    learn, l_l = learn14_menu(test, obj, fixed, known, max_sweeps=sweeps)
    l_f = menu_scores(test, obj, fixed[None])
    if l_l.mean() > l_f.mean():  # the fixed schedule is a two-week-learning schedule too
        learn, l_l = np.broadcast_to(fixed, (S, W, 1 + M)).copy(), l_f
    known_tr, _, _ = known_menu(train, obj, fixed, kseed, n_rand, sweeps)
    prefix = learn14_menu(train, obj, fixed, known_tr, max_sweeps=sweeps)[0][0, :LEARN_WEEKS].copy()
    trained, l_t = learn14_menu_continue(test, obj, prefix, known, sweeps)
    sec["learn14"] = time.time() - t0 - sum(sec.values())
    stack = np.stack([l_k, l_l, l_t, l_f])  # any schedule is a scenario-known candidate
    pick = np.argmin(stack, axis=0)
    cands = np.stack([known, learn, trained, np.broadcast_to(fixed, (S, W, 1 + M))])
    known = cands[pick, np.arange(S)]
    search = {"known_start_won": won, "known_improved_by": {c: int(np.sum(pick == i)) for i, c in
                                                             enumerate(("searched", "learn14", "learn14_trained", "fixed"))}}
    rules = {}
    if not task.get("skip_rules", False):
        best_fixed, best_all, info = tune_menu_rules(train, obj, task["seed"], reps=tuple(task["rule_reps"]))
        rules = {"rule_fixed": best_fixed, "rule": best_all}
        search["rules"] = info
        sec["rule_tuning"] = time.time() - t0 - sum(sec.values())
    R = int(task["reps"])
    scheds = {"fixed": fixed[None], "known": known, "learn14": learn, "learn14_trained": trained}
    res = {"setting": task["setting"], "price": price, "search": search,
           "classes": _score(test, scheds, rules, obj, R, int(task["seed"])),
           "schedules": {"fixed": fixed.tolist(), "prefix": prefix.tolist(), "insample_prefix": learn[0, :LEARN_WEEKS].tolist()},
           "rules": {k: [float(x) for x in g] for k, g in rules.items()}}
    sec["evaluation"] = time.time() - t0 - sum(sec.values())
    if task.get("fresh", False):
        fresh = alloc_bank(setting, N_FRESH, FRESH_SEED)
        Sf = fresh.shape[0]
        k_f, lk_f, _ = known_menu(fresh, obj, fixed, kseed, n_rand, sweeps)
        t_f, lt_f = learn14_menu_continue(fresh, obj, prefix, k_f, sweeps)
        lf_f = menu_scores(fresh, obj, fixed[None])
        stack = np.stack([lk_f, lt_f, lf_f])
        pick = np.argmin(stack, axis=0)
        k_f = np.stack([k_f, t_f, np.broadcast_to(fixed, (Sf, W, 1 + M))])[pick, np.arange(Sf)]
        res["fresh"] = _score(fresh, {"fixed": fixed[None], "known": k_f, "learn14_trained": t_f}, rules, obj, R,
                              FRESH_EVAL_SEED)
        sec["fresh"] = time.time() - t0 - sum(sec.values())
    sec["total"] = time.time() - t0
    res["seconds"] = sec
    return res
