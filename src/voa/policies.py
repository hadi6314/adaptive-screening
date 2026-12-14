"""Vectorized screening policies for the batched simulator.

Static (open-loop) policies depend only on the calendar. Adaptive policies use
only the operational observation (recent screens, positives, confirmations,
roster counts, capacity, kits), never latent compartments.
"""

from __future__ import annotations

import numpy as np

from .capacity import spend_scale
from .fastsim import INT, Scenarios, operating_index

# cadence codes: interval in operating days; 0 means "no screening"
NONE, EVERY5, EVERY3, DAILY = 0, 5, 3, 1
CADENCES = (NONE, EVERY5, EVERY3, DAILY)


def _due(interval: np.ndarray, opday: int) -> np.ndarray:
    """Boolean due mask on the global operating-day clock (phase zero)."""
    interval = np.asarray(interval)
    if opday < 0:
        return np.zeros(interval.shape, bool)
    safe = np.where(interval > 0, interval, 1)
    return (interval > 0) & (opday % safe == 0)


class CalendarCadence:
    """Open-loop calendar: interval per calendar day, shape (T,) or (B, T)."""

    def __init__(self, day_interval: np.ndarray, name: str = "calendar"):
        self.day_interval = np.asarray(day_interval, dtype=INT)
        self.name = name

    def reset(self, sc: Scenarios):
        B, T, M = sc.shape
        di = self.day_interval
        self._di = np.broadcast_to(di if di.ndim == 2 else di[None, :], (B, T))

    def act(self, d, obs):
        k = self._di[:, d]
        due = _due(k, obs["opday"])
        return _full_roster(due, obs)


def _full_roster(due: np.ndarray, obs) -> np.ndarray:
    """Screen the full eligible roster at due sites, limited by capacity and kits
    (a partial round screens a uniformly random subset of the roster)."""
    want = np.where(due[:, None], obs["roster"], 0)
    limit = np.minimum(obs["capacity"], obs["kits"])
    total = want.sum(axis=1)
    over = total > limit
    if over.any():
        want = want.copy()
        if want.shape[1] == 1:
            want[over, 0] = limit[over]
        else:
            want[over] = capped_largest_remainder(
                want[over].astype(float), want[over], limit[over])
    return want


def fixed(interval: int, T: int = 112) -> CalendarCadence:
    return CalendarCadence(np.full(T, interval, INT), name=f"fixed_{interval}")


def two_phase(first: int, second: int, switch_day: int, T: int = 112) -> CalendarCadence:
    di = np.where(np.arange(T) < switch_day, first, second).astype(INT)
    return CalendarCadence(di, name=f"two_phase_{first}_{second}_{switch_day}")


def weekly_plan(seq, T: int = 112) -> CalendarCadence:
    """Weekly cadence plan (one interval per calendar week)."""
    seq = np.asarray(seq, dtype=INT)
    weeks = np.arange(T) // 7
    if seq.ndim == 1:
        di = seq[weeks]
    else:  # (B, n_weeks)
        di = seq[:, weeks]
    return CalendarCadence(di, name="weekly_plan")


class ScreeningDays:
    """Open-loop calendar: screen the full roster on the marked days, (T,) or (B, T) bool,
    limited by capacity and kits. Days that are not operating days have no capacity."""

    def __init__(self, days, name: str = "screening_days"):
        self.days = np.asarray(days, dtype=bool)
        self.name = name

    def reset(self, sc: Scenarios):
        B, T, M = sc.shape
        days = self.days if self.days.ndim == 2 else self.days[None, :]
        self._days = np.broadcast_to(days, (B, T))

    def act(self, d, obs):
        return _full_roster(self._days[:, d], obs)


class ReactiveCadence:
    """Legacy reactive rule: base cadence, escalate to alert cadence for a fixed
    number of operating days when recent positivity or its change crosses a
    threshold (global clock never resets)."""

    def __init__(self, base, alert, p_thr, change_thr, duration):
        self.base, self.alert = base, alert
        self.p_thr, self.change_thr, self.duration = p_thr, change_thr, duration

    def reset(self, sc):
        self._through = np.full(sc.shape[0], -1, INT)

    def act(self, d, obs):
        h = obs["opday"]
        roster = obs["roster"]
        if h < 0:
            return np.zeros_like(roster)
        rp = obs["recent_positivity"][:, 0]
        pp = obs["previous_positivity"][:, 0]
        change = rp - pp
        alert_now = (~np.isnan(rp) & (rp >= self.p_thr)) | (
            ~np.isnan(change) & (change >= self.change_thr)
        )
        self._through = np.where(
            alert_now, np.maximum(self._through, h + self.duration - 1), self._through
        )
        k = np.where(h <= self._through, self.alert, self.base)
        due = _due(k, h)
        return _full_roster(due, obs)


class ThresholdCadence:
    """Adaptive cadence rule (new). At each review, set the cadence from the last
    seven days of operational records:
        signal >= t3 -> c3; >= t2 -> c2; >= t1 -> c1; else floor,
    with the ladder (c1, c2, c3) in operating days; Stage 1's is (5, 3, 1): every 5th,
    every 3rd, daily.
    signal = "positivity": primary-screen positives / screens (includes false
             positives, about 0.002 per screen at specificity 0.998);
    signal = "confirmed": returned confirmed positives / screens (false
             positives removed by the perfect confirmation test).
    review = "weekly" (Mondays) or "daily". A missing signal keeps the current
    cadence; the floor cadence acts as a sentinel. Tuned on training scenarios.
    """

    def __init__(self, t1, t2, t3, floor=EVERY5, start=EVERY3, signal="positivity",
                 review="weekly", ladder=(EVERY5, EVERY3, DAILY)):
        self.t = (t1, t2, t3)
        self.floor, self.start = floor, start
        self.signal, self.review = signal, review
        self.ladder = tuple(int(x) for x in ladder)  # cadences at t1, t2 and t3 (Stage 1: 5, 3, 1)

    def reset(self, sc):
        self._k = np.full(sc.shape[0], self.start, INT)

    def act(self, d, obs):
        review_now = d > 0 and (self.review == "daily" or d % 7 == 0)
        if review_now:
            vol = obs["recent_volume"][:, 0].astype(float)
            num = obs["recent_positives"][:, 0] if self.signal == "positivity" else obs["recent_confirmed"][:, 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                p = np.where(vol > 0, num / np.maximum(vol, 1.0), np.nan)
            t1, t2, t3 = self.t
            c1, c2, c3 = self.ladder
            k = np.where(p >= t3, c3, np.where(p >= t2, c2, np.where(p >= t1, c1, self.floor)))
            self._k = np.where(np.isnan(p), self._k, k).astype(INT)
        due = _due(self._k, obs["opday"])
        return _full_roster(due, obs)


# ---------------------------------------------------------------- allocation


def capped_largest_remainder(shares: np.ndarray, caps: np.ndarray, budget: np.ndarray) -> np.ndarray:
    """Vectorized analogue of the legacy projection: allocate min(budget, sum caps)
    integer tests proportionally to shares, respecting caps exactly."""
    B, M = caps.shape
    shares = np.asarray(shares, float)
    caps = np.asarray(caps, INT)
    target = np.minimum(np.asarray(budget, INT), caps.sum(axis=1))
    alloc = np.zeros((B, M), INT)
    remaining = target.copy()
    for _ in range(4 * M + 50):
        todo = remaining > 0
        if not todo.any():
            break
        resid = caps - alloc
        active = resid > 0
        w = np.where(active, shares, 0.0)
        wsum = w.sum(axis=1)
        fallback = wsum <= 0
        w = np.where(fallback[:, None], np.where(active, resid, 0).astype(float), w)
        wsum = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ideal = np.where(wsum[:, None] > 0, remaining[:, None] * w / wsum[:, None], 0.0)
        floor_units = np.minimum(np.floor(ideal).astype(INT), resid)
        floor_units = np.where(todo[:, None], floor_units, 0)
        got = floor_units.sum(axis=1)
        alloc += floor_units
        remaining -= got
        # rows where floors allocated nothing: one unit each to largest fractions
        stuck = todo & (got == 0)
        if stuck.any():
            frac = ideal - np.floor(ideal)
            key = np.where(active, -frac, np.inf)
            order = np.argsort(key, axis=1, kind="stable")
            n_active = active.sum(axis=1)
            units = np.minimum(remaining, n_active)
            ranks = np.empty_like(order)
            np.put_along_axis(ranks, order, np.arange(M)[None, :].repeat(B, 0), axis=1)
            give = stuck[:, None] & active & (ranks < units[:, None])
            alloc += give.astype(INT)
            remaining -= give.sum(axis=1)
    if np.any(remaining != 0):
        raise RuntimeError("allocation did not exhaust the feasible target")
    return alloc


def _spend_from_fraction(sc: Scenarios, fraction: float) -> np.ndarray:
    """A rule's daily spend: ``fraction`` of the season's largest daily capacity (registered), or of the largest
    the design can draw (``voa.capacity``, scale ``"preseason"``)."""
    maxcap = spend_scale(sc)
    return np.rint(fraction * maxcap).astype(INT)


class StaticShares:
    """Fixed site shares and a fixed operating-day spend (open-loop)."""

    def __init__(self, rule="uniform", fraction=1.0, shares=None, name=None):
        self.rule, self.fraction, self.fixed_shares = rule, fraction, shares
        self.name = name or f"static_{rule}_{fraction}"

    def reset(self, sc):
        B, T, M = sc.shape
        if self.fixed_shares is not None:
            s = np.broadcast_to(np.asarray(self.fixed_shares, float), (B, M))
        elif self.rule == "uniform":
            s = np.ones((B, M))
        elif self.rule == "population":
            s = sc.population.astype(float)
        elif self.rule == "raw_in_strength":
            s = sc.raw_influence.sum(axis=1)
            s = np.where(s.sum(axis=1, keepdims=True) > 0, s, 1.0)
        else:
            raise ValueError(self.rule)
        self._shares = s / s.sum(axis=1, keepdims=True)
        self._spend = _spend_from_fraction(sc, self.fraction)

    def act(self, d, obs):
        if obs["opday"] < 0:
            return np.zeros_like(obs["roster"])
        budget = np.minimum(np.minimum(self._spend, obs["capacity"]), obs["kits"])
        return capped_largest_remainder(self._shares, obs["roster"], budget)


class SiteVolumes:
    """Open-loop allocation schedule: tests asked for per site and day, (L, M) or (B, L, M) with
    L = T (daily) or L = ceil(T / 7) (weekly). Each day a site gets at most its roster (the asked
    number rounded); if the sites together ask for more than the day's capacity or the remaining
    kits, the total is shared in proportion to the asks (largest remainders), as under mean field
    (``meanfield.simulate_mf`` with ``volumes``)."""

    def __init__(self, volumes, name: str = "site_volumes"):
        self.volumes = np.asarray(volumes, dtype=float)
        self.name = name

    def reset(self, sc: Scenarios):
        B, T, M = sc.shape
        v = self.volumes if self.volumes.ndim == 3 else self.volumes[None]
        if v.shape[-1] != M or v.shape[1] not in (T, (T + 6) // 7):
            raise ValueError("volumes must be (B, L, M) with L = T or ceil(T / 7)")
        self._v = np.broadcast_to(v, (B,) + v.shape[1:])
        self._weekly = v.shape[1] != T

    def act(self, d, obs):
        want = np.minimum(np.rint(self._v[:, d // 7 if self._weekly else d, :]).astype(INT), obs["roster"])
        limit = np.minimum(obs["capacity"], obs["kits"])
        over = want.sum(axis=1) > limit
        if over.any():
            want = want.copy()
            want[over] = capped_largest_remainder(want[over].astype(float), want[over], limit[over])
        return want


class Hotspot:
    """Legacy reactive hotspot allocation (adaptive)."""

    def __init__(self, pw=0.5, cw=2.0, exponent=1.0, tw=1.0, fraction=1.0, name="hotspot"):
        self.pw, self.cw, self.exponent, self.tw = pw, cw, exponent, tw
        self.fraction, self.name = fraction, name

    def reset(self, sc):
        self._spend = _spend_from_fraction(sc, self.fraction)
        self._pop = sc.population.astype(float)

    def act(self, d, obs):
        if obs["opday"] < 0:
            return np.zeros_like(obs["roster"])
        rp = obs["recent_positivity"]
        change = rp - obs["previous_positivity"]
        trend = np.where(np.isnan(change), 0.0, np.maximum(change, 0.0))
        score = (
            self.pw * np.where(np.isnan(rp), 0.0, rp) ** self.exponent
            + self.cw * obs["recent_confirmed"] / self._pop
            + self.tw * trend
        )
        missing = np.isnan(rp).any(axis=1) | (score.sum(axis=1) == 0)
        shares = np.where(missing[:, None], self._pop, score)
        budget = np.minimum(np.minimum(self._spend, obs["capacity"]), obs["kits"])
        return capped_largest_remainder(shares, obs["roster"], budget)


class HotspotWhen(Hotspot):
    """Hotspot shares with a daily spend that switches on the region's reported positivity (new):
    the high spend while the positivity of the last seven days, over all sites, is at least
    ``threshold``, the low spend below it. Spends are fractions of the scenario's largest daily
    capacity, as for ``Hotspot``. A missing signal keeps the current spend; it starts high. A low
    spend of zero would switch screening off for good (no screens, no signal), so the low spend
    should stay positive."""

    def __init__(self, pw, cw, exponent, tw, f_low, f_high, threshold, name="hotspot_when"):
        super().__init__(pw, cw, exponent, tw, f_high, name=name)
        self.f_low, self.f_high, self.threshold = f_low, f_high, threshold

    def reset(self, sc):
        super().reset(sc)
        self._high_spend, self._low_spend = self._spend, _spend_from_fraction(sc, self.f_low)
        self._high = np.ones(sc.shape[0], bool)

    def act(self, d, obs):
        vol = obs["recent_volume"].sum(axis=1).astype(float)
        pos = obs["recent_positives"].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(vol > 0, pos / np.maximum(vol, 1.0), np.nan)
        self._high = np.where(np.isnan(p), self._high, p >= self.threshold)
        self._spend = np.where(self._high, self._high_spend, self._low_spend)
        return super().act(d, obs)


class NeverScreen:
    name = "never"

    def reset(self, sc):
        pass

    def act(self, d, obs):
        return np.zeros_like(obs["roster"])
