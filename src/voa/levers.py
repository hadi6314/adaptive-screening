"""Regime-map levers, applied as transforms of one scenario bank.

Redrawing a bank for every lever setting would change every random draw (a design's fingerprint
seeds its streams) and add scenario noise between the points of a sweep. Instead each setting
transforms the same bank, so every point holds the same scenarios (common random numbers):

- transmission centre c and relative spread w: each scenario's level (the mean of its
  transmission path over the episode, one full seasonal period) keeps its quantile u in the
  bank's level range (lo, hi) and moves to c (1 - w) + 2 c w u. The path is rescaled, so its
  seasonal shape is kept. The registered cadence design draws levels uniformly on (0.16, 0.32):
  c = 0.24, w = 1/3.
- importation surges: the external hazard is multiplied by ``surge_factor`` for
  ``regimes.SURGE_LENGTH`` days from the start of one week. A season has a surge if its first
  uniform is below ``surge_share``; its week comes from a window of ``surge_window`` weeks
  centred on week 7, by a second uniform. Both uniforms are fixed per scenario (seeded), so
  shares and windows nest across points. surge_window = 11 gives weeks 2-12, the Stage 1 surge
  regime's distribution (``regimes.add_surges``).
- assay: ``turnaround`` (days until results; see ``fastsim.Assay``) and ``sensitivity`` (to
  infectious people; the sensitivity to exposed people scales in proportion, 0.35 at 0.80) go
  into the bank's meta, which ``fastsim.simulate`` and ``meanfield.simulate_mf`` use.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from .fastsim import Assay, Scenarios
from .regimes import SURGE_LENGTH

BASE_LEVEL_RANGE = (0.16, 0.32)  # the registered cadence design's beta_level_range
SURGE_CENTRE_WEEK = 7


@dataclass(frozen=True)
class Levers:
    centre: float = 0.24
    spread: float = 1.0 / 3.0
    surge_factor: float = 1.0  # 1: no surges
    surge_share: float = 1.0  # share of seasons with a surge (when surge_factor > 1)
    surge_window: int = 11  # weeks in the start window, centred on week 7 (odd, 1-11)
    turnaround: int = 0
    sensitivity: float = 0.80

    def __post_init__(self):
        if not self.centre > 0 or not 0.0 <= self.spread < 1.0:
            raise ValueError("need centre > 0 and 0 <= spread < 1")
        if not self.surge_factor >= 1.0 or not 0.0 <= self.surge_share <= 1.0:
            raise ValueError("need surge_factor >= 1 and 0 <= surge_share <= 1")
        if self.surge_window not in (1, 3, 5, 7, 9, 11):
            raise ValueError("surge_window must be odd, 1 to 11 weeks")
        if int(self.turnaround) != self.turnaround or self.turnaround < 0:
            raise ValueError("turnaround must be a non-negative integer")
        if not 0.0 < self.sensitivity <= 1.0:
            raise ValueError("need 0 < sensitivity <= 1")

    @property
    def level_range(self) -> tuple:
        return (self.centre * (1.0 - self.spread), self.centre * (1.0 + self.spread))

    def assay(self) -> Assay:
        base = Assay()
        if self.sensitivity == base.sens_infectious:
            sens_e = base.sens_exposed
        else:
            sens_e = base.sens_exposed * self.sensitivity / base.sens_infectious
        return dataclasses.replace(base, sens_exposed=sens_e, sens_infectious=self.sensitivity,
                                   turnaround=int(self.turnaround))


def surge_uniforms(n: int, seed: int):
    """The two fixed uniforms per scenario: whether a season has a surge, and its week."""
    rng = np.random.default_rng([seed, 5_310])
    return rng.random(n), rng.random(n)


def surge_weeks(u_week: np.ndarray, window: int) -> np.ndarray:
    first = SURGE_CENTRE_WEEK - (window - 1) // 2
    return first + np.minimum((u_week * window).astype(np.int64), window - 1)


def apply(bank: Scenarios, lev: Levers, seed: int, level_range=BASE_LEVEL_RANGE) -> Scenarios:
    """The bank with the levers applied (single site). ``seed`` fixes the surge uniforms; use one
    seed per bank and the same seed at every point."""
    B, T, M = bank.shape
    if M != 1:
        raise ValueError("single site only")
    beta = bank.beta
    lo, hi = level_range
    new_lo, new_hi = lev.level_range
    if abs(new_lo - lo) > 1e-12 or abs(new_hi - hi) > 1e-12:
        level = beta.mean(axis=1, keepdims=True)  # (B, 1, M)
        u = (level - lo) / (hi - lo)
        if np.any(u < -1e-9) or np.any(u > 1.0 + 1e-9):
            raise ValueError("bank levels lie outside level_range")
        beta = beta * ((new_lo + u * (new_hi - new_lo)) / level)
    xi = bank.xi
    starts = np.full(B, -1, np.int64)
    if lev.surge_factor != 1.0:
        u_share, u_week = surge_uniforms(B, seed)
        has = u_share < lev.surge_share
        starts = np.where(has, 7 * surge_weeks(u_week, lev.surge_window), -1)
        xi = xi.copy()
        for b in np.flatnonzero(has):
            xi[b, starts[b]:starts[b] + SURGE_LENGTH, :] *= lev.surge_factor
    if np.any((starts >= 0) & (starts + SURGE_LENGTH > T)):
        raise ValueError("a surge runs past the horizon")
    meta = dict(bank.meta, levers=dataclasses.asdict(lev), surge_start_day=starts.tolist(), assay=lev.assay())
    return dataclasses.replace(bank, beta=beta, xi=xi, meta=meta)
