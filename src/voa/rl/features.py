"""What Stage 2's learned policies see.

``RecordFeatures`` turns ``fastsim``'s morning observation into the agent's features. The agent
sees what a screening programme records: the calendar, its own orders (tests ordered, days since
its last screen), capacity and kits, and per site the screens whose results have come back, their
primary-screen positives and the confirmations returned. It does not see the roster count that the
observation also carries (``obs["roster"]``): the roster drops when people fall ill or recover
unseen, which no programme records (the "legacy roster" of the earlier study). It sees no latent
state either. The roster is used only to size a screen, inside the environment, as every policy of
``policies`` does.

``scenario_features`` describes the scenario itself (its transmission and importation paths, week
by week, and its initial state): it is for the critic, which is used only in training, and for the
actor only in the oracle check, which asks whether training can reach the ceiling when the scenario
is known.
"""

from __future__ import annotations

import numpy as np

from ..capacity import feature_scale
from ..fastsim import Scenarios, operating_index

SITE_FEATURES = (
    "result_volume",  # tests whose results were recorded yesterday, per person
    "result_positives",  # their primary-screen positives, log1p(per 1,000 people)
    "result_positivity",  # their positivity (positives / tests), in %
    "has_result",  # 1 if results were recorded yesterday
    "confirmations_due",  # confirmations returned this morning, log1p(per 1,000)
    "week_positivity",  # positivity of the last seven days' records, in % (0 if none)
    "has_week_positivity",  # 1 if any results in the last seven days
    "week_confirmations",  # confirmations of the last seven days, log1p(per 1,000)
    "last_positivity",  # positivity of the most recent results, in % (0 before any)
    "result_age",  # days since the most recent results, / 28 (1 before any, capped at 1)
    "own_tests",  # tests the agent ordered so far, per person / 16
    "own_gap",  # days since the agent's last screen, / 28 (1 before any, capped at 1)
    "own_op_gap",  # operating days since the agent's last screen (``counter``), / 20, capped at 1
    "population_share",  # the site's share of the population
)
GLOBAL_FEATURES = (
    "day",  # day / horizon
    "operating",  # 1 on operating days
    "progress",  # operating days before today / operating days in the season
    "operating_left",  # operating days from today on / operating days in the season
    "capacity",  # today's capacity / the season's largest daily capacity (registered; voa.capacity)
    "kits",  # kits left / kits at the start
    "own_tests_total",  # tests the agent ordered so far, per person / 16
)
TEST_SCALE = 16.0  # tests per person and season: every fifth operating day
AGE_SCALE = 28.0  # days
GAP_SCALE = 20.0  # operating days


class RecordFeatures:
    """Daily features for a batch of B seasons with M sites: ``site`` (B, M, len(SITE_FEATURES))
    and ``glob`` (B, len(GLOBAL_FEATURES)). Call once per day, in order, then ``record`` the
    volumes screened that day. ``counter`` (B, M), set by each call, is the number of operating days
    since the site's last screen, counting today if it is an operating day; before the first screen
    it counts as if a screen had been on the operating day before the season's first."""

    def __init__(self, sc: Scenarios):
        B, T, M = sc.shape
        self.B, self.T, self.M = B, T, M
        self.pop = sc.population.astype(float)
        self.total = self.pop.sum(axis=1)
        self.share = self.pop / self.total[:, None]
        self.n_op = max(int(sc.operating.sum()), 1)
        self.ops_before = np.concatenate([[0], np.cumsum(sc.operating)[:-1]]).astype(float)
        self.opidx = operating_index(sc.operating)
        self.max_cap = feature_scale(sc)  # registered: the season's largest daily capacity (voa.capacity)
        self.kits0 = np.maximum(sc.kits.astype(float), 1.0)
        self.own = np.zeros((B, M))
        self.last_own = np.full((B, M), -np.inf)
        self.last_own_op = np.full((B, M), -1.0)  # operating index of the last screen
        self.counter = np.zeros((B, M))
        self.last_posit = np.zeros((B, M))
        self.last_result = np.full((B, M), -np.inf)
        self.day = -1

    def __call__(self, d: int, obs) -> tuple[np.ndarray, np.ndarray]:
        if d != self.day + 1:
            raise ValueError("features must be built day by day")
        self.day = d
        B, M = self.B, self.M
        if d > 0:
            v = obs["history_volume"][:, d - 1].astype(float)
            p = obs["history_positives"][:, d - 1].astype(float)
        else:
            v, p = np.zeros((B, M)), np.zeros((B, M))
        has = v > 0
        posit = np.where(has, p / np.maximum(v, 1.0), 0.0)
        self.last_posit = np.where(has, posit, self.last_posit)
        self.last_result = np.where(has, d - 1, self.last_result)
        wk = obs["recent_positivity"]
        has_wk = ~np.isnan(wk)
        o = self.opidx[d] if self.opidx[d] >= 0 else self.ops_before[d] - 1  # last operating index so far
        self.counter = o - self.last_own_op
        site = np.stack([
            v / self.pop,
            np.log1p(1000.0 * p / self.pop),
            100.0 * posit,
            has.astype(float),
            np.log1p(1000.0 * obs["confirmed_due"] / self.pop),
            100.0 * np.where(has_wk, wk, 0.0),
            has_wk.astype(float),
            np.log1p(1000.0 * obs["recent_confirmed"] / self.pop),
            100.0 * self.last_posit,
            np.minimum((d - self.last_result) / AGE_SCALE, 1.0),
            self.own / self.pop / TEST_SCALE,
            np.minimum((d - self.last_own) / AGE_SCALE, 1.0),
            np.minimum(self.counter / GAP_SCALE, 1.0),
            self.share,
        ], axis=-1)
        operating = obs["opday"] >= 0
        glob = np.stack([
            np.full(B, d / self.T),
            np.full(B, float(operating)),
            np.full(B, self.ops_before[d] / self.n_op),
            np.full(B, (self.n_op - self.ops_before[d]) / self.n_op),
            obs["capacity"] / self.max_cap,
            obs["kits"] / self.kits0,
            self.own.sum(axis=1) / self.total / TEST_SCALE,
        ], axis=-1)
        return site, glob

    def record(self, n: np.ndarray):
        """The volumes (B, M) screened today."""
        n = np.asarray(n, float)
        self.own += n
        self.last_own = np.where(n > 0, self.day, self.last_own)
        self.last_own_op = np.where(n > 0, float(self.opidx[self.day]), self.last_own_op)


N_SITE, N_GLOBAL = len(SITE_FEATURES), len(GLOBAL_FEATURES)

# Controls (Part 3 of the pre-registration): actors that see less, trained exactly as the
# registered ones, so that what the reports' contents add can be told apart from what the training
# pipeline finds without them. The critic, used only in training, sees every feature in each case.
# - "calendar": what follows from the calendar and the actor's own orders: the date and operating
#   days, the day's capacity, whether and when results came back, the gaps since its own screens
#   and (allocation) which county is which. On a full screen the number tested is the roster still
#   eligible, so the volumes of results, the actor's own test counts and the kits left also carry
#   the epidemic's course; they are left out. Played greedily, such an actor is a fixed calendar
#   (one site) or a fixed weekly schedule (counties).
# - "volume": the calendar's features plus those volumes, but no positives, positivity or
#   confirmations.
CONTROLS = ("calendar", "volume")
CALENDAR_SITE = ("has_result", "has_week_positivity", "result_age", "own_gap", "own_op_gap", "population_share")
CALENDAR_GLOBAL = ("day", "operating", "progress", "operating_left", "capacity")
VOLUME_SITE = CALENDAR_SITE + ("result_volume", "own_tests")
VOLUME_GLOBAL = CALENDAR_GLOBAL + ("kits", "own_tests_total")


def feature_masks(control: str | None):
    """0/1 masks (N_SITE,) and (N_GLOBAL,) of the features a control's actor sees; None: all."""
    if control is None:
        return np.ones(N_SITE), np.ones(N_GLOBAL)
    if control not in CONTROLS:
        raise ValueError(f"unknown control {control!r}; known: {CONTROLS}")
    site, glob = (CALENDAR_SITE, CALENDAR_GLOBAL) if control == "calendar" else (VOLUME_SITE, VOLUME_GLOBAL)
    return (np.array([f in site for f in SITE_FEATURES], float),
            np.array([f in glob for f in GLOBAL_FEATURES], float))


def scenario_features(sc: Scenarios) -> np.ndarray:
    """(B, M, F) static description of each scenario: weekly means of its transmission rate (/0.3)
    and of its external hazard (log1p of multiples of 1e-4), its initial exposed and infectious
    shares (%), its coupling, and each site's in-strength in the influence matrix."""
    B, T, M = sc.shape
    weeks = np.arange(T) // 7
    W = int(weeks[-1]) + 1
    beta = np.stack([sc.beta[:, weeks == w, :].mean(axis=1) for w in range(W)], axis=-1)
    xi = np.stack([sc.xi[:, weeks == w, :].mean(axis=1) for w in range(W)], axis=-1)
    pop = sc.population.astype(float)
    extra = np.stack([100.0 * sc.E0 / pop, 100.0 * sc.I0 / pop, sc.coupling.astype(float),
                      sc.W.sum(axis=1)], axis=-1)
    return np.concatenate([beta / 0.3, np.log1p(xi / 1e-4), extra], axis=-1)
