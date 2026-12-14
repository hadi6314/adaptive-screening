"""Stage 1 regimes for the single-site cadence task.

Each regime modifies the registered cadence design and draws fresh banks: 200 training and
100 test scenarios. ``regime_banks`` uses the seeds of the Stage 1 run, so every script sees
the same scenarios.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .fastsim import Scenarios
from .scen import fresh_bank, registered_design

BASE = registered_design("cadence")

REGIMES = {
    "base": dict(overrides={}, surge=False, kits_per_person=80, large=True),
    "wide_transmission": dict(overrides=dict(beta_level_range=(0.10, 0.60)), surge=False, kits_per_person=80, large=True),
    "import_surge": dict(overrides={}, surge=True, kits_per_person=80, large=True),
    "tight_budget": dict(overrides={}, surge=False, kits_per_person=12, large=True),
    "school_1000": dict(overrides=dict(populations=(1000,)), surge=False, kits_per_person=80, large=False),
    "school_1000_wide_surge": dict(overrides=dict(populations=(1000,), beta_level_range=(0.10, 0.60)),
                                   surge=True, kits_per_person=80, large=False),
}

# Loss normalizers (infections, UIPD, accounting units) recorded by the Stage 1 run of
# scripts/cadence_regimes.py: mean of the every-fifth-operating-day reference on each
# regime's training bank. They depend on the random stream, which the Stage 1 run shared
# across regimes (one process for the four large regimes, one for the two school regimes),
# so they are stored rather than recomputed.
STAGE1_ZETA = {
    "base": (5130.49625, 11419.660625, 2911306.668125),
    "wide_transmission": (28008.42, 56020.96125, 2828630.946875),
    "import_surge": (11383.5225, 24053.78125, 2893020.754375),
    "tight_budget": (6431.905, 17278.74875, 2225170.475),
    "school_1000": (28.286875, 62.958125, 16287.408125),
    "school_1000_wide_surge": (190.59, 381.519375, 15720.606875),
}


# Importation surges (surge regimes): the external hazard is multiplied by SURGE_FACTOR for
# SURGE_LENGTH days from the start of one week, drawn uniformly from SURGE_WEEKS.
SURGE_FACTOR, SURGE_LENGTH, SURGE_WEEKS = 10.0, 21, tuple(range(2, 13))


def add_surges(sc: Scenarios, rng, factor=SURGE_FACTOR, length=SURGE_LENGTH, first_week=SURGE_WEEKS[0],
               last_week=SURGE_WEEKS[-1]) -> Scenarios:
    """Multiply the external hazard by ``factor`` for ``length`` days from a random week start."""
    sc = dataclasses.replace(sc, xi=sc.xi.copy(), meta=dict(sc.meta))
    starts = 7 * rng.integers(first_week, last_week + 1, size=sc.shape[0])
    for b, s in enumerate(starts):
        sc.xi[b, s:s + length, :] *= factor
    sc.meta["surge_start_day"] = starts.tolist()
    return sc


def build(regime: str, seed_train: int, seed_test: int, surges: bool = True):
    spec = REGIMES[regime]
    pop = spec["overrides"].get("populations", BASE.populations)[0]
    ov = dict(spec["overrides"], episode_kit_budget=int(spec["kits_per_person"] * pop))
    train = fresh_bank(BASE, 200, seed_train, "training", **ov)
    test = fresh_bank(BASE, 100, seed_test, "training", **ov)
    if spec["surge"] and surges:
        train = add_surges(train, np.random.default_rng(seed_train))
        test = add_surges(test, np.random.default_rng(seed_test))
    return train, test, pop


def regime_banks(regime: str, surges: bool = True):
    """Training bank, test bank and population of a regime, with the Stage 1 seeds.

    surges=False returns the surge regimes' scenarios as drawn before their surges were added
    (the same scenarios otherwise), for analyses that place the surge themselves.
    """
    return build(regime, 11_000 + len(regime), 22_000 + len(regime), surges)
