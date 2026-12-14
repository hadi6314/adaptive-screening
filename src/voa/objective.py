"""Objectives for schedule searches and policy evaluation.

Stage 1 scored policies by a balanced loss: 0.4 infections + 0.3 UIPD + 0.3 accounting cost,
each divided by a regime normalizer (``zeta``, a 3-tuple). The regime map compares policies at
equal average testing instead. It traces each policy class's frontier of infections against
tests by minimizing infections plus a price per test, the Lagrangian relaxation of "fewest
infections for a given average number of tests per person". Every search and evaluation that
takes ``zeta`` (``meanfield.mf_loss``, ``diagnostics.scalar_loss`` and everything built on them)
also accepts a ``PricedInfections`` in its place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PricedInfections:
    """Loss = (infections + price x screens) / population, per episode.

    price: infections a test must avert to be worth using (infections per test);
    population: people at the site, so the loss is per person and season.
    """

    price: float
    population: float

    def __post_init__(self):
        if not (self.price >= 0.0 and self.population > 0.0):
            raise ValueError("price must be non-negative and population positive")

    def __call__(self, infections, screens) -> np.ndarray:
        return (np.asarray(infections, float) + self.price * np.asarray(screens, float)) / self.population
