"""Registered and fresh scenario banks as simulator inputs.

``registered_bank`` rebuilds the banks of the registered confirmatory study
(design records in ``data/registered_designs.json``); ``fresh_bank`` draws new
scenarios from the same design, optionally modified (for alternative regimes).
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

from .fastsim import Scenarios
from .scenario_factory import Design, build_bank


@lru_cache(maxsize=1)
def registered_records() -> dict:
    text = resources.files("voa").joinpath("data/registered_designs.json").read_text()
    return json.loads(text)["tasks"]


def registered_design(task: str) -> Design:
    return Design.from_registered(registered_records()[task]["scenario_design"])


def registered_normalizers(task: str) -> tuple:
    return tuple(registered_records()[task]["objective_normalizers_IN_UIPD_TC"])


def registered_bank(task: str, split: str) -> Scenarios:
    rec = registered_records()[task]
    return build_bank(registered_design(task), split, fingerprint=rec["design_fingerprint"])


def fresh_bank(design: Design, n_cases: int, master_seed: int, split: str = "training",
               **overrides) -> Scenarios:
    """New scenarios from ``design`` with a new master seed and any overrides
    (e.g. populations, beta_level_range, episode_kit_budget)."""
    d = design.replace(
        master_seed=master_seed,
        training_cases_per_regime=n_cases,
        validation_cases_per_regime=1,
        test_cases_per_regime=1,
        **overrides,
    )
    return build_bank(d, split)
