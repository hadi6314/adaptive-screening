"""Seasons drawn fresh from the Stage 2 settings' designs, without PyTorch.

Stage 2 trains each learned policy on fresh seasons and picks its checkpoint on a validation bank,
both drawn from the setting's design with ``single_bank`` or ``alloc_bank`` (``voa.rl.tasks``).
Part 3 of the pre-registration scores every class again on a fresh test bank drawn the same way
from a master seed that no earlier bank uses (``fresh_test_bank``); no result on it is looked at
before the registered runs.
"""

from __future__ import annotations

from . import allocmap, regimemap
from .levers import Levers, apply
from .regimes import BASE
from .scen import fresh_bank, registered_design
from .scenario_factory import build_bank

FRESH_SEED, N_FRESH, FRESH_EVAL_SEED = 8_000_000, 100, 20261211


def single_bank(lev: Levers, n: int, master_seed: int):
    """n seasons of a regime-map point, drawn from the base design with this master seed."""
    pop = BASE.populations[0]
    return apply(fresh_bank(BASE, n, master_seed, "training", episode_kit_budget=80 * pop), lev, master_seed)


def alloc_bank(setting, n: int, master_seed: int):
    """n seasons of an allocation-map setting, drawn from the registered design with this master seed."""
    d = registered_design("allocation").replace(
        regimes=(setting.regime,), master_seed=master_seed, training_cases_per_regime=n,
        validation_cases_per_regime=1, test_cases_per_regime=1)
    return allocmap.apply(build_bank(d, "training"), setting, master_seed)


def fresh_test_bank(stage1_id: str):
    """The fresh test bank of a Stage 1 map setting (a regime-map point "p..." or an allocation
    setting "a..."): ``N_FRESH`` seasons from ``FRESH_SEED``."""
    if stage1_id.startswith("p"):
        return single_bank(regimemap.design()[0][stage1_id], N_FRESH, FRESH_SEED)
    return alloc_bank(allocmap.design()[stage1_id], N_FRESH, FRESH_SEED)
