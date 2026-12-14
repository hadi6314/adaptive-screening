"""How a policy scales a day's screening capacity: by the season's largest daily capacity, or by a scale known before
the season (second pre-submission review, 12 December 2026).

Every registered run (Stage 1's maps, Stage 2 and Part 3 of ``docs/stage2_preregistration.md``) divided a day's
capacity by the season's largest daily capacity: the learned policies' ``capacity`` feature (``voa.rl.features``), kept
by both controls, and the spend of the daily hotspot rules (``voa.policies``: ``Hotspot``, ``HotspotWhen``,
``StaticShares``). In the ten-county task the daily capacities are drawn independently each day, so that maximum is
known only when the season ends: those policies saw a little of the season's future capacity. In the single-site task
the capacity is the same every operating day, and the two scales agree. The county schedules (``allocmap``,
``allocmenu``) and the weekly hotspot rule on the learned menu use only the day's capacity.

- ``"season_max"`` (the default) keeps the registered scale, so every registered result reproduces;
- ``"preseason"`` uses the largest daily capacity that the season's design can draw, known before the season: the
  bank's ``meta["capacity_ceiling"]``, set by ``scenario_factory.build_bank`` from the design and scaled with the
  capacity by ``allocmap.apply``.

Choose the scale for a whole evaluation with ``with capacity.scale("preseason"): ...``. Pure NumPy.
"""

from __future__ import annotations

import contextlib

import numpy as np

SCALES = ("season_max", "preseason")
_MODE = ["season_max"]


def mode() -> str:
    """The scale in force."""
    return _MODE[0]


@contextlib.contextmanager
def scale(name: str):
    """Use the scale ``name`` (one of ``SCALES``) inside the ``with`` block."""
    if name not in SCALES:
        raise ValueError(f"capacity scale {name!r}: one of {SCALES}")
    old = _MODE[0]
    _MODE[0] = name
    try:
        yield
    finally:
        _MODE[0] = old


def ceiling(sc) -> np.ndarray:
    """(B,) the largest daily capacity that each season's design can draw: known before the season."""
    c = sc.meta.get("capacity_ceiling")
    if c is None:
        raise ValueError("the bank records no capacity ceiling (banks from scenario_factory.build_bank do)")
    return np.full(sc.capacity.shape[0], float(c))


def feature_scale(sc) -> np.ndarray:
    """(B,) the divisor of the learned policies' ``capacity`` feature."""
    if _MODE[0] == "season_max":
        return np.maximum(sc.capacity.max(axis=1).astype(float), 1.0)
    return np.maximum(ceiling(sc), 1.0)


def spend_scale(sc) -> np.ndarray:
    """(B,) the capacity that a rule's spend fraction multiplies (``policies._spend_from_fraction``)."""
    if _MODE[0] == "season_max":
        return sc.capacity[:, sc.operating].max(axis=1)
    return np.rint(ceiling(sc)).astype(sc.capacity.dtype)
