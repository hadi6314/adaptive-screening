"""Individual-level simulator with common random numbers, and the full-state hindsight search."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from voa import policies as P
from voa.crnsim import crn_loss, make_paths, run
from voa.diagnostics import scalar_loss
from voa.fastsim import simulate
from voa.irbounds import best_hindsight
from voa.meanfield import weekly_calendar
from voa.regimes import STAGE1_ZETA, regime_banks

_, TEST, _ = regime_banks("school_1000")
ZETA = STAGE1_ZETA["school_1000"]
SCEN = np.array([2, 31, 64, 97])


def _z(a, b):
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def test_crn_matches_fastsim_in_mean():
    """Same conditional laws as fastsim, so mean losses agree within Monte Carlo error."""
    R = 48
    bank = make_paths(TEST, np.repeat(SCEN, R), np.tile(np.arange(R), len(SCEN)), master_seed=5)
    cal = weekly_calendar(np.array([3] * 16), TEST.operating)
    rule = P.ThresholdCadence(0.001, 0.002, 0.004, 5, 3, signal="confirmed", review="daily")
    rng = np.random.default_rng(6)
    for name, kw, pol in (("calendar", {"calendars": np.tile(cal, (len(bank.scenario), 1))}, P.ScreeningDays(cal)),
                          ("rule", {"policy": rule}, rule)):
        crn = crn_loss(run(bank, **kw), ZETA)[0]
        fast = scalar_loss(simulate(TEST.take(SCEN).replicate(R), pol, rng), ZETA)
        assert abs(_z(crn, fast)) < 4.0, (name, crn.mean(), fast.mean())


def test_hindsight_never_worse_than_its_start():
    bank = make_paths(TEST, SCEN[:2], np.array([0, 0]), master_seed=9)
    cal = weekly_calendar(np.array([3] * 16), TEST.operating)
    start_loss = crn_loss(run(bank, calendars=np.tile(cal, (2, 1))), ZETA)[0]
    best_cal, best = best_hindsight(bank, ZETA, [cal])
    assert np.all(best <= start_loss + 1e-12)
    again = crn_loss(run(bank, calendars=best_cal), ZETA)[0]
    assert np.allclose(again, best)
