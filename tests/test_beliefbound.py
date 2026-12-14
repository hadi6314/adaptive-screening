"""Hindsight search in the belief MDP and the mean-field continuation tables."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from voa.belief import BeliefModel, make_belief_paths
from voa.beliefbound import (_incumbent, hat_basis, hindsight_sweep, mf_continuation_tables, neighbours,
                             run_suffixes)
from voa.fastsim import operating_index
from voa.meanfield import mf_loss, simulate_mf, weekly_calendar
from voa.regimes import STAGE1_ZETA, regime_banks

_, TEST, _ = regime_banks("school_1000")
ZETA = STAGE1_ZETA["school_1000"]


def _setup():
    bm = BeliefModel(GE=60, GI=40, zeta=ZETA)
    paths = make_belief_paths(TEST, np.array([3, 40]), np.array([0, 1]), master_seed=11)
    cal = weekly_calendar(np.array([3] * 16), TEST.operating)
    return bm, paths, cal


def test_suffix_runs_equal_full_runs():
    bm, paths, cal = _setup()
    inc = _incumbent(bm, paths, 0, cal)
    opdays = np.flatnonzero(operating_index(TEST.operating) >= 0)
    C, t0 = neighbours(cal, opdays)
    sel = np.array([0, 7, 33, len(t0) - 1])
    sB = np.stack([inc["states"][t].B[0] for t in t0[sel]])
    sR = np.array([inc["states"][t].R[0] for t in t0[sel]])
    sK = np.array([inc["states"][t].K[0] for t in t0[sel]])
    suf, over, kits = run_suffixes(bm, paths, np.zeros(len(sel), int), C[sel], t0[sel], sB, sR, sK)
    total = np.array([inc["daily"][:t].sum() for t in t0[sel]]) + suf
    full = bm.run(paths, np.zeros(len(sel), int), calendars=C[sel])["cost"]
    assert np.allclose(total, full, rtol=0, atol=1e-12)


def test_sweep_reports_the_cost_of_its_calendar():
    bm, paths, cal = _setup()
    starts = np.stack([np.tile(cal, (2, 1))], axis=1)
    res = hindsight_sweep(bm, paths, np.array([0, 1]), starts, max_passes=1)
    fresh = bm.run(paths, np.array([0, 1]), calendars=res["calendar"])["cost"]
    assert np.allclose(fresh, res["cost"], rtol=0, atol=1e-12)
    assert np.all(res["cost"] <= res["start"][:, 0] + 1e-12)
    assert np.all(res["calendar"][:, operating_index(TEST.operating) < 0] == 0)


def test_hat_basis_is_a_partition_of_unity():
    H = hat_basis(112, 14)
    assert np.allclose(H.sum(axis=1), 1.0)
    assert H.min() >= 0.0


def test_continuation_tables_match_the_reference_calendar():
    scen = np.array([5, 60])
    sub = TEST.take(scen)
    ref = np.tile(weekly_calendar(np.array([3] * 16), TEST.operating), (2, 1))
    tb = mf_continuation_tables(TEST, scen, ref, ZETA, horizon_opdays=8)
    ref_loss = mf_loss(simulate_mf(sub, ref), ZETA)
    opdays = np.flatnonzero(operating_index(TEST.operating) >= 0)
    for t in (10, 50):
        # the continuation whose next screen is the reference's next screen reproduces it
        nxt = opdays[(opdays >= t) & ref[0, opdays]][0]
        j = int(np.sum((opdays >= t) & (opdays < nxt)))
        assert np.allclose(tb["A"][:, t, j], ref_loss, rtol=1e-12)
        # one more infectious person always adds to the loss
        assert np.all(tb["theta"][:, t, :, 1] > 0)
    # the recorded start-of-day roster is the population at day 0
    assert np.allclose(tb["ref"][:, 0, 2], sub.population[:, 0])


def test_checkpointed_sweep_is_identical():
    """Keeping states every k days and recomputing blocks gives the same search, bit for bit,
    also with the continuation penalty and for the mixture model."""
    bm, paths, cal = _setup()
    starts = np.stack([np.tile(cal, (2, 1)), np.zeros((2, cal.size), bool)], axis=1)
    a = hindsight_sweep(bm, paths, np.array([0, 1]), starts, max_passes=2)
    b = hindsight_sweep(bm, paths, np.array([0, 1]), starts, max_passes=2, checkpoint=9)
    for k in ("cost", "calendar", "final", "start", "rounds"):
        assert np.array_equal(a[k], b[k]), k
    from voa.hiddenbelief import (MixtureBeliefModel, MixtureContinuationValue, hidden_tables, hypotheses,
                                  level_grid)
    levels = level_grid(0.16, 0.32, 2)
    tab = hidden_tables(TEST, [3, 40], levels, None, ZETA, [cal], horizon_opdays=4)
    beta_h, xi_h, _, prior = hypotheses(paths.sc, levels)
    mix = MixtureBeliefModel(GE=60, GI=40, zeta=ZETA, beta_h=beta_h, xi_h=xi_h, prior=prior)
    cv = MixtureContinuationValue(tab, paths)
    kw = dict(max_passes=1, penalty=cv.penalty, value_fn=cv)
    a = hindsight_sweep(mix, paths, np.array([0, 1]), starts[:, :1], **kw)
    b = hindsight_sweep(mix, paths, np.array([0, 1]), starts[:, :1], checkpoint=16, **kw)
    for k in ("cost", "calendar", "final", "start", "rounds"):
        assert np.array_equal(a[k], b[k]), k
    fresh = mix.run(paths, np.array([0, 1]), calendars=a["calendar"], penalty=cv.penalty, value_fn=cv)
    assert np.allclose(fresh["objective"], a["cost"], rtol=0, atol=1e-12)
