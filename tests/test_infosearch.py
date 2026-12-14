import numpy as np

from voa.infosearch import group_mean, realize, reveal_day, search_contingent, surge_variants
from voa.meanfield import mf_loss, simulate_mf, weekly_calendar
from voa.mfsearch import search_calendar
from voa.regimes import STAGE1_ZETA, regime_banks


def test_surge_variants_contain_the_bank():
    """The variant with a scenario's own surge week is that scenario of the surge bank, exactly."""
    _, test, _ = regime_banks("import_surge")
    _, base, _ = regime_banks("import_surge", surges=False)
    rows, group, starts = surge_variants(base.take(np.arange(10)))
    assert rows.shape[0] == 10 * 11
    for b in range(10):
        own = test.meta["surge_start_day"][b]
        r = b * 11 + (own // 7 - 2)
        assert group[r] == b and starts[r] == own
        assert np.array_equal(rows.xi[r], test.xi[b])
        assert np.array_equal(rows.beta[r], test.beta[b])


def test_reveal_day_is_when_the_reports_first_differ():
    """Two variants that differ only in the surge week give the decision maker identical reports
    (roster each morning, screening results) until the reveal day, and different ones from it."""
    _, base, _ = regime_banks("import_surge", surges=False)
    rows, group, starts = surge_variants(base.take(np.array([3])))
    s = starts[2]                                   # surge in week 4 (row 2) vs week 5 (row 3)
    pair = rows.take(np.array([2, 3]))
    every3 = weekly_calendar(np.full(16, 3), base.operating)
    for screen_next in (True, False):
        cal = every3.copy()
        cal[s + 1] = screen_next
        st = {}
        simulate_mf(pair, np.tile(cal, (2, 1)), states_out=st)
        roster = st["start"][0, :, :, 2]
        first = int(np.flatnonzero(np.abs(roster[0] - roster[1]) > 1e-9 * roster[1].max())[0])
        assert first == reveal_day(cal[None], np.array([s]))[0] == s + (2 if screen_next else 3)


def test_contingent_search_reduces_to_calendar_search():
    """With one row per group and no surge, the parent level is the per-scenario calendar search."""
    _, test, _ = regime_banks("wide_transmission")
    sc = test.take(np.arange(4))
    zeta = STAGE1_ZETA["wide_transmission"]
    start = weekly_calendar(np.full(16, 3), sc.operating)
    cal_ref, loss_ref = search_calendar(sc, zeta, True, start, pairs=False)
    T = sc.shape[1]
    _, parent, _, loss = search_contingent(sc, zeta, np.arange(4), np.full(4, -1), np.zeros(T, bool),
                                           np.tile(start, (4, 1)), np.zeros((4, T), bool), levels=("parent",))
    assert np.array_equal(parent, cal_ref)
    assert np.allclose(loss, loss_ref, rtol=0, atol=1e-14)


def test_contingent_plan_is_non_anticipative_and_improves_on_no_reaction():
    _, base, _ = regime_banks("import_surge", surges=False)
    zeta = STAGE1_ZETA["import_surge"]
    rows, group, starts = surge_variants(base.take(np.array([0, 1])))
    T = rows.shape[1]
    start = weekly_calendar(np.full(16, 3), rows.operating)
    root = start.copy()
    # no reaction: one calendar per scenario, whatever the surge week
    _, flat, _, l_flat = search_contingent(rows, zeta, group, np.full(rows.shape[0], -1), root,
                                           np.tile(start, (2, 1)), np.zeros((rows.shape[0], T), bool),
                                           levels=("parent",))
    # contingency plans, with a two-week common start
    root2, parent, leaf, l_plan = search_contingent(rows, zeta, group, starts, root, flat,
                                                    np.tile(start, (rows.shape[0], 1)), d0=10)
    assert np.all(group_mean(l_plan, group) <= group_mean(l_flat, group) + 1e-12)
    cal, d = realize(root2, parent, leaf, group, starts, d0=10)
    assert np.allclose(mf_loss(simulate_mf(rows, cal), zeta), l_plan, rtol=0, atol=1e-12)
    for g in range(2):
        idx = np.flatnonzero(group == g)
        for a in idx:
            for b in idx:
                m = min(d[a], d[b])
                assert np.array_equal(cal[a, :m], cal[b, :m])   # same reports, same decisions
    assert np.all(cal[:, :10] == cal[0, :10])                    # nothing known before d0
    assert not np.any(cal[:, ~(rows.operating.astype(bool))])
