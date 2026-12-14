"""The day-14 class with its first two weeks fitted on the training bank (Part 3)."""

import numpy as np

from voa import allocmap, regimemap
from voa.infosearch import known_calendars, realize, search_contingent
from voa.levers import Levers
from voa.meanfield import mf_loss, simulate_mf
from voa.objective import PricedInfections


def test_regime_prefix_and_continuation():
    """Fitted on the test bank itself, the root is the in-sample class's; continued from the
    in-sample calendars it changes nothing (they are already best given the root); fitted on the
    training bank, the continuation keeps the trained first days and beats the start it searched
    from. The task's static and in-sample classes are the map's (``frontier_task``)."""
    lev = Levers(spread=0.5)
    train, test = regimemap.point_banks(lev, 12, 6)
    S, T, _ = test.shape
    obj = PricedInfections(0.0016, float(test.population[0, 0]))
    plan_w, cal_s = regimemap.static_calendar(train, obj, test.operating)
    k_cal, _ = known_calendars(test, obj, plan_w, cal_s)
    group, never = np.arange(S), np.full(S, -1)
    r_i, p_i, lf_i, _ = search_contingent(test, obj, group, never, cal_s, k_cal, np.zeros((S, T), bool),
                                          d0=regimemap.LEARN_DAYS, levels=("root", "parent"))
    cal_i, _ = realize(r_i, p_i, lf_i, group, never, regimemap.LEARN_DAYS)
    root_same = regimemap.learn14_root(test, obj, plan_w, cal_s)
    assert np.array_equal(root_same[:regimemap.LEARN_DAYS], cal_i[0, :regimemap.LEARN_DAYS])
    again = regimemap.learn14_continue(test, obj, root_same, cal_i)
    assert np.array_equal(again, cal_i)
    root = regimemap.learn14_root(train, obj, plan_w, cal_s)
    cal_t = regimemap.learn14_continue(test, obj, root, k_cal)
    assert np.all(cal_t[:, :regimemap.LEARN_DAYS] == root[None, :regimemap.LEARN_DAYS])
    start = k_cal.copy()
    start[:, :regimemap.LEARN_DAYS] = root[None, :regimemap.LEARN_DAYS]
    l_t = mf_loss(simulate_mf(test, cal_t), obj)
    assert np.all(l_t <= mf_loss(simulate_mf(test, start), obj) + 1e-12)
    # in sample, the common part is fitted on these very scenarios
    assert l_t.mean() >= mf_loss(simulate_mf(test, cal_i), obj).mean() - 1e-9


def test_regime_task_lines_up_with_frontier_task():
    task = {"point": "t", "levers": {"spread": 0.5}, "price": 0.0016, "n_train": 8, "n_test": 4, "reps": 2,
            "seed": 20261205, "rule_reps": [1, 1], "rule_stride": 128}
    a = regimemap.frontier_task(task)
    b = regimemap.learn14_trained_task(task)
    for c in ("static", "learn14"):
        assert a["classes"][c] == b["classes"][c]
    assert a["static_calendar_days"] == b["static_calendar_days"]
    assert set(b["classes"]) == {"static", "learn14", "learn14_trained"}
    assert len(b["root_days"]) <= regimemap.LEARN_DAYS


def test_allocation_prefix_and_continuation():
    setting = allocmap.AllocSetting("traveling_wave", 1.0)
    train, test = allocmap.setting_banks(setting, 6, 3)
    S = test.shape[0]
    obj = PricedInfections(0.04, float(test.population[0].sum()))
    fixed = allocmap.fixed_schedule(train, obj, 3, starts=(1.0,))
    known, _, _ = allocmap.known_schedules(test, obj, fixed, 7, n_random=0, max_sweeps=3)
    learn, l_l = allocmap.learn14_schedules(test, obj, fixed, known, max_sweeps=3)
    prefix_same = allocmap.learn14_prefix(test, obj, fixed, 7, 0, 3)
    assert np.array_equal(prefix_same, learn[0, :allocmap.LEARN_WEEKS])
    again, _ = allocmap.learn14_continue(test, obj, prefix_same, learn, 3)
    assert np.array_equal(again, learn)
    prefix = allocmap.learn14_prefix(train, obj, fixed, 7, 0, 3)
    trained, l_t = allocmap.learn14_continue(test, obj, prefix, known, 3)
    assert np.all(trained[:, :allocmap.LEARN_WEEKS] == prefix[None])
    assert l_t.mean() >= l_l.mean() - 1e-9 and trained.shape == (S,) + fixed.shape


def test_allocation_task_lines_up_with_alloc_task():
    spec = {"regime": "traveling_wave", "capacity_scale": 1.0, "lever": "none"}
    task = {"setting": "t", "spec": spec, "price": 0.04, "n_train": 6, "n_test": 3, "reps": 2, "seed": 20261206,
            "max_sweeps": 3, "known_random_starts": 0, "skip_rules": True, "rule_reps": [1, 1]}
    a = allocmap.alloc_task(task)
    b = allocmap.learn14_trained_task(task)
    for c in ("fixed", "learn14"):
        assert a["classes"][c] == b["classes"][c]
    assert a["schedules"]["fixed"] == b["schedules"]["fixed"]
    assert np.array(b["schedules"]["prefix"]).shape == (allocmap.LEARN_WEEKS, 10)
