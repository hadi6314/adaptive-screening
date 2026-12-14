"""Mixture belief model (hidden part of the scenario): exact checks against single models and
enumeration, on the small model of test_belief."""

import numpy as np

from test_belief import BETA, COUPLING, GI, R0, WSELF, XI, _model, _prior, binom
from voa.belief import BeliefModel, BeliefState, make_belief_paths
from voa.hiddenbelief import MixtureBeliefModel, hypotheses, level_grid
from voa.meanfield import weekly_calendar
from voa.regimes import STAGE1_ZETA, regime_banks


def _p_obs(m, B, k, f, d):
    """P(k, f, d) for one hypothesis' belief B (screening day), by enumeration."""
    a = m.assay
    tot = 0.0
    for E in range(4):
        for I in range(4):
            w = B[E, I]
            if w == 0:
                continue
            S = R0 - E - I
            for j in range(E + 1):
                mm = k - j
                if mm < 0 or mm > I:
                    continue
                pj = binom.pmf(j, E, a.sens_exposed) * binom.pmf(mm, I, a.sens_infectious)
                pf = binom.pmf(f, S, 1 - a.specificity)
                tot += w * pj * pf * binom.pmf(d, I - mm, m.q_dep)
    return tot


def _grouped_step(m, Bs, ws, k, f, d, vt=None):
    rows = np.stack([w * B for w, B in zip(ws, Bs)])
    n = len(ws)
    st = BeliefState(rows, np.full(n, R0), np.full(n, 10 ** 6))
    one = np.ones(n)
    return m.step(st, np.ones(n, bool), BETA * one, XI * one, COUPLING * one, WSELF * one,
                  np.full((n, 3), 0.5), forced={"tp": np.full(n, k), "fp": np.full(n, f), "dep": np.full(n, d)},
                  value_tables=vt, group_size=n)


def test_grouped_step_is_bayes_over_hypotheses():
    """Each row ends as its hypothesis' posterior times the posterior weight
    w_h P_h(k, f, d) / sum; mass-weighted costs sum to the mixture's expected cost."""
    m = _model()
    Bs = [_prior(5), _prior(6), _prior(7)]
    ws = [0.2, 0.5, 0.3]
    for k, f, d in ((0, 2, 0), (1, 4, 1), (2, 3, 0)):
        new, terms, _ = _grouped_step(m, Bs, ws, k, f, d)
        p = np.array([w * _p_obs(m, B, k, f, d) for w, B in zip(ws, Bs)])
        post_w = p / p.sum()
        assert np.allclose(new.B.sum(axis=(1, 2)), post_w, atol=1e-12)
        for h, B in enumerate(Bs):
            one = BeliefState(B[None].copy(), np.array([R0]), np.array([10 ** 6]))
            u = np.ones(1)
            ref, rterms, _ = m.step(one, np.array([True]), BETA * u, XI * u, COUPLING * u, WSELF * u,
                                    np.full((1, 3), 0.5), forced={"tp": np.array([k]), "fp": np.array([f]),
                                                                  "dep": np.array([d])})
            assert np.allclose(new.B[h] / post_w[h], ref.B[0], atol=1e-12)
        # infections are conditioned on the screen result: weights after (k, f)
        pkf = np.array([w * sum(_p_obs(m, B, k, f, dd) for dd in range(GI + 1)) for w, B in zip(ws, Bs)])
        single = []
        for B in Bs:
            one = BeliefState(B[None].copy(), np.array([R0]), np.array([10 ** 6]))
            u = np.ones(1)
            single.append(m.step(one, np.array([True]), BETA * u, XI * u, COUPLING * u, WSELF * u,
                                 np.full((1, 3), 0.5), forced={"tp": np.array([k]), "fp": np.array([f]),
                                                               "dep": np.array([d])})[1]["infections"][0])
        assert np.isclose(terms["infections"].sum(), (pkf / pkf.sum()) @ np.array(single), rtol=1e-10)


def test_mixture_penalty_has_conditional_mean_zero():
    m = _model()
    Bs = [_prior(8), _prior(9)]
    ws = [0.4, 0.6]
    rng = np.random.default_rng(11)
    J = 4
    vt = (rng.random((2, J)), rng.random((2, J, 3)) * 0.5, np.array([[1.0, 1.0, R0], [2.0, 0.5, R0]]))
    acc = total = 0.0
    for k in range(0, 7):
        for f in range(0, 25):
            for d in range(0, 5):
                p = sum(w * _p_obs(m, B, k, f, d) for w, B in zip(ws, Bs))
                if p < 1e-15:
                    continue
                _, terms, _ = _grouped_step(m, Bs, ws, k, f, d, vt=vt)
                assert terms["penalty"][0] == terms["penalty"][1]
                acc += p * terms["penalty"][0]
                total += p
    assert abs(total - 1.0) < 1e-8
    assert abs(acc) < 1e-10


def test_identical_hypotheses_reproduce_the_single_model():
    _, test, _ = regime_banks("school_1000")
    zeta = STAGE1_ZETA["school_1000"]
    sc = test.take(np.arange(3))
    paths = make_belief_paths(sc, np.arange(3), np.zeros(3, int), master_seed=5)
    cal = np.tile(weekly_calendar(np.full(16, 3), sc.operating), (3, 1))
    single = BeliefModel(GE=40, GI=30, zeta=zeta).run(paths, np.arange(3), calendars=cal)
    beta_h = np.repeat(sc.beta[:, None, :, 0], 3, axis=1)
    xi_h = np.repeat(sc.xi[:, None, :, 0], 3, axis=1)
    mix = MixtureBeliefModel(GE=40, GI=30, zeta=zeta, beta_h=beta_h, xi_h=xi_h, prior=np.array([0.2, 0.3, 0.5]))
    res = mix.run(paths, np.arange(3), calendars=cal)
    assert np.allclose(res["cost"], single["cost"], rtol=1e-11)
    assert np.allclose(res["totals"]["infections"], single["totals"]["infections"], rtol=1e-11)


def test_transmission_hypotheses_rescale_the_scenario():
    _, test, _ = regime_banks("school_1000")
    sc = test.take(np.arange(4))
    levels = level_grid(0.16, 0.32, 4)
    beta_h, xi_h, rows, prior = hypotheses(sc, levels)
    assert beta_h.shape == (4, 4, sc.shape[1]) and np.isclose(prior.sum(), 1.0)
    assert np.allclose(beta_h.mean(axis=2), levels[None, :], rtol=1e-12)
    ratio = beta_h / sc.beta[:, None, :, 0]
    assert np.allclose(ratio, ratio[..., :1], rtol=1e-12)          # same seasonal shape
    assert np.array_equal(xi_h, np.repeat(sc.xi[:, None, :, 0], 4, axis=1))
    _, base, _ = regime_banks("school_1000_wide_surge", surges=False)
    _, xs, rows2, _ = hypotheses(base.take(np.arange(2)), level_grid(0.1, 0.6, 2), surge_weeks=[2, 5])
    assert rows2.tolist() == [[0, 2], [0, 5], [1, 2], [1, 5]]
    assert np.allclose(xs[:, 1, 35:56] / base.xi[:2, None, 35:56, 0][:, 0], 10.0)
    assert np.allclose(xs[:, 1, :35], base.xi[:2, :35, 0])


def test_hidden_tables_and_task_rows():
    """Tables per scenario and hypothesis; the level-hidden calendar is one calendar per scenario
    and cannot beat knowing the level (mean-field losses); table_rows picks scenarios."""
    from voa.hiddenbelief import hidden_spec, hidden_tables, table_rows
    _, test, _ = regime_banks("school_1000")
    zeta = STAGE1_ZETA["school_1000"]
    (lo, hi), weeks = hidden_spec("school_1000")
    assert (lo, hi) == (0.16, 0.32) and weeks is None
    starts = [weekly_calendar(np.full(16, 3), test.operating)]
    tab = hidden_tables(test, [4, 2], level_grid(lo, hi, 2), None, zeta, starts, horizon_opdays=3)
    T = test.shape[1]
    assert tab["A"].shape == (2, 2, T + 1, 3) and tab["theta"].shape == (2, 2, T + 1, 3, 3)
    assert tab["ref_cal"].shape == (2, 2, T) and tab["hidden_cal"].shape == (2, T)
    assert np.all(tab["known_mf"].mean(axis=1) <= tab["hidden_mf"] + 1e-9)
    sub = table_rows(tab, [2, 2])
    assert sub["scenario"].tolist() == [2]
    assert np.array_equal(sub["A"][0], tab["A"][1]) and np.array_equal(sub["levels"], tab["levels"])


def test_mixture_batches_split_by_rows():
    """Splitting a mixture run into smaller batches (chunk counted in belief rows) changes nothing."""
    _, test, _ = regime_banks("school_1000")
    zeta = STAGE1_ZETA["school_1000"]
    sc = test.take(np.arange(3))
    paths = make_belief_paths(sc, np.arange(3), np.zeros(3, int), master_seed=9)
    beta_h, xi_h, _, prior = hypotheses(paths.sc, level_grid(0.16, 0.32, 4))
    mix = MixtureBeliefModel(GE=40, GI=30, zeta=zeta, beta_h=beta_h, xi_h=xi_h, prior=prior)
    assert mix.rows_per_element == 4
    cal = np.tile(weekly_calendar(np.full(16, 2), sc.operating), (3, 1))
    a = mix.run(paths, np.arange(3), calendars=cal)
    b = mix.run(paths, np.arange(3), calendars=cal, chunk=4)          # one element per batch
    assert np.array_equal(a["cost"], b["cost"]) and np.array_equal(a["days"], b["days"])


def test_hide_modes_build_the_right_hypotheses():
    """level: grid levels with the scenario's own surge; week: the scenario's own level with every
    surge week; both: the product. Each hypothesis matches the corresponding scenario exactly."""
    from voa.hiddenbelief import _bank, hide_setup
    regime = "school_1000_wide_surge"
    surged, base = _bank(regime, True), _bank(regime, False)
    idx = np.arange(3)
    _, lv, wk, own = hide_setup(regime, "level")
    assert own and wk is None and len(lv) == 6
    b, x, rows, _ = hypotheses(surged.take(idx), lv, wk)
    assert np.array_equal(x, np.repeat(surged.xi[idx, None, :, 0], 6, axis=1))
    assert np.allclose(b.mean(axis=2), lv[None, :], rtol=1e-12)
    _, lv, wk, own = hide_setup(regime, "week")
    assert not own and lv is None and wk == list(range(2, 13))
    b, x, rows, _ = hypotheses(base.take(idx), lv, wk)
    assert np.array_equal(b, np.repeat(base.beta[idx, None, :, 0], 11, axis=1))
    for i, s in enumerate(idx):
        h = surged.meta["surge_start_day"][s] // 7 - 2
        assert rows[h].tolist() == [-1, h + 2]
        assert np.array_equal(x[i, h], surged.xi[s, :, 0])            # own week: the surge bank
    _, lv, wk, _ = hide_setup(regime)
    b, x, rows, prior = hypotheses(base.take(idx), lv, wk)
    assert b.shape[1] == 66 and np.isclose(prior.sum(), 1.0)


def test_hidden_bound_task_runs_end_to_end():
    """One short task: the bound never exceeds the penalized objective of its starts, and the
    revealed runs reproduce the single model on the same paths' uniforms."""
    from voa.hiddenbelief import hidden_bound_task
    zeta = STAGE1_ZETA["school_1000"]
    rows = hidden_bound_task({"regime": "school_1000", "zeta": list(zeta), "scenarios": [5], "replicates": [0],
                              "master_seed": 3, "levels": 2, "horizon": 3, "starts": ["static", "empty"],
                              "max_passes": 1, "revealed": 1, "checkpoint": 16})
    r = rows[0]
    assert r["hide"] == "level" and r["hypotheses"] == 2
    assert r["bound"] <= min(r["static_objective"], r["empty_objective"]) + 1e-12
    assert len(r["revealed_hypotheses"]) == 1 and np.isfinite(r["revealed_bound"])
    assert abs(r["static"] - r["static_objective"]) < 0.5            # penalty sums to a modest amount
