"""Belief-state model: exact one-day Bayes updates against brute-force enumeration.

The hidden state is (E, I) with susceptibles S = R - E - I on the roster R. One day:
screen (j of E and m of I detected, f false positives among S), then from the post-screen
state, departures d ~ Bin(I_p, q), progression e ~ Bin(E_p, pE) and new infections
Bin(S - f, p(I_p / pool)) with pool = R - j - m - f. The observations are k = j + m, f and d.
"""

import sys
from functools import lru_cache
from math import comb
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from voa.belief import (BeliefModel, BeliefState, binom_pmf, binom_pmf_kfirst, LUCK_FIELDS)
from voa.fastsim import Assay, _competing

GE, GI = 16, 8


class binom:  # exact binomial pmf for small integer arguments (enumeration only)
    @staticmethod
    @lru_cache(maxsize=None)
    def pmf(k, n, p):
        k, n = int(k), int(n)
        if k < 0 or k > n:
            return 0.0
        return comb(n, k) * p ** k * (1.0 - p) ** (n - k)


R0 = 40
BETA, XI, COUPLING, WSELF = 0.10, 0.001, 0.4, 1.3


def _model():
    return BeliefModel(GE=GE, GI=GI, assay=Assay(specificity=0.9), zeta=(1.0, 1.0, 1.0))


def _prior(seed=0):
    rng = np.random.default_rng(seed)
    B = np.zeros((GE + 1, GI + 1))
    B[:4, :4] = rng.random((4, 4))
    return B / B.sum()


def _p_inf(m, ip, pool):
    prev = ip / pool
    lam = BETA * ((1 - COUPLING) * prev + COUPLING * WSELF * prev)
    a, b = _competing(np.array(lam), np.array(XI))
    return float(a + b)


def _brute(m: BeliefModel, B, screen, k_obs, f_obs, d_obs):
    """Joint probability of the observations and the next-day posterior, by enumeration."""
    a = m.assay
    q = m.q_dep
    pE = m.pE
    post_next = np.zeros_like(B)
    post_screen = np.zeros_like(B)          # P(E_p, I_p, k, f)
    p_kf = 0.0
    exp_inf_num = 0.0
    for E in range(4):
        for I in range(4):
            w = B[E, I]
            if w == 0:
                continue
            S = R0 - E - I
            for j in range(E + 1):
                for mm in range(I + 1):
                    if screen:
                        if j + mm != k_obs:
                            continue
                        pj = binom.pmf(j, E, a.sens_exposed) * binom.pmf(mm, I, a.sens_infectious)
                        pf = binom.pmf(f_obs, S, 1 - a.specificity)
                        f = f_obs
                    else:
                        if j or mm:
                            continue
                        pj, pf, f = 1.0, 1.0, 0
                    wt = w * pj * pf
                    if wt == 0:
                        continue
                    Ep, Ip = E - j, I - mm
                    pool = R0 - j - mm - f
                    p_kf += wt
                    post_screen[Ep, Ip] += wt
                    pinf = _p_inf(None, Ip, pool)
                    exp_inf_num += wt * (S - f) * pinf
                    pd = binom.pmf(d_obs, Ip, q)
                    if pd == 0:
                        continue
                    for e in range(Ep + 1):
                        pe = binom.pmf(e, Ep, pE)
                        for nn in range(0, 13):
                            pn = binom.pmf(nn, S - f, pinf)
                            post_next[Ep - e + nn, Ip - d_obs + e] += wt * pd * pe * pn
    return post_next / post_next.sum(), post_screen / p_kf, exp_inf_num / p_kf


def _step(m, B, screen, k, f, d):
    st = BeliefState(B[None].copy(), np.array([R0]), np.array([10 ** 6]))
    one = np.ones(1)
    return m.step(st, np.array([screen]), BETA * one, XI * one, COUPLING * one, WSELF * one,
                  np.full((1, 3), 0.5), forced={"tp": np.array([k]), "fp": np.array([f]), "dep": np.array([d])})


def test_binomial_tables_agree():
    n = np.array([[0.0, 3.0, 40.0], [7.0, 1000.0, 12.0]])
    p = np.array([0.0, 0.2, 0.003])
    a = binom_pmf(n, p, 9)
    b = binom_pmf_kfirst(n, p, 9)
    assert np.allclose(np.moveaxis(b, 0, -1), a, rtol=1e-12, atol=1e-300)
    ref = np.array([binom.pmf(k, 40, 0.003) for k in range(10)])
    assert np.allclose(a[0, 2], ref, rtol=1e-10)


def test_screening_day_matches_enumeration():
    m = _model()
    B = _prior(1)
    for k, f, d in ((0, 2, 0), (1, 4, 1), (2, 3, 0)):
        new, terms, ob = _step(m, B, True, k, f, d)
        ref_next, ref_post, ref_inf = _brute(m, B, True, k, f, d)
        assert np.allclose(new.B[0], ref_next, atol=1e-12), (k, f, d)
        assert np.isclose(terms["infections"][0], ref_inf, rtol=1e-10)
        Eg, Ig = np.arange(GE + 1)[:, None], np.arange(GI + 1)[None, :]
        assert np.isclose(terms["means"][0, 0], (ref_post * Eg).sum(), rtol=1e-10)
        assert np.isclose(terms["means"][0, 1], (ref_post * Ig).sum(), rtol=1e-10)
        assert new.R[0] == R0 - k - d
        assert terms["overflow"][0] < 1e-12


def test_quiet_day_matches_enumeration():
    m = _model()
    B = _prior(2)
    for d in (0, 1, 2):
        new, terms, ob = _step(m, B, False, 0, 0, d)
        ref_next, _, ref_inf = _brute(m, B, False, 0, 0, d)
        assert np.allclose(new.B[0], ref_next, atol=1e-12), d
        assert np.isclose(terms["infections"][0], ref_inf, rtol=1e-10)


def test_surprises_have_conditional_mean_zero():
    """Average the surprises over all observations, weighted by their predictive probability."""
    m = _model()
    B = _prior(3)
    a = m.assay
    for screen in (True, False):
        acc = np.zeros(len(LUCK_FIELDS))
        total = 0.0
        ks = range(0, 7) if screen else (0,)
        fs = range(0, 25) if screen else (0,)
        for k in ks:
            for f in fs:
                # P(k, f) by enumeration
                pkf = 0.0
                for E in range(4):
                    for I in range(4):
                        S = R0 - E - I
                        if screen:
                            pk = sum(binom.pmf(j, E, a.sens_exposed) * binom.pmf(k - j, I, a.sens_infectious)
                                     for j in range(0, min(k, E) + 1) if k - j <= I)
                            pkf += B[E, I] * pk * binom.pmf(f, S, 1 - a.specificity)
                        else:
                            pkf += B[E, I]
                if pkf < 1e-14:
                    continue
                _, terms0, _ = _step(m, B, screen, k, f, 0)
                mpI = terms0["means"][0, 1]
                for d in range(0, 5):
                    pd = sum(binom.pmf(d, i, m.q_dep) * p for i, p in enumerate(_post_I(m, B, screen, k, f)))
                    if pd < 1e-15:
                        continue
                    _, terms, _ = _step(m, B, screen, k, f, d)
                    acc += pkf * pd * terms["luck"][0]
                    total += pkf * pd
        assert abs(total - 1.0) < 1e-8
        assert np.all(np.abs(acc) < 1e-9), dict(zip(LUCK_FIELDS, acc))


def _post_I(m, B, screen, k, f):
    """Posterior pmf of I after the screen observation (for the departure predictive)."""
    _, post, _ = _brute(m, B, screen, k, f, 0)
    return post.sum(axis=0)


def test_continuation_penalty_has_conditional_mean_zero():
    """The step's continuation penalty, averaged over every (k, f, d) with its predictive weight."""
    m = _model()
    B = _prior(4)
    a = m.assay
    rng = np.random.default_rng(7)
    J = 4
    vt = (rng.random((1, J)), rng.random((1, J, 3)) * 0.5, np.array([[1.0, 1.0, R0]]))
    for screen in (True, False):
        acc, total, n_out = 0.0, 0.0, 0
        for k in (range(0, 7) if screen else (0,)):
            for f in (range(0, 25) if screen else (0,)):
                pkf = 0.0
                for E in range(4):
                    for I in range(4):
                        S = R0 - E - I
                        if screen:
                            pk = sum(binom.pmf(j, E, a.sens_exposed) * binom.pmf(k - j, I, a.sens_infectious)
                                     for j in range(0, min(k, E) + 1) if k - j <= I)
                            pkf += B[E, I] * pk * binom.pmf(f, S, 1 - a.specificity)
                        else:
                            pkf += B[E, I]
                if pkf < 1e-14:
                    continue
                postI = _post_I(m, B, screen, k, f)
                for d in range(0, 5):
                    pd = sum(binom.pmf(d, i, m.q_dep) * p for i, p in enumerate(postI))
                    if pd < 1e-15:
                        continue
                    st = BeliefState(B[None].copy(), np.array([R0]), np.array([10 ** 6]))
                    one = np.ones(1)
                    _, terms, _ = m.step(st, np.array([screen]), BETA * one, XI * one, COUPLING * one,
                                         WSELF * one, np.full((1, 3), 0.5),
                                         forced={"tp": np.array([k]), "fp": np.array([f]), "dep": np.array([d])},
                                         value_tables=vt)
                    acc += pkf * pd * terms["penalty"][0]
                    total += pkf * pd
                    n_out += 1
        assert abs(total - 1.0) < 1e-8
        assert n_out > 1
        assert abs(acc) < 1e-10, (screen, acc)


def test_continuation_penalty_is_a_function_of_true_positives_and_departures():
    """What the penalty is (third pre-submission review, 13 December 2026): it values the next day at the
    observed true positives k and departures d, with the expected number of false positives in the
    transmission pool, and subtracts its expectation over (k, d). A realized false positive moves the
    posterior, so the continuation valued at the full posterior would move with it; the implemented
    penalty does not. It is still a valid penalty: its conditional mean is zero (the test above).
    The study's assay, the enumeration prior, a roster of 40 and the affine continuation E_b[E]."""
    m = BeliefModel(GE=GE, GI=GI, assay=Assay())
    B = _prior(4)
    one = np.ones(1)
    vt = (np.zeros((1, 1)), np.array([[[1.0, 0.0, 0.0]]]), np.zeros((1, 3)))
    post, pen = [], []
    for f in (0, 1):
        st = BeliefState(B[None].copy(), np.array([R0]), np.array([10 ** 6]))
        new, terms, _ = m.step(st, np.array([True]), 0.1 * one, 0.001 * one, 0 * one, one, np.full((1, 3), 0.5),
                               forced={"tp": np.array([1]), "fp": np.array([f]), "dep": np.array([0])},
                               value_tables=vt)
        post.append(float((new.B * np.arange(GE + 1)[None, :, None]).sum()))
        pen.append(float(terms["penalty"][0]))
    assert abs(post[0] - 0.8695968) < 1e-6 and abs(post[1] - 0.8479478) < 1e-6   # the posterior moves
    assert pen[0] == pen[1]                                                         # the penalty does not
    assert abs(pen[0] - 0.0440635) < 1e-6
