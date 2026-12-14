"""Part 3's reading of a class at a spend: mixtures fixed on one bank, scored on another.

The registered comparison (``voa.rl.compare``) reads every class on the lower convex hull of its
policies' averages over Stage 1's test scenarios, and recomputes the hulls in every resample: the
mixture between two prices that a class plays at a spend is chosen on the scenarios that score it.
Part 3 of the pre-registration fixes each mixture on Stage 1's test bank (the "fit" bank) and
scores it on the fresh bank (the "score" bank), where nothing is chosen:

- at spend b, the class's hull on the fit bank mixes two of its policies, k1 and k2 (k1 = k2 at a
  hull point), with weight ``phi`` on k2, and its slope there is ``slope`` (change in infections
  per person per extra test: negative where testing more averts infections);
- on the score bank the class plays the same policies with the same weight. Its average spend T
  differs from b by sampling, and its infections are moved to b along the fit bank's segment:
  I_b = I + slope * (b - T), that is, priced at the segment's local price;
- uncertainty: resamples of the score bank's scenarios, the same for every class, with the
  mixtures, slopes and spends held fixed.

Read on the fit bank itself, I_b is the hull's value at b, the registered estimate, to the last bit
but for rounding. Pure NumPy: needs no PyTorch.

With ``voa.regimemap.budget_frontier()`` (``VOA_FRONTIER=budget``) the fit bank's frontier is the one
of the manuscript's Equation (2), the fewest infections at an average spend of at most b: a spend
beyond a class's fewest infections is slack, so the class plays that policy alone and its slope, the
budget's price, is 0. At a hull point the move then takes the slope on its own side (``move_slope``):
up the frontier when the class spent less than b on the score bank, down it when it spent more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import regimemap as _rm
from ..regimemap import lower_hull

FRESH_BOOT_SEED = 20261213  # Part 3's resamples of the fresh scenarios
N_BOOT = 2000


@dataclass(frozen=True)
class Mixture:
    """Two policies (indices into the class's policies), the weight on the second, the slope of the
    fit bank's hull there (infections per person per test), and the spend it was fixed at. At a hull
    point, where the hull has a kink, ``slope`` is the slope of the segment below it (above it at the
    first point) and ``slope_right`` the slope on the other side: of the segment above it, 0 where the
    frontier of Equation (2) is flat beyond it, NaN where the registered hull ends. Between two hull
    points the two slopes are the same."""

    k1: int
    k2: int
    phi: float
    slope: float
    spend: float
    slope_right: float = float("nan")


def mixture(inf, tests, b) -> Mixture | None:
    """The mixture a class plays at spend ``b`` on the bank where ``inf`` and ``tests`` (arrays
    (P, S), or the policies' averages (P,)) were scored: the two hull points around b and the weight
    on the upper one; at a hull point, that policy alone, with the slope of the segment below it (of
    the one above it at the first point). None where the hull does not reach b. With
    ``voa.regimemap.budget_frontier()``, the hull is the frontier of Equation (2): beyond its fewest
    infections the budget is slack, and the class plays that policy alone with slope 0."""
    inf, tests = np.asarray(inf, float), np.asarray(tests, float)
    x, y = (tests.mean(axis=1), inf.mean(axis=1)) if tests.ndim == 2 else (tests, inf)
    budget = _rm.budget_frontier()
    h = _rm.budget_hull(x, y) if budget else lower_hull(x, y)
    xh, yh = x[h], y[h]
    b = float(b)
    end = 0.0 if budget else float("nan")  # the slope beyond the last hull point
    if not (np.isfinite(b) and xh[0] <= b and (budget or b <= xh[-1])):
        return None
    if budget and b > xh[-1]:  # slack: the fewest infections cost less than the budget
        return Mixture(int(h[-1]), int(h[-1]), 0.0, 0.0, b, 0.0)
    if h.size == 1:
        return Mixture(int(h[0]), int(h[0]), 0.0, 0.0, b, end)
    j = int(np.searchsorted(xh, b))  # first hull point at or above b
    if j == 0:  # b is the first hull point
        up = float((yh[1] - yh[0]) / (xh[1] - xh[0]))
        return Mixture(int(h[0]), int(h[1]), 0.0, up, b, up)
    slope = float((yh[j] - yh[j - 1]) / (xh[j] - xh[j - 1]))
    if xh[j] == b:
        right = float((yh[j + 1] - yh[j]) / (xh[j + 1] - xh[j])) if j + 1 < h.size else end
        return Mixture(int(h[j]), int(h[j]), 0.0, slope, b, right)
    return Mixture(int(h[j - 1]), int(h[j]), float((b - xh[j - 1]) / (xh[j] - xh[j - 1])), slope, b, slope)


def play(m: Mixture, inf, tests):
    """Per-scenario (infections, tests) per person of the mixture on a bank: arrays (S,)."""
    inf, tests = np.asarray(inf, float), np.asarray(tests, float)
    w1, w2 = 1.0 - m.phi, m.phi
    return w1 * inf[m.k1] + w2 * inf[m.k2], w1 * tests[m.k1] + w2 * tests[m.k2]


def move_slope(m: Mixture, T: float) -> float:
    """The slope that moves a mixture's infections from its spend T on the score bank to the spend
    it was fixed at. As registered, the slope of the segment below at a hull point. With
    ``voa.regimemap.budget_frontier()``, the slope on the side of the move: reaching a larger spend
    means mixing in the next policy up the frontier (``slope_right``: 0 beyond the fewest
    infections, where no budget buys anything), a smaller one the next policy down (``slope``).
    Between two hull points the two are the same."""
    if _rm.budget_frontier() and m.spend > T and np.isfinite(m.slope_right):
        return m.slope_right
    return m.slope


def read(m: Mixture | None, inf, tests, ix=None) -> tuple:
    """(infections moved to the spend, average spend before the move) on the scenarios ``ix`` (all
    by default); (NaN, NaN) without a mixture."""
    if m is None:
        return float("nan"), float("nan")
    i, t = play(m, inf, tests)
    if ix is not None:
        i, t = i[ix], t[ix]
    T = float(t.mean())
    return float(i.mean()) + move_slope(m, T) * (m.spend - T), T


def full_spend(fit: dict, names) -> float:
    """The "full budget" of the registered comparison: the largest spend that every one of the named
    classes reaches on the fit bank."""
    return min(float(np.asarray(fit[c][1], float).mean(axis=1).max()) for c in names)


def _quantities(vals: dict, ref: str, ceiling: str, pairs) -> dict:
    """As ``voa.rl.compare._quantities`` at one spend: each class's infections per 1,000, its gain
    over ``ref`` and share of the ceiling, and each pair's lead (positive: the first does better)."""
    q = {}
    ceil = vals[ref] - vals[ceiling] if ref in vals and ceiling in vals else float("nan")
    for c, v in vals.items():
        q[f"{c}_infections_per_1000"] = 1000 * v
        if c != ref and ref in vals:
            q[f"{c}_gain_over_{ref}_per_1000"] = 1000 * (vals[ref] - v)
            q[f"{c}_share_of_ceiling"] = (vals[ref] - v) / ceil if ceil != 0 else float("nan")
    for a, b in pairs:
        q[f"{a}_ahead_of_{b}_per_1000"] = 1000 * (vals[b] - vals[a]) if a in vals and b in vals else float("nan")
    return q


def compare_frozen(fit: dict, score: dict, spends, ref: str = "fixed", ceiling: str = "known", pairs=(),
                   n_boot: int = N_BOOT, seed: int = FRESH_BOOT_SEED, coverage: float = 0.95) -> list:
    """Every class at every spend, mixtures fixed on the fit bank and scored on the score bank, with
    the score bank's scenarios resampled. ``fit`` and ``score``: {class: (inf, tests)}, arrays (P, S)
    with the same P policies in the same order on both banks (S may differ between banks; within a
    bank every class has the same scenarios). ``spends``: tests per person (numbers). Returns one
    dict per spend: the spend, each quantity of ``_quantities`` with its 95% interval (``_lo95``,
    ``_hi95``; none where fewer than ``coverage`` of the resamples give a finite value), and per
    class its mixture (``mix_<class>``: k1, k2, phi, slope), its average spend on the score bank and
    the move to the spend (per 1,000)."""
    fit = {c: (np.asarray(i, float), np.asarray(t, float)) for c, (i, t) in fit.items()}
    score = {c: (np.asarray(i, float), np.asarray(t, float)) for c, (i, t) in score.items()}
    if set(fit) != set(score):
        raise ValueError("fit and score need the same classes")
    for c in fit:
        if fit[c][0].shape[0] != score[c][0].shape[0]:
            raise ValueError(f"class {c}: {fit[c][0].shape[0]} policies fitted, {score[c][0].shape[0]} scored")
    S = {v[0].shape[1] for v in score.values()}
    if len(S) != 1:
        raise ValueError("every class needs the same scenarios on the score bank")
    S = S.pop()
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, S, S) for _ in range(n_boot)]
    rows = []
    for b in spends:
        b = float(b)
        mixes = {c: mixture(*fit[c], b) for c in fit}
        est, spent = {}, {}
        for c, m in mixes.items():
            est[c], spent[c] = read(m, *score[c])
        q = _quantities(est, ref, ceiling, pairs)
        boot = {k: np.empty(n_boot) for k in q}
        for r, ix in enumerate(draws):
            bq = _quantities({c: read(m, *score[c], ix)[0] for c, m in mixes.items()}, ref, ceiling, pairs)
            for k, v in bq.items():
                boot[k][r] = v
        row = {"spend": b, "tests_per_person": b}
        for k, v in q.items():
            ok = np.isfinite(boot[k])
            row[k] = float(v)
            if np.isfinite(v) and ok.mean() >= coverage:
                row[f"{k}_lo95"], row[f"{k}_hi95"] = (float(x) for x in np.quantile(boot[k][ok], [0.025, 0.975]))
            else:
                row[f"{k}_lo95"] = row[f"{k}_hi95"] = float("nan")
        for c, m in mixes.items():
            row[f"mix_{c}"] = "" if m is None else f"{m.k1},{m.k2},{m.phi:.6g},{m.slope:.6g}"
            row[f"{c}_scored_tests_per_person"] = spent[c]
            row[f"{c}_move_per_1000"] = (float("nan") if m is None
                                         else 1000 * move_slope(m, spent[c]) * (b - spent[c]))
            if _rm.budget_frontier():  # at a kink: the slope above, and the move with the slope below throughout
                row[f"{c}_slope_right"] = float("nan") if m is None else m.slope_right
                row[f"{c}_move_slope_below_per_1000"] = (float("nan") if m is None
                                                         else 1000 * m.slope * (b - spent[c]))
        rows.append(row)
    return rows


def verdict(est: float, lo: float, hi: float) -> str:
    """The pre-registered wording of a difference (positive: the first class does better)."""
    if not np.isfinite(est):
        return "not made"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    if lo > 0:
        return "ahead"
    if hi < 0:
        return "behind"
    return "no clear difference"
