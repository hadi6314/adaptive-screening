"""Stage 2's comparison at equal spend: learned policies against Stage 1's classes on the same test
scenarios, read along each class's frontier as Stage 1 read its classes.

A class is a set of policies, each with per-scenario infections and tests per person on the test bank
(arrays (P, S): P policies, S scenarios). Its frontier is the lower convex hull of the policies'
average (tests, infections) points; at a spend between two hull points, the class mixes the two
policies across seasons (``regimemap.at_spend``). Every class is read at the same spends, which may
include "full": the largest spend that every class reaches. Uncertainty is Stage 1's: 2,000
resamples of the test scenarios, the same resample for every class, with every frontier (and the
full spend) recomputed in each resample; a quantity gets a 95% interval only where at least 95% of
the resamples can compute it.

The learned class holds one policy per price: of the seeds trained at that price, the one with the
lowest priced loss on the validation bank, scored with 16 replicates after training (a bank that
chose checkpoints, never the test bank). Pure NumPy: needs no PyTorch.

With ``regimemap.budget_frontier()`` (``VOA_FRONTIER=budget``) every frontier is read as the
manuscript's Equation (2) defines it, the fewest infections at an average spend of at most the spend
(``regimemap.at_most``); "full" keeps its registered value.
"""

from __future__ import annotations

import numpy as np

from .. import regimemap as _rm
from ..regimemap import at_spend, lower_hull

BOOT_SEED = 20261207
N_BOOT = 2000


def valid_loss(r: dict) -> float:
    """Priced loss per person of one trained policy on the validation bank (16 replicates)."""
    inf = np.asarray(r["valid"]["sim_inf"], float)
    tests = np.asarray(r["valid"]["sim_tests"], float)
    return float(np.mean(inf + float(r["price"]) * tests))


def test_loss(r: dict) -> float:
    inf = np.asarray(r["test"]["sim_inf"], float)
    tests = np.asarray(r["test"]["sim_tests"], float)
    return float(np.mean(inf + float(r["price"]) * tests))


def select_by_validation(results, setting: str, oracle: bool = False, seed=None):
    """One policy per price for ``setting``: the seed with the lowest validation priced loss (ties:
    the lowest seed), or only the given ``seed``. Returns the chosen results by increasing price."""
    by = {}
    for r in results:
        if r["setting"] != setting or bool(r["oracle"]) != oracle:
            continue
        if seed is not None and int(r["seed"]) != int(seed):
            continue
        p, v = float(r["price"]), valid_loss(r)
        if p not in by or (v, int(r["seed"])) < (by[p][0], int(by[p][1]["seed"])):
            by[p] = (v, r)
    return [by[p][1] for p in sorted(by)]


def class_arrays(results) -> tuple:
    """(infections, tests) per person on the test bank, arrays (P, S), of a list of results."""
    return (np.array([r["test"]["sim_inf"] for r in results], float),
            np.array([r["test"]["sim_tests"] for r in results], float))


def _means(classes: dict, ix) -> dict:
    """Each class's average (infections, tests) per policy over the scenarios ``ix``. Every reading
    of a frontier goes through here, so spends and frontier points agree to the last bit."""
    return {c: (inf[:, ix].mean(axis=1), tests[:, ix].mean(axis=1)) for c, (inf, tests) in classes.items()}


def read_at(classes: dict, ix, spends, means: dict | None = None) -> tuple:
    """Each class's infections per person at each spend on the scenarios ``ix`` (NaN outside its
    frontier). ``spends``: tests per person, or "full" for the largest spend every class reaches.
    Returns ({class: (n,) array}, (n,) spends)."""
    means = _means(classes, ix) if means is None else means
    full = min(float(t.max()) for _, t in means.values())
    xs = np.array([full if s == "full" else float(s) for s in spends], float)
    return {c: at_spend(t, i, xs) for c, (i, t) in means.items()}, xs


def hull_gap(inf, tests, x0) -> float:
    """Tests per person between the two frontier points that a class mixes at spend x0 (0 at a point;
    NaN outside the frontier). ``inf`` and ``tests``: arrays (P, S), or the policies' averages (P,)."""
    inf, tests = np.asarray(inf, float), np.asarray(tests, float)
    x, y = (tests.mean(axis=1), inf.mean(axis=1)) if tests.ndim == 2 else (tests, inf)
    h = _rm.frontier_hull(x, y)
    xh = x[h]
    if _rm.budget_frontier() and xh[0] <= x0 and x0 >= xh[-1]:
        return 0.0  # at or beyond the fewest infections: that policy alone
    if not (xh[0] <= x0 <= xh[-1]):
        return float("nan")
    j = int(np.searchsorted(xh, x0))
    if j < xh.size and xh[j] == x0:
        return 0.0
    return float(xh[j] - xh[j - 1])


def _quantities(vals: dict, xs, ref: str, ceiling: str, pairs) -> dict:
    """Per spend: tests, each class's infections per 1,000, each class's gain over ``ref`` per 1,000
    and share of the ceiling, and for each pair (a, b) how many more infections per 1,000 b leaves
    than a (positive: a does better)."""
    q = {"tests_per_person": xs}
    ceil = vals[ref] - vals[ceiling]
    for c, v in vals.items():
        q[f"{c}_infections_per_1000"] = 1000 * v
        if c != ref:
            q[f"{c}_gain_over_{ref}_per_1000"] = 1000 * (vals[ref] - v)
            with np.errstate(divide="ignore", invalid="ignore"):
                q[f"{c}_share_of_ceiling"] = (vals[ref] - v) / ceil
    for a, b in pairs:
        q[f"{a}_ahead_of_{b}_per_1000"] = 1000 * (vals[b] - vals[a])
    return q


def compare(classes: dict, spends, ref: str = "fixed", ceiling: str = "known", pairs=(), n_boot: int = N_BOOT,
            seed: int = BOOT_SEED, coverage: float = 0.95) -> list:
    """Every class at every spend, with the paired scenario bootstrap. ``classes``: {name: (inf,
    tests)}, arrays (P, S) on the same S scenarios. Returns one dict per spend: the spend's label,
    then for each quantity of ``_quantities`` its estimate and 95% interval (keys ``name``,
    ``name_lo95``, ``name_hi95``), and each class's frontier gap at the spend (``hull_gap_<class>``)."""
    classes = {c: (np.asarray(i, float), np.asarray(t, float)) for c, (i, t) in classes.items()}
    S = {v[0].shape[1] for v in classes.values()}
    if len(S) != 1 or any(i.shape != t.shape for i, t in classes.values()):
        raise ValueError("every class needs (P, S) infections and tests on the same S scenarios")
    S = S.pop()
    full_means = _means(classes, np.arange(S))
    vals, xs = read_at(classes, np.arange(S), spends, full_means)
    est = _quantities(vals, xs, ref, ceiling, pairs)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in est}
    for _ in range(n_boot):
        bv, bx = read_at(classes, rng.integers(0, S, S), spends)
        for k, v in _quantities(bv, bx, ref, ceiling, pairs).items():
            boot[k].append(v)
    rows = []
    for j, s in enumerate(spends):
        row = {"spend": s if s == "full" else float(s)}
        for k, v in est.items():
            b = np.array([x[j] for x in boot[k]], float)
            ok = np.isfinite(b)
            row[k] = float(v[j])
            if ok.mean() >= coverage and np.isfinite(v[j]):
                row[f"{k}_lo95"], row[f"{k}_hi95"] = (float(x) for x in np.quantile(b[ok], [0.025, 0.975]))
            else:
                row[f"{k}_lo95"] = row[f"{k}_hi95"] = float("nan")
        for c, (mi, mt) in full_means.items():
            row[f"hull_gap_{c}"] = hull_gap(mi, mt, xs[j])
        rows.append(row)
    return rows


def at_own_spend(point: tuple, classes: dict, ref: str = "fixed", ceiling: str = "known", n_boot: int = N_BOOT,
                 seed: int = BOOT_SEED, coverage: float = 0.95) -> dict:
    """One policy (``point``: per-scenario infections and tests, arrays (S,)) at its own average
    spend, against every class's frontier there, with the same bootstrap (the spend resampled with
    the scenarios). Used for the oracle check and for single policies."""
    inf, tests = (np.asarray(a, float) for a in point)
    S = inf.size
    classes = {c: (np.asarray(i, float), np.asarray(t, float)) for c, (i, t) in classes.items()}

    def one(ix):
        x0 = tests[ix].mean()
        vals = {c: float(at_spend(t[:, ix].mean(axis=1), i[:, ix].mean(axis=1), x0)) for c, (i, t) in classes.items()}
        y = inf[ix].mean()
        q = {"tests_per_person": x0, "infections_per_1000": 1000 * y,
             "gain_over_ref_per_1000": 1000 * (vals[ref] - y), "ceiling_per_1000": 1000 * (vals[ref] - vals[ceiling])}
        q["share_of_ceiling"] = q["gain_over_ref_per_1000"] / q["ceiling_per_1000"] if q["ceiling_per_1000"] else np.nan
        for c, v in vals.items():
            q[f"ahead_of_{c}_per_1000"] = 1000 * (v - y)
        return q

    est = one(np.arange(S))
    rng = np.random.default_rng(seed)
    boots = [one(rng.integers(0, S, S)) for _ in range(n_boot)]
    out = {}
    for k, v in est.items():
        b = np.array([x[k] for x in boots], float)
        ok = np.isfinite(b)
        out[k] = float(v)
        if ok.mean() >= coverage and np.isfinite(v):
            out[f"{k}_lo95"], out[f"{k}_hi95"] = (float(x) for x in np.quantile(b[ok], [0.025, 0.975]))
        else:
            out[f"{k}_lo95"] = out[f"{k}_hi95"] = float("nan")
    return out
