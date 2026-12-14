"""The marginal value of a test in the full mean-field model against the regime map (Section 8.2, Appendix C).

Tests the first form of the second-order formula (19), Var over scenarios of the marginal value of a test
over twice its mean curvature, with marginal values computed in the full mean-field model rather than in the
stylized one, and writes source_data/marginal_value_vs_regime_map.csv. Needs the study's repository (package
``voa``) on the Python path, for the scenario banks and the mean-field model, and numpy and pandas:

    PYTHONPATH=<repo>/src python analysis/marginal_value_check.py            # the family on every setting (about 5 minutes)
    PYTHONPATH=<repo>/src python analysis/marginal_value_check.py refresh    # the checks from the table's own columns

At each regime-map setting:
1. A nested family of fixed calendars is fitted to the training bank's mean: starting from no screening, each
   step adds the operating day whose whole-roster screen most lowers mean infections (80 steps, 81 calendars).
2. Every calendar of the family is run on the 100 test scenarios in mean field, giving each scenario's
   infections per 1,000 and tests per person along the family; each scenario's curve is convexified (lower
   hull, i.e. mixing two calendars of the family).
3. At each spend b of the map, the family's common policy mixes the two calendars whose mean spend brackets b.
   - Exact intensity-only allocation: the best mean infections when each scenario takes its own point on its
     hull, with the same mean spend (a fractional knapsack over the hulls' edges, which solves this convex
     allocation exactly). Its gain over the map's fixed comparator, static_mf - tailored_family
     (``gain_intensity_fixed``), is the part of the ceiling that tailoring the intensity alone reaches, so its share
     of the ceiling decomposes the ceiling on one baseline; ``gain_intensity`` measures the same tailoring from the
     family's own common policy (a within-family gain, on another baseline than the ceiling's).
   - Second-order estimate G2 = Var(J') / (2 E J''), with each scenario's slope J' and curvature J'' taken by
     central differences on its hull over +-h around its spend under the common policy, h = H_MAIN * b
     (at least one test); H_FRACS gives the sensitivity to h.
Both are compared with the regime map's computed ceilings (static against scenario-known calendars).
The estimate is applied where the reallocation it implies, sd(J') / E[J''], does not exceed the spend
(``in_domain``). The family also checks the map's own frontiers: its common policies are fixed-class policies
and its per-scenario points scenario-known ones, so the better of each pair (``*_best``) bounds the class's value
at least as tightly as the computed frontier. ``summary`` prints the numbers quoted in the text.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd

from voa import regimemap as RM
from voa.levers import Levers
from voa.meanfield import simulate_mf
from voa.regimemap import lower_hull

HERE = pathlib.Path(__file__).resolve().parent.parent
H_FRACS = (0.15, 0.25, 0.40)   # half-window of the finite differences, as a share of the spend
H_MAIN = 0.25                  # about the typical reallocation, sd(J') / E[J''], at the base setting
LEVERS = ["centre", "spread", "surge_factor", "surge_share", "surge_window", "turnaround", "sensitivity"]


def operating_days(bank) -> np.ndarray:
    op = bank.operating[0] if bank.operating.ndim == 2 else bank.operating
    return np.flatnonzero(np.asarray(op, bool))


def mean_infections(bank, cand: np.ndarray) -> np.ndarray:
    """Mean infections per person over the bank's scenarios of candidate calendars cand (C, T)."""
    return simulate_mf(bank, cand[:, None, :]).infections.mean(1) / float(bank.population[0, 0])


def nested_family(train) -> np.ndarray:
    """(81, T) bool: calendar n screens the whole roster on n operating days, each step adding the day that
    most lowers the training bank's mean infections."""
    days = operating_days(train)
    cur = np.zeros(train.shape[1], bool)
    fam = [cur.copy()]
    for _ in days:
        free = days[~cur[days]]
        cand = np.repeat(cur[None], len(free), 0)
        cand[np.arange(len(free)), free] = True
        cur = cand[np.argmin(mean_infections(train, cand))]
        fam.append(cur.copy())
    return np.array(fam)


def outcomes(fam: np.ndarray, bank):
    """Infections per 1,000 and tests per person of every family calendar in every scenario, (K, S) each."""
    out = simulate_mf(bank, fam[:, None, :])
    n = float(bank.population[0, 0])
    return out.infections / n * 1000.0, out.screens / n


def analyse(J: np.ndarray, Sp: np.ndarray, spends) -> pd.DataFrame:
    K, S = J.shape
    mx, my = Sp.mean(1), J.mean(1)
    hv = lower_hull(mx, my)
    hulls = []
    for s in range(S):
        h = lower_hull(Sp[:, s], J[:, s])
        hulls.append((Sp[h, s], J[h, s]))
    # exact intensity-only allocation: take the hulls' edges in order of infections averted per test
    x0 = np.array([hx[0] for hx, _ in hulls]).mean()
    y0 = np.array([hy[0] for _, hy in hulls]).mean()
    dS = np.concatenate([np.diff(hx) for hx, _ in hulls])
    dJ = np.concatenate([np.diff(hy) for _, hy in hulls])
    keep = dJ < 0
    dS, dJ = dS[keep], dJ[keep]
    order = np.argsort(dJ / dS)
    cumS = x0 + np.concatenate([[0.0], np.cumsum(dS[order])]) / S
    cumJ = y0 + np.concatenate([[0.0], np.cumsum(dJ[order])]) / S
    rows = []
    for b in spends:
        i = int(np.searchsorted(mx[hv], b)) - 1
        k1, k2 = hv[i], hv[i + 1]
        phi = (b - mx[k1]) / (mx[k2] - mx[k1])
        s0 = (1 - phi) * Sp[k1] + phi * Sp[k2]
        common = ((1 - phi) * J[k1] + phi * J[k2]).mean()
        tailored = float(np.interp(b, cumS, cumJ))
        row = dict(tests=b, common_family=common, tailored_family=tailored, gain_intensity=common - tailored)
        for hf in H_FRACS:
            h = max(1.0, hf * b)
            d1, d2 = np.empty(S), np.empty(S)
            for s, (hx, hy) in enumerate(hulls):
                lo, hi = max(hx[0], s0[s] - h), min(hx[-1], s0[s] + h)
                f_lo, f_0, f_hi = np.interp([lo, s0[s], hi], hx, hy)
                d1[s] = (f_hi - f_lo) / (hi - lo)
                d2[s] = 2.0 * ((f_hi - f_0) / (hi - s0[s]) - (f_0 - f_lo) / (s0[s] - lo)) / (hi - lo)
            with np.errstate(divide="ignore", invalid="ignore"):  # zero mean curvature: outside the domain
                row[f"second_order_h{hf:.2f}"] = d1.var() / (2.0 * d2.mean())
            if hf == H_MAIN:
                row.update(marginal_value_mean=d1.mean(), marginal_value_sd=d1.std(), curvature_mean=d2.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    rm = pd.read_csv(HERE / "source_data" / "regime_map_equal_spend.csv")
    sty = pd.read_csv(HERE / "source_data" / "stylized_vs_regime_map.csv")
    recs = []
    t0 = time.time()
    for _, s in rm[LEVERS + ["point", "sweeps"]].drop_duplicates("point").iterrows():
        lev = Levers(centre=float(s.centre), spread=float(s.spread), surge_factor=float(s.surge_factor),
                     surge_share=float(s.surge_share), surge_window=int(s.surge_window),
                     turnaround=int(s.turnaround), sensitivity=float(s.sensitivity))
        train, test = RM.point_banks(lev, 200, 100)
        J, Sp = outcomes(nested_family(train), test)
        r = rm[rm.point == s.point].sort_values("tests_per_person")
        a = analyse(J, Sp, r.tests_per_person.values)
        a.insert(0, "point", s.point)
        a["sweeps"] = s.sweeps
        for c in LEVERS:
            a[c] = s[c]
        a["static_mf"] = r.static_infections_per_1000_mf.values
        a["ceiling_mf"] = r.ceiling_per_1000_mf.values
        a["ceiling_mf_lo"] = r.ceiling_per_1000_mf_lo95.values
        a["ceiling_mf_hi"] = r.ceiling_per_1000_mf_hi95.values
        recs.append(a)
        print(f"{s.point} done, {time.time() - t0:.0f} s", flush=True)
    out = pd.concat(recs, ignore_index=True)
    out["known_mf"] = out.static_mf - out.ceiling_mf
    out = out.merge(sty[["point", "tests", "family", "subcritical", "ceiling_sty", "ceiling_2nd"]],
                    on=["point", "tests"], how="left", validate="one_to_one")
    out = add_checks(out)
    out.to_csv(HERE / "source_data" / "marginal_value_vs_regime_map.csv", index=False)
    summary(out)
    return out


def add_checks(out: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["reallocation_over_spend"] = out.marginal_value_sd / out.curvature_mean / out.tests
    out["in_domain"] = out.reallocation_over_spend <= 1.0
    out["gain_intensity_fixed"] = out.static_mf - out.tailored_family      # same baseline as the ceiling
    out["intensity_share_of_ceiling"] = out.gain_intensity_fixed / out.ceiling_mf
    out["static_best"] = np.minimum(out.static_mf, out.common_family)
    out["known_best"] = np.minimum(out.known_mf, out.tailored_family)
    out["ceiling_best"] = out.static_best - out.known_best
    return out


def spearman(a, b) -> float:
    return float(np.corrcoef(pd.Series(np.asarray(a)).rank(), pd.Series(np.asarray(b)).rank())[0, 1])


def ratio(d, col, ref="ceiling_mf") -> str:
    r = d[col] / d[ref]
    return (f"rank correlation {spearman(d[col], d[ref]):.3f}, median factor {r.median():.2f} "
            f"(IQR {r.quantile(.25):.2f} to {r.quantile(.75):.2f}; 10th-90th {r.quantile(.1):.2f} to {r.quantile(.9):.2f})")


def summary(out: pd.DataFrame) -> None:
    key = f"second_order_h{H_MAIN:.2f}"
    dom = out[out.in_domain]
    print(f"\nDomain (implied reallocation <= spend): {len(dom)} of {len(out)} points; outside at spends "
          f"{sorted(set(out[~out.in_domain].tests))}, fixed-calendar infections per 1,000 from "
          f"{out[~out.in_domain].static_mf.min():.0f} (median {out[~out.in_domain].static_mf.median():.0f}); "
          f"stylized-domain points outside: {int((out.subcritical & ~out.in_domain).sum())}")
    print("Second order vs computed:", ratio(dom, key))
    ae = dom[key] - dom.ceiling_mf
    print(f"  absolute error: median {ae.abs().median():.2f} per 1,000 (90th percentile {ae.abs().quantile(.9):.2f}, "
          f"largest {ae.abs().max():.1f}); signed median {ae.median():.2f}")
    for hf in H_FRACS:
        if hf != H_MAIN:
            print(f"  window {hf:.2f} of the spend:", ratio(dom, f"second_order_h{hf:.2f}"))
    print("  surges:", ratio(dom[dom.family == "surges"], key))
    print("  without surges:", ratio(dom[dom.family != "surges"], key))
    print("  within spend:", {t: round(spearman(g[key], g.ceiling_mf), 2) for t, g in dom.groupby("tests")})
    sub = out[out.subcritical]
    print("  stylized domain (%d points): second order %s; stylized %s" % (len(sub), ratio(sub, key), ratio(sub, "ceiling_sty")))
    print("  within spend, stylized domain, second order:",
          {t: round(spearman(g[key], g.ceiling_mf), 2) for t, g in sub.groupby("tests")})
    print("  within spend, stylized domain, stylized model:",
          {t: round(spearman(g.ceiling_sty, g.ceiling_mf), 2) for t, g in sub.groupby("tests")})
    base = out[out.point == "p000"]
    print(f"  base setting: implied reallocation {base.reallocation_over_spend.min():.2f} to "
          f"{base.reallocation_over_spend.max():.2f} of the spend")
    print("Intensity-only gain over the map's fixed comparator, share of the ceiling, all points:", ratio(out, "gain_intensity_fixed"))
    print("  surges:", ratio(out[out.family == "surges"], "gain_intensity_fixed"))
    print("  without surges:", ratio(out[out.family != "surges"], "gain_intensity_fixed"))
    sh = out.intensity_share_of_ceiling
    print(f"  below half at {int((sh < .5).sum())} of {len(out)} points, below a quarter at {int((sh < .25).sum())}; "
          f"by spend: {dict((t, round(float(g.median()), 3)) for t, g in sh.groupby(out.tests))}")
    print("Within-family intensity gain (from the family's own common policy) over the ceiling:", ratio(out, "gain_intensity"))
    print("  surges:", ratio(out[out.family == "surges"], "gain_intensity"))
    print("  without surges:", ratio(out[out.family != "surges"], "gain_intensity"))
    print("Second order vs intensity-only gain:", ratio(dom, key, "gain_intensity"))
    rel = (out.common_family - out.static_mf) / out.static_mf
    print(f"Family's fixed policy vs searched fixed calendar: median {100 * rel.median():.2f}%, "
          f"10th-90th {100 * rel.quantile(.1):.1f}% to {100 * rel.quantile(.9):.1f}%")
    fx = (out.static_mf - out.common_family) / out.ceiling_mf      # > 0: a family calendar beats the searched fixed frontier
    kn = (out.known_mf - out.tailored_family) / out.ceiling_mf     # > 0: the family's per-scenario choice beats the scenario-known one
    print(f"Family check: its fixed policy lies below the computed fixed frontier at {int((fx > 1e-9).sum())} points, by a median "
          f"{100 * fx[fx > 1e-9].median():.1f}% of the ceiling (90th percentile {100 * fx[fx > 1e-9].quantile(.9):.0f}%, largest "
          f"{100 * fx.max():.0f}%; above 10% at {int((fx > .1).sum())} points, at spends {sorted(set(out.tests[fx > .1]))}); "
          f"its per-scenario choice beats the scenario-known frontier at {int((kn > 1e-9).sum())} points, by at most {100 * kn.max():.1f}% of the ceiling")
    r = out.ceiling_best / out.ceiling_mf
    print(f"  better-of-both ceilings / computed: median {r.median():.3f}, 10th-90th {r.quantile(.1):.2f} to {r.quantile(.9):.2f}, "
          f"min {r.min():.2f}; moved >10%: {int((abs(r - 1) > .1).sum())}")
    print("  against better-of-both ceilings: second order", ratio(dom, key, "ceiling_best"), "| stylized", ratio(sub, "ceiling_sty", "ceiling_best"))


def refresh():
    """Re-derive the checks from the table's own columns (the family's values are kept) and print the summary."""
    path = HERE / "source_data" / "marginal_value_vs_regime_map.csv"
    keep = ["reallocation_over_spend", "in_domain", "gain_intensity_fixed", "intensity_share_of_ceiling",
            "static_best", "known_best", "ceiling_best"]
    out = pd.read_csv(path, float_precision="round_trip")
    out = add_checks(out.drop(columns=[c for c in keep if c in out.columns]))
    out.to_csv(path, index=False)
    summary(out)
    return out


if __name__ == "__main__":
    import sys
    refresh() if sys.argv[1:] == ["refresh"] else main()
