"""The stylized model of Section 5 against the regime map (Section 8.2, Appendix C).

Evaluates the stylized branching model on the regime map's test scenarios and writes
source_data/stylized_vs_regime_map.csv. Needs the study's repository (package ``voa``) on the Python
path, for the scenario banks, and numpy, pandas and scipy:

    PYTHONPATH=<repo>/src python analysis/stylized_model.py            # evaluate and write the table
    PYTHONPATH=<repo>/src python analysis/stylized_model.py summary    # the numbers quoted in the text, from the table

Model (per scenario w): screening is a constant hazard x = KAPPA * b / T tests per person per day.
A new infection is exposed (rate SIG_E to infectious; detected at rate sE*x), then infectious (removed at
rate GAM; detected at rate sI*x); a positive is isolated d days after its test. tau(x, d) is the expected
infectious time of a new infection, R_w(x) = mean transmission rate * tau, and the season's infections are
J = (imports + E0 R + I0 beta tauI) / (1 - R) while R < 1. The fixed class screens at x in every scenario;
the scenario-known class chooses x_w >= 0 with the same mean (convex problem, solved by its dual).
KAPPA is the one calibrated constant: the base fixed calendar's 24.0 infections per 1,000 at 16 tests (mean field).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from voa import regimemap as RM
from voa.levers import Levers

SIG_E, GAM, T = 0.28, 0.20, 112
MAX_R = 0.95                     # points where the fixed intensity leaves any scenario at R >= MAX_R are excluded
HERE = pathlib.Path(__file__).resolve().parent.parent


def tau_parts(x, sI, sE, d):
    """Expected infectious time of a new infection, and the remaining one of a person infectious at day 0."""
    x = np.asarray(x, float)
    p = SIG_E / (SIG_E + sE * x)
    q = sI * x / (sI * x + GAM)
    tauI = (1.0 / GAM) * (1.0 - q * np.exp(-GAM * d))
    g = 0.0 if d == 0 else (1.0 / GAM) * (1.0 - np.exp(-SIG_E * d)
                                         - SIG_E * (np.exp(-SIG_E * d) - np.exp(-GAM * d)) / (GAM - SIG_E))
    return p * tauI + (1.0 - p) * g, tauI


def scen_params(bank):
    pop = bank.population[:, 0]
    return dict(beta=bank.beta[:, :, 0].mean(axis=1), imports=bank.xi[:, :, 0].sum(axis=1) * bank.S0[:, 0] / pop,
                E0=bank.E0[:, 0] / pop, I0=bank.I0[:, 0] / pop)


def J(x, P, sI=0.8, sE=0.35, d=0):
    tau, tauI = tau_parts(x, sI, sE, d)
    R = P["beta"] * tau
    num = P["imports"] + P["E0"] * R + P["I0"] * P["beta"] * tauI
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(R < 1.0, num / (1.0 - R), np.inf), R


def known_value(xbar, P, xmax, **kw):
    """min mean J(x_w) s.t. mean x_w = xbar, 0 <= x_w <= xmax, by bisection on the dual price."""
    n = len(P["beta"])

    def dJ(x):
        h = 1e-7
        lo = np.maximum(x - h, 0.0)
        with np.errstate(invalid="ignore"):          # inf - inf where R >= 1: treated as 'screen more' below
            return (J(x + h, P, **kw)[0] - J(lo, P, **kw)[0]) / (x + h - lo)

    def x_of(eta):
        lo, hi = np.zeros(n), np.full(n, xmax)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            g = dJ(mid)
            up = np.where(np.isfinite(g), g, -np.inf) + eta < 0
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    lo_e, hi_e = 1e-9, 1e3
    for _ in range(100):
        mid = np.sqrt(lo_e * hi_e)
        if x_of(mid).mean() > xbar:
            lo_e = mid
        else:
            hi_e = mid
    return J(x_of(np.sqrt(lo_e * hi_e)), P, **kw)[0].mean()


def ceiling(b, P, kappa, **kw):
    """(fixed infections, ceiling) per 1,000, and the largest R the fixed intensity leaves."""
    xbar = kappa * b / T
    Jf, R = J(xbar, P, **kw)
    if not np.all(np.isfinite(Jf)):
        return np.nan, np.nan, R.max()
    return 1000 * Jf.mean(), 1000 * (Jf.mean() - known_value(xbar, P, kappa * 80 / T, **kw)), R.max()


def second_order(b, P, kappa, **kw):
    """Var over scenarios of dJ/dx over twice the mean d2J/dx2, at the fixed intensity, per 1,000."""
    x = kappa * b / T
    h = 1e-4 * max(x, 1e-3)
    Jm, J0, Jp = (J(v, P, **kw)[0] for v in (x - h, x, x + h))
    if not (np.all(np.isfinite(Jm)) and np.all(np.isfinite(Jp))):
        return np.nan
    return 1000 * ((Jp - Jm) / (2 * h)).var() / (2 * ((Jp - 2 * J0 + Jm) / h ** 2).mean())


def main():
    rm = pd.read_csv(HERE / "source_data" / "regime_map_equal_spend.csv")
    _, base_test = RM.point_banks(Levers(), 200, 100)
    Pb = scen_params(base_test)
    target = float(rm[(rm.point == "p000") & (rm.tests_per_person == 16)].static_infections_per_1000_mf.iloc[0])
    kappa = brentq(lambda k: 1000 * J(k * 16.0 / T, Pb)[0].mean() - target, 1.0, 3.0)
    cols = ["centre", "spread", "surge_factor", "surge_share", "surge_window", "turnaround", "sensitivity"]
    recs = []
    for _, s in rm[cols + ["point", "sweeps"]].drop_duplicates("point").iterrows():
        lev = Levers(centre=float(s.centre), spread=float(s.spread), surge_factor=float(s.surge_factor),
                     surge_share=float(s.surge_share), surge_window=int(s.surge_window),
                     turnaround=int(s.turnaround), sensitivity=float(s.sensitivity))
        _, tb = RM.point_banks(lev, 200, 100)
        P = scen_params(tb)
        kw = dict(sI=float(s.sensitivity), sE=0.35 * float(s.sensitivity) / 0.8, d=int(s.turnaround))
        for _, r in rm[rm.point == s.point].iterrows():
            sf, sg, rmax = ceiling(r.tests_per_person, P, kappa, **kw)
            R = J(kappa * r.tests_per_person / T, P, **kw)[1]
            recs.append(dict(point=s.point, sweeps=s.sweeps, **{c: s[c] for c in cols}, tests=r.tests_per_person,
                             static_mf=r.static_infections_per_1000_mf, static_sty=sf,
                             ceiling_mf=r.ceiling_per_1000_mf, ceiling_mf_lo=r.ceiling_per_1000_mf_lo95,
                             ceiling_mf_hi=r.ceiling_per_1000_mf_hi95, ceiling_sty=sg, maxR_fixed=rmax,
                             ceiling_2nd=second_order(r.tests_per_person, P, kappa, **kw),
                             Rbar=R.mean(), sdR=R.std()))
    out = pd.DataFrame(recs)
    out["family"] = np.select([out.surge_factor > 1, ~np.isclose(out.sensitivity, 0.8), out.turnaround != 0],
                              ["surges", "sensitivity", "turnaround"], default="transmission")
    out["subcritical"] = (out.maxR_fixed < MAX_R) & np.isfinite(out.ceiling_sty) & (out.ceiling_sty > 0) & (out.ceiling_mf > 0)
    out.insert(0, "kappa", kappa)
    out.to_csv(HERE / "source_data" / "stylized_vs_regime_map.csv", index=False)
    summary(out, Pb, kappa, target)


def summary(out: pd.DataFrame, Pb, kappa: float, target: float) -> None:
    """Print every number that Section 8.2 and Appendix C quote from this comparison."""
    def rho(a, b):
        return float(np.corrcoef(pd.Series(np.asarray(a)).rank(), pd.Series(np.asarray(b)).rank())[0, 1])
    def fac(d, col="ceiling_sty"):
        r = d[col] / d.ceiling_mf
        return f"rank correlation {rho(d[col], d.ceiling_mf):.3f}, median factor {r.median():.3f} (IQR {r.quantile(.25):.2f} to {r.quantile(.75):.2f})"
    ok = out[out.subcritical]
    print(f"kappa {kappa:.4f}, calibrated to the base fixed calendar's {target:.3f} infections per 1,000 at 16 tests")
    print(f"points below the threshold: {len(ok)} of {len(out)}; excluded {len(out) - len(ok)}, of which at 4 to 8 tests "
          f"{int((~out.subcritical & out.tests.between(4, 8)).sum())}")
    err = (ok.static_sty / ok.static_mf - 1).abs()
    print(f"fixed calendar's infections: median error {100 * err.median():.1f}% (90th percentile {100 * err.quantile(.9):.1f}%)")
    print(f"computed ceilings on these points: {ok.ceiling_mf.min():.3f} to {ok.ceiling_mf.max():.1f} per 1,000 "
          f"({ok.ceiling_mf.max() / ok.ceiling_mf.min():.0f}-fold)")
    print("stylized:", fac(ok))
    print("  surges:", fac(ok[ok.family == "surges"]), "| without surges:", fac(ok[ok.family != "surges"]))
    o2 = ok[np.isfinite(ok.ceiling_2nd) & (ok.ceiling_2nd > 0)]
    print("second order (stylized):", fac(o2, "ceiling_2nd"), f"on {len(o2)} points")
    # absolute errors, per 1,000 people, and what the domain leaves out
    ae = (ok.ceiling_sty - ok.ceiling_mf)
    print(f"absolute error of the stylized ceiling on these points: median {ae.abs().median():.2f} per 1,000 "
          f"(90th percentile {ae.abs().quantile(.9):.2f}, largest {ae.abs().max():.1f}); signed median {ae.median():.2f}; "
          f"by spend, median |error|: {dict((t, round(float(g.abs().median()), 2)) for t, g in ae.groupby(ok.tests))}")
    for fam, g in ok.groupby("family"):
        e = (g.ceiling_sty - g.ceiling_mf)
        print(f"  {fam}: {len(g)} points, median |error| {e.abs().median():.2f}, largest {e.abs().max():.1f} per 1,000; "
              f"median computed ceiling {g.ceiling_mf.median():.2f}")
    e2 = (o2.ceiling_2nd - o2.ceiling_mf)
    print(f"absolute error of the stylized second order: median {e2.abs().median():.2f}, 90th percentile {e2.abs().quantile(.9):.2f} per 1,000")
    ex = out[~out.subcritical]
    print(f"excluded points: {len(ex)}, median computed ceiling {ex.ceiling_mf.median():.1f} per 1,000 against "
          f"{ok.ceiling_mf.median():.2f} on the included ones; {int((ex.ceiling_mf > ok.ceiling_mf.max()).sum())} above the "
          f"largest included ceiling; excluded share of all ceilings' sum {ex.ceiling_mf.sum() / out.ceiling_mf.sum():.0%}")
    b = out[out.point == "p000"].set_index("tests")
    print(f"base: stylized {b.ceiling_sty[8.0]:.2f} at 8 tests to {b.ceiling_sty[40.0]:.2f} at 40 (computed {b.ceiling_mf[8.0]:.2f} to {b.ceiling_mf[40.0]:.2f})")
    for p in ("p000", "p006"):
        r = out[(out.point == p) & (out.tests == 16.0)].iloc[0]
        print(f"{p} at 16 tests: mean R {r.Rbar:.2f}, sd {r.sdR:.2f}; stylized ceiling {r.ceiling_sty:.2f}, computed {r.ceiling_mf:.2f}")
    for lim in (0.95, 1.0):
        bt = brentq(lambda b_: J(kappa * b_ / T, Pb)[1].max() - lim, 2.0, 20.0)
        print(f"base: some scenario's R reaches {lim} below {bt:.2f} tests per person")


def summary_only():
    """The summary from the written table (no re-evaluation)."""
    out = pd.read_csv(HERE / "source_data" / "stylized_vs_regime_map.csv")
    _, base_test = RM.point_banks(Levers(), 200, 100)
    rm = pd.read_csv(HERE / "source_data" / "regime_map_equal_spend.csv")
    target = float(rm[(rm.point == "p000") & (rm.tests_per_person == 16)].static_infections_per_1000_mf.iloc[0])
    summary(out, scen_params(base_test), float(out.kappa.iloc[0]), target)


if __name__ == "__main__":
    import sys
    summary_only() if sys.argv[1:] == ["summary"] else main()
