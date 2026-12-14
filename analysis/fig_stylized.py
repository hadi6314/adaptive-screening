"""Figure 5 of the manuscript (figures/fig_stylized.png): the stylized model and the second-order formula against the
regime map's computed ceilings.

Draws from source_data/marginal_value_vs_regime_map.csv (analysis/marginal_value_check.py) and
source_data/stylized_vs_regime_map.csv (analysis/stylized_model.py); panel a's curves recompute the nested family at the
base setting (marginal_value_check.nested_family) and the stylized model's ceiling (stylized_model.ceiling). Needs the
study's repository on the Python path (package ``voa``), numpy, pandas, scipy and matplotlib; the figure style is in
analysis/figure_style.py:

    PYTHONPATH=<repo>/src python analysis/fig_stylized.py [OUT_DIR]      # default: figures/
"""

from __future__ import annotations

import os
import pathlib
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import spearmanr

import voa.regimemap as rm

HERE = pathlib.Path(__file__).resolve().parent.parent
SD = HERE / "source_data"

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style, panel_letter, render_check  # noqa: E402

FAM_STYLE = {"transmission": ("#0072B2", "o"), "surges": ("#D55E00", "^"), "sensitivity": ("#009E73", "s"), "turnaround": ("#CC79A7", "D")}
SHORT = {"transmission": "Transmission", "surges": "Surges", "sensitivity": "Sensitivity", "turnaround": "Turnaround"}


def main(argv):
    out = pathlib.Path(argv[1]) if len(argv) > 1 else HERE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ns = runpy.run_path(str(HERE / "analysis" / "marginal_value_check.py"), run_name="mvc")
    sty_ns = runpy.run_path(str(HERE / "analysis" / "stylized_model.py"), run_name="sty")
    mv = pd.read_csv(SD / "marginal_value_vs_regime_map.csv")
    sty = pd.read_csv(SD / "stylized_vs_regime_map.csv")
    key = f"second_order_h{ns['H_MAIN']:.2f}"
    points, _ = rm.design()
    trb, tb = rm.point_banks(points["p000"], 200, 100)
    Jb, Sb = ns["outcomes"](ns["nested_family"](trb), tb)
    fine_b = ns["analyse"](Jb, Sb, np.round(np.arange(4.0, 40.01, 0.5), 2))
    kappa = float(sty.kappa.iloc[0])
    Pb = sty_ns["scen_params"](tb)
    b095 = brentq(lambda b: sty_ns["J"](kappa * b / 112, Pb)[1].max() - 0.95, 3.0, 20.0)
    grid = np.concatenate([[b095 + 1e-6], np.linspace(7.0, 40, 67)])
    sty_curve = np.array([sty_ns["ceiling"](bt, Pb, kappa)[1] for bt in grid])
    chk16 = fine_b[fine_b.tests == 16].iloc[0]
    m16 = mv[(mv.point == "p000") & (mv.tests == 16)].iloc[0]
    print(f"kappa {kappa:.4f} | threshold spend {b095:.2f} | base 16 tests: family curve second order {chk16[key]:.3f} "
          f"vs table {m16[key]:.3f}")

    bs = mv[mv.point == "p000"].sort_values("tests")
    okb = mv[mv.subcritical == True]   # noqa: E712 (a column of booleans read from CSV)
    okc = mv[mv.in_domain]
    rho_b = spearmanr(okb.ceiling_sty, okb.ceiling_mf)[0]
    rho_c = spearmanr(okc[key], okc.ceiling_mf)[0]
    vals = np.concatenate([okb.ceiling_mf, okb.ceiling_sty, okc.ceiling_mf, okc[key]])
    lo, hi = vals.min() / 1.6, vals.max() * 1.6
    print(f"points: b {len(okb)}, c {len(okc)} | rho b {rho_b:.3f}, c {rho_c:.3f} | axis {lo:.3f}-{hi:.1f}")

    apply_figure_style()
    # Methods:
    # 1. Computed ceilings: the regime map's mean-field ceilings at 27 prices, the best fixed calendar (searched at each price, completed by a nested family of fixed calendars) against calendars chosen with the scenario known (mixed within each scenario), at equal mean spend (100 test scenarios per setting; 95% intervals in a).
    # 2. Stylized model: each test scenario's mean transmission, season imports and initial infections, screening as a constant hazard with kappa calibrated once (base, 16 tests); b keeps the points where the fixed intensity leaves every scenario's R below 0.95.
    # 3. Full model: a nested family of fixed calendars (one screening day added at a time, fitted to the training scenarios' mean) run on every test scenario in mean field; each scenario's infections against tests convexified.
    # 4. Second order: variance across scenarios of the slope at the common spend over twice the mean curvature, by central differences over +-25% of the spend (at least one test).
    # 5. Intensity only: the best fixed calendar's infections minus the exact optimum when each scenario takes its own point on the family's curve at equal mean spend, at the map's spends.
    # 6. Panel c omits the points (4 to 8 tests) where the implied reallocation, sd of slope over mean curvature, exceeds the spend.
    fig = plt.figure(figsize=(6.5, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 2.2], wspace=0.36)
    gs_r = gs[1].subgridspec(1, 2, wspace=0.16)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs_r[0])
    ax_c = fig.add_subplot(gs_r[1], sharex=ax_b, sharey=ax_b)

    ax = ax_a
    ax.axvspan(3.0, b095, color="0.92", lw=0, zorder=0)
    ax.text(0.03, 0.04, "near the\nthreshold", transform=ax.transAxes, fontsize=7, color="0.35", va="bottom", ha="left")
    ax.errorbar(bs.tests, bs.ceiling_mf, yerr=[bs.ceiling_mf - bs.ceiling_mf_lo, bs.ceiling_mf_hi - bs.ceiling_mf],
                fmt="o", color="black", ms=3.2, lw=0.8, capsize=0, label="Computed", zorder=4)
    ax.plot(grid, sty_curve, color="#0072B2", lw=1.4, label="Stylized model", zorder=2)
    ax.plot(fine_b.tests, fine_b[key], color="0.3", lw=1.0, ls=(0, (3, 2)), label="Second order", zorder=3)
    ax.plot(bs.tests, bs.gain_intensity_fixed, color="0.3", lw=1.0, ls=(0, (1, 1.3)), label="Intensity only", zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(3, 41.5)
    ax.set_ylim(0.15, 200)
    ax.set_xlabel("Tests per person per season")
    ax.set_ylabel("Ceiling (infections per 1,000)")
    ax.set_title("Base: falls with spend", loc="left")
    ax.legend(loc="upper right", handlelength=1.8, borderaxespad=0.2)
    panel_letter(ax, "a")

    for ax, d_, col, title in ((ax_b, okb, "ceiling_sty", f"Stylized, ρ = {rho_b:.2f}"), (ax_c, okc, key, f"Full model, ρ = {rho_c:.2f}")):
        for fam, (c, mk) in FAM_STYLE.items():
            g = d_[d_.family == fam]
            ax.scatter(g.ceiling_mf, g[col], s=8, color=c, marker=mk, alpha=0.75, lw=0, label=SHORT[fam])
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8, ls=":", zorder=0)
        ax.set_title(title, loc="left")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(lo, hi)
    ax_b.set_ylim(lo, hi)
    ax_b.set_ylabel("Estimated ceiling (per 1,000)")
    ax_c.tick_params(axis="y", which="both", labelleft=False)
    panel_letter(ax_b, "b")
    panel_letter(ax_c, "c", dx=-0.13)
    pb, pc = ax_b.get_position(), ax_c.get_position()
    xmid = ((pb.x0 + pc.x1) / 2 - pb.x0) / pb.width
    ax_b.set_xlabel("Computed ceiling (per 1,000)")
    ax_b.xaxis.set_label_coords(xmid, -0.17)
    h_, l_ = ax_b.get_legend_handles_labels()
    ax_b.legend(h_, l_, loc="upper center", bbox_to_anchor=(xmid, -0.25), ncol=4, handletextpad=0.05, columnspacing=0.8,
                borderaxespad=0.0, markerscale=1.4, frameon=False)

    fig.savefig(out / "fig_stylized.png", bbox_inches="tight")
    found = render_check(fig, bbox_inches="tight", final_width_in=6.5, min_pt=7)
    findings = {k: v for k, v in found.items() if v}
    print("fig_stylized.png: layout check", findings if findings else ("not checked" if () in found.values() else "nothing found"))
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv)
