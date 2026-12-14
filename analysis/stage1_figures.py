"""Figures 1-4, 6 and 7 of the manuscript: the single-site regime map and the ten-county allocation map.

Draws them from the tables that analysis/stage1_maps.py writes (source_data/*_estimates.npz, regime_map.csv) and, for
Figure 1, Stage 2's learned policies (source_data/stage2_allocation/rl_map.csv), with the figure code of the Stage 1
analysis. Each figure's title states a finding; ``claims`` checks every one against the numbers and prints the result.
Needs the study's repository on the Python path (package ``voa``, for the designs), numpy, pandas, matplotlib and
Pillow; the figure style is in analysis/figure_style.py:

    PYTHONPATH=<repo>/src python analysis/stage1_figures.py OUT_DIR
"""

from __future__ import annotations

import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

import voa.allocmap as am
import voa.regimemap as rm

HERE = pathlib.Path(__file__).resolve().parent.parent
SD = HERE / "source_data"

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style, panel_letter, render_check  # noqa: E402

COL = {"known": "#1f4e8c", "learn14": "#6fa3d6", "rule": "#d9822b"}
LAB = {"known": "Scenario known in advance (ceiling)", "learn14": "Scenario revealed on day 14", "rule": "Tuned threshold rule"}
CLAIMS = {}


def load():
    Z = np.load(SD / "regime_map_estimates.npz")
    q = {k[:-4]: (Z[k], Z[k[:-4] + "_lo"], Z[k[:-4] + "_hi"]) for k in Z.files if k.endswith("_est")}
    gap = {tuple(k[4:].rsplit("_", 1)): Z[k] for k in Z.files if k.startswith("gap_")}
    A = np.load(SD / "allocation_map_estimates.npz")
    aq = {k[:-4]: (A[k], A[k[:-4] + "_lo"], A[k[:-4] + "_hi"]) for k in A.files if k.endswith("_est")}
    return Z, q, gap, A, aq


def save(fig, path, width):
    fig.savefig(path)
    found = render_check(fig, final_width_in=width, min_pt=7)
    findings = {k: v for k, v in found.items() if v}
    print(f"{path.name}: layout check", findings if findings else ("not checked" if () in found.values() else "nothing found"))
    plt.close(fig)


def fig_levers(out, Z, q, sweeps, pi, SPEND):
    j16 = int(np.where(SPEND == 16.0)[0][0])
    spec = [("centre", "Transmission level (centre)", "Ceiling rises with transmission", 0.24),
            ("spread", "Transmission uncertainty (± fraction)", "Ceiling rises with uncertainty", 1 / 3),
            ("surge_factor", "Surge size (× importation)", "Ceiling rises with surge size", 10.0),
            ("surge_share", "Share of seasons with a surge", "Ceiling rises with surge share", 1.0),
            ("surge_window", "Surge-start window (weeks)", "Ceiling rises with timing spread", 11),
            ("turnaround", "Result turnaround (days)", "Ceiling soars as results slow", 0),
            ("sensitivity", "Test sensitivity", "Ceiling falls as tests improve", 0.80)]
    for s, _, title, _ in spec:   # each title: the ceiling moves in the stated direction from the sweep's first value to its last
        e = q["ceiling_mf"][0][[pi[p] for _, p in sweeps[s]], j16]
        CLAIMS[f"Figure 2, {s}: {title}"] = bool(e[-1] < e[0]) if s == "sensitivity" else bool(e[-1] > e[0])
    apply_figure_style(sizes=(9, 8, 7))
    # Methods:
    # 1. Regime-map cluster runs: 64 lever settings x 27 prices per test (14 doubling, then the 13 half-steps between them), the fixed class completed by a nested family of fixed calendars (analysis/fixed_family.py: those with the least training loss at some price); 100 test scenarios of 178,793 people, the same scenarios at every setting.
    # 2. Per class, infections and tests per person were averaged over the test scenarios at each price, and the lower convex hull of (tests, infections) was read at 16 tests per person; the scenario-known class mixes its calendars within each scenario, at the same mean spend.
    # 3. Plotted: the best fixed calendar's infections minus each class's, per 1,000 people; calendars scored under mean field, the rule in the stochastic simulator (16 replicates per scenario).
    # 4. The rule is the threshold-rule family re-tuned in the rule-only cluster runs (3,840 rules, the Stage 1 grid among them), with the same scenarios and random-number streams.
    # 5. Bands: 95% scenario-bootstrap intervals (2,000 resamples of the test scenarios, frontiers recomputed each time).
    # 6. Dotted vertical line: the reference setting of each sweep: the base point, except in c-e, where it marks the 10-fold surge in every season (weeks 2-12) that d and e vary around.
    fig, axes = plt.subplots(3, 3, figsize=(6.65, 7.0))
    axs = axes.ravel()
    for i, (s, xlab, title, ref) in enumerate(spec):
        ax = axs[i]
        xs = np.array([v for v, _ in sweeps[s]], float)
        idx = [pi[p] for _, p in sweeps[s]]
        for key, name in (("ceiling_mf", "known"), ("learn14_gain_mf", "learn14"), ("rule_gain_sim", "rule")):
            e, lo, hi = (x[idx, j16] for x in q[key])
            if name != "learn14":
                ax.fill_between(xs, lo, hi, color=COL[name], alpha=0.18, lw=0)
            ax.plot(xs, e, marker="o", color=COL[name], ms=3, lw=1.6 if name == "known" else 1.2, label=LAB[name],
                    zorder=3 if name == "known" else 2, ls="--" if name == "learn14" else "-")
        ax.axhline(0, color="0.55", lw=0.8, zorder=1)
        ax.axvline(ref, color="0.6", lw=0.7, ls=":", zorder=0)
        ax.set_xlabel(xlab)
        ax.set_title(title)
        if i % 3 == 0:
            ax.set_ylabel("Infections averted per 1,000\nvs best fixed calendar")
        ax.margins(x=0.04, y=0.06)
        lo_, hi_ = ax.get_ylim()
        top_tick = max(t for t in ax.get_yticks() if t <= hi_)
        if hi_ - top_tick < 0.03 * (hi_ - lo_):     # a tick label at the very top would touch the panel letter
            ax.set_ylim(lo_, hi_ + 0.05 * (hi_ - lo_))
        panel_letter(ax, "abcdefg"[i], dx=-0.2)
    axs[7].axis("off")
    axs[8].axis("off")
    h, l_ = axs[0].get_legend_handles_labels()
    axs[7].legend(h, l_, loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, title="At 16 tests per person per season")
    axs[7].text(0.0, 0.18, "Zero line: best fixed calendar (no reports).\nBands: 95% intervals over test scenarios.", transform=axs[7].transAxes,
                fontsize=plt.rcParams["legend.fontsize"], color="0.35", va="top")
    fig.tight_layout(h_pad=1.4, w_pad=1.6)
    save(fig, out / "fig1_levers_at_16_tests.png", 7.2)


def sig2(v):
    s = f"{float(f'{abs(v):.2g}'):g}"
    return ("−" if v < 0 else "") + s


def fig_grid(out, q, gap, sweeps, pi, SPEND):
    j16 = int(np.where(SPEND == 16.0)[0][0])
    cents = [v for v, _ in sweeps["centre"]]
    sprs = [v for v, _ in sweeps["spread"]]
    gid = dict(sweeps["grid"])

    def grid_matrix(key, mult=1.0):
        M = np.full((len(cents), len(sprs)), np.nan)
        for (c, s), p in gid.items():
            M[cents.index(c), sprs.index(s)] = q[key][0][pi[p], j16] * mult
        return M
    wide = {(cents.index(c), sprs.index(s)) for (c, s), p in gid.items()
            if gap[("static", "mf")][pi[p], j16] > 10 or gap[("static", "sim")][pi[p], j16] > 10}
    A = grid_matrix("ceiling_mf")
    Bm = grid_matrix("rule_share_sim", 100)
    sp = np.array(sprs)[None, :]
    CLAIMS["Figure 3a: Ceiling peaks at high, uncertain transmission"] = bool(np.nanargmax(A) == np.ravel_multi_index((len(cents) - 1, len(sprs) - 1), A.shape))
    CLAIMS["Figure 3b: Large rule gains need wide uncertainty (no share of 30% or more below ±0.5; all positive from ±0.7)"] = bool(
        np.nanmax(np.where(sp < 0.5, Bm, np.nan)) < 30 and np.nanmin(np.where(sp >= 0.7, Bm, np.nan)) > 0)
    CLAIMS["Figure 3: cells marked with a dagger"] = sorted(wide)
    xt = [f"{s:.2g}" if s not in (0.0,) else "0" for s in sprs]
    apply_figure_style(sizes=(9, 8, 7))
    # Methods:
    # 1. Regime-map cluster runs: 42 settings on a grid of transmission centre (0.16-0.40) x uncertainty (level drawn within ± that fraction of the centre); 100 test scenarios of 178,793 people per setting, the same scenarios throughout.
    # 2. Per class, infections and tests per person were averaged over the test scenarios at each of 27 prices per test (the fixed class also at the nested family's calendars with the least training loss at some price), and the lower convex hull of (tests, infections) was read at 16 tests per person; the scenario-known class mixes its calendars within each scenario.
    # 3. a: best fixed calendar minus scenario-known calendars, per 1,000 people, both scored under mean field; colour on a log scale.
    # 4. b: (best fixed calendar - tuned threshold rule) / (best fixed calendar - scenario-known calendars), all in the stochastic simulator (16 replicates per scenario); colour clipped at -100%. The rule is the re-tuned family (3,840 rules, the Stage 1 grid among them).
    # 5. Dagger: the fixed calendars' frontier points around 16 tests are more than 10 tests apart, so the value interpolates between two distant calendars.
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.7, 3.2))
    for ax, M, cmap, norm, title, cbl in (
            (axA, A, colormaps["viridis"], LogNorm(vmin=0.4, vmax=160), "Ceiling peaks at high, uncertain transmission", "Infections averted per 1,000 (log scale)"),
            (axB, Bm, colormaps["RdBu"], Normalize(vmin=-100, vmax=100), "Large rule gains need wide uncertainty", "Rule's share of the ceiling (%)")):
        im_ = ax.imshow(np.clip(M, norm.vmin, norm.vmax), origin="lower", cmap=cmap, norm=norm, aspect="auto")
        cb = fig.colorbar(im_, ax=ax, fraction=0.06, pad=0.03, extend="min" if ax is axB else "neither")
        cb.set_label(cbl)
        if ax is axA:
            cb.set_ticks([0.5, 1, 2, 5, 10, 20, 50, 100])
            cb.set_ticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
        else:
            cb.set_ticks([-100, -50, 0, 50, 100])
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                r, g, b_, _ = cmap(norm(np.clip(M[i, j], norm.vmin, norm.vmax)))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b_
                ax.text(j, i, sig2(M[i, j]) + ("†" if (i, j) in wide else ""), ha="center", va="center",
                        fontsize=plt.rcParams["legend.fontsize"], color="white" if lum < 0.45 else "black")
        ax.set_xticks(range(len(sprs)))
        ax.set_xticklabels(xt)
        ax.set_yticks(range(len(cents)))
        ax.set_yticklabels([f"{c:.2f}" for c in cents] if ax is axA else [])
        ax.set_xlabel("Transmission uncertainty (± fraction)")
        ax.set_title(title)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.tick_params(length=0)
    axA.set_ylabel("Transmission level (centre)")
    panel_letter(axA, "a", dx=-0.22)
    panel_letter(axB, "b", dx=-0.08)
    fig.tight_layout(w_pad=1.0)
    save(fig, out / "fig2_grid_at_16_tests.png", 7.2)


def fig_spend(out, Z, q, gap, pi, SPEND):
    sel = [("p000", "Base"), ("p006", "Transmission centre 0.40"), ("p011", "Transmission uncertainty ±0.9"),
           ("p016", "Surge ×30"), ("p028", "Turnaround 4 days"), ("p029", "Sensitivity 0.5")]
    STY = {"p000": ("#222222", "o"), "p006": ("#009E73", "s"), "p011": ("#CC79A7", "D"),
           "p016": ("#8C6D1F", "^"), "p028": ("#D55E00", "v"), "p029": ("#56B4E9", "P")}
    j6 = int(np.where(SPEND == 6.0)[0][0])
    lose6 = [p for p, _ in sel if q["rule_gain_sim"][2][pi[p], j6] < 0]
    cov6 = [p for p, _ in sel if np.isfinite(q["rule_gain_sim"][0][pi[p], j6])]
    CLAIMS["Figure 4c: Rules lose below 8 tests at 4 of 5 settings (covered at 6 tests, losing)"] = (cov6, lose6)
    rel = 100 * q["ceiling_mf_rel"][0]
    CLAIMS["Figure 4b: Relative ceiling peaks at or below 12 tests (spend of the peak per setting)"] = {p: float(SPEND[int(np.nanargmax(rel[pi[p]]))]) for p, _ in sel}
    CLAIMS["Figure 4a: Ceiling is largest at low spend (spend of the largest ceiling per setting)"] = {p: float(SPEND[int(np.nanargmax(q['ceiling_mf'][0][pi[p]]))]) for p, _ in sel}
    apply_figure_style(sizes=(9, 8, 7))
    # Methods:
    # 1. Regime-map cluster runs: six of the 64 settings (base; the far end of four sweeps; sensitivity 0.5); 100 test scenarios of 178,793 people each, the same scenarios throughout.
    # 2. Per class, infections and tests per person were averaged over the test scenarios at each of 27 prices per test (the fixed class also at the nested family's calendars with the least training loss at some price), and each class's lower convex hull of (tests, infections) was read at 4-40 tests per person; the scenario-known class mixes its calendars within each scenario.
    # 3. a, b: best fixed calendar minus scenario-known calendars under mean field, per 1,000 people (a, log scale) and as a share of the fixed calendar's infections (b).
    # 4. c: best fixed calendar minus tuned threshold rule, both in the stochastic simulator (16 replicates per scenario): solid, the re-tuned family (3,840 rules); dashed, the Stage 1 family (1,024 rules). Missing points lie outside the rule's frontier.
    # 5. Open markers: the two frontier points around that spend are more than 9 tests apart (in either class compared), so the value interpolates between two distant policies.
    # 6. d: the ceiling with a scenario-wise mean budget (each class's spend given the scenario, counting a mixture of two calendars at its average, within the target; the fixed class by a linear program over its calendars) over the pooled ceiling, in mean field (analysis/season_cap.py); not a hard cap, see analysis/budget_strict.py.
    capd = pd.read_csv(SD / "season_cap.csv")
    kept = {p: capd[capd.point == p].set_index("tests_per_person").cap_share_of_ceiling_mf.reindex(SPEND).to_numpy() for p, _ in sel}
    CLAIMS["Figure 4d: Above 12 tests a budget held in each season keeps under half, except surges (largest share kept above 12 tests, per setting)"] = {
        p: round(float(np.nanmax(100 * kept[p][SPEND > 12])), 1) for p, _ in sel}
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.9))
    axa, axb, axc, axd = axes.ravel()
    for p, name in sel:
        i = pi[p]
        c, m = STY[p]
        ga = np.maximum(gap[("static", "mf")][i], gap[("known", "mf")][i])
        gc = np.maximum(gap[("static", "sim")][i], gap[("rule", "sim")][i])
        for ax, y, g in ((axa, q["ceiling_mf"][0][i], ga), (axb, 100 * q["ceiling_mf_rel"][0][i], ga), (axc, q["rule_gain_sim"][0][i], gc)):
            okk = np.isfinite(y)
            ax.plot(SPEND[okk], y[okk], "-", color=c, lw=1.2, zorder=2)
            far = okk & (g > 9)
            ax.plot(SPEND[okk & ~far], y[okk & ~far], ls="none", marker=m, ms=4, color=c, zorder=3)
            ax.plot(SPEND[far], y[far], ls="none", marker=m, ms=4, mfc="white", mec=c, mew=1.0, zorder=3)
        y1 = q["rule1_gain_sim"][0][i]
        ok1 = np.isfinite(y1)
        axc.plot(SPEND[ok1], y1[ok1], ls=(0, (3, 2)), color=c, lw=0.9, alpha=0.7, zorder=1)
    axa.set_yscale("log")
    axa.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100, 200])
    axa.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100", "200"])
    axa.minorticks_off()
    axa.set_ylabel("Ceiling: infections\naverted per 1,000")
    axa.set_title("Ceiling is largest at low spend")
    axb.set_ylabel("Ceiling, % of fixed-calendar infections")
    axb.set_title("Relative ceiling peaks at or below 12 tests")
    axc.axhline(0, color="0.55", lw=0.8, zorder=1)
    axc.set_ylabel("Rule's gain: infections\naverted per 1,000")
    axc.set_title("Rules lose below 8 tests at 4 of 5 settings")
    for ax in (axa, axb, axc):
        ax.axvline(16, color="0.6", lw=0.7, ls=":", zorder=0)
        ax.set_xticks([4, 8, 12, 16, 20, 24, 32, 40])
        ax.set_xlabel("Tests per person per season")
        ax.margins(x=0.04, y=0.06)
    axb.set_ylim(bottom=0)
    for ax, L in zip((axa, axb, axc), "abc"):
        panel_letter(ax, L, dx=-0.22)
    for p, name in sel:
        c, m = STY[p]
        y = 100 * kept[p]
        okk = np.isfinite(y)
        axd.plot(SPEND[okk], y[okk], "-", color=c, lw=1.2, marker=m, ms=4, zorder=2)
    axd.axhline(100, color="0.55", lw=0.8, zorder=1)
    axd.axhline(50, color="0.75", lw=0.6, ls=(0, (2, 2)), zorder=0)
    axd.axvline(16, color="0.6", lw=0.7, ls=":", zorder=0)
    axd.set_xticks([4, 8, 12, 16, 20, 24, 32, 40])
    axd.set_xlabel("Tests per person per season")
    axd.set_ylabel("Ceiling kept, scenario-wise\nmean budget (%)")
    axd.set_title("Above 12 tests under half is kept, except surges")
    axd.set_ylim(0, 120)
    axd.margins(x=0.04)
    panel_letter(axd, "d", dx=-0.22)
    hs = [Line2D([], [], color=STY[p][0], marker=STY[p][1], ms=4, lw=1.2, label=name) for p, name in sel]
    hs += [Line2D([], [], color="0.3", marker="o", ms=4, mfc="white", ls="none", label="Interpolated: frontier points\n>9 tests apart"),
           Line2D([], [], color="0.3", lw=0.9, ls=(0, (3, 2)), alpha=0.7, label="c, dashed: Stage 1 rule family"),
           Line2D([], [], color="0.6", lw=0.7, ls=":", label="16 tests (headline spend)")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, title="Setting (other levers at base)")
    fig.tight_layout(h_pad=1.6, w_pad=2.6, rect=(0, 0.14, 1, 1))
    save(fig, out / "fig3_ceiling_across_spend.png", 7.2)


def fig_alloc(out, A, aq):
    D = am.design()
    SET = [str(s) for s in A["settings"]]
    si_ = {s_: i for i, s_ in enumerate(SET)}
    fb = aq["ceiling_mf"][0].shape[1] - 1
    REG = ["independent", "sparse", "heterogeneous", "traveling_wave", "synchronized"]
    REGLAB = {"independent": "Independent", "sparse": "Sparse", "heterogeneous": "Heterogeneous", "traveling_wave": "Travelling wave",
              "synchronized": "Synchronized"}

    def sid_of(regime, scale, lever="none"):
        return next(s_ for s_ in SET if D[s_].regime == regime and D[s_].capacity_scale == scale and D[s_].lever == lever)

    def val(key, s_, j=fb):
        i = si_[s_]
        return aq[key][0][i, j], aq[key][1][i, j], aq[key][2][i, j]
    ok4 = []
    for scale in (0.5, 1.0, 2.0):
        ce = {r_: val("ceiling_mf", sid_of(r_, scale))[0] for r_ in REG}
        ok4.append(min(ce["independent"], ce["sparse"]) > max(ce["heterogeneous"], ce["traveling_wave"], ce["synchronized"])
                   and val("when_gain_sim", sid_of("traveling_wave", scale))[2] < 0 and val("when_gain_sim", sid_of("synchronized", scale))[0] < 0)
    CLAIMS["Figure 6: Adapting pays most where counties' epidemics are independent; the rule loses where they move together"] = ok4
    d_surge = {r_: val("ceiling_mf", sid_of(r_, 1.0, "local_surge"))[0] - val("ceiling_mf", sid_of(r_, 1.0))[0] for r_ in REG}
    d_wide = {r_: val("ceiling_mf", sid_of(r_, 1.0, "wide_transmission"))[0] - val("ceiling_mf", sid_of(r_, 1.0))[0] for r_ in REG}
    CLAIMS["Figure 7: A one-county surge changes little (no ceiling moves 2 per 1,000); wide uncertainty raises the ceiling, most where counties are sparse"] = (
        max(abs(v_) for v_ in d_surge.values()) < 2 and max(d_wide, key=d_wide.get) == "sparse",
        {k_: round(float(v_), 2) for k_, v_ in d_surge.items()}, {k_: round(float(v_), 2) for k_, v_ in d_wide.items()})
    ys = np.arange(len(REG))[::-1].astype(float)
    HS = [Line2D([], [], color=COL["known"], marker="o", ms=4, lw=1.0, label="Scenario known in advance (ceiling)"),
          Line2D([], [], color=COL["learn14"], marker="o", ms=4, mfc="white", ls="none", mew=1.2, label="Scenario revealed on day 14"),
          Line2D([], [], color=COL["rule"], marker="s", ms=3.5, lw=1.0, label="Tuned hotspot rule")]

    def forest(ax, rows_, head):
        for (s_, y0) in rows_:
            e, lo, hi = val("ceiling_mf", s_)
            ax.errorbar(e, y0 + 0.22, xerr=[[e - lo], [hi - e]], fmt="o", ms=4, color=COL["known"], lw=1.0, capsize=0, zorder=3)
            ax.plot(val("learn14_gain_mf", s_)[0], y0, "o", ms=4, mfc="white", mec=COL["learn14"], mew=1.2, zorder=3)
            e3, lo3, hi3 = val("when_gain_sim", s_)
            ax.errorbar(e3, y0 - 0.22, xerr=[[e3 - lo3], [hi3 - e3]], fmt="s", ms=3.5, color=COL["rule"], lw=1.0, capsize=0, zorder=3)
        ax.axvline(0, color="0.55", lw=0.8, zorder=1)
        for y0 in ys[:-1] - 0.5:
            ax.axhline(y0, color="0.9", lw=0.6, zorder=0)
        ax.set_title(head)
        ax.set_xlabel("Infections averted per 1,000\nvs best fixed schedule")
        ax.margins(x=0.06)

    def figure_rows(heads_sids, name, header):
        apply_figure_style(sizes=(9, 8, 7))
        fig, axes = plt.subplots(1, len(heads_sids), figsize=(6.9, 3.15), sharey=True)
        for ax, (head, sids) in zip(axes, heads_sids):
            forest(ax, list(zip(sids, ys)), head)
        axes[0].set_yticks(ys)
        axes[0].set_yticklabels([REGLAB[r_] for r_ in REG])
        axes[0].set_ylim(ys.min() - 0.5, ys.max() + 0.5)
        xl = (min(a.get_xlim()[0] for a in axes), max(a.get_xlim()[1] for a in axes))
        for a in axes:
            a.set_xlim(*xl)
        for a, L in zip(axes, "abc"):
            panel_letter(a, L, dx=-0.08 if L != "a" else -0.55)
        fig.legend(handles=HS, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(header, x=0.01, ha="left", fontsize=plt.rcParams["axes.titlesize"])
        fig.tight_layout(w_pad=0.8, rect=(0, 0.07, 1, 0.97))
        save(fig, out / name, 7.2)

    # Methods: fig4_allocation_by_regime_and_budget.png
    # 1. Allocation-map cluster runs: ten counties (361,144 people), five network regimes, each with 200 training and 100 test scenarios drawn fresh from the registered design; daily capacity and kits scaled by 0.5, 1 or 2.
    # 2. Per class, infections and tests per person were averaged over the test scenarios at each of 21 prices per test (11 doubling, then the 10 half-steps between them); each class's lower convex hull of (tests, infections) was read at the largest spend that every class reaches (about the season's capacity); the scenario-known class mixes its schedules within each scenario.
    # 3. Plotted: the best fixed weekly county schedule's infections minus each class's, per 1,000 people. Scenario-known and day-14 schedules scored under mean field; the tuned hotspot rule (positivity-switched spend allowed) and the fixed schedule it is compared with, in the stochastic simulator (16 replicates per scenario).
    # 4. Bars: 95% scenario-bootstrap intervals (2,000 resamples of the test scenarios, frontiers and the comparison spend recomputed each time); none for the day-14 class.
    figure_rows([(h, [sid_of(r_, sc) for r_ in REG]) for h, sc in (("Budget ≈1 test per person", 0.5), ("≈2 tests (registered)", 1.0), ("≈4 tests per person", 2.0))],
                "fig4_allocation_by_regime_and_budget.png",
                "Adapting pays most where counties' epidemics are independent; the rule loses where they move together")
    # Methods: fig5_allocation_levers.png
    # 1. Allocation-map cluster runs, registered budget (about 2 tests per person per season): no lever, a ten-fold importation surge for 21 days in one county (county and start week drawn per scenario), or transmission levels spread to ±90% of their centre.
    # 2. Per class, infections and tests per person were averaged over the 100 test scenarios at each of 21 prices per test; each class's lower convex hull was read at the largest spend that every class reaches (lower with wide uncertainty, where the scenario-known schedules stop screening mild seasons); the scenario-known class mixes its schedules within each scenario.
    # 3. Plotted: the best fixed weekly county schedule's infections minus each class's, per 1,000 people; scenario-known and day-14 schedules under mean field, the tuned hotspot rule and its comparator in the stochastic simulator (16 replicates).
    # 4. Bars: 95% scenario-bootstrap intervals (2,000 resamples of the test scenarios); none for the day-14 class.
    figure_rows([(h, [sid_of(r_, 1.0, lv_) for r_ in REG]) for h, lv_ in (("No lever", "none"), ("One-county surge", "local_surge"), ("Wide transmission uncertainty", "wide_transmission"))],
                "fig5_allocation_levers.png",
                "A one-county surge changes little; wide uncertainty raises the ceiling, most where counties are sparse")


def fig_frontiers(out, Z, pi):
    rmc = pd.read_csv(SD / "regime_map.csv")
    rl = pd.read_csv(SD / "stage2_allocation" / "rl_map.csv")
    fine = Z["fine_spend"]

    def hull(x, y):
        h = rm.lower_hull(x, y)
        hx, hy = x[h], y[h]
        k = int(np.argmin(hy))
        return hx[:k + 1], hy[:k + 1]

    def read(hx, hy, s):
        return np.nan if s < hx[0] or s > hx[-1] else float(np.interp(s, hx, hy))

    def class_pts(point, cls):
        d = rmc[(rmc.point == point) & (rmc["class"] == cls) & (rmc.scored_by == "simulator")]
        return d.tests_per_person.to_numpy(), d.infections_per_1000.to_numpy()

    def rl_pts(setting):
        d = rl[(rl.setting == setting) & rl.selected & ~rl.oracle]
        return d.test_tests_per_person.to_numpy(), d.test_infections_per_1000.to_numpy()
    PANELS = [("p000", "base", "Base setting", 4.0), ("p011", "spread09", r"Transmission level uncertain to $\pm$90%", 6.0)]
    STYLE = {"static": ("Best fixed calendar", "#8c8c8c", "-", 1.3, "s"),
             "known": ("Scenario known in advance", "#222222", "-", 1.3, "D"),
             "rule": ("Re-tuned threshold rule", "#d68a00", "-", 1.1, "^"),
             "rl": ("Learned policy", "#1f5fa6", "-", 1.8, "o")}
    apply_figure_style(sizes=(9, 8, 7))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True)
    for k, (ax, (pid, setting, title, s0)) in enumerate(zip(axes, PANELS)):
        lines = {}
        for cls in ("static", "known", "rule", "rl"):
            x, y = rl_pts(setting) if cls == "rl" else class_pts(pid, cls)
            lab, col, ls, lw, mk = STYLE[cls]
            keep = x <= 31
            ax.plot(x[keep], y[keep], ls="none", marker=mk, ms=2.6, mfc="white", mec=col, mew=0.7, zorder=3)
            if cls == "known":    # the scenario-known class mixes within each scenario: its frontier lies on or below these points' hull
                hx, hy = fine, 1000 * Z["known_curve_sim"][pi[pid]]
                good = np.isfinite(hy)
                hx, hy = hx[good], hy[good]
                kk = int(np.argmin(hy))
                hx, hy = hx[:kk + 1], hy[:kk + 1]
            else:
                hx, hy = hull(x, y)
            lines[cls] = (hx, hy)
            hk = hx <= 31
            ax.plot(hx[hk], hy[hk], color=col, ls=ls, lw=lw, label=lab, zorder=2 if cls != "rl" else 4)
        f, kn = read(*lines["static"], s0), read(*lines["known"], s0)
        CLAIMS[f"Figure 1, {setting}: ceiling at {s0:g} tests (simulator), per 1,000"] = round(f - kn, 2)
        ax.axvline(s0, color="0.6", lw=0.7, ls=":", zorder=1)
        ax.annotate("", xy=(s0, kn), xytext=(s0, f), arrowprops=dict(arrowstyle="<->", lw=0.9, color="#222222", shrinkA=0, shrinkB=0), zorder=5)
        ax.set_yscale("log")
        ax.set_xlim(0, 31)
        ax.set_ylim(8, 900)
        ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Tests per person per season")
        ax.set_title(title, fontsize=8)
        panel_letter(ax, "ab"[k])
    axes[0].set_ylabel("Infections per 1,000 people")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    # Methods: fig_frontiers.png
    # 1. Two single-site settings of the regime map (178,793 people): the base, and transmission levels uncertain to ±90% of their centre.
    # 2. Each point is one policy chosen at one of 27 prices per test, or for the fixed class a calendar of the nested family with the least training loss at some price (the learned policy: at its registered prices), scored on Stage 1's 100 test scenarios in the stochastic simulator (16 replicates each): its average tests per person and infections per 1,000 people.
    # 3. Classes: the best fixed calendar, calendars chosen with each scenario known, the re-tuned threshold rule, and the learned policy (validation-selected seed at each of its prices); policies spending more than 31 tests per person are not drawn.
    # 4. Lines: each class's lower convex hull, from its least spend to its fewest infections; a spend between two vertices mixes the two policies across seasons. The scenario-known line mixes within each scenario (chosen in mean field, scored in the simulator), so it can lie below its points' hull.
    # 5. Arrows: the ceiling, the fixed calendar's line minus the scenario-known line, at 4 and 6 tests per person.
    save(fig, out / "fig_frontiers.png", 6.5)


def main(argv):
    out = pathlib.Path(argv[1]) if len(argv) > 1 else HERE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    Z, q, gap, A, aq = load()
    points, sweeps = rm.design()
    P = [str(p) for p in Z["points"]]
    pi = {p: i for i, p in enumerate(P)}
    SPEND = Z["spend"]
    fig_frontiers(out, Z, pi)
    fig_levers(out, Z, q, sweeps, pi, SPEND)
    fig_grid(out, q, gap, sweeps, pi, SPEND)
    fig_spend(out, Z, q, gap, pi, SPEND)
    fig_alloc(out, A, aq)
    print("\nTitles and claims:")
    for k, v in CLAIMS.items():
        print(f"  {k}: {v}")
    return CLAIMS


if __name__ == "__main__":
    main(sys.argv)
