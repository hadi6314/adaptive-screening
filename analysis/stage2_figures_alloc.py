# Stage 2, Part 2 (allocation) figures: the code that drew them in the analysis notebook, unchanged. Run by
# analysis/stage2_figures.py, which supplies eq, orc, ma, res, SID, alloc_points, selected_alloc and read.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style, panel_letter, render_check  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

apply_figure_style(sizes=(9, 8, 7))

APANELS = [("independent_half", "Independent counties, half budget", 1.0),
           ("sparse_half", "Sparse links, half budget", 1.0),
           ("wave", "Travelling wave", 2.0),
           ("sync", "Synchronized counties", 2.0)]
ASTYLE = {"known": ("Scenario known in advance (ceiling)", "#222222", "-", 1.3),
          "day14": ("Scenario revealed on day 14", "#8c8c8c", "--", 1.1),
          "rl": ("Learned policy", "#1f5fa6", "-", 1.8),
          "rule": ("Tuned switching hotspot rule", "#d68a00", "-", 1.1)}


def alloc_class_xy(setting, cls):
    if cls == "rl":
        sel = selected_alloc(setting)
        return [float(np.mean(r["test"]["sim_tests"])) for r in sel], [float(np.mean(r["test"]["sim_inf"])) for r in sel]
    x, y, _ = alloc_points(setting, cls)
    return x, y


def alloc_gains_figure(path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for k, (ax, (setting, title, hi)) in enumerate(zip(axes.ravel(), APANELS)):
        grid = np.linspace(0.0, hi, 500)
        fx, fy = alloc_class_xy(setting, "fixed")
        fixed = np.array([read(fx, fy, s) for s in grid])
        for cls in ("known", "day14", "rule", "rl"):
            x, y = alloc_class_xy(setting, cls)
            vals = np.array([read(x, y, s) for s in grid])
            label, colour, ls, lw = ASTYLE[cls]
            ax.plot(grid, 1000 * (fixed - vals), color=colour, ls=ls, lw=lw, label=label, zorder=3 if cls == "rl" else 2)
        rows = eq[(eq.setting == setting) & (eq.class_rl == "validation-selected")]
        for _, r in rows.iterrows():
            v, l, h = r.rl_gain_over_fixed_per_1000, r.rl_gain_over_fixed_per_1000_lo95, r.rl_gain_over_fixed_per_1000_hi95
            colour = ASTYLE["rl"][1]
            ax.errorbar([r.tests_per_person], [v], yerr=[[v - l], [h - v]], fmt="o", ms=3.5,
                        mfc=colour if r.primary else "white", mec=colour, ecolor=colour, elinewidth=0.9, capsize=2, zorder=4)
        ax.axhline(0, color="0.55", lw=0.8, zorder=1)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-0.03 * hi, 1.03 * hi)
        ax.margins(y=0.06)
        if k >= 2:
            ax.set_xlabel("Tests per person per season")
        if k % 2 == 0:
            ax.set_ylabel("Infections averted per 1,000\nvs best fixed schedule")
        panel_letter(ax, "abcd"[k])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.6, w_pad=2.0)
    fig.savefig(path)
    return fig


def alloc_oracle_figure(path):
    o = orc[orc.setting.isin([s for s, _, _ in APANELS])]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    names = {"independent_half": "Independent,\nhalf budget", "wave": "Travelling\nwave"}
    labels = []
    for i, ((setting, price), g) in enumerate(o.groupby(["setting", "price"], sort=False)):
        labels.append(names[setting] + f",\n{price:g} per test")
        for j, oracle in enumerate((True, False)):
            r = g[g.oracle == oracle].iloc[0]
            v, l, h = 100 * r.share_of_ceiling, 100 * r.share_of_ceiling_lo95, 100 * r.share_of_ceiling_hi95
            colour = "#1f5fa6" if not oracle else "#6a3d9a"
            x = i + (j - 0.5) * 0.28
            lab = ("Told the scenario (oracle)" if oracle else "From reports only") if i == 0 else None
            if np.isfinite(l):
                ax.errorbar([x], [v], yerr=[[v - l], [h - v]], fmt="o", ms=4, color=colour, capsize=2, elinewidth=0.9, label=lab)
            else:  # no interval: fewer than 95% of resamples reach this spend on every frontier
                ax.plot([x], [v], "o", ms=4, mfc="white", mec=colour, label=lab)
    ax.axhline(80, color="0.5", lw=0.8, ls="--")
    ax.text(0.5, 81.5, "80% rule", color="0.4", fontsize=7, ha="center", va="bottom")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Share of the ceiling captured (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=4, color="#6a3d9a", label="Told the scenario (oracle)"),
               Line2D([], [], marker="o", ls="", ms=4, color="#1f5fa6", label="From reports only"),
               Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="0.35", label="No interval")]
    ax.legend(handles=handles, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def alloc_curves_figure(path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("viridis_dark", mpl.colormaps["viridis"](np.linspace(0, 0.92, 256)))
    norm = mpl.colors.LogNorm(vmin=0.01, vmax=0.64)
    for k, (ax, (setting, title, _)) in enumerate(zip(axes.ravel(), APANELS)):
        for r in selected_alloc(setting):
            rows = [c for c in r["curve"] if c.get("valid_loss") is not None]
            it = np.array([c["iteration"] for c in rows])
            v = 1000 * np.array([c["valid_loss"] for c in rows])
            if v[0] - v.min() <= 0:
                continue
            colour = cmap(norm(r["price"]))
            ax.plot(it, v[0] - v, color=colour, lw=1.0)
            b = int(np.flatnonzero(it == r["best_iteration"])[0])
            ax.plot([it[b]], [v[0] - v[b]], "o", ms=3, color=colour)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_title(title, fontsize=8)
        ax.margins(y=0.06)
        if k >= 2:
            ax.set_xlabel("Iteration")
        if k % 2 == 0:
            ax.set_ylabel("Improvement over the\nimitating policy (per 1,000)")
        panel_letter(ax, "abcd"[k], dx=-0.2)
    fig.tight_layout(rect=(0, 0, 0.88, 1), h_pad=1.4, w_pad=1.6)
    cax = fig.add_axes([0.905, 0.2, 0.018, 0.6])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Price per test")
    fig.savefig(path)
    return fig
