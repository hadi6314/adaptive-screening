# Stage 2, Part 1 figures: the code that drew them in the analysis notebook, unchanged. Run by
# analysis/stage2_figures.py, which supplies RM, RR, POINT, res, m, eq, orc, lower_hull/read and class_points.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style, panel_letter, render_check  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

apply_figure_style(sizes=(9, 8, 7))

PANELS = [("base", "Base point", (3.0, 17.0)),
          ("turnaround4", "Results after 4 days", (6.0, 17.0)),
          ("sensitivity05", "Test sensitivity 0.5", (3.0, 9.0)),
          ("spread09", "Transmission ±90% (control)", (5.0, 17.0))]
STYLE = {"known": ("Scenario known in advance (ceiling)", "#222222", "-", 1.3),
         "learn14": ("Scenario revealed on day 14", "#8c8c8c", "--", 1.1),
         "rl": ("Learned policy", "#1f5fa6", "-", 1.8),
         "rule": ("Re-tuned threshold rule", "#d68a00", "-", 1.1)}


def selected_runs(setting):
    keep = {(round(float(p), 10), int(s)) for p, s in m[(m.setting == setting) & m.selected & ~m.oracle][["price", "seed"]].values}
    return sorted((r for r in res if r["setting"] == setting and not r["oracle"]
                   and (round(float(r["price"]), 10), int(r["seed"])) in keep), key=lambda r: r["price"])


def selected_points(setting):
    sel = selected_runs(setting)
    return [float(np.mean(r["test"]["sim_tests"])) for r in sel], [float(np.mean(r["test"]["sim_inf"])) for r in sel]


def gains_figure(path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for k, (ax, (setting, title, (lo, hi))) in enumerate(zip(axes.ravel(), PANELS)):
        grid = np.linspace(lo, hi, 400)
        fx, fy = class_points(setting, "static")
        fixed = np.array([read(fx, fy, s) for s in grid])
        for cls in ("known", "learn14", "rule", "rl"):
            if cls == "rl":
                x, y = selected_points(setting)
            else:
                x, y = class_points(setting, cls)
            vals = np.array([read(x, y, s) for s in grid])
            label, colour, ls, lw = STYLE[cls]
            ax.plot(grid, 1000 * (fixed - vals), color=colour, ls=ls, lw=lw, label=label, zorder=3 if cls == "rl" else 2)
        rows = eq[(eq.setting == setting) & (eq.class_rl == "validation-selected")]
        for _, r in rows.iterrows():
            if not lo <= r.tests_per_person <= hi:
                continue
            v, l, h = r.rl_gain_over_fixed_per_1000, r.rl_gain_over_fixed_per_1000_lo95, r.rl_gain_over_fixed_per_1000_hi95
            ax.errorbar([r.tests_per_person], [v], yerr=[[v - l], [h - v]], fmt="o" if r.primary else "o", ms=3.5,
                        mfc=STYLE["rl"][1] if r.primary else "white", mec=STYLE["rl"][1], ecolor=STYLE["rl"][1],
                        elinewidth=0.9, capsize=2, zorder=4)
        ax.axhline(0, color="0.55", lw=0.8, zorder=1)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(lo - 0.3, hi + 0.3)
        ax.margins(y=0.06)
        if k >= 2:
            ax.set_xlabel("Tests per person per season")
        if k % 2 == 0:
            ax.set_ylabel("Infections averted per 1,000\nvs best fixed calendar")
        panel_letter(ax, "abcd"[k])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6, w_pad=2.0)
    fig.savefig(path)
    return fig


def oracle_figure(path):
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    labels = []
    names = {"base": "Base", "turnaround4": "Results after\n4 days"}
    for i, ((setting, price), g) in enumerate(orc.groupby(["setting", "price"], sort=False)):
        labels.append(names[setting] + f",\n{price:g} per test")
        for j, oracle in enumerate((True, False)):
            r = g[g.oracle == oracle].iloc[0]
            v, l, h = 100 * r.share_of_ceiling, 100 * r.share_of_ceiling_lo95, 100 * r.share_of_ceiling_hi95
            colour = "#1f5fa6" if not oracle else "#6a3d9a"
            ax.errorbar([i + (j - 0.5) * 0.28], [v], yerr=[[v - l], [h - v]], fmt="o", ms=4, color=colour, capsize=2,
                        elinewidth=0.9, label=("Told the scenario (oracle)" if oracle else "From reports only") if i == 0 else None)
    ax.axhline(80, color="0.5", lw=0.8, ls="--")
    ax.text(0.5, 81.5, "80% rule", color="0.4", fontsize=7, ha="center", va="bottom")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Share of the ceiling captured (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def curves_figure(path):
    import matplotlib as mpl
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey=True)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("viridis_dark", mpl.colormaps["viridis"](np.linspace(0, 0.92, 256)))
    norm = mpl.colors.LogNorm(vmin=0.0004, vmax=0.1024)
    for k, (ax, (setting, title, _)) in enumerate(zip(axes.ravel(), PANELS)):
        for r in selected_runs(setting):
            rows = [c for c in r["curve"] if c.get("valid_loss") is not None]
            it = np.array([c["iteration"] for c in rows])
            v = 1000 * np.array([c["valid_loss"] for c in rows])
            gain = v[0] - v.min()
            if gain <= 0:
                continue
            colour = cmap(norm(r["price"]))
            ax.plot(it, (v[0] - v) / gain, color=colour, lw=1.0)
            b = int(np.flatnonzero(it == r["best_iteration"])[0])
            ax.plot([it[b]], [1.0], "o", ms=3, color=colour)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_title(title, fontsize=8)
        if k >= 2:
            ax.set_xlabel("Iteration")
        if k % 2 == 0:
            ax.set_ylabel("Share of the policy's\nfinal improvement")
        panel_letter(ax, "abcd"[k], dx=-0.2)
    fig.tight_layout(rect=(0, 0, 0.88, 1), h_pad=1.4, w_pad=1.6)
    cax = fig.add_axes([0.905, 0.2, 0.018, 0.6])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Price per test")
    fig.savefig(path)
    return fig
