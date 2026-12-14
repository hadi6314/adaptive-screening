"""The figures' style: matplotlib settings, panel letters and a light layout check.

The figure scripts (stage1_figures.py, fig_stylized.py, stage2_figures_single.py, stage2_figures_alloc.py) import
these three functions; with matplotlib 3.11.2 they redraw the shipped PNG files pixel for pixel.
"""

from __future__ import annotations

import itertools

import matplotlib as mpl


def apply_figure_style(*, sizes=(9, 8, 7)):
    """Open frame (left and bottom spines), outward ticks, frameless legends, left-aligned regular titles and 400-dpi
    saving with a tight bounding box. ``sizes`` is (titles and axis labels, legends, tick labels) in points."""
    base, secondary, tick = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelweight": "normal",
        "lines.linewidth": 1.5,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    """A bold lower-case panel letter just outside the axes' top-left corner, one point above the base font size."""
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams["font.size"] + 1, va="bottom", ha="left")


def render_check(fig, bbox_inches=None, final_width_in=None, min_pt=None):
    """Check the drawn figure's text: labels that overlap each other, and labels smaller than ``min_pt`` points once
    the figure is printed ``final_width_in`` inches wide. Other layout problems are not checked (returned as ())."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    width = fig.get_size_inches()[0]
    if bbox_inches == "tight":
        width = fig.get_tightbbox(renderer).width
    scale = final_width_in / width if final_width_in else 1.0
    small = [(t.get_text(), round(t.get_fontsize() * scale, 1)) for t in texts
             if min_pt is not None and t.get_fontsize() * scale < min_pt]
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    overlaps = [(a.get_text(), b.get_text()) for (a, ea), (b, eb) in itertools.combinations(boxes, 2)
                if ea.overlaps(eb) and ea.width > 0 and eb.width > 0]
    return {"overlaps": overlaps, "outside": (), "cut": (), "small": small, "on_data": ()}
