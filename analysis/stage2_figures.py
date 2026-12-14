"""Stage 2's six figures (Section 8.6 and Appendix G), as the analysis notebook drew them.

The figure code is the notebook's, unchanged: analysis/stage2_figures_single.py (one site: gains by spend, the oracle
check, learning curves) and analysis/stage2_figures_alloc.py (ten counties: the same three). This script supplies what
the notebook's comparison cells gave that code: the registered Stage 2 runs, Stage 1's first map runs (the classes at
doubling prices that the registered comparison reads), the registered comparison's tables in source_data/stage2 and
source_data/stage2_allocation, and the notebook's own lower hull and interpolation. With the figure style in
analysis/figure_style.py it reproduces the shipped PNG files.

Usage (from the repository root):
    PYTHONPATH=src python -P analysis/stage2_figures.py rl_single=RLS.json rl_allocation=RLA.json \\
        regime_map=RM1.json regime_map_rules=RR1.json allocation_map=AM1.json [out=figures] [check=yes]
With check=yes the new files are compared, pixel by pixel, with the ones in figures/.
"""

from __future__ import annotations

import json
import os
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from voa.regimemap import budget_frontier  # noqa: E402
from voa.rl.settings import ALLOC, SINGLE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "source_data")
FIGS = (("gains_figure", "stage2_gains_by_spend.png"), ("oracle_figure", "stage2_oracle_check.png"),
        ("curves_figure", "stage2_learning_curves.png"))
AFIGS = (("alloc_gains_figure", "stage2_allocation_gains_by_spend.png"),
         ("alloc_oracle_figure", "stage2_allocation_oracle_check.png"),
         ("alloc_curves_figure", "stage2_allocation_learning_curves.png"))


def lower_hull(x, y):
    """The notebook's lower hull (NumPy only), from the least spend."""
    pts = sorted(set(zip(x, y)))
    h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
            h.pop()
        h.append(p)
    return np.array(h)


def read(x, y, s):
    h = lower_hull(x, y)
    if budget_frontier():   # Equation (2) (VOA_FRONTIER=budget): up to the fewest infections, flat beyond
        h = h[: int(np.argmin(h[:, 1])) + 1]
        if s >= h[0, 0] - 1e-12:
            s = min(s, h[-1, 0])
    if s < h[0, 0] - 1e-12 or s > h[-1, 0] + 1e-12:
        return np.nan
    return float(np.interp(s, h[:, 0], h[:, 1]))


def same_image(a, b):
    from PIL import Image
    x, y = np.asarray(Image.open(a).convert("RGBA")), np.asarray(Image.open(b).convert("RGBA"))
    if x.shape != y.shape:
        return f"sizes differ: {x.shape} vs {y.shape}"
    d = np.abs(x.astype(int) - y.astype(int)).max(axis=2)
    return "identical" if not d.any() else f"{100 * (d > 0).mean():.3f}% of pixels differ (largest {d.max()})"


def main(argv):
    o = dict(a.split("=", 1) for a in argv[1:])
    out = o.get("out", os.path.join(HERE, "..", "figures"))
    os.makedirs(out, exist_ok=True)
    RM, RR, AM = (json.load(open(o[k])) for k in ("regime_map", "regime_map_rules", "allocation_map"))
    res_s = json.load(open(o["rl_single"]))["results"]
    res_a = json.load(open(o["rl_allocation"]))["results"]

    POINT = dict(SINGLE)

    def class_points(setting, cls):
        rows = sorted([r for r in RM["results"] if r["point"] == POINT[setting]], key=lambda r: r["price"])
        if cls == "rule":
            rules = {r["price"]: r for r in RR["results"] if r["point"] == POINT[setting]}
            recs = [rules[r["price"]]["rule_class"] for r in rows]
        else:
            recs = [r["classes"][cls] for r in rows]
        return [np.mean(c["sim_tests"]) for c in recs], [np.mean(c["sim_inf"]) for c in recs]

    single = dict(RM=RM, RR=RR, POINT=POINT, res=res_s, pd=pd, lower_hull=lower_hull, read=read, class_points=class_points,
                  m=pd.read_csv(os.path.join(SD, "stage2", "rl_map.csv")),
                  eq=pd.read_csv(os.path.join(SD, "stage2", "rl_equal_spend.csv")),
                  orc=pd.read_csv(os.path.join(SD, "stage2", "rl_oracle_check.csv")))
    ns = runpy.run_path(os.path.join(HERE, "stage2_figures_single.py"), init_globals=single)
    for fn, name in FIGS:
        plt.close(ns[fn](os.path.join(out, name)))

    SID = dict(ALLOC)
    ACLS = {"fixed": "fixed", "known": "known", "day14": "learn14", "rule": "hotspot_when", "rule_fixed_spend": "hotspot"}
    ma = pd.read_csv(os.path.join(SD, "stage2_allocation", "rl_map.csv"))

    def alloc_points(setting, cls):
        rows = sorted([r for r in AM["results"] if r["setting"] == SID[setting]], key=lambda r: r["price"])
        return ([np.mean(r["classes"][ACLS[cls]]["sim_tests"]) for r in rows],
                [np.mean(r["classes"][ACLS[cls]]["sim_inf"]) for r in rows], rows)

    def selected_alloc(setting):
        keep = {(round(float(p), 10), int(s)) for p, s in ma[(ma.setting == setting) & ma.selected & ~ma.oracle][["price", "seed"]].values}
        return sorted((r for r in res_a if r["setting"] == setting and not r["oracle"]
                       and (round(float(r["price"]), 10), int(r["seed"])) in keep), key=lambda r: r["price"])

    helpers = {k: ns[k] for k in ("apply_figure_style", "set_frame", "panel_letter", "goodness_arrow", "panel_crops",
                                   "render_check") if k in ns}
    alloc = dict(helpers, res=res_a, SID=SID, ma=ma, pd=pd, read=read, alloc_points=alloc_points, selected_alloc=selected_alloc,
                 eq=pd.read_csv(os.path.join(SD, "stage2_allocation", "rl_equal_spend.csv")),
                 orc=pd.read_csv(os.path.join(SD, "stage2_allocation", "rl_oracle_check.csv")))
    na = runpy.run_path(os.path.join(HERE, "stage2_figures_alloc.py"), init_globals=alloc)
    for fn, name in AFIGS:
        plt.close(na[fn](os.path.join(out, name)))
    for _, name in FIGS + AFIGS:
        msg = ""
        if o.get("check") == "yes":
            msg = same_image(os.path.join(out, name), os.path.join(HERE, "..", "figures", name))
        print(f"{name}: written {msg}")


if __name__ == "__main__":
    main(sys.argv)
