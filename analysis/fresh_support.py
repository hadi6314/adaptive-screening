"""Part 3 on the fresh scenarios: what each frozen mixture spent, how far the registered reading moved it, and the
county comparators split into prices and menu (answers to the second pre-submission review, comments 3 and 4).

The registered reading (voa.rl.frozen) fixes each class's mixture between two policies on Stage 1's test bank and
scores it on the fresh bank. Its average spend there, T, differs from the target b, and the reading moves its
infections to b along the old bank's segment: I_b = I + slope (b - T). This script reports, for every class at every
registered spend, the two policies' own spends on the fresh scenarios, whether they bracket b (if neither does, the
move extrapolates), the mixture's spend T and the move per 1,000. It adds, as an exploratory reading without
intervals, each class re-interpolated on the fresh scenarios themselves (its hull over the fresh averages read at b).

Across counties it reads the map's fixed schedule at the registered prices (11), on the refined price grid (21) and on
the learned policies' weekly menu (21 prices) side by side, on Stage 1's test bank as registered (frontiers in every
resample, full budget as in analysis/part3_stage1_full.py) and on the fresh bank with frozen mixtures and the fresh
resamples: the steps from the registered fixed schedule to the refined one (prices) and from the refined one to the
menu's (menu and its search), with paired 95% intervals. The fresh column of Appendix Table G.22 comes from here.

Writes OUT_DIR/fresh_support.csv and OUT_DIR/menu_decomposition.csv. Every fresh-bank estimate of the registered
reading equals fresh_equal_spend.csv in OUT_DIR, or else source_data/part3's (checked).

Usage (from the repository root):
    PYTHONPATH=src python -P analysis/fresh_support.py OUT_DIR rl=SINGLE.json,ALLOC.json \\
        controls=CONTROLS.json fresh=FRESH.json menu=MENU.json regime_map=A.json,B.json regime_map_rules=C.json \\
        allocation_map=E.json,F.json
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)

import fresh_compare as fc  # noqa: E402  (the committed comparison's loaders and settings)
from part3_stage1_full import compare_full  # noqa: E402  (the full budget on Stage 1's banks, read as registered)

from voa.rl.compare import BOOT_SEED, N_BOOT, compare  # noqa: E402
from voa.rl.frozen import FRESH_BOOT_SEED, compare_frozen, mixture, read  # noqa: E402

try:  # the slope that moves a fresh score (registered: the segment below; Equation (2): the side of the move)
    from voa.rl.frozen import move_slope  # noqa: E402
except ImportError:  # a snapshot before the third review's frontier reading
    def move_slope(m, T):
        return m.slope

CLASSES = ("fixed", "known", "day14", "rule", "rule_fixed_spend", "rl", "calendar", "volume", "fixed_refined",
           "known_refined")


def support_rows(base, labels, primary, nums, cls):
    rows = []
    for lab, pr, b in zip(labels, primary, nums):
        for c in CLASSES:
            if c not in cls:
                continue
            (fi, ft), (si, st) = cls[c]
            m = mixture(fi, ft, b)
            r = {**base, "spend_level": lab, "primary": pr, "class": c, "target": b}
            if m is None:
                rows.append({**r, "mixture": "not reached"})
                continue
            st, si = np.asarray(st, float), np.asarray(si, float)
            t1, t2 = float(st[m.k1].mean()), float(st[m.k2].mean())
            I, T = read(m, si, st)
            mh = mixture(si, st, b)
            ms = move_slope(m, T)
            r.update({"mixture": "one policy" if m.k1 == m.k2 else "two policies", "k1": m.k1, "k2": m.k2,
                      "phi": m.phi, "slope_per_test": ms, "fresh_spend_k1": t1, "fresh_spend_k2": t2,
                      "fresh_spend": T, "spend_gap_pct": 100 * (T / b - 1),
                      "bracketed": bool(min(t1, t2) - 1e-12 <= b <= max(t1, t2) + 1e-12),
                      "move_per_1000": 1000 * ms * (b - T), "adjusted_infections_per_1000": 1000 * I,
                      "fresh_hull_infections_per_1000": 1000 * read(mh, si, st)[0] if mh is not None else float("nan")})
            rows.append(r)
    return rows


def main(argv):
    out_dir = argv[1]
    o = dict(a.split("=", 1) for a in argv[2:])
    os.makedirs(out_dir, exist_ok=True)
    registered = []
    for p in o["rl"].split(","):
        registered += [r for r in fc.load(p)["results"] if not r.get("oracle")]
    controls = fc.load(o["controls"])["results"]
    fresh = fc.load(o["fresh"])
    maps_r = [fc.load(p) for p in o["regime_map"].split(",")]
    rules = fc.load(o["regime_map_rules"])
    maps_a = [fc.load(p) for p in o["allocation_map"].split(",")]
    menu = fc.load(o["menu"])
    sup, dec = [], []
    chk = {"static_calendars": {}, "schedules": {}, "rules": {}}
    for setting in list(fc.SINGLE) + list(fc.ALLOC):
        single = setting in fc.SINGLE
        sid = fc.SINGLE.get(setting) or fc.ALLOC[setting]
        if single:
            cls, cap = fc.stage1_single(maps_r, rules, fresh, sid, chk), None
        else:
            cls, cap = fc.stage1_alloc(maps_a, fresh, sid, chk)
        fit_rl, score_rl, _ = fc.learned_pairs(registered, fresh, setting)
        cls["rl"] = (fit_rl, score_rl)
        for c in ("calendar", "volume"):
            pair = fc.control_pairs(controls, setting, c)
            if pair is not None:
                cls[c] = pair
        full = None if single else fc.full_spend({c: cls[c][0] for c in fc.REGISTERED if c in cls},
                                                 [c for c in fc.REGISTERED if c in cls])
        levels = fc.SPENDS[setting]
        nums = [float(s) if single else (full if s == "full" else s * cap) for s in levels]
        labels = [str(s) if single else ("full budget" if s == "full" else f"{int(100 * s)}% of capacity") for s in levels]
        primary = [s in fc.PRIMARY[setting] for s in levels]
        base = {"setting": setting, "stage1_id": sid}
        sup += support_rows(base, labels, primary, nums, cls)
        if single:
            continue
        mc = fc.menu_classes(menu, sid)
        pairs = (("fixed_refined", "fixed"), ("menu_fixed", "fixed_refined"), ("menu_fixed", "fixed"),
                 ("rl", "fixed"), ("rl", "fixed_refined"), ("rl", "menu_fixed"))
        names = ("fixed", "fixed_refined", "menu_fixed", "menu_known", "rl")
        both = {**cls, "menu_fixed": mc["menu_fixed"], "menu_known": mc["menu_known"]}
        old = {c: both[c][0] for c in names}
        rows = compare(old, nums, ref="menu_fixed", ceiling="menu_known", pairs=pairs, n_boot=N_BOOT, seed=BOOT_SEED)
        reg_names = [c for c in fc.REGISTERED if c in cls]
        for i, (lab, pr, row) in enumerate(zip(labels, primary, rows)):
            if levels[i] == "full":  # the full budget on Stage 1's bank, set by the registered classes in every resample
                row = compare_full({**{c: cls[c][0] for c in reg_names}, **old}, reg_names, ref="menu_fixed",
                                   ceiling="menu_known", pairs=pairs)
            dec.append({"bank": "stage1_test", **base, "spend_level": lab, "primary": pr, **row})
        rows = compare_frozen({c: both[c][0] for c in names}, {c: both[c][1] for c in names}, nums, ref="menu_fixed",
                              ceiling="menu_known", pairs=pairs, n_boot=N_BOOT, seed=FRESH_BOOT_SEED)
        for lab, pr, row in zip(labels, primary, rows):
            dec.append({"bank": "fresh", **base, "spend_level": lab, "primary": pr, **row})

    # check: every adjusted fresh-bank value of a registered class equals the committed comparison's
    eq_path = os.path.join(out_dir, "fresh_equal_spend.csv")  # the comparison of the same inputs (fresh_compare.py)
    if not os.path.exists(eq_path):
        eq_path = os.path.join(HERE, "..", "source_data", "part3", "fresh_equal_spend.csv")
    eq = pd.read_csv(eq_path)
    eq = eq[(eq.bank == "fresh") & (eq.variant == "validation-selected")]
    sp = pd.DataFrame(sup)
    worst = 0.0
    for c in ("fixed", "known", "day14", "rule", "rl", "calendar", "volume"):
        col = f"{c}_infections_per_1000"
        if col not in eq:
            continue
        m = sp[sp["class"] == c].merge(eq[["setting", "spend_level", col]].astype({"spend_level": str}),
                                       on=["setting", "spend_level"], how="inner")
        d = (m.adjusted_infections_per_1000 - m[col]).abs()
        worst = max(worst, float(np.nanmax(d.values)) if d.notna().any() else 0.0)
    print(f"largest difference from fresh_equal_spend.csv: {worst:.2e} per 1,000")
    assert worst < 1e-3, worst

    for name, rows in (("fresh_support.csv", sup), ("menu_decomposition.csv", dec)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(out_dir, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: fc.fmt(r.get(k, "")) for k in keys})
        print(f"{len(rows)} rows -> {os.path.join(out_dir, name)}")


if __name__ == "__main__":
    main(sys.argv)
