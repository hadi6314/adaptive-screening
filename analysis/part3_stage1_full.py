"""Part 3, secondary analyses 2 and 4 at the county settings' full budget on Stage 1's test banks, read as registered.

Part 3 of the pre-registration reads the controls (secondary analysis 2) and the classes on the learned policies' menu
(secondary analysis 4) on Stage 1's test banks "as registered": every frontier recomputed in each resample, at the
registered spends. At the county settings' full budget, the registered reading (Part 2, scripts/rl_compare.py)
recomputes the budget in each resample as the largest spend that every registered class reaches. The committed
scripts/fresh_compare.py passed the sample's full budget as a fixed number instead. It also averaged the policies'
tests in another way than the reading does, and the two averages differ in the last bit, so the class that sets the
budget was not read there. This script reads those rows as registered. It is a reported deviation (Part 3, runs and
deviations); every other row, and every fresh-bank row, is as fresh_compare.py wrote it.

Check: with the registered classes alone, the rows equal Part 2's registered ones (source_data/stage2_allocation/
rl_equal_spend.csv), estimates and intervals.

Writes OUT_DIR/stage1_full_budget.csv: per county setting, the registered classes, the two controls and the classes on
the menu at the full budget (two readings: ``registered and controls`` against the fixed schedule and its ceiling, and
``menu`` against the menu's fixed schedule and its ceiling), with Stage 1's paired resamples (2,000, seed as registered).

Usage (from the repository root):
    PYTHONPATH=src python -P analysis/part3_stage1_full.py OUT_DIR rl=SINGLE.json,ALLOC.json \\
        controls=CONTROLS.json fresh=FRESH.json menu=MENU.json allocation_map=E.json,F.json
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import fresh_compare as fc  # noqa: E402  (the committed comparison's loaders)

from voa.regimemap import at_spend  # noqa: E402
from voa.rl.compare import BOOT_SEED, N_BOOT, _means, _quantities, hull_gap  # noqa: E402
from voa.rl.settings import ALLOC  # noqa: E402


def read_full(classes: dict, ix, registered) -> tuple:
    """Every class at the full budget on the scenarios ``ix``: the largest spend that every registered class reaches,
    from the same averages as the frontiers (``voa.rl.compare._means``)."""
    means = _means(classes, ix)
    xs = np.array([min(float(means[c][1].max()) for c in registered)])
    return {c: at_spend(t, i, xs) for c, (i, t) in means.items()}, xs


def compare_full(classes: dict, registered, ref="fixed", ceiling="known", pairs=(), n_boot=N_BOOT, seed=BOOT_SEED,
                 coverage=0.95) -> dict:
    """``voa.rl.compare.compare`` at spend "full", with the full budget set by the registered classes only (the controls
    and the menu classes are read at it, as the registered spends require)."""
    classes = {c: (np.asarray(i, float), np.asarray(t, float)) for c, (i, t) in classes.items()}
    S = next(iter(classes.values()))[0].shape[1]
    vals, xs = read_full(classes, np.arange(S), registered)
    est = _quantities(vals, xs, ref, ceiling, pairs)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in est}
    for _ in range(n_boot):
        bv, bx = read_full(classes, rng.integers(0, S, S), registered)
        for k, v in _quantities(bv, bx, ref, ceiling, pairs).items():
            boot[k].append(v)
    row = {"spend": float(xs[0])}
    for k, v in est.items():
        b = np.array([x[0] for x in boot[k]], float)
        ok = np.isfinite(b)
        row[k] = float(v[0])
        if ok.mean() >= coverage and np.isfinite(v[0]):
            row[f"{k}_lo95"], row[f"{k}_hi95"] = (float(x) for x in np.quantile(b[ok], [0.025, 0.975]))
        else:
            row[f"{k}_lo95"] = row[f"{k}_hi95"] = float("nan")
    full_means = _means(classes, np.arange(S))
    for c, (mi, mt) in full_means.items():
        row[f"hull_gap_{c}"] = hull_gap(mi, mt, xs[0])
    return row


def main(argv):
    out_dir = argv[1]
    o = dict(a.split("=", 1) for a in argv[2:])
    os.makedirs(out_dir, exist_ok=True)
    registered = []
    for p in o["rl"].split(","):
        registered += [r for r in fc.load(p)["results"] if not r.get("oracle")]
    controls = fc.load(o["controls"])["results"]
    fresh = fc.load(o["fresh"])
    maps_a = [fc.load(p) for p in o["allocation_map"].split(",")]
    menu = fc.load(o["menu"])
    rows = []
    for setting, sid in ALLOC.items():
        cls, _cap = fc.stage1_alloc(maps_a, fresh, sid, {"static_calendars": {}, "schedules": {}, "rules": {}})
        fit_rl, _score, _ = fc.learned_pairs(registered, fresh, setting)
        reg = {c: cls[c][0] for c in fc.REGISTERED if c in cls and c != "rl"}
        reg["rl"] = fit_rl
        names = list(reg)
        # the registered classes alone: must equal Part 2's registered reading
        rows.append({"setting": setting, "stage1_id": sid, "reading": "registered classes",
                     **compare_full(reg, names, pairs=[p for p in fc.PAIRS if p[0] in reg and p[1] in reg])})
        # with the controls beside them (secondary analysis 2)
        both = dict(reg)
        for c in ("calendar", "volume"):
            pair = fc.control_pairs(controls, setting, c)
            if pair is not None:
                both[c] = pair[0]
        rows.append({"setting": setting, "stage1_id": sid, "reading": "registered and controls",
                     **compare_full(both, names, pairs=[p for p in fc.PAIRS if p[0] in both and p[1] in both])})
        # the classes on the learned menu (secondary analysis 4), against the menu's own fixed schedule and ceiling
        mc = fc.menu_classes(menu, sid)
        if mc:
            m = {**{c: v[0] for c, v in mc.items()}, **reg}
            mpairs = (("rl", "menu_rule"), ("rl", "menu_day14_trained"), ("rl", "menu_known"), ("menu_fixed", "fixed"))
            rows.append({"setting": setting, "stage1_id": sid, "reading": "menu",
                         **compare_full(m, names, ref="menu_fixed", ceiling="menu_known", pairs=mpairs)})
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = os.path.join(out_dir, "stage1_full_budget.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main(sys.argv)
