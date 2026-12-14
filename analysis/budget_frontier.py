"""Every frontier read as the manuscript's Equation (2) defines it, beside the registered readings (third pre-submission
review, 13 December 2026).

Equation (2) defines a class's frontier as the fewest infections at an average spend of at most b. The registered
analyses read each frontier at exactly b, on the whole lower convex hull of the class's policies, which beyond the
class's fewest infections rises with spend, and give no reading above its largest spend. voa.regimemap.FRONTIER
(VOA_FRONTIER=budget) reads every frontier as Equation (2) does instead: on the hull up to the fewest infections and
flat beyond; on the fresh scenarios a frozen mixture's move to the spend takes, at a hull point, the slope on the side
of the move (voa.rl.frozen.move_slope). analysis/reproduce.sh reruns the analyses that read frontiers that way in a copy
of the folder (EQ2_DIR); this script compares them with the registered result files and writes, into OUT_DIR
(default source_data/budget_frontier):

  - every result file whose values change, at its own path under OUT_DIR (the Equation (2) version; the county Stage 2
    files there hold the county rows only);
  - changes.csv: every reading whose estimate, 95% interval or wording changes, registered beside Equation (2):
    analysis, file, the row's keys, the quantity, and for each reading its estimate, interval and wording (ahead /
    behind / no clear difference where the interval decides; "no interval" or "not compared" otherwise); for the
    frozen readings on fresh scenarios also the estimate with the slope below at every hull point, the registered
    convention, where it differs;
  - summary.json: what changes and what does not.

Usage:
    PYTHONPATH=src python -P analysis/budget_frontier.py eq2=EQ2_DIR/source_data [out=source_data/budget_frontier]
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

ROOT = pathlib.Path(__file__).resolve().parents[1]
SD = ROOT / "source_data"
TOL = 5e-4  # below the tables' last digit: gains per 1,000 to one decimal, shares to a percent

GAIN = ["known_gain_over_fixed_per_1000", "rl_gain_over_fixed_per_1000", "rl_share_of_ceiling",
        "rl_ahead_of_calendar_per_1000", "rl_ahead_of_volume_per_1000", "rl_ahead_of_rule_per_1000",
        "calendar_gain_over_fixed_per_1000", "volume_gain_over_fixed_per_1000", "rule_gain_over_fixed_per_1000",
        "day14_gain_over_fixed_per_1000", "rl_registered_gain_over_fixed_per_1000"]
# (analysis, file, keys, quantities): "long" files carry one quantity per row (estimate, lo95, hi95, wording)
SPECS = [
    ("Stage 2, Stage 1's test scenarios", "stage2/rl_equal_spend.csv", ["setting", "spend_level", "class_rl"], GAIN),
    ("Stage 2, Stage 1's test scenarios", "stage2_allocation/rl_equal_spend.csv", ["setting", "spend_level", "class_rl"], GAIN),
    ("Part 3, fresh scenarios (primary)", "part3/fresh_primary.csv", ["setting", "spend_level", "quantity"], "long"),
    ("Part 3, every bank", "part3/fresh_equal_spend.csv", ["bank", "setting", "spend_level", "variant"], GAIN),
    ("Part 3, full budget on Stage 1's test scenarios", "part3/stage1_full_budget.csv", ["setting", "reading"], GAIN),
    ("Part 3, the learned menu", "part3/menu_equal_spend.csv", ["bank", "setting", "spend_level"], "auto"),
    ("Part 3, day 14 fitted on training", "part3/day14_trained_allocation.csv", ["setting", "scored_by", "spend_level"],
     ["ceiling_per_1000", "trained_gain_over_fixed_per_1000", "trained_share_of_ceiling"]),
    ("Part 4a, fresh scenarios (primary)", "part4/part4_capacity_primary.csv", ["setting", "spend_level", "quantity"], "long"),
    ("Part 4a, every bank", "part4/part4_capacity_equal_spend.csv", ["bank", "setting", "spend_level", "variant"], GAIN),
    ("Stage 2 against the refined classes", "stage2_refined_sensitivity.csv", ["setting", "spend_level"], "auto"),
    ("Capacity replay", "capacity_preseason/comparison.csv",
     ["section", "setting", "spend_level", "quantity", "bank", "reading"], "replay"),
    ("Allocation map", "allocation_equal_spend.csv", ["setting", "spend_level"],
     ["ceiling_per_1000_mf", "ceiling_per_1000_sim", "learn14_share_of_ceiling_mf", "learn14_share_of_ceiling_sim",
      "hotspot_gain_over_fixed_per_1000_sim", "hotspot_when_gain_over_fixed_per_1000_sim"]),
    ("Regime map", "regime_map_equal_spend.csv", ["point", "sweeps", "tests_per_person"],
     ["ceiling_per_1000_mf", "ceiling_per_1000_sim", "learn14_share_of_ceiling_mf", "rule_gain_over_static_per_1000_sim",
      "rule_share_of_ceiling_sim", "stage1_rule_gain_over_static_per_1000_sim"]),
]


def verdict(e, lo, hi) -> str:
    if not np.isfinite(e):
        return "not compared"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    return "ahead" if lo > 0 else ("behind" if hi < 0 else "no clear difference")


def _f(r, c):
    v = r.get(c, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _differs(a, b) -> bool:
    if np.isnan(a) and np.isnan(b):
        return False
    if np.isnan(a) != np.isnan(b):
        return True
    return abs(a - b) > TOL


def compare(analysis, rel, keys, qs, eq2):
    reg, new = pd.read_csv(SD / rel), pd.read_csv(eq2 / rel)
    keys = [k for k in keys if k in reg.columns and k in new.columns]
    for d in (reg, new):  # keys as text, a missing one as ""
        for k in keys:
            d[k] = d[k].astype(object).where(d[k].notna(), "").astype(str)
    if reg.duplicated(keys).any():  # rows not told apart by their keys: the same script wrote both in the same order
        if len(reg) != len(new) or not all((reg[k].astype(str) == new[k].astype(str)).all() for k in keys):
            raise SystemExit(f"{rel}: rows do not line up")
        m = new.add_suffix("_eq2").join(reg.add_suffix("_reg"))
        for k in keys:
            m[k] = new[k]
    else:
        m = new.merge(reg, on=keys, how="inner", suffixes=("_eq2", "_reg"))
    if len(m) != len(new):
        raise SystemExit(f"{rel}: {len(new)} rows under Equation (2), {len(m)} matched")
    if qs == "auto":
        qs = [c for c in reg.columns if c.endswith("_per_1000") or c.endswith("_share_of_ceiling")]
        qs = [c for c in qs if not c.endswith("_lo95") and not c.endswith("_hi95") and is_numeric_dtype(reg[c])]
    out = []
    for _, r in m.iterrows():
        base = {"analysis": analysis, "file": rel, **{k: r[k] for k in keys}}
        if qs == "long":
            e0, l0, h0 = (_f(r, c + "_reg") for c in ("estimate", "lo95", "hi95"))
            e1, l1, h1 = (_f(r, c + "_eq2") for c in ("estimate", "lo95", "hi95"))
            w0, w1 = str(r.get("wording_reg", "")), str(r.get("wording_eq2", ""))
            if any(_differs(x, y) for x, y in ((e0, e1), (l0, l1), (h0, h1))) or w0 != w1:
                out.append({**base, "registered": e0, "registered_lo95": l0, "registered_hi95": h0,
                            "registered_reading": w0 if w0 != "nan" else "", "eq2": e1, "eq2_lo95": l1,
                            "eq2_hi95": h1, "eq2_reading": w1 if w1 != "nan" else ""})
            continue
        if qs == "replay":
            for side in ("registered", "replayed"):
                e0, l0, h0 = (_f(r, side + s + "_reg") for s in ("", "_lo95", "_hi95"))
                e1, l1, h1 = (_f(r, side + s + "_eq2") for s in ("", "_lo95", "_hi95"))
                if any(_differs(x, y) for x, y in ((e0, e1), (l0, l1), (h0, h1))):
                    out.append({**base, "quantity": f"{r['quantity']} ({side})", "registered": e0,
                                "registered_lo95": l0, "registered_hi95": h0, "registered_reading": verdict(e0, l0, h0),
                                "eq2": e1, "eq2_lo95": l1, "eq2_hi95": h1, "eq2_reading": verdict(e1, l1, h1)})
            continue
        for q in qs:
            if q + "_reg" not in r.index:
                continue
            e0, l0, h0 = (_f(r, q + s + "_reg") for s in ("", "_lo95", "_hi95"))
            e1, l1, h1 = (_f(r, q + s + "_eq2") for s in ("", "_lo95", "_hi95"))
            if not any(_differs(x, y) for x, y in ((e0, e1), (l0, l1), (h0, h1))):
                continue
            row = {**base, "quantity": q, "registered": e0, "registered_lo95": l0, "registered_hi95": h0,
                   "registered_reading": verdict(e0, l0, h0), "eq2": e1, "eq2_lo95": l1, "eq2_hi95": h1,
                   "eq2_reading": verdict(e1, l1, h1)}
            if q == "rl_gain_over_fixed_per_1000" and "rl_move_slope_below_per_1000" in r.index:
                # the same reading with the slope below at every hull point (the registered convention); columns
                # that only the Equation (2) file has keep their names in the merge
                d = ((_f(r, "fixed_move_slope_below_per_1000") - _f(r, "fixed_move_per_1000_eq2"))
                     - (_f(r, "rl_move_slope_below_per_1000") - _f(r, "rl_move_per_1000_eq2")))
                if np.isfinite(d) and abs(d) > TOL:
                    row["eq2_slope_below"] = e1 + d
            out.append(row)
    return out


def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    eq2 = pathlib.Path(opts["eq2"]).resolve()
    out = pathlib.Path(opts.get("out", SD / "budget_frontier"))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copied = []
    for p in sorted(eq2.rglob("*")):
        rel = p.relative_to(eq2)
        q = SD / rel
        if p.is_dir() or not q.exists() or rel.parts[0] == "budget_frontier" or _sha(p) == _sha(q):
            continue
        if rel.suffix == ".json" and rel.name in ("part4_checks.json", "fresh_checks.json", "day14_trained_checks.json"):
            continue  # these differ in the input files' paths only
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out / rel)
        copied.append(str(rel))
    rows = []
    for analysis, rel, keys, qs in SPECS:
        if (eq2 / rel).exists():
            rows += compare(analysis, rel, keys, qs, eq2)
    ch = pd.DataFrame(rows)
    ch.to_csv(out / "changes.csv", index=False)

    def n(analysis, **kw):
        t = ch[ch["analysis"] == analysis]
        for k, v in kw.items():
            t = t[t[k].astype(str).isin([str(x) for x in (v if isinstance(v, (list, tuple)) else [v])])]
        return t
    single = ["base", "turnaround4", "sensitivity05", "spread09"]
    p3 = n("Part 3, fresh scenarios (primary)")
    p4 = n("Part 4a, fresh scenarios (primary)")
    summary = {
        "files_changed": copied,
        "readings_changed": int(len(ch)),
        "single_site_readings_changed": int(ch[ch.get("setting", pd.Series(dtype=str)).astype(str).isin(single)
                                                & ch["analysis"].str.startswith(("Stage 2", "Part 3", "Part 4"))].shape[0]),
        "county_spend_levels_changed": sorted(set(ch.loc[ch["analysis"].str.startswith(("Stage 2", "Part 3", "Part 4")),
                                                          "spend_level"].dropna().astype(str))),
        "part3_primary_changed": p3[["setting", "spend_level", "quantity", "registered", "eq2", "registered_reading",
                                     "eq2_reading"]].to_dict("records"),
        "part4a_primary_changed": p4[["setting", "spend_level", "quantity", "registered", "eq2", "registered_reading",
                                      "eq2_reading"]].to_dict("records"),
        "allocation_map_ceiling_mf_max_abs_change": float(
            (n("Allocation map", quantity="ceiling_per_1000_mf")["eq2"]
             - n("Allocation map", quantity="ceiling_per_1000_mf")["registered"]).abs().max()),
        "regime_map_ceilings_changed": int(n("Regime map", quantity=["ceiling_per_1000_mf", "ceiling_per_1000_sim"]).shape[0]),
        "regime_map_rule_cells_readable_only_under_eq2": int(
            n("Regime map", quantity="rule_gain_over_static_per_1000_sim").pipe(
                lambda t: (t["registered"].isna() & t["eq2"].notna()).sum())),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"{len(copied)} result files changed; {len(ch)} readings in {out / 'changes.csv'}")


if __name__ == "__main__":
    main(sys.argv)
