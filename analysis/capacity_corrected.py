"""The registered county analyses on the replayed scores (second pre-submission review, comment 2).

analysis/capacity_replay.py plays the registered county learned policies, both controls and the tuned daily hotspot rules
again, frozen, with the capacity scale known before the season, and writes copies of the registered run files with
those scores in place (REPLAY/corrected/). This script runs the registered analyses on the copies, with their code
unchanged, into OUT_DIR (default source_data/capacity_preseason):
- the allocation map, as analysis/stage1_maps.py reads it (its allocation part): the tuned rules' gains;
- Stage 2's registered county comparison (scripts/rl_compare.py), into OUT_DIR/stage2_allocation;
- Part 3's registered comparison on the fresh scenarios (scripts/fresh_compare.py), its full-budget
  rows on Stage 1's test banks (analysis/part3_stage1_full.py) and the spend support and county decomposition
  (analysis/fresh_support.py), into OUT_DIR/part3;
- with refined_rules= (the regime map's two rule runs, as analysis/stage2_refined.py takes them), the sensitivity analysis
  against the refined maps' classes (analysis/stage2_refined.py), into OUT_DIR.
Then it sets every replayed reading beside the registered one (OUT_DIR/comparison.csv: estimate, 95% interval and
reading, ahead / behind / no clear difference where the interval decides) and summarizes the replay itself
(OUT_DIR/replay_summary.json: how many decisions and daily budgets changed, and whether the registered scale reproduced
the registered scores), beside a copy of the replay's own records (replay_policies.csv, replay_rules.csv).

Usage (from the repository root):
    PYTHONPATH=src python -P analysis/capacity_corrected.py replay=REPLAY_DIR rl=RLS.json,RLA.json \\
        controls=CTRL.json fresh=FRESH.json menu=MENU.json regime_map=RM1.json,RM2.json regime_map_rules=RR1.json \\
        allocation_map=AM1.json,AM2.json [refined_rules=RR2.json,RR1.json] [fixed=source_data/fixed_family.json] \\
        [out=source_data/capacity_preseason]
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
SD = ROOT / "source_data"
COUNTIES = ("independent_half", "sparse_half", "wave", "sync")


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def reading(e, lo, hi):
    if not np.isfinite(e):
        return "not compared"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    return "ahead" if lo > 0 else ("behind" if hi < 0 else "no clear difference")


def pair(section, reg, rep, keys, quantities, rows):
    """Long rows: each quantity of each key, registered beside replayed."""
    reg, rep = reg.set_index(keys), rep.set_index(keys)
    for k in reg.index:
        if k not in rep.index:
            continue
        a, b = reg.loc[k], rep.loc[k]
        for q, name in quantities:
            e0, e1 = float(a[q]), float(b[q])
            l0, h0 = float(a.get(q + "_lo95", np.nan)), float(a.get(q + "_hi95", np.nan))
            l1, h1 = float(b.get(q + "_lo95", np.nan)), float(b.get(q + "_hi95", np.nan))
            rows.append({"section": section, **dict(zip(keys, k if isinstance(k, tuple) else (k,))), "quantity": name,
                         "registered": e0, "registered_lo95": l0, "registered_hi95": h0,
                         "registered_reading": reading(e0, l0, h0),
                         "replayed": e1, "replayed_lo95": l1, "replayed_hi95": h1, "replayed_reading": reading(e1, l1, h1),
                         "difference": e1 - e0})


def compare(out):
    rows = []
    # the county map's tuned rules (Stage 1's test banks, simulator)
    q = [("hotspot_when_gain_over_fixed_per_1000_sim", "rule gain over fixed"),
         ("hotspot_gain_over_fixed_per_1000_sim", "fixed-spend rule gain over fixed")]
    pair("allocation map", pd.read_csv(SD / "allocation_equal_spend.csv"), pd.read_csv(out / "allocation_equal_spend.csv"),
         ["setting", "spend_level"], q, rows)
    # Stage 2 as registered (Stage 1's test banks)
    q = [("rl_gain_over_fixed_per_1000", "learned gain over fixed"), ("rl_share_of_ceiling", "learned share of the ceiling"),
         ("rule_gain_over_fixed_per_1000", "rule gain over fixed"), ("rl_ahead_of_rule_per_1000", "learned ahead of rule")]
    a = pd.read_csv(SD / "stage2_allocation" / "rl_equal_spend.csv", dtype={"spend_level": str})
    b = pd.read_csv(out / "stage2_allocation" / "rl_equal_spend.csv", dtype={"spend_level": str})
    sel = lambda d: d[d["setting"].isin(COUNTIES) & (d["class_rl"] == "validation-selected")]  # noqa: E731
    pair("stage 2", sel(a), sel(b), ["setting", "spend_level"], q, rows)
    # Part 3: the primary comparison on the fresh scenarios, then the secondary readings on both banks
    a = pd.read_csv(SD / "part3" / "fresh_primary.csv", dtype={"spend_level": str})
    b = pd.read_csv(out / "part3" / "fresh_primary.csv", dtype={"spend_level": str})
    a, b = a[a["setting"].isin(COUNTIES)], b[b["setting"].isin(COUNTIES)]
    for (s, lev), g in a.groupby(["setting", "spend_level"], sort=False):
        h = b[(b["setting"] == s) & (b["spend_level"] == lev)].set_index("quantity")
        for _, r in g.iterrows():
            if r["quantity"] not in h.index:
                continue
            x = h.loc[r["quantity"]]
            rows.append({"section": "part 3 primary", "setting": s, "spend_level": lev, "quantity": r["quantity"],
                         "registered": r["estimate"], "registered_lo95": r["lo95"], "registered_hi95": r["hi95"],
                         "registered_reading": r["wording"], "replayed": x["estimate"], "replayed_lo95": x["lo95"],
                         "replayed_hi95": x["hi95"], "replayed_reading": x["wording"],
                         "difference": float(x["estimate"]) - float(r["estimate"])})
    q = [("rl_gain_over_fixed_per_1000", "learned gain over fixed"), ("calendar_gain_over_fixed_per_1000", "calendar-only gain"),
         ("volume_gain_over_fixed_per_1000", "volume-only gain"), ("rl_ahead_of_calendar_per_1000", "learned ahead of calendar-only"),
         ("rl_ahead_of_volume_per_1000", "learned ahead of volume-only"), ("rule_gain_over_fixed_per_1000", "rule gain over fixed"),
         ("rl_ahead_of_rule_per_1000", "learned ahead of rule")]
    a = pd.read_csv(SD / "part3" / "fresh_equal_spend.csv", dtype={"spend_level": str})
    b = pd.read_csv(out / "part3" / "fresh_equal_spend.csv", dtype={"spend_level": str})
    sel = lambda d: d[d["setting"].isin(COUNTIES) & (d["variant"] == "validation-selected")]  # noqa: E731
    pair("part 3", sel(a), sel(b), ["bank", "setting", "spend_level"], q, rows)
    q = [("rl_gain_over_fixed_per_1000", "learned gain over fixed"), ("rl_ahead_of_rule_per_1000", "learned ahead of rule")]
    pair("part 3 full budget", pd.read_csv(SD / "part3" / "stage1_full_budget.csv"),
         pd.read_csv(out / "part3" / "stage1_full_budget.csv"), ["setting", "reading"], q, rows)
    if (out / "stage2_refined_sensitivity.csv").exists():
        q = [("rl_gain_over_fixed_per_1000", "learned gain over the refined fixed class"),
             ("rl_ahead_of_rule_per_1000", "learned ahead of rule (refined maps)")]
        sel = lambda d: d[d["setting"].isin(COUNTIES)]  # noqa: E731
        pair("refined", sel(pd.read_csv(SD / "stage2_refined_sensitivity.csv", dtype={"spend_level": str})),
             sel(pd.read_csv(out / "stage2_refined_sensitivity.csv", dtype={"spend_level": str})),
             ["setting", "spend_level"], q, rows)
    q = [("rl_ahead_of_menu_fixed_per_1000", "learned ahead of the menu's fixed schedule")]
    pair("menu", pd.read_csv(SD / "part3" / "menu_decomposition.csv", dtype={"spend_level": str}),
         pd.read_csv(out / "part3" / "menu_decomposition.csv", dtype={"spend_level": str}),
         ["bank", "setting", "spend_level"], q, rows)
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False, float_format="%.7g")
    return df


def summarize(replay, out):
    p = pd.read_csv(pathlib.Path(replay) / "replay_policies.csv")
    r = pd.read_csv(pathlib.Path(replay) / "replay_rules.csv")
    s = {"policies": {}, "rules": {}}
    p["d_inf_per_1000"] = 1000 * (p["inf_preseason"] - p["inf_registered"])
    p["d_tests_per_person"] = p["tests_preseason"] - p["tests_registered"]
    for (pol, bank), g in p.groupby(["policy", "bank"]):
        s["policies"][f"{pol} / {bank}"] = {
            "n": int(len(g)), "all_reproduced": bool(g["reproduced"].astype(str).eq("True").all()),
            "decisions_changed_median": float(g["decisions_changed"].median()),
            "decisions_changed_max": float(g["decisions_changed"].max()),
            "d_inf_per_1000_median_abs": float(g["d_inf_per_1000"].abs().median()),
            "d_inf_per_1000_max_abs": float(g["d_inf_per_1000"].abs().max()),
            "d_tests_per_person_max_abs": float(g["d_tests_per_person"].abs().max())}
    r["d_inf_per_1000"] = 1000 * (r["inf_preseason"] - r["inf_registered"])
    r["d_tests_per_person"] = r["tests_preseason"] - r["tests_registered"]
    chk = r[r["reproduced"].astype(str).isin(["True", "False"])]
    for bank, g in r.groupby("bank"):
        s["rules"][bank] = {"n": int(len(g)), "same_daily_budgets": int(g["same_daily_budgets"].astype(str).eq("True").sum()),
                            "checked_registered_scale": int((chk["bank"] == bank).sum()),
                            "all_checked_reproduced": bool(chk[chk["bank"] == bank]["reproduced"].astype(str).eq("True").all()),
                            "d_inf_per_1000_median_abs": float(g["d_inf_per_1000"].abs().median()),
                            "d_inf_per_1000_max_abs": float(g["d_inf_per_1000"].abs().max()),
                            "d_tests_per_person_max_abs": float(g["d_tests_per_person"].abs().max())}
    json.dump(s, open(out / "replay_summary.json", "w"), indent=1)
    return s


def main(argv):
    o = dict(a.split("=", 1) for a in argv[1:])
    out = pathlib.Path(o.get("out", "source_data/capacity_preseason"))
    if not out.is_absolute():
        out = ROOT / out
    rep = pathlib.Path(o["replay"])
    c = lambda p: rep / "corrected" / os.path.basename(p)  # noqa: E731
    rls, rla = o["rl"].split(",")
    rm1, rm2 = o["regime_map"].split(",")
    am1, am2 = o["allocation_map"].split(",")
    ctrl, fresh, menu, rr1 = o["controls"], o["fresh"], o["menu"], o["regime_map_rules"]
    (out / "stage2_allocation").mkdir(parents=True, exist_ok=True)
    (out / "part3").mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-P"]
    import stage1_maps
    stage1_maps.allocation(str(out), [str(c(am1)), str(c(am2))], "scenario")
    run(py + ["scripts/rl_compare.py", out / "stage2_allocation", f"rl={c(rla)}", f"regime_map={rm1}",
              f"regime_map_rules={rr1}", f"allocation_map={c(am1)}"])
    common = [f"controls={c(ctrl)}", f"fresh={c(fresh)}", f"menu={menu}"]
    run(py + ["scripts/fresh_compare.py", out / "part3", f"rl={rls},{c(rla)}", *common,
              f"regime_map={rm1},{rm2}", f"regime_map_rules={rr1}", f"allocation_map={c(am1)},{c(am2)}"])
    run(py + ["analysis/part3_stage1_full.py", out / "part3", f"rl={rls},{c(rla)}", *common,
              f"allocation_map={c(am1)},{c(am2)}"])
    run(py + ["analysis/fresh_support.py", out / "part3", f"rl={rls},{c(rla)}", *common, f"regime_map={rm1},{rm2}",
              f"regime_map_rules={rr1}", f"allocation_map={c(am1)},{c(am2)}"])
    if "refined_rules" in o:
        run(py + ["analysis/stage2_refined.py", f"rl={rls},{c(rla)}", f"regime_map={rm1},{rm2}",
                  f"regime_map_rules={o['refined_rules']}", f"allocation_map={c(am1)},{c(am2)}",
                  f"fixed={o.get('fixed', 'source_data/fixed_family.json')}", f"out={out}"])
    df = compare(out)
    s = summarize(rep, out)
    for name in ("replay_policies.csv", "replay_rules.csv"):  # the replay's own records, kept with its analyses
        shutil.copyfile(rep / name, out / name)
    changed = df[(df["registered_reading"] != df["replayed_reading"])
                 & ~df["registered_reading"].isin(["not compared"])]
    print(json.dumps(s, indent=1))
    print(f"{len(df)} readings compared; {len(changed)} change their reading:")
    if len(changed):
        print(changed[["section", "setting", "spend_level", "quantity", "registered", "registered_reading", "replayed",
                       "replayed_reading"]].to_string())
    print("largest differences by section:")
    print(df.assign(ad=df["difference"].abs()).groupby(["section", "quantity"])["ad"].max().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv)
