"""Part 4's comparisons (docs/stage2_preregistration.md, Part 4), on Part 4's fresh banks.

Part 4a, the capacity scale (the four county settings): Part 3's frozen reading (``voa.rl.frozen``) with every
county class under the capacity scale known before the season: the retrained learned policies and controls, the
retuned hotspot rules, and Stage 1's fixed, scenario-known and day-14 classes. Each class's mixture between prices
is fixed on Stage 1's test bank: the learned policies' and controls' test-bank scores (validation-selected seed per
price), the retuned rules' test-bank scores (part4_classes.py), the allocation map's for the other classes. Part 4b,
a hard per-season budget (all eight settings, ``voa.part4.HARD_BUDGETS``): every class plays one policy, within the
budget in every season; differences are read with paired resamples of the fresh scenarios
(``voa.part4.compare_hard``).

Writes:
- part4_capacity_primary.csv: the 32 primary readings of Part 4a (8 spends x 4 quantities, Part 3's), each with its
  95% interval and wording, whether the learned mixture's two policies bracket the spend on the fresh bank, and at
  each spend the controls' reading (Part 3's rules);
- part4_capacity_equal_spend.csv: every class at every spend: frozen mixtures (validation-selected, and per training
  seed), the fresh bank's own hulls (secondary), Stage 1's test bank as registered, and, with registered=, the
  registered policies replayed with the pre-season scale;
- part4_hard_budget.csv: Part 4b's 19 budgets: the learned policy's gain over the fixed class, its share of the
  hard-budget ceiling and its lead over the rule (the primary readings), with every class's infections and spend,
  and per training seed;
- part4_checks.json: the inputs' SHA-256; that the fixed schedules refitted for Part 4a are the map's; that no class
  spent more than its budget in any season; completeness.

Usage: python scripts/part4_compare.py OUTDIR learned=CAP.json,HARD.json classes=CAPCLS.json,HARDCLS.json
         allocation_map=E.json,F.json [registered=ALLOC_RUN.json] [boot=2000] [partial=no]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fresh_compare import (PAIRS, PRIMARY_QUANTITIES, REG_ALLOC, _at, load, pooled, reading, sha256,  # noqa: E402
                           sim, stack, write_csv)

from voa.part4 import BOOT4_SEED, FRESH4_SEED, HARD_BUDGETS, N_FRESH4, compare_hard  # noqa: E402
from voa.rl.compare import class_arrays, compare, select_by_validation  # noqa: E402
from voa.rl.frozen import compare_frozen, full_spend, verdict  # noqa: E402
from voa.rl.settings import ALLOC, SEEDS  # noqa: E402

REGISTERED = ("fixed", "known", "day14", "rule", "rule_fixed_spend", "rl")  # the classes that set the full budget
HARD_PAIRS = (("rl", "rule"), ("rl", "day14"), ("rl", "known"), ("rl", "rule_fixed_spend"), ("rule", "fixed"))
HARD_PRIMARY = (("rl_gain_over_fixed_per_1000", "learned gain over fixed", True),
                ("rl_share_of_ceiling", "learned share of the hard-budget ceiling", False),
                ("rl_ahead_of_rule_per_1000", "learned lead over the rule", True))
BUDGET_SLACK = 1e-9  # tests per person: kits are whole tests, so a class can only fall short of the budget


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    o = {"learned": "", "classes": "", "allocation_map": "", "registered": "", "boot": "2000", "partial": "no"}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown option {k}; known: {sorted(o)}")
        o[k] = v
    for k in ("learned", "classes", "allocation_map"):
        if not o[k]:
            raise SystemExit(f"{k}= is needed")
    return argv[1], o


def by_part(paths, partial):
    """{part: run} of part4_learned.py or part4_classes.py outputs (one file per part)."""
    out = {}
    for p in paths.split(","):
        d = load(p, partial)
        d["_path"] = p
        part = d["options"]["part"]
        if part in out:
            raise SystemExit(f"two {part} files")
        out[part] = d
    return out


def bracket(m: str, spends: np.ndarray, b: float) -> bool | None:
    """Whether the mixture ``m`` ("k1,k2,phi,slope") plays policies whose average spends on the scored bank bracket
    the spend ``b`` (one policy: only if it spends exactly b). None without a mixture."""
    if not m:
        return None
    k1, k2 = (int(x) for x in m.split(",")[:2])
    lo, hi = sorted((spends[k1], spends[k2]))
    return bool(lo <= b <= hi)


def differs(a, b) -> bool:
    """Whether two tuned rules' parameters differ. The switched-spend rule's family holds members with 5 and with 7
    parameters, so a retuned rule can have another length than the map's: it differs. (Deviation of 13 December
    2026: the committed check compared the vectors with np.allclose alone, which stops on two lengths; this check
    feeds no reading.)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape != b.shape or not np.allclose(a, b)


def capacity_part(cap_l, cap_c, maps, registered, B, checks, partial="no"):
    primary_rows, spend_rows = [], []
    learned = [r for r in cap_l["results"] if r.get("part") == "capacity" and r.get("control") is None]
    controls = [r for r in cap_l["results"] if r.get("part") == "capacity" and r.get("control")]
    replays = {r["setting"]: r for r in cap_l["results"] if r.get("part") == "replay"}
    for setting, sid in ALLOC.items():
        rows = pooled(maps, "setting", sid)
        prices = [float(r["price"]) for r in rows]
        c4 = {round(float(r["price"]), 12): r for r in cap_c["results"] if r["setting"] == setting}
        if partial == "yes" and (not c4 or not any(r["setting"] == setting for r in learned)):
            checks["missing"].append(setting)  # a partial run: read what is there
            continue
        reg = _at(prices, REG_ALLOC)
        cls = {}
        for ours, theirs, mine in (("fixed", "fixed", "fixed"), ("known", "known", "known"),
                                   ("day14", "learn14", "learn14_trained")):
            cls[ours] = (stack([sim(rows[i]["classes"][theirs]) for i in reg]),
                         stack([sim(c4[round(prices[i], 12)]["classes"][mine]) for i in reg]))
        for ours, mine in (("rule", "hotspot_when"), ("rule_fixed_spend", "hotspot")):
            cls[ours] = (stack([sim(c4[round(prices[i], 12)]["test_classes"][mine]) for i in reg]),
                         stack([sim(c4[round(prices[i], 12)]["classes"][mine]) for i in reg]))
        chosen = select_by_validation(learned, setting)
        cls["rl"] = (class_arrays(chosen), stack([sim(r["fresh4"]) for r in chosen]))
        for c in ("calendar", "volume"):
            mine = [dict(r, oracle=False) for r in controls if r["control"] == c]
            ch = select_by_validation(mine, setting)
            if ch:
                cls[c] = (class_arrays(ch), stack([sim(r["fresh4"]) for r in ch]))
        for i, p in enumerate(prices):  # the fixed schedule uses only the day's capacity: it is the map's
            f = c4.get(round(p, 12))
            if f is not None:
                checks["schedules"][f"{sid} {p:.7g}"] = f["schedules"]["fixed"] == rows[i]["schedules"]["fixed"]
                checks["rules_retuned"][f"{sid} {p:.7g}"] = {
                    k: differs(f["rules"][k], rows[i]["rules"][k]) for k in ("hotspot", "hotspot_when")}
        cap = float(np.mean(rows[0]["season_capacity"]))
        checks["season_capacity"][setting] = cap
        full = full_spend({c: cls[c][0] for c in REGISTERED}, REGISTERED)
        levels = (0.25, 0.5, 0.75, "full")
        nums = [full if s == "full" else s * cap for s in levels]
        labels = ["full budget" if s == "full" else f"{int(100 * s)}% of capacity" for s in levels]
        primary = [s in (0.5, "full") for s in levels]
        base = {"setting": setting, "stage1_id": sid}
        names = [c for c in ("fixed", "known", "day14", "rule", "rule_fixed_spend", "rl", "calendar", "volume")
                 if c in cls]
        pairs = [p for p in PAIRS if p[0] in cls and p[1] in cls]
        res = compare_frozen({c: cls[c][0] for c in names}, {c: cls[c][1] for c in names}, nums, pairs=pairs,
                             n_boot=B, seed=BOOT4_SEED)
        for lab, pr, b, row in zip(labels, primary, nums, res):
            spends = {c: cls[c][1][1].mean(axis=1) for c in names}
            row = {**row, **{f"{c}_brackets_spend": bracket(row[f"mix_{c}"], spends[c], b) for c in names}}
            spend_rows.append({"bank": "fresh4", **base, "spend_level": lab, "primary": pr,
                               "variant": "validation-selected", **row})
            if not pr:
                continue
            vs = {}
            for q, text in PRIMARY_QUANTITIES:
                lo, hi = row.get(f"{q}_lo95", float("nan")), row.get(f"{q}_hi95", float("nan"))
                vs[q] = verdict(row.get(q, float("nan")), lo, hi) if q != "rl_share_of_ceiling" else ""
                primary_rows.append({**base, "spend_level": lab, "tests_per_person": b, "quantity": text,
                                     "estimate": row.get(q, float("nan")), "lo95": lo, "hi95": hi, "wording": vs[q],
                                     "learned_scored_tests_per_person": row["rl_scored_tests_per_person"],
                                     "learned_brackets_spend": row["rl_brackets_spend"]})
            primary_rows.append({**base, "spend_level": lab, "tests_per_person": b, "quantity": "controls' reading",
                                 "wording": reading(vs["rl_gain_over_fixed_per_1000"],
                                                    vs["rl_ahead_of_calendar_per_1000"],
                                                    vs["rl_ahead_of_volume_per_1000"])})
        for seed in SEEDS:  # per training seed
            per = {"fixed": cls["fixed"], "known": cls["known"]}
            ch = select_by_validation(learned, setting, seed=seed)
            if ch:
                per["rl"] = (class_arrays(ch), stack([sim(r["fresh4"]) for r in ch]))
            for c in ("calendar", "volume"):
                ch = select_by_validation([dict(r, oracle=False) for r in controls if r["control"] == c], setting,
                                          seed=seed)
                if ch:
                    per[c] = (class_arrays(ch), stack([sim(r["fresh4"]) for r in ch]))
            out = compare_frozen({c: v[0] for c, v in per.items()}, {c: v[1] for c, v in per.items()}, nums,
                                 pairs=[p for p in PAIRS if p[0] in per and p[1] in per], n_boot=B, seed=BOOT4_SEED)
            for lab, pr, row in zip(labels, primary, out):
                spend_rows.append({"bank": "fresh4", **base, "spend_level": lab, "primary": pr,
                                   "variant": f"seed {seed}", **row})
        # the fresh bank's own hulls (secondary): each class re-interpolated on the scenarios that score it
        out = compare({c: cls[c][1] for c in names}, nums, pairs=pairs, n_boot=B, seed=BOOT4_SEED)
        for lab, pr, row in zip(labels, primary, out):
            spend_rows.append({"bank": "fresh4", **base, "spend_level": lab, "primary": pr, "variant": "fresh hull",
                               **row})
        # Stage 1's test bank, read as registered (frontiers recomputed in every resample)
        out = compare({c: cls[c][0] for c in names}, nums, pairs=pairs, n_boot=B, seed=BOOT4_SEED)
        for lab, pr, row in zip(labels, primary, out):
            spend_rows.append({"bank": "stage1_test", **base, "spend_level": lab, "primary": pr,
                               "variant": "validation-selected", **row})
        # the registered policies replayed with the pre-season scale (secondary): registered mixtures
        if registered is not None and setting in replays:
            ch = select_by_validation(registered, setting)
            by = {(round(float(p["price"]), 12), int(p["seed"])): p for p in replays[setting]["policies"]}
            rep = (class_arrays(ch), stack([sim(by[(round(float(r["price"]), 12), int(r["seed"]))]["fresh4"])
                                            for r in ch]))
            two = {"fixed": cls["fixed"], "known": cls["known"], "rl": cls["rl"], "rl_registered": rep}
            out = compare_frozen({c: v[0] for c, v in two.items()}, {c: v[1] for c, v in two.items()}, nums,
                                 pairs=(("rl", "rl_registered"),), n_boot=B, seed=BOOT4_SEED)
            for lab, pr, row in zip(labels, primary, out):
                spend_rows.append({"bank": "fresh4", **base, "spend_level": lab, "primary": pr,
                                   "variant": "registered policies replayed", **row})
    return primary_rows, spend_rows


def hard_part(hard_l, hard_c, B, checks, partial="no"):
    out = []
    learned = [r for r in hard_l["results"] if r.get("part") == "hard_budget"]
    for setting, levels in HARD_BUDGETS.items():
        single = setting not in ALLOC
        for level in levels:
            c = [r for r in hard_c["results"] if r["setting"] == setting and str(r["level"]) == str(level)]
            if partial == "yes" and not c:
                checks["missing"].append(f"{setting} {level}")  # a partial run: read what is there
                continue
            if len(c) != 1:
                raise SystemExit(f"{setting} {level}: {len(c)} rows of classes")
            c = c[0]
            b = float(c["budget_tests_per_person"])
            mine = [dict(r, price=0.0) for r in learned if r["setting"] == setting and str(r["level"]) == str(level)]
            names = {"fixed": "fixed", "known": "known", "day14": "learn14_trained",
                     "rule": "rule" if single else "hotspot_when"}
            if not single:
                names["rule_fixed_spend"] = "hotspot"
            score = {ours: sim(c["classes"][theirs]) for ours, theirs in names.items()}
            for ours, theirs in names.items():
                worst = float(c["classes"][theirs]["max_tests_per_person"])
                checks["within_budget"][f"{setting} {level} {ours}"] = worst <= b + BUDGET_SLACK
            label = f"{level} tests per person" if single else (
                "full budget" if level == "full" else f"{int(100 * float(level))}% of capacity")
            base = {"setting": setting, "stage1_id": c["stage1_id"], "budget_level": label,
                    "budget_tests_per_person": b}
            for variant, seed in [("validation-selected", None)] + [(f"seed {k}", k) for k in SEEDS]:
                ch = select_by_validation(mine, setting, seed=seed)
                sc = dict(score)
                if ch:
                    sc["rl"] = sim(ch[0]["fresh4"])
                    checks["within_budget"][f"{setting} {level} rl {variant}"] = bool(
                        np.max(sc["rl"][1]) <= b + BUDGET_SLACK)
                row = compare_hard(sc, pairs=[p for p in HARD_PAIRS if p[0] in sc and p[1] in sc], n_boot=B,
                                   seed=BOOT4_SEED)
                for ours, theirs in names.items():  # the budget checks of each class of Stage 1
                    row[f"{ours}_max_tests_per_person"] = c["classes"][theirs]["max_tests_per_person"]
                    row[f"{ours}_share_budget_used_up"] = c["classes"][theirs].get("share_kits_used_up", float("nan"))
                if variant == "validation-selected":
                    for q, text, worded in HARD_PRIMARY:
                        lo, hi = row.get(f"{q}_lo95", float("nan")), row.get(f"{q}_hi95", float("nan"))
                        row[f"{q}_wording"] = verdict(row.get(q, float("nan")), lo, hi) if worded else ""
                out.append({**base, "variant": variant, "learned_seed": ch[0]["seed"] if ch else "", **row})
    return out


def main(argv=None):
    out_dir, o = parse(sys.argv if argv is None else argv)
    os.makedirs(out_dir, exist_ok=True)
    B, partial = int(o["boot"]), o["partial"]
    learned, classes = by_part(o["learned"], partial), by_part(o["classes"], partial)
    maps = [load(p, "no") for p in o["allocation_map"].split(",")]
    registered = None
    if o["registered"]:
        registered = [r for r in load(o["registered"], "no")["results"] if not r.get("oracle")]
    paths = [p for k in ("learned", "classes", "allocation_map", "registered") for p in o[k].split(",") if p]
    checks = {"inputs": {os.path.basename(p): sha256(p) for p in paths},
              "complete": {p: bool(load(p, "yes").get("complete", False)) for p in paths},
              "schedules": {}, "rules_retuned": {}, "season_capacity": {}, "within_budget": {}, "missing": [],
              "fresh_bank": {os.path.basename(p): d.get("fresh_bank") for part in (learned, classes)
                             for d in part.values() for p in [d["_path"]]}}
    checks["fresh_bank_is_part4s"] = all(
        fb is not None and fb.get("master_seed") == FRESH4_SEED and fb.get("seasons") == N_FRESH4
        for fb in checks["fresh_bank"].values())
    if not checks["fresh_bank_is_part4s"]:
        print("WARNING: a run did not score Part 4's fresh banks (a stand-in or a smaller bank): not the registered "
              "readings")
    if "capacity" in learned and "capacity" in classes:
        primary_rows, spend_rows = capacity_part(learned["capacity"], classes["capacity"], maps, registered, B, checks,
                                                 partial)
        write_csv(os.path.join(out_dir, "part4_capacity_primary.csv"), primary_rows)
        write_csv(os.path.join(out_dir, "part4_capacity_equal_spend.csv"), spend_rows)
        n = sum(r["quantity"] != "controls' reading" for r in primary_rows)
        print(f"Part 4a: {n} primary readings, {len(spend_rows)} equal-spend rows")
    if "hard_budget" in learned and "hard_budget" in classes:
        rows = hard_part(learned["hard_budget"], classes["hard_budget"], B, checks, partial)
        write_csv(os.path.join(out_dir, "part4_hard_budget.csv"), rows)
        print(f"Part 4b: {len(rows)} rows")
    bad = sorted(k for k, ok in checks["schedules"].items() if not ok)
    checks["schedules_mismatches"] = bad
    over = sorted(k for k, ok in checks["within_budget"].items() if not ok)
    checks["over_budget"] = over
    for what, lst in (("fixed schedules refitted for Part 4a differ from the map's", bad),
                      ("classes spent more than their budget", over)):
        if lst:
            print(f"WARNING: {len(lst)} {what}: {lst[:5]}")
    with open(os.path.join(out_dir, "part4_checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
