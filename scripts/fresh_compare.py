"""Part 3's comparisons (docs/stage2_preregistration.md, Part 3): every class of the Stage 2 settings on
the fresh test banks, with each class's mixture between prices fixed on Stage 1's test bank
(``voa.rl.frozen``), the two controls beside the learned policies, and the classes on the learned
policies' weekly menu.

Reads the registered Stage 2 runs (scripts/rl_map.py, 7 December), the controls (scripts/rl_map.py
controls=calendar,volume fresh=yes), the fresh-bank job (scripts/fresh_bank_scores.py), Stage 1's map
runs (scripts/regime_map.py and its half-step run, scripts/regime_map_rules.py, scripts/allocation_map.py
and its half-step run) and, if given, the menu job (scripts/allocation_menu_map.py). Writes:
- fresh_primary.csv: the 76 primary readings (19 spends x 4 quantities), each with its 95% interval and
  the registered wording, and at each spend the controls' reading (the rules of Part 3);
- fresh_equal_spend.csv: per bank, setting, spend and variant, every class read at the spend: on the
  fresh bank with frozen mixtures (the primary rows, the learned class and the controls per training
  seed, the refined price grid); on Stage 1's test bank as registered (frontiers recomputed in every
  resample), with the controls beside the registered classes;
- menu_equal_spend.csv (with menu=): the classes on the learned menu with the learned policies, on
  both banks;
- fresh_checks.json: whether the comparators refitted for the fresh banks are the maps' own (static
  calendars, schedules, rule parameters), and the inputs' SHA-256.

Usage: python scripts/fresh_compare.py OUTDIR rl=SINGLE.json,ALLOC.json controls=CONTROLS.json
         fresh=FRESH.json regime_map=A.json,B.json regime_map_rules=C.json allocation_map=E.json,F.json
         [menu=MENU.json] [boot=2000] [partial=no]
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rl_compare import ALLOC_CLASSES, PRIMARY, SPENDS  # noqa: E402  (the registered spends and classes)

from voa.rl.compare import BOOT_SEED, class_arrays, compare, select_by_validation  # noqa: E402
from voa.rl.frozen import FRESH_BOOT_SEED, N_BOOT, compare_frozen, full_spend, verdict  # noqa: E402
from voa.rl.settings import ALLOC, SEEDS, SINGLE  # noqa: E402

# The registered comparison's Stage 1 prices (the maps' first runs, doubling); the half-step runs add
# the refined grid's prices between them.
REG_SINGLE = [2.5e-5 * 2 ** k for k in range(14)]
REG_ALLOC = [0.00125 * 2 ** k for k in range(11)]
REGISTERED = ("fixed", "known", "day14", "rule", "rule_fixed_spend", "rl")  # the classes of the registered "full"
PAIRS = (("rl", "calendar"), ("rl", "volume"), ("rl", "rule"), ("rl", "day14"), ("rl", "known"))
PRIMARY_QUANTITIES = (("rl_gain_over_fixed_per_1000", "learned gain over fixed"),
                      ("rl_share_of_ceiling", "learned share of the ceiling"),
                      ("rl_ahead_of_calendar_per_1000", "learned lead over calendar-only"),
                      ("rl_ahead_of_volume_per_1000", "learned lead over volume-only"))


def parse(argv):
    if len(argv) < 2 or "=" in argv[1]:
        raise SystemExit(__doc__)
    o = {"rl": "", "controls": "", "fresh": "", "regime_map": "", "regime_map_rules": "", "allocation_map": "",
         "menu": "", "boot": str(N_BOOT), "partial": "no"}
    for a in argv[2:]:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown option {k}; known: {sorted(o)}")
        o[k] = v
    for k in ("rl", "controls", "fresh", "regime_map", "regime_map_rules", "allocation_map"):
        if not o[k]:
            raise SystemExit(f"{k}=PATH is needed")
    return argv[1], o


def load(path, partial="no"):
    d = json.load(open(path))
    if not d.get("complete", False) and partial != "yes":
        raise SystemExit(f"{path} is not complete (rerun with partial=yes to read it anyway)")
    return d


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _at(prices, grid):
    """Indices of ``prices`` (sorted) that lie on ``grid``."""
    return [i for i, p in enumerate(prices) if np.any(np.isclose(p, grid, rtol=1e-6, atol=0))]


def sim(c):
    return np.asarray(c["sim_inf"], float), np.asarray(c["sim_tests"], float)


def stack(rows):
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def pooled(maps, key_name, sid):
    """A map's results for one point or setting, pooled over runs that differ only in their prices,
    sorted by price."""
    rows = {}
    for m in maps:
        for r in m["results"]:
            if r[key_name] == sid:
                rows.setdefault(round(float(r["price"]), 12), r)
    return [rows[p] for p in sorted(rows)]


def fresh_rows(fresh, kind, sid):
    rows = [r for r in fresh["results"] if r["map"] == kind and (r.get("point") or r.get("setting")) == sid]
    return {round(float(r["price"]), 12): r for r in rows}


def learned_pairs(registered, fresh, setting, seed=None):
    """The learned class (one validation-selected policy per price, or one seed's) on both banks."""
    chosen = select_by_validation(registered, setting, seed=seed)
    fr = [r for r in fresh["results"] if r["map"] == "learned" and r["setting"] == setting]
    if len(fr) != 1:
        raise SystemExit(f"the fresh-bank file has {len(fr)} learned entries for {setting}")
    by = {(round(float(p["price"]), 12), int(p["seed"])): p for p in fr[0]["policies"]}
    fit = class_arrays(chosen)
    score = stack([sim(by[(round(float(r["price"]), 12), int(r["seed"]))]["fresh"]) for r in chosen])
    return fit, score, chosen


def control_pairs(controls, setting, control, seed=None):
    mine = [dict(r, oracle=False) for r in controls if r.get("control") == control and r["setting"] == setting]
    chosen = select_by_validation(mine, setting, seed=seed)
    if not chosen:
        return None
    return class_arrays(chosen), stack([sim(r["fresh"]) for r in chosen])


def stage1_single(maps, rules, fresh, point, checks):
    """Stage 1's classes at one point: {class: (fit, score)}, registered prices (and the refined grid)."""
    rows = pooled(maps, "point", point)
    prices = [float(r["price"]) for r in rows]
    rr = {round(float(r["price"]), 12): r for r in rules["results"] if r["point"] == point}
    fr = fresh_rows(fresh, "regime", point)
    reg = _at(prices, REG_SINGLE)
    out = {}
    for ours, theirs, fresh_name, ix in (("fixed", "static", "static", reg), ("known", "known", "known", reg),
                                         ("day14", "learn14", "learn14_trained", reg),
                                         ("fixed_refined", "static", "static", range(len(rows))),
                                         ("known_refined", "known", "known", range(len(rows)))):
        fit = stack([sim(rows[i]["classes"][theirs]) for i in ix])
        score = stack([sim(fr[round(prices[i], 12)]["classes"][fresh_name]) for i in ix])
        out[ours] = (fit, score)
    fit = stack([sim(rr[round(prices[i], 12)]["rule_class"]) for i in reg])
    score = stack([sim(fr[round(prices[i], 12)]["classes"]["rule"]) for i in reg])
    out["rule"] = (fit, score)
    for i, p in enumerate(prices):  # the comparators refitted for the fresh bank are the map's own
        f = fr[round(p, 12)]
        checks["static_calendars"][f"{point} {p:.7g}"] = f["static_calendar_days"] == rows[i]["static_calendar_days"]
        if i in reg:
            checks["rules"][f"{point} {p:.7g}"] = f["rule"] == rr[round(p, 12)]["rule"]["params"]
    return out


def stage1_alloc(maps, fresh, sid, checks):
    rows = pooled(maps, "setting", sid)
    prices = [float(r["price"]) for r in rows]
    fr = fresh_rows(fresh, "allocation", sid)
    reg = _at(prices, REG_ALLOC)
    out = {}
    for ours, theirs, fresh_name, ix in (("fixed", "fixed", "fixed", reg), ("known", "known", "known", reg),
                                         ("day14", "learn14", "learn14_trained", reg),
                                         ("rule", ALLOC_CLASSES["rule"], "hotspot_when", reg),
                                         ("rule_fixed_spend", ALLOC_CLASSES["rule_fixed_spend"], "hotspot", reg),
                                         ("fixed_refined", "fixed", "fixed", range(len(rows))),
                                         ("known_refined", "known", "known", range(len(rows)))):
        fit = stack([sim(rows[i]["classes"][theirs]) for i in ix])
        score = stack([sim(fr[round(prices[i], 12)]["classes"][fresh_name]) for i in ix])
        out[ours] = (fit, score)
    for i, p in enumerate(prices):
        f = fr[round(p, 12)]
        checks["schedules"][f"{sid} {p:.7g}"] = f["schedules"]["fixed"] == rows[i]["schedules"]["fixed"]
        checks["rules"][f"{sid} {p:.7g}"] = all(np.allclose(f["rules"][k], rows[i]["rules"][k])
                                               for k in ("hotspot", "hotspot_when"))
    cap = float(np.mean(rows[0]["season_capacity"]))
    return out, cap


def menu_classes(menu, sid):
    """The classes on the learned menu at one setting: {class: (fit, score)} (score None without the
    fresh bank)."""
    rows = sorted([r for r in menu["results"] if r["setting"] == sid], key=lambda r: r["price"])
    names = {"menu_fixed": "fixed", "menu_known": "known", "menu_day14": "learn14",
             "menu_day14_trained": "learn14_trained", "menu_rule": "rule", "menu_rule_fixed_spend": "rule_fixed"}
    out = {}
    for ours, theirs in names.items():
        if not all(theirs in r["classes"] for r in rows):
            continue
        fit = stack([sim(r["classes"][theirs]) for r in rows])
        score = None
        if all("fresh" in r and theirs in r["fresh"] for r in rows):
            score = stack([sim(r["fresh"][theirs]) for r in rows])
        out[ours] = (fit, score)
    return out


def reading(g: str, c: str, v: str) -> str:
    """Part 3's reading of the controls at one spend, from the verdicts on the learned class's gain
    over the fixed class (g) and its leads over the calendar-only (c) and volume-only (v) controls."""
    if "not made" in (g, c, v) or "no interval" in (g, c, v):
        return "not read (a comparison is not made or has no interval)"
    if g != "ahead":
        return "no gain over the fixed class shown"
    if c != "ahead":
        return "not shown to need information (no lead over calendar-only)"
    if v == "ahead":
        return "information, including the reports' contents"
    if v == "behind":
        return "information; volume-only does better"
    return "information available from its own volumes (no lead over volume-only)"


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.6g}"


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in keys})


def main(argv=None):
    out_dir, o = parse(sys.argv if argv is None else argv)
    os.makedirs(out_dir, exist_ok=True)
    B, part = int(o["boot"]), o["partial"]
    registered = []
    for p in o["rl"].split(","):
        registered += [r for r in load(p, "no")["results"] if not r.get("oracle")]
    controls = load(o["controls"], part)["results"]
    fresh = load(o["fresh"], part)
    maps_r = [load(p) for p in o["regime_map"].split(",")]
    rules = load(o["regime_map_rules"])
    maps_a = [load(p) for p in o["allocation_map"].split(",")]
    menu = load(o["menu"], part) if o["menu"] else None
    checks = {"static_calendars": {}, "schedules": {}, "rules": {},
              "inputs": {os.path.basename(p): sha256(p) for k in ("rl", "controls", "fresh", "regime_map",
                                                                  "regime_map_rules", "allocation_map", "menu")
                         for p in o[k].split(",") if p},
              "fresh_bank": fresh.get("fresh_bank"), "boot": B, "boot_seed": FRESH_BOOT_SEED}
    # the fresh-bank job played the policies of the same registered files
    played = fresh.get("inputs", {})
    checks["learned_inputs_match"] = sorted(played.values()) == sorted(sha256(p) for p in o["rl"].split(","))
    if not checks["learned_inputs_match"]:
        print("WARNING: the fresh-bank job read other Stage 2 run files than rl= names:", played)

    primary_rows, spend_rows, menu_rows = [], [], []
    for setting in list(SINGLE) + list(ALLOC):
        single = setting in SINGLE
        sid = SINGLE.get(setting) or ALLOC[setting]
        if single:
            cls, cap = stage1_single(maps_r, rules, fresh, sid, checks), None
        else:
            cls, cap = stage1_alloc(maps_a, fresh, sid, checks)
        fit_rl, score_rl, _ = learned_pairs(registered, fresh, setting)
        cls["rl"] = (fit_rl, score_rl)
        for c in ("calendar", "volume"):
            pair = control_pairs(controls, setting, c)
            if pair is not None:
                cls[c] = pair
        # the registered spends, as numbers: the "full budget" is the registered one
        full = None if single else full_spend({c: cls[c][0] for c in REGISTERED if c in cls}, [c for c in REGISTERED if c in cls])
        levels = SPENDS[setting]
        nums = [float(s) if single else (full if s == "full" else s * cap) for s in levels]
        labels = [str(s) if single else ("full budget" if s == "full" else f"{int(100 * s)}% of capacity") for s in levels]
        primary = [s in PRIMARY[setting] for s in levels]
        base = {"setting": setting, "stage1_id": sid}

        # 1. fresh bank, frozen mixtures: the primary comparison and its secondaries
        names = [c for c in ("fixed", "known", "day14", "rule", "rule_fixed_spend", "rl", "calendar", "volume") if c in cls]
        rows = compare_frozen({c: cls[c][0] for c in names}, {c: cls[c][1] for c in names}, nums, pairs=PAIRS, n_boot=B)
        for lab, pr, row in zip(labels, primary, rows):
            spend_rows.append({"bank": "fresh", **base, "spend_level": lab, "primary": pr, "variant": "validation-selected", **row})
            if not pr:
                continue
            vs = {}
            for q, text in PRIMARY_QUANTITIES:
                lo, hi = row.get(f"{q}_lo95", float("nan")), row.get(f"{q}_hi95", float("nan"))
                vs[q] = verdict(row.get(q, float("nan")), lo, hi) if q != "rl_share_of_ceiling" else ""
                primary_rows.append({**base, "spend_level": lab, "tests_per_person": row["tests_per_person"],
                                     "quantity": text, "estimate": row.get(q, float("nan")), "lo95": lo, "hi95": hi,
                                     "wording": vs[q]})
            primary_rows.append({**base, "spend_level": lab, "tests_per_person": row["tests_per_person"],
                                 "quantity": "controls' reading", "wording": reading(
                                     vs["rl_gain_over_fixed_per_1000"], vs["rl_ahead_of_calendar_per_1000"],
                                     vs["rl_ahead_of_volume_per_1000"])})
        # per training seed: the learned class and each control from one seed's policies
        for seed in SEEDS:
            per = {"fixed": cls["fixed"], "known": cls["known"]}
            f_rl, s_rl, chosen = learned_pairs(registered, fresh, setting, seed=seed)
            if chosen:
                per["rl"] = (f_rl, s_rl)
            for c in ("calendar", "volume"):
                pair = control_pairs(controls, setting, c, seed=seed)
                if pair is not None:
                    per[c] = pair
            rows = compare_frozen({c: v[0] for c, v in per.items()}, {c: v[1] for c, v in per.items()}, nums,
                                  pairs=[p for p in PAIRS if p[1] in per], n_boot=B)
            for lab, pr, row in zip(labels, primary, rows):
                spend_rows.append({"bank": "fresh", **base, "spend_level": lab, "primary": pr, "variant": f"seed {seed}", **row})
        # the refined price grid (secondary)
        ref = {"fixed_refined": cls["fixed_refined"], "known_refined": cls["known_refined"], "rl": cls["rl"]}
        rows = compare_frozen({c: v[0] for c, v in ref.items()}, {c: v[1] for c, v in ref.items()}, nums,
                              ref="fixed_refined", ceiling="known_refined", n_boot=B)
        for lab, pr, row in zip(labels, primary, rows):
            spend_rows.append({"bank": "fresh", **base, "spend_level": lab, "primary": pr, "variant": "refined grid", **row})

        # 2. Stage 1's test bank, read as registered (frontiers in every resample), with the controls
        old = {c: cls[c][0] for c in names}
        rows = compare(old, nums, pairs=[p for p in PAIRS if p[0] in old and p[1] in old], n_boot=B, seed=BOOT_SEED)
        for lab, pr, row in zip(labels, primary, rows):
            spend_rows.append({"bank": "stage1_test", **base, "spend_level": lab, "primary": pr,
                               "variant": "validation-selected", **row})

        # 3. the classes on the learned menu (counties; secondary)
        if menu is not None and not single:
            mc = menu_classes(menu, sid)
            if mc:
                old = {**{c: v[0] for c, v in mc.items()}, "fixed": cls["fixed"][0], "known": cls["known"][0], "rl": cls["rl"][0]}
                mpairs = (("rl", "menu_rule"), ("rl", "menu_day14_trained"), ("rl", "menu_known"), ("menu_fixed", "fixed"))
                rows = compare(old, nums, ref="menu_fixed", ceiling="menu_known", pairs=mpairs, n_boot=B, seed=BOOT_SEED)
                for lab, pr, row in zip(labels, primary, rows):
                    menu_rows.append({"bank": "stage1_test", **base, "spend_level": lab, "primary": pr, **row})
                if all(v[1] is not None for c, v in mc.items() if c != "menu_day14"):
                    use = [c for c in mc if c != "menu_day14"]  # its prefix was fitted on the test bank: not on fresh
                    fit = {**{c: mc[c][0] for c in use}, "rl": cls["rl"][0]}
                    score = {**{c: mc[c][1] for c in use}, "rl": cls["rl"][1]}
                    rows = compare_frozen(fit, score, nums, ref="menu_fixed", ceiling="menu_known",
                                          pairs=[p for p in mpairs if p[0] in fit and p[1] in fit], n_boot=B)
                    for lab, pr, row in zip(labels, primary, rows):
                        menu_rows.append({"bank": "fresh", **base, "spend_level": lab, "primary": pr, **row})

    for k in ("static_calendars", "schedules", "rules"):
        bad = sorted(key for key, ok in checks[k].items() if not ok)
        checks[f"{k}_mismatches"] = bad
        if bad:
            print(f"WARNING: {len(bad)} {k} refitted for the fresh banks differ from the maps': {bad[:5]}")
    write_csv(os.path.join(out_dir, "fresh_primary.csv"), primary_rows)
    write_csv(os.path.join(out_dir, "fresh_equal_spend.csv"), spend_rows)
    if menu_rows:
        write_csv(os.path.join(out_dir, "menu_equal_spend.csv"), menu_rows)
    with open(os.path.join(out_dir, "fresh_checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1)
    n = sum(r["quantity"] != "controls' reading" for r in primary_rows)
    print(f"{n} primary readings, {len(spend_rows)} equal-spend rows, {len(menu_rows)} menu rows -> {out_dir}")


if __name__ == "__main__":
    main()
