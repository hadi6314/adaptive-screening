"""The school-size contrasts (Section 8.3, Appendix E): source_data/school_belief_bound_contrasts.csv and
source_data/school_hidden_scenario_contrasts.csv, rebuilt from the belief-bound runs in raw_inputs/.

The analysis notebook made these two tables; this script makes them from the runs (answer to the second pre-submission
review). Every quantity is a mean over the 200 simulated paths (100 scenarios, 2 paths each); differences are paired
by path, and the "penalized" ones use the objectives with the continuation penalty. Intervals: the mean plus or minus
1.96 standard errors of the 100 per-scenario means (scenario-clustered), for every mean and difference; ratios of means
("share") take the 2.5 and 97.5% points of 2,000 resamples of the scenarios (seed 20261204). Rows that compare two runs
pair them by scenario.

One input is not a run: the scenario-known calendar of the belief-bound table (each scenario's mean-field calendar,
fixed in advance, played on the same 200 paths) was simulated in the notebook, and its per-path loss and objective are
shipped as source_data/school_scenario_known_paths.csv; no script in this folder rebuilds that column.

Check: every mean and every scenario-clustered interval equals the shipped table's to 1e-9; the bootstrap intervals of
the shares, whose seed the notebook did not record, differ from the shipped ones by resampling error only (printed).

Usage (from the repository root):
    python -P analysis/school_contrasts.py belief=E.json,F.json hidden=G.json,H.json,I.json [out=source_data] [check=yes]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "source_data")
SEED, B = 20261204, 2000


def _paths(path):
    r = json.load(open(path))
    d = pd.DataFrame(r["paths"])
    return r, d.rename(columns={"rule_objective": "rule_obj", "static_objective": "static_obj"})


def clustered(x, scen):
    """Mean over paths and the scenario-clustered 95% interval."""
    x = np.asarray(x, float)
    m = pd.Series(x).groupby(np.asarray(scen)).mean().to_numpy()
    h = 1.96 * m.std(ddof=1) / np.sqrt(len(m))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def ratio(num, den, scen, rng):
    """Ratio of means and its scenario-bootstrap interval."""
    num, den, scen = np.asarray(num, float), np.asarray(den, float), np.asarray(scen)
    keys = np.unique(scen)
    a = pd.Series(num).groupby(scen).sum().reindex(keys).to_numpy()
    b = pd.Series(den).groupby(scen).sum().reindex(keys).to_numpy()
    idx = rng.integers(0, len(keys), (B, len(keys)))
    r = a[idx].sum(1) / b[idx].sum(1)
    lo, hi = np.quantile(r, [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def paired_by_scenario(x, sx, y, sy):
    """Difference of two runs' means, paired by scenario: mean of the per-scenario differences and its interval."""
    a = pd.Series(np.asarray(x, float)).groupby(np.asarray(sx)).mean()
    b = pd.Series(np.asarray(y, float)).groupby(np.asarray(sy)).mean()
    d = (a - b.reindex(a.index)).to_numpy()
    h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def belief_table(runs, ck):
    rows = []
    for path in runs:
        r, d = _paths(path)
        reg = r["regime"]
        d = d.merge(ck[ck.regime == reg][["scenario", "replicate", "ck_loss", "ck_obj"]], on=["scenario", "replicate"], how="left")
        assert d.ck_loss.notna().all(), f"{reg}: scenario-known calendar missing for some paths"
        s, rng = d.scenario.to_numpy(), np.random.default_rng(SEED)
        n_s = d.scenario.nunique()
        q = [("loss: tuned rule", clustered(d.rule, s), "expected loss in the belief model, same 200 paths"),
             ("loss: static plan", clustered(d.static, s), ""),
             ("loss: scenario-known calendar", clustered(d.ck_loss, s), "per-scenario mean-field calendar, fixed in advance"),
             ("lower bound", clustered(d.bound, s), "hindsight with the continuation penalty"),
             ("rule - bound", clustered(d.rule_obj - d.bound, s), "room below the rule (penalized objectives, paired)"),
             ("static - bound", clustered(d.static_obj - d.bound, s), ""),
             ("scenario-known calendar - bound", clustered(d.ck_obj - d.bound, s), ""),
             ("static - rule", clustered(d.static_obj - d.rule_obj, s), "what the rule gains"),
             ("rule - scenario-known calendar", clustered(d.rule_obj - d.ck_obj, s), ""),
             ("static - scenario-known calendar", clustered(d.static_obj - d.ck_obj, s), "value of knowing the scenario, fixed calendars"),
             ("rule's share of (static - bound)", ratio(d.static_obj - d.rule_obj, d.static_obj - d.bound, s, rng),
              "ratio of means, scenario bootstrap"),
             ("rule's share of (static - scenario-known calendar)", ratio(d.static_obj - d.rule_obj, d.static_obj - d.ck_obj, s, rng),
              "as the large-population 'share captured'"),
             ("scenario-known calendar's share of (rule - bound)", ratio(d.rule_obj - d.ck_obj, d.rule_obj - d.bound, s, rng), "")]
        for name, (m, lo, hi), note in q:
            rows.append({"regime": reg, "quantity": name, "mean": m, "ci95_low": lo, "ci95_high": hi, "n_paths": len(d),
                         "n_scenarios": n_s, "note": note})
    return pd.DataFrame(rows)


def hidden_table(belief_runs, hidden_runs):
    rows = []

    def add(reg, design, name, v):
        rows.append({"regime": reg, "design": design, "quantity": name, "mean": v[0], "ci_lo": v[1], "ci_hi": v[2]})

    rev = {}
    for path in belief_runs:
        r, d = _paths(path)
        rev[r["regime"]] = d
    hid = {}
    for path in hidden_runs:
        r, d = _paths(path)
        hid[(r["regime"], r["options"].get("hide") or "level")] = d
    for reg in ("school_1000", "school_1000_wide_surge"):
        hides = ("level",) if reg == "school_1000" else ("level", "week")
        for hide in hides:
            d = hid[(reg, hide)]
            s, rng = d.scenario.to_numpy(), np.random.default_rng(SEED)
            design = "level hidden" if reg == "school_1000" else ("level hidden (week known)" if hide == "level" else "week hidden (level known)")
            add(reg, design, "static", clustered(d.static, s))
            add(reg, design, "rule", clustered(d.rule, s))
            add(reg, design, "hidden-part-blind MF calendar", clustered(d.hidden_calendar, s))
            add(reg, design, "bound", clustered(d.bound, s))
            add(reg, design, "rule - bound (penalized, paired)", clustered(d.rule_obj - d.bound, s))
            add(reg, design, "static - bound (penalized, paired)", clustered(d.static_obj - d.bound, s))
            add(reg, design, "rule's share of (static - bound)", ratio(d.static_obj - d.rule_obj, d.static_obj - d.bound, s, rng))
            add(reg, design, "MF calendar - rule (unpenalized, paired)", clustered(d.hidden_calendar - d.rule, s))
            add(reg, design, "penalty along the rule (cost - objective)", clustered(d.rule - d.rule_obj, s))
            add(reg, design, "MF: blind calendar - known calendar", clustered(d.hidden_calendar_mf - d.known_calendar_mf, s))
            if reg == "school_1000":
                rd = "level revealed, same design"
                add(reg, rd, "static", clustered(d.revealed_static, s))
                add(reg, rd, "rule", clustered(d.revealed_rule, s))
                add(reg, rd, "level-known MF calendar", clustered(d.revealed_known, s))
                add(reg, rd, "bound", clustered(d.revealed_bound, s))
                add(reg, rd, "rule - bound (penalized, paired)", clustered(d.revealed_rule_objective - d.revealed_bound, s))
                hm = "hidden minus revealed (same paths)"
                add(reg, hm, "bound", clustered(d.bound - d.revealed_bound, s))
                add(reg, hm, "rule (sanity: same policy, same design)", clustered(d.rule - d.revealed_rule, s))
                add(reg, hm, "static (sanity)", clustered(d.static - d.revealed_static, s))
        e = rev[reg]
        s, rng = e.scenario.to_numpy(), np.random.default_rng(SEED)
        rd = "revealed run (continuous level, PR #4)" if reg == "school_1000" else "revealed run (PR #5)"
        add(reg, rd, "static", clustered(e.static, s))
        add(reg, rd, "rule", clustered(e.rule, s))
        add(reg, rd, "bound", clustered(e.bound, s))
        add(reg, rd, "rule - bound (penalized, paired)", clustered(e.rule_obj - e.bound, s))
        add(reg, rd, "static - bound (penalized, paired)", clustered(e.static_obj - e.bound, s))
        add(reg, rd, "rule's share of (static - bound)", ratio(e.static_obj - e.rule_obj, e.static_obj - e.bound, s, rng))
        if reg == "school_1000_wide_surge":
            for hide in ("level", "week"):
                d = hid[(reg, hide)]
                lab = f"{hide} hidden minus revealed run (scenario-paired)"
                add(reg, lab, "bound", paired_by_scenario(d.bound, d.scenario, e.bound, e.scenario))
                add(reg, lab, "rule", paired_by_scenario(d.rule, d.scenario, e.rule, e.scenario))
                add(reg, lab, "static", paired_by_scenario(d.static, d.scenario, e.static, e.scenario))
                add(reg, lab, "room", paired_by_scenario(d.rule_obj - d.bound, d.scenario, e.rule_obj - e.bound, e.scenario))
    return pd.DataFrame(rows)


def compare(new, old, keys, cols, bootstrap):
    m = new.merge(old, on=keys, suffixes=("", "_shipped"), how="outer", indicator=True)
    assert (m._merge == "both").all(), f"rows differ: {m[m._merge != 'both'][keys].values.tolist()}"
    worst, boot = 0.0, 0.0
    for c in cols:
        d = (m[c] - m[c + "_shipped"]).abs()
        b = m.quantity.isin(bootstrap)
        worst = max(worst, float(d[~b | (c == "mean")].max()))
        if c != "mean":
            boot = max(boot, float(d[b].max()))
    return worst, boot


def main(argv):
    o = dict(a.split("=", 1) for a in argv[1:])
    out = o.get("out", SD)
    ck = pd.read_csv(os.path.join(SD, "school_scenario_known_paths.csv"))
    bt = belief_table(o["belief"].split(","), ck)
    ht = hidden_table(o["belief"].split(","), o["hidden"].split(","))
    if o.get("check") == "yes":
        shares = [q for q in set(bt.quantity) | set(ht.quantity) if "share" in q]
        w1, b1 = compare(bt, pd.read_csv(os.path.join(SD, "school_belief_bound_contrasts.csv")), ["regime", "quantity"],
                         ["mean", "ci95_low", "ci95_high"], shares)
        w2, b2 = compare(ht, pd.read_csv(os.path.join(SD, "school_hidden_scenario_contrasts.csv")), ["regime", "design", "quantity"],
                         ["mean", "ci_lo", "ci_hi"], shares)
        print(f"belief table: largest difference {w1:.1e} (means and clustered intervals), {b1:.4f} (bootstrap ends)")
        print(f"hidden table: largest difference {w2:.1e} (means and clustered intervals), {b2:.4f} (bootstrap ends)")
        assert w1 < 1e-9 and w2 < 1e-9
    bt.to_csv(os.path.join(out, "school_belief_bound_contrasts.csv"), index=False)
    ht.to_csv(os.path.join(out, "school_hidden_scenario_contrasts.csv"), index=False)
    print(f"{len(bt)} + {len(ht)} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv)
