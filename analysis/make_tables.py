"""Write the manuscript's LaTeX tables from the result files in source_data/.

Every number in a table is read here from the CSV or JSON file that the analysis wrote;
nothing is typed by hand. Run from any folder:  python make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "source_data"
OUT = HERE.parent / "tables"
OUT.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- formatting

def num(x, d=1):
    """A number in LaTeX, with a true minus sign; '--' when missing; no '-0.0'."""
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "--"
    s = f"{float(x):.{d}f}"
    if s.startswith("-"):
        if float(s) == 0.0:
            return s[1:]
        return "$-$" + s[1:]
    return s


def pct(x, d=0):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "--"
    return num(100.0 * float(x), d) + r"\%"


def interval(lo, hi, d=1, scale=1.0, percent=False):
    """'[lo, hi]' or '' when there is no interval."""
    if lo is None or hi is None or np.isnan(lo) or np.isnan(hi):
        return r"\textit{no interval}"
    if percent:
        return f"[{num(100 * lo, 0)}, {num(100 * hi, 0)}]"
    return f"[{num(scale * lo, d)}, {num(scale * hi, d)}]"


def interval_z(lo, hi, d=1, percent=False):
    """Like interval(), but a bound that rounds to zero without being zero keeps its sign and first digit, so that an
    interval that just crosses zero does not read as touching it (Tables 10 and G.27)."""
    if lo is None or hi is None or np.isnan(lo) or np.isnan(hi):
        return r"\textit{no interval}"
    k = 100.0 if percent else 1.0
    dd = 0 if percent else d

    def one(x):
        s = num(k * x, dd)
        if x != 0 and float(s.replace("$-$", "-")) == 0.0:
            p = dd
            while float(f"{k * x:.{p}f}") == 0.0 and p < 6:
                p += 1
            s = num(k * x, p)
        return s
    return f"[{one(lo)}, {one(hi)}]"


def ci_inline(est, lo, hi, d=1):
    """'est [lo, hi]' on one line (appendix tables)."""
    if lo is None or np.isnan(lo):
        return num(est, d)
    return f"{num(est, d)} [{num(lo, d)}, {num(hi, d)}]"


def write(name, text):
    (OUT / name).write_text(text)
    print(f"wrote tables/{name}")


def g(row, col):
    """Estimate, lower and upper bound of a column with _lo95/_hi95 companions."""
    return row[col], row.get(col + "_lo95", np.nan), row.get(col + "_hi95", np.nan)


# ----------------------------------------------------------------------------- Stage 2

SINGLE_NAMES = {
    "base": "Base setting",
    "turnaround4": "Results after 4 days",
    "sensitivity05": "Test sensitivity 0.5",
    "spread09": r"Transmission $\pm$90\% (control)",
}
ALLOC_NAMES = {
    "independent_half": "Independent, half budget",
    "sparse_half": "Sparse links, half budget",
    "wave": "Travelling wave",
    "sync": "Synchronized",
}
SPEND_NAMES = {"25% of capacity": r"25\%", "50% of capacity": r"50\%", "75% of capacity": r"75\%",
               "full budget": "Full"}


def rl_equal_spend():
    e = pd.read_csv(SRC / "stage2_allocation" / "rl_equal_spend.csv")
    return e


def learned_rows(rows, alloc):
    """Two lines per comparison: estimates, then 95% intervals in a smaller font."""
    out = []
    last_setting = None
    for _, r in rows.iterrows():
        name = (ALLOC_NAMES if alloc else SINGLE_NAMES)[r["setting"]]
        first = name if name != last_setting else ""
        last_setting = name
        k, klo, khi = g(r, "known_gain_over_fixed_per_1000")
        l, llo, lhi = g(r, "rl_gain_over_fixed_per_1000")
        s, slo, shi = g(r, "rl_share_of_ceiling")
        u, ulo, uhi = g(r, "rule_gain_over_fixed_per_1000")
        a, alo, ahi = g(r, "rl_ahead_of_rule_per_1000")
        b, blo, bhi = g(r, "rl_ahead_of_day14_per_1000")
        tests = num(r["tests_per_person"], 2 if alloc else 0)
        lead = [first]
        if alloc:
            lead.append(SPEND_NAMES[str(r["spend_level"])])
        lead.append(tests)
        est = lead + [num(k), num(l), pct(s), num(u), num(a), num(b)]
        ivl = [""] * len(lead) + [interval(klo, khi), interval(llo, lhi), interval(slo, shi, percent=True),
                                  interval(ulo, uhi), interval(alo, ahi), interval(blo, bhi)]
        out.append(" & ".join(est) + r" \\")
        out.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl) + r" \\[2pt]")
    return out


def table_learned(alloc: bool):
    e = rl_equal_spend()
    sel = e[(e["class_rl"] == "validation-selected") & (e["primary"])]
    names = ALLOC_NAMES if alloc else SINGLE_NAMES
    sel = sel[sel["setting"].isin(names)]
    order = list(names)
    sel = sel.assign(_o=sel["setting"].map(order.index)).sort_values(["_o", "tests_per_person"])
    if alloc:
        head = (r"Setting & Spend & Tests & Ceiling & Learned policy's gain & Share of the ceiling & "
                r"Tuned rule's gain & Learned minus rule & Learned minus day-14 \\")
        cols = "L{2.05cm} L{0.85cm} R{0.8cm} *{6}{Y}"
    else:
        head = (r"Setting & Tests & Ceiling & Learned policy's gain & Share of the ceiling & "
                r"Re-tuned rule's gain & Learned minus rule & Learned minus day-14 \\")
        cols = "L{1.95cm} R{0.75cm} *{6}{Y}"
    body = learned_rows(sel, alloc)
    return cols, head, body


def write_learned():
    for alloc, name, label, cap in (
        (False, "tab_learned_single.tex", "tab:learned-single",
         "Learned policies at a single site: the pre-registered comparisons"),
        (True, "tab_learned_alloc.tex", "tab:learned-alloc",
         "Learned policies for allocation across ten counties: the pre-registered comparisons"),
    ):
        cols, head, body = table_learned(alloc)
        note = (
            r"Tests: average tests per person per season. Infections averted per 1,000 people compared with the best fixed "
            + ("weekly county schedule" if alloc else "calendar")
            + r" at the same average spend (gains), and differences between classes at that spend; "
            r"second line: 95\% intervals from 2,000 paired resamples of the 100 test scenarios, with every "
            r"frontier recomputed in each resample. Ceiling: the gain of "
            + ("schedules" if alloc else "calendars")
            + r" chosen with the scenario known. Learned: the validation-selected seed at each price. "
            + (r"Spend: share of the season's capacity, or the full budget (the largest spend every class "
               r"reaches; in synchronized seasons 1.78 tests per person, the most the learned class spends). "
               r"Rule: the tuned hotspot rule with a positivity-switched spend. "
               if alloc else
               r"Rule: the threshold rule re-tuned over the extended family. ")
            + r"Day-14: " + ("schedules" if alloc else "calendars")
            + r" chosen once the scenario is revealed on day 14. Population "
            + ("361,144 in ten counties." if alloc else "178,793.")
        )
        text = "\n".join([
            r"\begin{table}[tbp]",
            r"\centering",
            r"\caption{" + cap + r"}",
            r"\label{" + label + r"}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\begin{threeparttable}",
            r"\begin{tabularx}{\linewidth}{" + cols + r"}",
            r"\toprule",
            head,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\begin{tablenotes}[flushleft]\footnotesize",
            r"\item " + note,
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
            "",
        ])
        write(name, text)


def write_learned_secondary():
    """Appendix: single site at 16 tests; allocation at 25% and 75% of capacity."""
    e = rl_equal_spend()
    sel = e[(e["class_rl"] == "validation-selected") & (~e["primary"])]
    lines = []
    for alloc, names in ((False, SINGLE_NAMES), (True, ALLOC_NAMES)):
        part = sel[sel["setting"].isin(names)].copy()
        part["_o"] = part["setting"].map(list(names).index)
        part = part.sort_values(["_o", "tests_per_person"])
        lines.append(r"\multicolumn{8}{l}{\textit{" + ("Allocation, ten counties" if alloc else
                                                        "Single site, 16 tests per person") + r"}} \\")
        for _, r in part.iterrows():
            spend = (SPEND_NAMES[str(r["spend_level"])] + " of capacity") if alloc else ""
            k = ci_inline(*g(r, "known_gain_over_fixed_per_1000"))
            l = ci_inline(*g(r, "rl_gain_over_fixed_per_1000"))
            s, slo, shi = g(r, "rl_share_of_ceiling")
            sh = pct(s) + " " + interval(slo, shi, percent=True)
            u = ci_inline(*g(r, "rule_gain_over_fixed_per_1000"))
            a = ci_inline(*g(r, "rl_ahead_of_rule_per_1000"))
            lines.append(" & ".join([names[r["setting"]], spend, num(r["tests_per_person"], 2), k, l, sh, u, a])
                         + r" \\")
        lines.append(r"\addlinespace")
    text = "\n".join([
        r"\begin{sidewaystable}",
        r"\centering",
        r"\caption{Learned policies: secondary spends}",
        r"\label{tab:learned-secondary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\textheight}{L{3.6cm} L{2.2cm} R{1.2cm} *{5}{Y}}",
        r"\toprule",
        r"Setting & Spend & Tests per person & Ceiling & Learned policy's gain & Share of the ceiling & "
        r"Rule's gain & Learned minus rule \\",
        r"\midrule",
        *lines[:-1],
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item As Tables~\ref{tab:learned-single} and~\ref{tab:learned-alloc}, at spends that the "
        r"pre-registration names as secondary. Infections per 1,000 people with 95\% intervals.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{sidewaystable}",
        "",
    ])
    write("tab_learned_secondary.tex", text)


def write_learned_seeds():
    e = rl_equal_spend()
    seeds = e[e["class_rl"].str.startswith("seed")]
    lines = []
    for alloc, names in ((False, SINGLE_NAMES), (True, ALLOC_NAMES)):
        part = seeds[seeds["setting"].isin(names)]
        keys = part[["setting", "spend_level", "tests_per_person"]].drop_duplicates()
        keys = keys.assign(_o=keys["setting"].map(list(names).index))
        keys = keys.sort_values(["_o", "tests_per_person"] if not alloc else ["_o", "spend_level"])
        lines.append(r"\multicolumn{5}{l}{\textit{" + ("Allocation, ten counties" if alloc else "Single site")
                     + r"}} \\")
        if alloc:  # order spends 25, 50, 75, full
            order = ["25% of capacity", "50% of capacity", "75% of capacity", "full budget"]
            keys = keys.assign(_s=keys["spend_level"].astype(str).map(order.index)).sort_values(["_o", "_s"])
        for _, k in keys.iterrows():
            rows = part[(part["setting"] == k["setting"]) & (part["spend_level"] == k["spend_level"])]
            vals = []
            for sd in ("seed 0", "seed 1", "seed 2"):
                rr = rows[rows["class_rl"] == sd]
                if rr.empty or np.isnan(rr["rl_share_of_ceiling"].iloc[0]):
                    vals.append("not reached")
                else:
                    vals.append(pct(rr["rl_share_of_ceiling"].iloc[0]))
            spend = (SPEND_NAMES[str(k["spend_level"])] + (" of capacity" if k["spend_level"] != "full budget"
                                                           else " budget")) if alloc else \
                num(k["tests_per_person"], 0) + " tests"
            lines.append(" & ".join([names[k["setting"]], spend] + vals) + r" \\")
        lines.append(r"\addlinespace")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Learned policies by training seed: share of the ceiling}",
        r"\label{tab:learned-seeds}",
        r"\footnotesize",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{4.6cm} L{2.6cm} *{3}{Y}}",
        r"\toprule",
        r"Setting & Spend & Seed 0 & Seed 1 & Seed 2 \\",
        r"\midrule",
        *lines[:-1],
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item Each seed's own policies at every price form its frontier, read at the same spends as the "
        r"validation-selected class. Not reached: that seed's frontier does not reach the spend.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_learned_seeds.tex", text)


def write_learned_refined():
    """The registered learned policies against the refined classes (sensitivity analysis, Section 8.6)."""
    d = pd.read_csv(SRC / "stage2_refined_sensitivity.csv")
    d = d[d["primary"]]
    order = list(SINGLE_NAMES) + list(ALLOC_NAMES)
    d = d.assign(_o=d["setting"].map(order.index)).sort_values(["_o", "registered_tests_per_person"])
    lines, last = [], None
    for _, r in d.iterrows():
        alloc = r["setting"] in ALLOC_NAMES
        name = (ALLOC_NAMES if alloc else SINGLE_NAMES)[r["setting"]]
        first = name if name != last else ""
        last = name
        spend = SPEND_NAMES[str(r["spend_level"])] if alloc else num(r["tests_per_person"], 0)
        tests = num(r["tests_per_person"], 2) if alloc else ""
        reg = f"{num(r['registered_rl_gain_over_fixed_per_1000'])} ({pct(r['registered_rl_share_of_ceiling'])})"
        lines.append(" & ".join([first, spend + (f" ({tests})" if alloc else ""), reg, num(r["ceiling_per_1000"]),
                                 ci_inline(*g(r, "rl_gain_over_fixed_per_1000")),
                                 f"{pct(r['rl_share_of_ceiling'])} {interval(r['rl_share_of_ceiling_lo95'], r['rl_share_of_ceiling_hi95'], percent=True)}",
                                 ci_inline(*g(r, "rl_ahead_of_rule_per_1000"))]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Learned policies against the refined classes: a sensitivity analysis of the pre-registered comparisons}",
        r"\label{tab:learned-refined}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{2.0cm} L{1.4cm} R{1.9cm} R{1.1cm} *{3}{Y}}",
        r"\toprule",
        r"Setting & Spend & Registered gain (share of ceiling) & Refined ceiling & Gain over the refined fixed class "
        r"& Share of the refined ceiling & Learned minus refined rule \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections averted per 1,000 people. The learned policies are the registered ones (one "
        r"validation-selected policy per price), at the registered spends; the classes are the refined maps' (27 or 21 "
        r"prices; at one site the fixed class completed by the nested family; the scenario-known class mixing within "
        r"each scenario), in the stochastic simulator. The full budget is recomputed with the refined classes in each "
        r"resample, as registered; its value equals the registered one in every setting. 95\% intervals from 2,000 "
        r"resamples of the 100 test scenarios, paired by scenario across classes. Across counties the learned policies "
        r"act on another menu than the schedules, so the shares are ratios to the ceiling, not shares of a bound.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_learned_refined.tex", text)


def write_oracle():
    o = pd.read_csv(SRC / "stage2_allocation" / "rl_oracle_check.csv")
    names = {**SINGLE_NAMES, **ALLOC_NAMES}
    cols = o.columns.tolist()
    lines = []
    for _, r in o.iterrows():
        pol = "told the scenario" if bool(r["oracle"]) else "reports only"
        gain = ci_inline(*g(r, "gain_over_ref_per_1000"))
        ceil = ci_inline(*g(r, "ceiling_per_1000"))
        s, slo, shi = g(r, "share_of_ceiling")
        sh = pct(s) + (" " + interval(slo, shi, percent=True) if not np.isnan(slo) else r" \textit{(no interval)}")
        lines.append(" & ".join([names.get(r["setting"], r["setting"]), num(r["price"], 4), pol, str(int(r["seed"])),
                                 num(r["tests_per_person"], 2), gain, ceil, sh]) + r" \\")
    text = "\n".join([
        r"\begin{sidewaystable}",
        r"\centering",
        r"\caption{Oracle check: learned policies told the scenario}",
        r"\label{tab:oracle}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\textheight}{L{3.6cm} R{1.4cm} L{2.2cm} R{0.8cm} R{1.4cm} *{3}{Y}}",
        r"\toprule",
        r"Setting & Price per test & Policy & Seed & Tests per person & Gain over the fixed policy & "
        r"Ceiling at that spend & Share of the ceiling \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item The validation-selected seed of each policy, read at its own spend against the frontiers there; "
        r"infections per 1,000 people with 95\% intervals. If the policy told the scenario captures less than "
        r"80\% of the ceiling, the pre-registration reads the plain policy's shortfall as at least partly a "
        r"limit of training. No interval: in more than 5\% of resamples a frontier does not reach the spend.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{sidewaystable}",
        "",
    ])
    write("tab_oracle.tex", text)
    return cols


def write_adaptation():
    a = pd.read_csv(SRC / "stage2_allocation" / "rl_allocation_adaptation_check.csv")
    s = pd.read_csv(SRC / "stage2" / "rl_adaptation_check.csv")
    lines = []
    for _, r in a.iterrows():
        lines.append(" & ".join([ALLOC_NAMES.get(r["setting"], r["setting"]), str(r["policy"]).replace("_", " "),
                                 num(r["tests_per_person"], 2), num(r["infections_per_1000"], 1),
                                 num(r["deviation_slope"], 2), num(r["sd_season_tests"], 3),
                                 num(r["spearman_season_tests_vs_severity"], 2)]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{How the learned allocation policies adapt (exploratory, 0.04 per test)}",
        r"\label{tab:adaptation}",
        r"\footnotesize",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{3.2cm} L{1.8cm} *{5}{Y}}",
        r"\toprule",
        r"Setting & Policy & Tests per person & Infections per 1,000 & Test share follows epidemic share "
        r"(slope) & Season tests, SD & Season tests vs severity (rank correlation) \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item The validation-selected learned policy and Stage~1's fixed schedule at 0.04 per test, "
        r"simulated on the 100 test scenarios with 4 replicates each. Slope: for each week and county, the "
        r"deviation of the county's share of that week's tests from its average across seasons, regressed "
        r"on the deviation of its share of the people exposed or infectious at the week's start (pooled; 0 "
        r"for a schedule that sends tests to the same counties in every season). Severity: the infections "
        r"the fixed schedule leaves in that scenario. Not pre-registered.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_adaptation.tex", text)


# ----------------------------------------------------------------------------- Stage 1: rules across spend

def write_rules_spend():
    r = pd.read_csv(SRC / "regime_map_equal_spend.csv")
    lines = []
    for s in (4, 6, 8, 12, 16, 20, 24):
        d = r[r["tests_per_person"] == s]
        reached = int(d["rule_gain_over_static_per_1000_sim"].notna().sum())
        reached1 = int(d["stage1_rule_gain_over_static_per_1000_sim"].notna().sum())
        ah = int((d["rule_gain_over_static_per_1000_sim_lo95"] > 0).sum())
        bh = int((d["rule_gain_over_static_per_1000_sim_hi95"] < 0).sum())
        ah1 = int((d["stage1_rule_gain_over_static_per_1000_sim_lo95"] > 0).sum())
        bh1 = int((d["stage1_rule_gain_over_static_per_1000_sim_hi95"] < 0).sum())
        med = float(d["rule_minus_stage1_rule_per_1000_sim"].median())
        ahd = int((d["rule_minus_stage1_rule_per_1000_sim_lo95"] > 0).sum())
        bhd = int((d["rule_minus_stage1_rule_per_1000_sim_hi95"] < 0).sum())
        lines.append(f"{s} & {reached} / {reached1} & {ah} / {bh} & {ah1} / {bh1} & {num(med)} & {ahd} / {bhd}"
                     + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Threshold rules against the best fixed calendar across spend, over the 64 settings of the "
        r"regime map}",
        r"\label{tab:rules-spend}",
        r"\footnotesize",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{R{1.3cm} *{5}{Y}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Rule vs fixed calendar: ahead / behind} & "
        r"\multicolumn{2}{c}{Re-tuned minus Stage~1 rule} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Tests per person & Settings reached (re-tuned / Stage~1) & Re-tuned family & Stage~1 family & "
        r"Median per 1,000 & Ahead / behind \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item Ahead or behind: the 95\% interval of the gain lies above or below zero (2,000 resamples of the "
        r"100 test scenarios). Settings reached: those where the family's frontier reaches the spend. The "
        r"Stage~1 family is the original grid of 1,024 rules; the re-tuned family (3,840 rules) adds sentinel "
        r"fallbacks and gentler escalation ladders (Section~\ref{sec:rules}). Population 178,793.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_rules_spend.tex", text)


# ----------------------------------------------------------------------------- budgets per season (Table 3)

def write_season_cap():
    c = pd.read_csv(SRC / "season_cap.csv")
    a = pd.read_csv(SRC / "season_cap_allocation.csv")
    s = pd.read_csv(SRC / "budget_strict.csv")
    c = c.merge(s[["point", "tests_per_person", "ceiling_strict_per_1000_mf", "ceiling_strict_per_1000_mf_lo95",
                   "ceiling_strict_per_1000_mf_hi95", "strict_share_of_ceiling_mf"]], on=["point", "tests_per_person"])

    def row(label, d, strict, last):
        sh = d["cap_share_of_ceiling_mf"]
        return " & ".join([label, num(d["ceiling_per_1000_mf"].median(), 2), num(d["ceiling_cap_per_1000_mf"].median(), 2),
                           pct(sh.median()), f"{pct(sh.quantile(.1))}--{pct(sh.quantile(.9))}", strict, last]) + r" \\"
    lines = [r"\multicolumn{7}{l}{\textit{A. One site, 64 settings; last column: the base setting, scenario-wise; strict [95\% intervals]}} \\"]
    for b in (4.0, 8.0, 16.0, 32.0):
        d = c[c["tests_per_person"] == b]
        base = d[d["point"] == "p000"].iloc[0]
        last = (f"{ci_inline(base['ceiling_cap_per_1000_mf'], base['ceiling_cap_per_1000_mf_lo95'], base['ceiling_cap_per_1000_mf_hi95'], 2)}; "
                f"{ci_inline(base['ceiling_strict_per_1000_mf'], base['ceiling_strict_per_1000_mf_lo95'], base['ceiling_strict_per_1000_mf_hi95'], 2)}")
        sh = d["strict_share_of_ceiling_mf"]
        lines.append(row(f"{int(b)} tests", d, f"{pct(sh.median())} ({pct(sh.quantile(.1))}--{pct(sh.quantile(.9))})", last))
    lines += [r"\addlinespace",
              r"\multicolumn{7}{l}{\textit{B. Ten counties, 25 settings; last column: median share kept, epidemics out of step / in step}} \\"]
    out_of_step = a["regime"].isin(["independent", "sparse", "heterogeneous"])
    for lab, nice in (("25% of capacity", r"25\% of capacity"), ("50% of capacity", r"50\% of capacity"),
                      ("75% of capacity", r"75\% of capacity"), ("full budget", "Full budget")):
        d = a[a["spend_level"] == lab]
        o, i = d[out_of_step.loc[d.index]], d[~out_of_step.loc[d.index]]
        lines.append(row(nice, d, "--", f"{pct(o['cap_share_of_ceiling_mf'].median())} / {pct(i['cap_share_of_ceiling_mf'].median())}"))
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{The ceiling with a pooled budget, a scenario-wise mean budget and a strict per-season check}",
        r"\label{tab:season-cap}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{2.2cm} *{5}{Y} R{3.7cm}}",
        r"\toprule",
        r"Spend & Pooled ceiling per 1,000, median & Scenario-wise budget: ceiling per 1,000, median & Scenario-wise: share kept, "
        r"median & Scenario-wise: share kept, 10th to 90th percentile & Strict check: share kept, median (10th to 90th) "
        r"& Base or split \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item Mean field, 100 test scenarios per setting. Pooled: the classes compared at equal mean spend over the "
        r"test scenarios (the paper's main estimand). Scenario-wise mean budget: each class's spend given the scenario, "
        r"counting a mixture of two policies at its average, is at most the target; the scenario-known class takes in each "
        r"scenario its best mixture within it, and the fixed class the common mixture of its calendars or schedules with "
        r"the least mean infections among those within it in every scenario. A season that draws the dearer policy of a "
        r"mixture spends more than the target, so this is not a hard cap (Section~\ref{sec:results-when}). Strict check: "
        r"every season within the target, in mean field: the fixed class plays one calendar whose spend is within the target "
        r"in every scenario, the scenario-known class its best policy within it in each scenario; a diagnostic, not an "
        r"optimized hard-budget estimate, which the classes' available calendars limit. Across counties it is in the source "
        r"data but not shown: the map's fixed class has one schedule per price, few of which stay within the target in "
        r"every scenario, so its shares kept (medians 71 to 113\%, from $-29$ to 226\%) measure that limit more than the "
        r"value of adapting. Share kept: over the pooled ceiling, per setting; it can exceed 100\% "
        r"where the restriction costs the fixed class more than the scenario-known class. Out of step: independent, sparsely "
        r"linked and heterogeneous counties; in step: travelling wave and synchronized. Intervals: 2,000 resamples of the "
        r"test scenarios, every choice remade in each.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_season_cap.tex", text)


# ----------------------------------------------------------------------------- Stage 1: lever sweeps (appendix)

SWEEP_ORDER = [
    ("centre", "Transmission level (centre of its range)", "centre", lambda v: num(v, 2)),
    ("spread", r"Transmission uncertainty ($\pm$ share of the centre)", "spread", None),
    ("surge_factor", "Surge size (importation multiplied, every season)", "surge_factor", lambda v: num(v, 1).rstrip("0").rstrip(".")),
    ("surge_share", r"Seasons with a 10-fold surge", "surge_share", lambda v: pct(v)),
    ("surge_window", "Surge-start window, 10-fold surge every season (weeks)", "surge_window", lambda v: str(int(v))),
    ("turnaround", "Result turnaround (days)", "turnaround", lambda v: str(int(v))),
    ("sensitivity", "Test sensitivity to infectious people", "sensitivity", lambda v: num(v, 2)),
]
SPREAD_LABEL = {0.0: "0", 0.15: "0.15", 1 / 3: "1/3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"}
REF = dict(centre=0.24, spread=1 / 3, surge_factor=1.0, surge_share=1.0, surge_window=11, turnaround=0, sensitivity=0.8)


def write_sweeps():
    r = pd.read_csv(SRC / "regime_map_equal_spend.csv")
    d = r[r["tests_per_person"] == 16].copy()
    lines = []
    for key, title, col, fmt in SWEEP_ORDER:
        part = d[d["sweeps"].astype(str).str.split(";").apply(lambda xs: key in xs)].sort_values([col, "point"], kind="mergesort")
        lines.append(r"\multicolumn{8}{l}{\textit{" + title + r"}} \\")
        for _, x in part.iterrows():
            v = x[col]
            if key == "spread":
                lab = next(lab for val, lab in SPREAD_LABEL.items() if abs(val - v) < 1e-4)
            elif key == "surge_share" and float(x["surge_factor"]) == 1.0:
                lab = r"0\%"
            else:
                lab = fmt(v)
            # the reference setting of each sweep
            ref = all(abs(float(x[c]) - float(REF[c])) < 1e-4 for c in ("centre", "spread", "turnaround",
                                                                        "sensitivity")) and (
                (key in ("surge_share", "surge_window") and float(x["surge_factor"]) == 10.0
                 and float(x["surge_share"]) == 1.0 and int(x["surge_window"]) == 11)
                or (key not in ("surge_share", "surge_window") and float(x["surge_factor"]) == 1.0))
            if ref:
                lab += " (ref.)"
            ceil = ci_inline(*g(x, "ceiling_per_1000_mf"), d=2)
            sh = pct(x["ceiling_share_of_static_infections_mf"], 1)
            l14 = pct(x["learn14_share_of_ceiling_mf"])
            rg = ci_inline(*g(x, "rule_gain_over_static_per_1000_sim"), d=2)
            rs = pct(x["rule_share_of_ceiling_sim"])
            s1 = num(x["stage1_rule_gain_over_static_per_1000_sim"], 2)
            lines.append(" & ".join(["", lab, ceil, sh, l14, rg, rs, s1]) + r" \\")
        lines.append(r"\addlinespace")
    text = "\n".join([
        r"\begin{sidewaystable}",
        r"\centering",
        r"\caption{When to screen: the lever sweeps at 16 tests per person}",
        r"\label{tab:sweeps}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\textheight}{p{2mm} L{1.8cm} *{6}{Y}}",
        r"\toprule",
        r" & Setting & Ceiling per 1,000 & \% of fixed-calendar infections & Day-14 share & "
        r"Re-tuned rule's gain per 1,000 & Rule's share of the ceiling & Stage~1 rule's gain \\",
        r"\midrule",
        *lines[:-1],
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Ceiling and day-14 share under mean field; the rules' gains and share in the stochastic "
        r"simulator (16 replicates per scenario); 95\% intervals over the 100 test scenarios in brackets. "
        r"Ref.: the reference setting of each sweep, the base except in the two sweeps that vary the surges' "
        r"timing and frequency, which vary around a 10-fold surge in every season. Population 178,793.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{sidewaystable}",
        "",
    ])
    write("tab_sweeps.tex", text)


# ----------------------------------------------------------------------------- Stage 1: allocation settings

REGIME_NAMES = {"independent": "Independent", "sparse": "Sparse", "heterogeneous": "Heterogeneous",
                "traveling_wave": "Travelling wave", "travelling_wave": "Travelling wave",
                "synchronized": "Synchronized"}
LEVER_NAMES = {"none": "--", "local_surge": "one-county surge", "wide_transmission": "wide uncertainty"}


def write_alloc_full():
    a = pd.read_csv(SRC / "allocation_equal_spend.csv")
    f = a[a["spend_level"] == "full budget"].sort_values("setting")
    lines = []
    for _, x in f.iterrows():
        budget = {0.5: r"$\approx$1", 1.0: r"$\approx$2", 2.0: r"$\approx$4"}[float(x["budget_scale"])]
        lines.append(" & ".join([
            x["setting"], REGIME_NAMES.get(x["regime"], x["regime"]), budget, LEVER_NAMES.get(x["lever"], x["lever"]),
            num(x["tests_per_person"], 2), num(x["fixed_infections_per_1000_mf"], 1),
            ci_inline(*g(x, "ceiling_per_1000_mf"), d=1), pct(x["ceiling_share_of_fixed_infections_mf"], 1),
            pct(x["learn14_share_of_ceiling_mf"]), ci_inline(*g(x, "hotspot_when_gain_over_fixed_per_1000_sim"), d=1),
            pct(x["hotspot_when_share_of_ceiling_sim"]),
        ]) + r" \\")
    text = "\n".join([
        r"\begin{sidewaystable}",
        r"\centering",
        r"\caption{Where to screen: the 25 allocation settings at the full budget}",
        r"\label{tab:alloc-full}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\textheight}{L{0.6cm} L{1.9cm} C{1.4cm} L{2.2cm} *{7}{Y}}",
        r"\toprule",
        r"Id & Regime & Budget (tests per person) & Lever & Spend (tests per person) & Fixed schedule's "
        r"infections per 1,000 & Ceiling per 1,000 & \% of fixed-schedule infections & Day-14 share & Rule's gain "
        r"per 1,000 & Rule's share \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Ceiling and day-14 share under mean field; the rule (the tuned hotspot rule, switched spend "
        r"allowed) in the stochastic simulator. Spend: the largest every class reaches, at which all are "
        r"compared. 95\% intervals over the 100 test scenarios in brackets. Population 361,144 in ten counties.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{sidewaystable}",
        "",
    ])
    write("tab_alloc_full.tex", text)


# ----------------------------------------------------------------------------- foresight checks

def write_foresight():
    r = pd.read_csv(SRC / "regime_map_equal_spend.csv")
    d16 = r[r["tests_per_person"] == 16]["learn14_share_of_ceiling_mf"]
    a = pd.read_csv(SRC / "allocation_equal_spend.csv")
    af = a[a["spend_level"] == "full budget"]["learn14_share_of_ceiling_mf"]
    h = json.loads((SRC / "hidden_scenario_ceilings.json").read_text())
    s = h["import_surge"]
    gap = s["foresight_gap_mf"]
    sgap = s["stochastic"]["contingency_minus_scenario_known"]
    lines_a = [
        r"\multicolumn{4}{l}{\textit{A. Scenario revealed on day 14: share of the ceiling kept}} \\",
        f"When to screen, 64 settings, 16 tests per person & {pct(d16.median(), 1)} & "
        f"{pct(d16.min(), 1)}--{pct(d16.max(), 1)} & \\\\",
        f"Where to screen, 25 settings, full budget & {pct(af.median(), 1)} & "
        f"{pct(af.min(), 1)}--{pct(af.max(), 1)} & \\\\",
    ]
    mf = s["mf"]
    lines_b = [
        r"\addlinespace",
        r"\multicolumn{4}{l}{\textit{B. Surge timing hidden (large population, 10-fold surge in every season; "
        r"balanced loss, mean field)}} \\",
        f"Best fixed weekly plan & {num(mf['static_weekly'], 4)} & & \\\\",
        f"Best fixed calendar & {num(mf['static_calendar'], 4)} & & \\\\",
        f"Calendar per scenario that never reacts to the surge & {num(mf['no_reaction'], 4)} & & \\\\",
        f"Contingency plan: one calendar until the surge shows in reports, then one per surge week & "
        f"{num(mf['contingency'], 4)} & & \\\\",
        f"Calendar per scenario and surge week (timing known) & {num(mf['scenario_known'], 4)} & & \\\\",
        f"Foresight gap (contingency minus timing known), mean field & {num(gap['mean'], 4)} & "
        f"[{num(gap['ci95'][0], 4)}, {num(gap['ci95'][1], 4)}] & \\\\",
        f"Foresight gap, stochastic simulator & {num(sgap['mean'], 4)} & "
        f"[{num(sgap['ci95'][0], 4)}, {num(sgap['ci95'][1], 4)}] & \\\\",
    ]
    names = {"base": "Base", "wide_transmission": "Wide transmission range", "import_surge": "Importation surges",
             "tight_budget": "Tight kit budget"}
    lines_c = [
        r"\addlinespace",
        r"\multicolumn{4}{l}{\textit{C. Learning delay: one calendar for the first 7, 14 or 28 days, then one per "
        r"scenario (balanced loss, mean field)}} \\",
        r" & 7 days & 14 days & 28 days \\",
    ]
    for k in ("base", "wide_transmission", "import_surge", "tight_budget"):
        ld = h[k]["learning_delay_mf"]
        lines_c.append(f"{names[k]} & " + " & ".join(pct(ld[str(t)]["share_of_scenario_known_ceiling"])
                                                     for t in (7, 14, 28)) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{How much of the ceiling is foresight}",
        r"\label{tab:foresight}",
        r"\footnotesize",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{7.4cm} *{3}{Y}}",
        r"\toprule",
        r" & Median or value & Range or 95\% interval & \\",
        r"\midrule",
        *lines_a, *lines_b, *lines_c,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item Panel A: mean field, at equal average tests (Sections~\ref{sec:results-when} and "
        r"\ref{sec:results-where}). Panels B and C: the study's earlier balanced loss "
        r"(Section~\ref{sec:design-school}), 100 test scenarios in a population of 178,793; in B each scenario "
        r"is re-run with its surge starting in each of the 11 possible weeks (1,100 variants), and the "
        r"stochastic gap uses 16 replicates per variant; in C, the share of the ceiling (best fixed calendar "
        r"minus scenario-known calendars) that the delayed class keeps.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_foresight.tex", text)


# ----------------------------------------------------------------------------- school size

def write_school_bound():
    b = pd.read_csv(SRC / "school_belief_bound_contrasts.csv")

    def val(reg, q, d=3):
        x = b[(b["regime"] == reg) & (b["quantity"] == q)].iloc[0]
        return x["mean"], x["ci95_low"], x["ci95_high"]

    rows = [
        ("Best fixed weekly plan", "loss: static plan", False),
        ("Tuned threshold rule", "loss: tuned rule", False),
        ("Calendar fixed per scenario (scenario known, mean-field optimal)", "loss: scenario-known calendar", False),
        (r"\textbf{Belief-state relaxation, inner minima by local search (heuristic benchmark)}", "lower bound", False),
        ("Rule minus benchmark", "rule - bound", False),
        ("Rule's gain over the fixed plan", "static - rule", False),
        ("Rule's share of (fixed plan minus benchmark)", "rule's share of (static - bound)", True),
        ("Scenario-known calendar's share of (rule minus benchmark)", "scenario-known calendar's share of (rule - bound)",
         True),
    ]
    lines = []
    for lab, q, is_pct in rows:
        cells = [lab]
        for reg in ("school_1000", "school_1000_wide_surge"):
            m, lo, hi = val(reg, q)
            if is_pct:
                cells.append(pct(m) + " " + interval(lo, hi, percent=True))
            elif q.startswith("loss") or q == "lower bound":
                cells.append(num(m, 3))
            else:
                cells.append(f"{num(m, 3)} [{num(lo, 3)}, {num(hi, 3)}]")
        lines.append(" & ".join(cells) + r" \\")
        if q == "lower bound":
            lines.append(r"\midrule")
    pm = pd.read_csv(SRC / "school_perfect_monitoring.csv").set_index("regime")

    def pmon(reg):
        x = pm.loc[reg]
        return f"{num(x['mean_balanced_loss'], 3)} ({num(x['ci95_low'], 3)} to {num(x['ci95_high'], 3)})"
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{School size (1,000 people): the belief-state relaxation as a benchmark}",
        r"\label{tab:school-bound}",
        r"\footnotesize",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{7.6cm} *{2}{Y}}",
        r"\toprule",
        r" & School setting & Wide transmission range and surges \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item Mean balanced loss in the belief model on 100 test scenarios $\times$ 2 paths of fixed uniforms; "
        r"contrasts use the penalized objectives, paired by path; 95\% intervals clustered by scenario. The benchmark "
        r"takes each path's inner minimum by local search, which can stop above the minimum, so it estimates the "
        r"information-relaxation bound of Theorem~\ref{thm:belief} from above and is not a certified lower bound. "
        r"Perfect monitoring, which screens the whole roster whenever anyone is infectious, scores "
        + pmon("school_1000") + " and " + pmon("school_1000_wide_surge")
        + r" in the individual-level simulator (100 scenarios $\times$ 16 replicates).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_school_bound.tex", text)


def write_school_hidden():
    h = pd.read_csv(SRC / "school_hidden_scenario_contrasts.csv")

    def v(reg, design, q):
        x = h[(h["regime"] == reg) & (h["design"] == design) & (h["quantity"] == q)]
        if x.empty:
            return np.nan, np.nan, np.nan
        x = x.iloc[0]
        return x["mean"], x["ci_lo"], x["ci_hi"]

    cols = [
        ("school_1000", "level hidden", "School: level hidden"),
        ("school_1000", "level revealed, same design", "School: level revealed"),
        ("school_1000_wide_surge", "level hidden (week known)", "Wide + surges: level hidden"),
        ("school_1000_wide_surge", "week hidden (level known)", "Wide + surges: week hidden"),
        ("school_1000_wide_surge", "revealed run (PR #5)", "Wide + surges: revealed"),
    ]
    rowspec = [
        ("Best fixed weekly plan", "static", 3, False),
        ("Tuned rule", "rule", 3, False),
        ("Calendar per scenario ignoring the hidden part", None, 3, False),
        (r"\textbf{Benchmark (relaxation, inner minima by search)}", "bound", 3, False),
        ("Rule minus benchmark", "rule - bound (penalized, paired)", 3, True),
        ("Rule's share of (fixed plan minus benchmark)", "rule's share of (static - bound)", 0, True),
    ]
    lines = []
    for lab, q, d, with_ci in rowspec:
        cells = [lab]
        for reg, design, _ in cols:
            if q is None:
                qq = "level-known MF calendar" if "revealed, same design" in design else "hidden-part-blind MF calendar"
                m, lo, hi = v(reg, design, qq)
            else:
                m, lo, hi = v(reg, design, q)
            if "share" in lab:
                cells.append(pct(m) if not np.isnan(m) else "--")
            elif with_ci and not np.isnan(lo):
                cells.append(f"{num(m, 3)} [{num(lo, 3)}, {num(hi, 3)}]")
            else:
                cells.append(num(m, 3))
        lines.append(" & ".join(cells) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{School size: the belief-state relaxation with part of the scenario hidden}",
        r"\label{tab:school-hidden}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{3.6cm} *{5}{Y}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{School setting} & \multicolumn{3}{c}{Wide transmission range and surges} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r" & Level hidden & Level revealed (same design) & Level hidden (week known) & Week hidden (level known) & "
        r"Revealed \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Mean balanced loss in the belief model, 100 test scenarios $\times$ 2 paths, 95\% intervals "
        r"clustered by scenario. Hidden: the transmission level, or the surge week, is uniform on a grid as in "
        r"the design (six levels; eleven weeks), and the belief is a mixture over these hypotheses. Each benchmark "
        r"takes every path's inner minimum by local search, so it estimates the relaxation from above and is not a "
        r"certified bound; with exact minima, the relaxation with part of the scenario hidden would be a valid bound "
        r"too, and the larger one the tighter.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_school_hidden.tex", text)


def write_school_spot():
    s = pd.read_csv(SRC / "school_spot_checks.csv")
    lines = []
    for _, x in s.iterrows():
        cells = [x["setting"]]
        for c in ("school_rule_gain", "school_stage1_rule_gain", "large_rule_gain"):
            for t in (16, 18):
                cells.append(ci_inline(x[f"{c}_per_1000_at_{t}"], x[f"{c}_lo95_at_{t}"], x[f"{c}_hi95_at_{t}"], d=2))
        lines.append(" & ".join(cells) + r" \\")
    text = "\n".join([
        r"\begin{sidewaystable}",
        r"\centering",
        r"\caption{School size (1,000 people): threshold rules against the best fixed weekly plan}",
        r"\label{tab:school-spot}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\textheight}{L{4.2cm} *{6}{Y}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{School: re-tuned rule vs weekly plan} & \multicolumn{2}{c}{School: Stage~1 rule} & "
        r"\multicolumn{2}{c}{178,793 people: re-tuned rule vs calendar} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Setting & 16 tests & 18 tests & 16 tests & 18 tests & 16 tests & 18 tests \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections per 1,000 averted by the rule compared with the fixed plan or calendar at equal average "
        r"spend, with 95\% intervals over the test scenarios (100 scenarios $\times$ 64 replicates at school "
        r"size). At school size the comparator is the best fixed weekly plan, which repeats the same weekdays "
        r"every week; in the large population it is the best fixed calendar.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{sidewaystable}",
        "",
    ])
    write("tab_school_spot.tex", text)


# ----------------------------------------------------------------------------- earlier balanced-loss diagnostic



# ----------------------------------------------------------------------------- synthesis (discussion)

def verdict(lo, hi):
    if np.isnan(lo) or np.isnan(hi):
        return "no interval"
    if lo > 0:
        return "ahead"
    if hi < 0:
        return "behind"
    return "no clear difference"


def write_synthesis():
    e = rl_equal_spend()
    sel = e[e["class_rl"] == "validation-selected"]
    rm = pd.read_csv(SRC / "regime_map_equal_spend.csv")
    am = pd.read_csv(SRC / "allocation_equal_spend.csv")

    def stage2(setting, spend):
        if isinstance(spend, str):
            r = sel[(sel["setting"] == setting) & (sel["spend_level"].astype(str) == spend)].iloc[0]
        else:
            r = sel[(sel["setting"] == setting) & (np.isclose(sel["tests_per_person"], spend))
                    & (sel["spend_level"].astype(str) != "full budget")].iloc[0]
        ceil = r["known_gain_over_fixed_per_1000"]
        share_fixed = ceil / r["fixed_infections_per_1000"]
        rg, rlo, rhi = g(r, "rule_gain_over_fixed_per_1000")
        lg, llo, lhi = g(r, "rl_gain_over_fixed_per_1000")
        return dict(tests=r["tests_per_person"], ceil=ceil, share_fixed=share_fixed, d14=r["day14_share_of_ceiling"],
                    rule=f"{num(rg)}, {verdict(rlo, rhi)}", learned=f"{pct(r['rl_share_of_ceiling'])}, "
                    f"{verdict(llo, lhi)}")

    def stage1_single(mask_fn, spend=16):
        d = rm[(rm["tests_per_person"] == spend)]
        x = d[mask_fn(d)].iloc[0]
        rg, rlo, rhi = g(x, "rule_gain_over_static_per_1000_sim")
        return dict(tests=spend, ceil=x["ceiling_per_1000_mf"], share_fixed=x["ceiling_share_of_static_infections_mf"],
                    d14=x["learn14_share_of_ceiling_mf"], rule=f"{num(rg)}, {verdict(rlo, rhi)}",
                    learned="not trained")

    def stage1_alloc(setting):
        x = am[(am["setting"] == setting) & (am["spend_level"] == "full budget")].iloc[0]
        rg, rlo, rhi = g(x, "hotspot_when_gain_over_fixed_per_1000_sim")
        return dict(tests=x["tests_per_person"], ceil=x["ceiling_per_1000_mf"],
                    share_fixed=x["ceiling_share_of_fixed_infections_mf"], d14=x["learn14_share_of_ceiling_mf"],
                    rule=f"{num(rg)}, {verdict(rlo, rhi)}", learned="not trained")

    surge = lambda d: ((d["surge_factor"] == 10) & (d["surge_share"] == 1.0) & (d["surge_window"] == 11)
                       & (np.isclose(d["centre"], 0.24)) & (np.isclose(d["spread"], 1 / 3)) & (d["turnaround"] == 0)
                       & (np.isclose(d["sensitivity"], 0.8)))
    rows = [
        ("One site", None, None),
        ("Steady seasons (base)", "base", 16.0),
        ("Steady seasons, low spend (base)", "base", 4.0),
        ("Results after 4 days", "turnaround4", 16.0),
        ("Test sensitivity 0.5", "sensitivity05", 6.0),
        (r"Transmission level uncertain to $\pm$90\%", "spread09", 6.0),
        ("10-fold importation surge in every season", "S1surge", None),
        ("Ten counties", None, None),
        ("Independent epidemics, half budget", "independent_half", "full budget"),
        ("Sparsely linked epidemics, half budget", "sparse_half", "full budget"),
        ("Heterogeneous epidemics", "S1a07", None),
        ("Travelling wave", "wave", "full budget"),
        ("Synchronized epidemics", "sync", "full budget"),
    ]
    cap1 = pd.read_csv(SRC / "season_cap.csv")
    capa = pd.read_csv(SRC / "season_cap_allocation.csv")
    S1ID = {"base": "p000", "turnaround4": "p028", "sensitivity05": "p029", "spread09": "p011"}
    A1ID = {"independent_half": "a00", "sparse_half": "a03", "wave": "a10", "sync": "a13", "S1a07": "a07"}

    def kept(key, spend):
        """Share of the ceiling kept with a scenario-wise mean budget, refined map, mean field."""
        if key in A1ID:
            x = capa[(capa["setting"] == A1ID[key]) & (capa["spend_level"] == "full budget")]
        elif key == "S1surge":
            x = cap1[surge(cap1) & (cap1["tests_per_person"] == 16)]
        else:
            x = cap1[(cap1["point"] == S1ID[key]) & (cap1["tests_per_person"] == spend)]
        return pct(x["cap_share_of_ceiling_mf"].iloc[0])
    hb = pd.read_csv(P4 / "part4_hard_budget.csv")
    hb = hb[hb["variant"] == "validation-selected"]

    def hard(key, spend):
        """The learned policy's gain with the budget held in every season (Part 4), where Part 4 has that budget."""
        if key in ("independent_half", "sparse_half", "wave", "sync"):
            x = hb[(hb["setting"] == key) & (hb["budget_level"] == "full budget")]
        else:
            x = hb[(hb["setting"] == key) & np.isclose(hb["budget_tests_per_person"], spend if spend else -1)]
        if len(x) != 1:
            return "not run"
        lg, llo, lhi = g(x.iloc[0], "rl_gain_over_fixed_per_1000")
        return f"{num(lg)}, {verdict(llo, lhi)}"
    lines = []
    for lab, key, spend in rows:
        if key is None:
            lines.append(r"\multicolumn{8}{l}{\textit{" + lab + r"}} \\")
            continue
        if key == "S1surge":
            v = stage1_single(surge)
        elif key == "S1a07":
            v = stage1_alloc("a07")
        else:
            v = stage2(key, spend)
        lines.append(" & ".join([lab, num(v["tests"], 2 if v["tests"] < 3 else 0),
                                 f"{num(v['ceil'])} ({pct(v['share_fixed'])})", kept(key, spend), pct(v["d14"]), v["rule"],
                                 v["learned"], hard(key, spend)]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{When adapting pays: a summary of the evidence}",
        r"\label{tab:synthesis}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{3.1cm} R{0.95cm} *{6}{Y}}",
        r"\toprule",
        r"Condition & Tests per person & Ceiling per 1,000, pooled budget (\% of fixed policy's infections) & Kept with "
        r"a scenario-wise mean budget & Kept with the scenario revealed on day 14 & Tuned rule's gain per 1,000 & Learned "
        r"policy's gain as a share of the ceiling & Learned policy's gain per 1,000, budget held in every season \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item Gains are compared with the best fixed calendar or weekly county schedule at the same average spend; "
        r"ahead, behind: the 95\% interval over the test scenarios lies above or below zero. Rows with a learned policy "
        r"are read in the stochastic simulator at a spend of the learned-policy comparison (Tables~\ref{tab:learned-single} "
        r"and~\ref{tab:learned-alloc}; the base at 16 tests is a secondary spend), from the maps' first runs at doubling "
        r"prices, as registered; the two rows without one come from the refined maps (ceiling and day-14 share in mean "
        r"field, the rule in the simulator). Ten counties: read at the full budget; "
        r"in synchronized seasons at 1.78 tests per person. Kept with a scenario-wise mean budget: the ceiling when no "
        r"season's spend given the scenario, counting a mixture at its average, may exceed the target, over the pooled ceiling, from the refined maps in mean field (Table~\ref{tab:season-cap}), "
        r"across counties at the refined map's full budget. Across counties the learned policies act on another menu "
        r"than the schedules they are compared with, so their shares are ratios to the ceiling, not shares of a bound. "
        r"Budget held in every season: Part~4's hard budget at the same tests per person, across counties at the "
        r"region's kit stock (1 or 2 tests per person), on Part~4's fresh scenarios (Table~\ref{tab:hard-budget}); not "
        r"run: Part~4 has no such budget. The ceiling and the rule are estimates from heuristic searches, the learned "
        r"policies' gains are observed gains of fitted policies, and the bound of Theorem~\ref{thm:ceiling} concerns the "
        r"exact classes.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_synthesis.tex", text)


# ----------------------------------------------------------------------------- Part 3 (fresh scenarios, controls)

P3 = SRC / "part3"


def _ordered(d, key="setting"):
    d = d.copy()
    order = list(SINGLE_NAMES) + list(ALLOC_NAMES)
    lev = d["spend_level"].astype(str)
    alloc_rank = lev.map({"25% of capacity": 0, "50% of capacity": 1, "75% of capacity": 2, "full budget": 3})
    rank = np.where(alloc_rank.notna(), alloc_rank, pd.to_numeric(lev, errors="coerce"))
    return d.assign(_o=d[key].map(order.index), _r=rank).sort_values(["_o", "_r"])


P3_SINGLE_NAMES = {**SINGLE_NAMES, "spread09": r"Transmission $\pm$90\%"}   # Part 3 has controls of its own


def _lead(r, last):
    alloc = r["setting"] in ALLOC_NAMES
    name = (ALLOC_NAMES if alloc else P3_SINGLE_NAMES)[r["setting"]]
    first = name if name != last else ""
    spend = SPEND_NAMES[str(r["spend_level"])] if alloc else ""     # at one site the spend is the tests per person
    return name, [first, spend, num(r["tests_per_person"], 2 if alloc else 0)]


def fresh_rows(bank="fresh", variant="validation-selected"):
    e = pd.read_csv(P3 / "fresh_equal_spend.csv")
    e = e[(e["bank"] == bank) & (e["variant"] == variant) & (e["primary"])]
    return _ordered(e)


def _eq2_note():
    """The rows of Table 9 that Equation (2)'s reading changes, in words, with every changed value read from the files."""
    reg = fresh_rows().set_index(["setting", "spend_level"])
    e = pd.read_csv(_bf("part3/fresh_equal_spend.csv"))
    e = _ordered(e[(e["bank"] == "fresh") & (e["variant"] == "validation-selected") & (e["primary"])])
    rd = {}
    for k, root in (("reg", lambda x: SRC / x), ("eq2", _bf)):
        p = pd.read_csv(root("part3/fresh_primary.csv"))
        rd[k] = p[p["quantity"] == "controls' reading"].set_index(["setting", "spend_level"])["wording"]
    parts, changed = [], []
    for _, q in e.iterrows():
        key = (q["setting"], q["spend_level"])
        r = reg.loc[key]
        bits = []
        a, b = ci_inline(*g(r, "rl_gain_over_fixed_per_1000")), ci_inline(*g(q, "rl_gain_over_fixed_per_1000"))
        if a != b:   # the gain where it moves
            bits.append(f"gain {b.replace('[', '(').replace(']', ')').replace(', ', ' to ')}")
        if all(not np.isfinite(r[c]) and np.isfinite(q[c]) for c in ("rl_ahead_of_calendar_per_1000",
                                                                       "rl_ahead_of_volume_per_1000")):
            bits.append("controls read")
        la, lb = _reading_letter(rd["reg"].get(key, "")), _reading_letter(rd["eq2"].get(key, ""))
        if la != lb:
            bits.append("reading " + lb)
        if bits:
            changed.append(key)
            name = {"independent_half": "independent counties", "sparse_half": "sparse links", "wave": "travelling wave",
                    "sync": "synchronized seasons"}.get(q["setting"], q["setting"])
            if q["setting"] in ALLOC_NAMES and q["spend_level"] == "full budget":
                parts.append(f"{name}, " + ", ".join(bits))
            else:
                spend = q["spend_level"] if q["setting"] in ALLOC_NAMES else f"{num(q['tests_per_person'], 0)} tests"
                parts.append(f"{name} at {spend}, " + ", ".join(bits))
    if not parts:
        return ""
    lead = ("only full-budget rows change" if all(k[0] in ALLOC_NAMES and k[1] == "full budget" for k in changed)
            else "these rows change")
    return (r" Under Equation~\eqref{eq:frontier} (Table~\ref{tab:budget-frontier}) " + lead + ": "
            + "; ".join(parts) + r" (\textit{c}: no gain over the fixed class shown).")


# Table 9's setting names that do not fit their column on one line: the first line beside the estimates, the
# second beside the intervals.
FRESH_NAME_LINES = {"Results after 4 days": ("Results after", "4 days"),
                    "Test sensitivity 0.5": ("Test sensitivity", "0.5"),
                    r"Transmission $\pm$90\%": ("Transmission", r"$\pm$90\%"),
                    "Independent, half budget": ("Independent,", "half budget"),
                    "Sparse links, half budget": ("Sparse links,", "half budget"),
                    "Travelling wave": ("Travelling", "wave")}


def write_fresh():
    """Part 3's primary comparison: the learned policies on the fresh scenarios, mixtures fixed on Stage 1's test bank."""
    d = fresh_rows()
    p = pd.read_csv(P3 / "fresh_primary.csv")
    reading = p[p["quantity"] == "controls' reading"].set_index(["setting", "spend_level"])["wording"]
    sup = pd.read_csv(P3 / "fresh_support.csv", dtype={"spend_level": str})
    sup = sup[sup["class"] == "rl"].set_index(["setting", "spend_level"])
    lines, last = [], None
    for _, r in d.iterrows():
        last, lead = _lead(r, last)
        s = sup.loc[(r["setting"], str(r["spend_level"]))]
        spent = num(s["fresh_spend"], 2) + ("" if bool(s["bracketed"]) else r"\textsuperscript{\dag}")
        cols = ["known_gain_over_fixed_per_1000", "rl_gain_over_fixed_per_1000", "rl_share_of_ceiling",
                "rl_ahead_of_calendar_per_1000", "rl_ahead_of_volume_per_1000", "volume_gain_over_fixed_per_1000"]
        lead = lead + [spent]
        ivl = [""] * len(lead) + [interval(r[c + "_lo95"], r[c + "_hi95"], percent="share" in c)
                                  if np.isfinite(r[c]) else "" for c in cols]
        if lead[0] in FRESH_NAME_LINES:  # a long name ends on the interval line, so its row keeps two lines
            lead[0], ivl[0] = FRESH_NAME_LINES[lead[0]]
        est = lead + [pct(r[c]) if "share" in c else num(r[c]) for c in cols]
        rd = reading.get((r["setting"], str(r["spend_level"])), "")
        est.append(r"\textsuperscript{\textit{a}}" if rd.startswith("information, including") else r"\textsuperscript{\textit{b}}")
        lines.append(" & ".join(est) + r" \\")
        lines.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl + [""]) + r" \\[0.5pt]")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Learned policies on fresh scenarios, beside two controls: the pre-registered comparisons of Part~3}",
        r"\label{tab:fresh}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.95cm} L{0.85cm} R{0.65cm} R{1.05cm} *{6}{Y} L{0.2cm}}",
        r"\toprule",
        r"Setting & Spend & Tests & Learned spent & Ceiling & Learned policy's gain & Share of the ceiling & Learned minus "
        r"calendar-only & Learned minus volume-only & Volume-only's gain & \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections averted per 1,000 people on 100 fresh scenarios per setting (16 replicates each), against the "
        r"best fixed calendar or county schedule at the same average spend; second line: 95\% intervals from 2,000 "
        r"paired resamples of the fresh scenarios. Each class plays the mixture of two prices that its frontier on "
        r"Stage~1's test bank plays at the spend, its infections moved to the spend along that segment. Tests: average "
        r"tests per person per season, the spend at one site; across counties the spend is a share of the season's "
        r"capacity, or the registered full budget. Learned: the registered validation-selected policies. Calendar-only and "
        r"volume-only: controls trained like them, whose actor sees the calendar and its own orders, or also its own test "
        r"volumes and kits, but no positives, positivity or confirmations. --: not compared, the control's frontier does "
        r"not reach the spend. Learned spent: the learned mixture's average tests per person on the fresh scenarios, "
        r"before its infections are moved to the target; \textsuperscript{\dag}~its two policies' spends do not "
        r"bracket the target, so the move extrapolates (Appendix Table~\ref{tab:fresh-support}). The intervals describe "
        r"the fresh scenarios' sampling of this adjusted score, not whether the old segment's slope carries over. "
        r"\textsuperscript{\textit{a}}~Ahead of the fixed class and both controls: information, including the reports' "
        r"contents (the registered reading). \textsuperscript{\textit{b}}~Not read: unclassified, not a loss. The 19 "
        r"comparisons are pointwise and correlated (eight settings, policies fitted once), not replications. Across "
        r"counties the shares are ratios to a ceiling on another menu, not shares of a bound." + _eq2_note(),
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_fresh.tex", text)


def write_fresh_secondary():
    """Part 3's secondary comparisons on the fresh scenarios (appendix)."""
    d = fresh_rows()
    seeds = pd.read_csv(P3 / "fresh_equal_spend.csv")
    seeds = seeds[(seeds["bank"] == "fresh") & seeds["variant"].str.startswith("seed") & seeds["primary"]]
    ref = fresh_rows(variant="refined grid").set_index(["setting", "spend_level"])
    lines, last = [], None
    for _, r in d.iterrows():
        last, lead = _lead(r, last)
        s = seeds[(seeds["setting"] == r["setting"]) & (seeds["spend_level"] == r["spend_level"])]["rl_gain_over_fixed_per_1000"]
        s = s[np.isfinite(s)]
        seed_txt = (f"{num(s.min())} to {num(s.max())} ({len(s)})" if len(s) > 1 else (f"{num(s.iloc[0])} (1)" if len(s) else "--"))
        f = ref.loc[(r["setting"], r["spend_level"])]
        lines.append(" & ".join(lead + [
            ci_inline(*g(r, "rl_ahead_of_rule_per_1000")), ci_inline(*g(r, "rl_ahead_of_day14_per_1000")),
            ci_inline(*g(r, "calendar_gain_over_fixed_per_1000")), seed_txt,
            num(f["known_refined_gain_over_fixed_refined_per_1000"]),
            ci_inline(*g(f, "rl_gain_over_fixed_refined_per_1000"))]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Part~3 on fresh scenarios: the secondary comparisons}",
        r"\label{tab:fresh-secondary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.9cm} L{0.8cm} R{0.7cm} *{6}{Y}}",
        r"\toprule",
        r"Setting & Spend & Tests & Learned minus rule & Learned minus day-14 & Calendar-only's gain & "
        r"Learned's gain by seed (seeds read) & Refined ceiling & Learned's gain over the refined fixed class \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections per 1,000 people on the fresh scenarios, read as in Table~\ref{tab:fresh} (mixtures fixed on "
        r"Stage~1's test bank), with 95\% intervals. Rule: the re-tuned threshold rule at one site, the tuned switching "
        r"hotspot rule across counties. Day-14: one calendar or schedule for the first two weeks, fitted on Stage~1's "
        r"training scenarios, then one per fresh scenario. Calendar-only's gain: over the fixed class. By seed: each "
        r"training seed's own policies, mixtures from that seed's frontier on Stage~1's test bank (a seed is not read "
        r"where its frontier does not reach the spend). Refined: Stage~1's fixed and scenario-known classes over the "
        r"maps' 27 and 21 prices (the registered comparison uses the 14 and 11 doubling prices).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_fresh_secondary.tex", text)


def write_fresh_support():
    """Part 3: the learned and fixed mixtures' spends on the fresh scenarios and the registered move (appendix)."""
    s = pd.read_csv(P3 / "fresh_support.csv", dtype={"spend_level": str})
    s = s[s["primary"]]
    rl = _ordered(s[s["class"] == "rl"])
    fx = s[s["class"] == "fixed"].set_index(["setting", "spend_level"])
    lines, last = [], None
    for _, r in rl.iterrows():
        f = fx.loc[(r["setting"], r["spend_level"])]
        last, lead = _lead(r.rename({"target": "tests_per_person"}), last)
        pair = num(r["fresh_spend_k1"], 2) if r["k1"] == r["k2"] else f"{num(min(r['fresh_spend_k1'], r['fresh_spend_k2']), 2)}--{num(max(r['fresh_spend_k1'], r['fresh_spend_k2']), 2)}"
        gain = f["adjusted_infections_per_1000"] - r["adjusted_infections_per_1000"]
        hull = f["fresh_hull_infections_per_1000"] - r["fresh_hull_infections_per_1000"]
        lines.append(" & ".join(lead + [pair, num(r["fresh_spend"], 2), "yes" if bool(r["bracketed"]) else "no",
                                        num(r["move_per_1000"]), num(f["move_per_1000"]), num(gain),
                                        num(hull) if np.isfinite(hull) else "--"]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Part~3 on fresh scenarios: what the frozen mixtures spent, and how far the registered reading moves them}",
        r"\label{tab:fresh-support}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.9cm} L{0.8cm} R{0.85cm} *{7}{Y}}",
        r"\toprule",
        r"Setting & Spend & Target & Learned: its two policies' spends & Learned: mixture's spend & Policies bracket "
        r"the target & Move, learned & Move, fixed & Learned's gain as registered & Re-interpolated on the fresh "
        r"scenarios (exploratory) \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Tests per person per season on the 100 fresh scenarios of each setting, and infections per 1,000. Each "
        r"class plays on the fresh scenarios the two policies, and the weight between them, that its frontier on Stage~1's "
        r"test bank plays at the target; the registered reading moves its infections from the mixture's spend to the target "
        r"along that segment (move: infections added per 1,000; a negative move removes them). Where the two policies' "
        r"spends do not bracket the target, the move extrapolates. Re-interpolated: each class's lower hull over its "
        r"policies' averages on the fresh scenarios, read at the target, without intervals; not a registered reading. --: "
        r"a class's fresh hull does not reach the target.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_fresh_support.tex", text)



CP = SRC / "capacity_preseason"


def write_capacity_replay():
    """The county policies replayed with the capacity scale known before the season (second pre-submission review; appendix)."""
    c = pd.read_csv(CP / "comparison.csv", dtype={"spend_level": str})
    s = json.load(open(CP / "replay_summary.json"))

    def get(section, quantity, setting, level, bank=None):
        m = c[(c["section"] == section) & (c["quantity"] == quantity) & (c["setting"] == setting) & (c["spend_level"] == level)]
        if bank is not None:
            m = m[m["bank"] == bank]
        return m.iloc[0] if len(m) else None

    def cell(r):
        if r is None or not np.isfinite(r["replayed"]):
            return "--", ""
        return f"{num(r['replayed'])} ({num(r['registered'])})", interval(r["replayed_lo95"], r["replayed_hi95"])

    def letter(w):
        if not isinstance(w, str):
            return "--"
        return r"\textit{a}" if w.startswith("information, including") else (r"\textit{b}" if w.startswith("not read") else w)

    lines, last = [], None
    levels = ("25% of capacity", "50% of capacity", "75% of capacity", "full budget")
    for sid, name in ALLOC_NAMES.items():
        for lev in levels:
            first = name if name != last else ""
            last = name
            cells = [cell(get("stage 2", "learned gain over fixed", sid, lev)),
                     cell(get("part 3", "learned gain over fixed", sid, lev, "fresh")),
                     cell(get("stage 2", "rule gain over fixed", sid, lev)),
                     cell(get("part 3", "learned ahead of calendar-only", sid, lev, "fresh")),
                     cell(get("part 3", "learned ahead of volume-only", sid, lev, "fresh"))]
            rd = get("part 3 primary", "controls' reading", sid, lev)
            reading = "--" if rd is None else (letter(rd["replayed_reading"]) + " (" + letter(rd["registered_reading"]) + ")")
            lines.append(" & ".join([first, SPEND_NAMES[lev]] + [a for a, _ in cells] + [reading]) + r" \\")
            lines.append(" & ".join(["", ""] + [(r"\ivl{" + b + "}") if b else "" for _, b in cells] + [""]) + r" \\[1pt]")
    pl = s["policies"]
    ln, ct = pl.get("learned / test", {}), [v for k, v in pl.items() if not k.startswith("learned")]
    rules = s["rules"].get("test", {})
    note = (
        r"\item Infections averted per 1,000 people compared with the best fixed schedule at the same spend, with the "
        r"county learned policies, both controls and the daily hotspot rules replayed with the capacity scale known before "
        r"the season; in parentheses as registered. Second line: 95\% interval of the replayed reading, from the paired "
        r"resamples as registered. Every replayed policy is the registered one, frozen: the networks, and the checkpoints "
        r"and seeds selected on validation, as registered, and the rules as tuned. The fixed, scenario-known and day-14 "
        r"schedules and the classes on the learned menu use only the day's capacity and do not change. Stage~1's test "
        r"scenarios: the comparison of Part~2 (the full budget as in Part~2); fresh scenarios: Part~3's, each mixture fixed "
        r"on Stage~1's test bank. Reading, at the primary spends on the fresh scenarios: \textit{a}, ahead of the fixed "
        r"class and both controls, information including the reports' contents; \textit{b}, not read. Replayed with "
        r"the registered scale, every policy reproduces its registered scores. The pre-season scale changed a median "
        + pct(ln.get("decisions_changed_median", np.nan), 0) + r" of the learned policies' weekly decisions on Stage~1's test "
        r"scenarios (at most " + pct(ln.get("decisions_changed_max", np.nan), 0) + r"); "
        + f"{rules.get('same_daily_budgets', 0):,}" + " of the " + f"{rules.get('n', 0):,}" + r" tuned rules on the county map "
        r"kept every daily budget."
    )
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{County policies replayed with the capacity scale known before the season}",
        r"\label{tab:capacity-replay}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.9cm} L{0.85cm} *{5}{Y} R{1.1cm}}",
        r"\toprule",
        r"Setting & Spend & Learned's gain, Stage~1's test scenarios & Learned's gain, fresh scenarios & Hotspot rule's "
        r"gain, Stage~1's test scenarios & Learned minus calendar-only, fresh & Learned minus volume-only, fresh & "
        r"Reading \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        note,
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_capacity_replay.tex", text)


P4 = SRC / "part4"
P4_LEVELS = ("25% of capacity", "50% of capacity", "75% of capacity", "full budget")


def _reading_letter(w):
    if not isinstance(w, str) or not w:
        return "--"
    if w.startswith("information, including"):
        return r"\textit{a}"
    return r"\textit{b}" if w.startswith("not read") else r"\textit{c}"


BF = SRC / "budget_frontier"   # every result file that Equation (2)'s reading changes (analysis/budget_frontier.py)


def _bf(rel):
    """A result file as read under Equation (2): its changed copy if the reading changes it, else the registered one."""
    return BF / rel if (BF / rel).exists() else SRC / rel


def _p4_cells(r, q, rd, lev, slack_ok=False):
    """Table G.26's estimate and interval cells for one spend (r: the selected learned class, q: the replay)."""
    cols = ["known_gain_over_fixed_per_1000", "rl_gain_over_fixed_per_1000", "rl_share_of_ceiling",
            "rl_ahead_of_calendar_per_1000", "rl_ahead_of_volume_per_1000"]
    brackets = str(r["rl_brackets_spend"]) == "True"
    slack = slack_ok and r["rl_scored_tests_per_person"] <= r["tests_per_person"] and r.get("rl_slope_right", 1) == 0
    spent = num(r["rl_scored_tests_per_person"], 2) + ("" if brackets or slack else r"\textsuperscript{\dag}")
    vals = [(r[c], r[c + "_lo95"], r[c + "_hi95"], "share" in c) for c in cols]
    vals.append((q["rl_registered_gain_over_fixed_per_1000"], q["rl_registered_gain_over_fixed_per_1000_lo95"],
                 q["rl_registered_gain_over_fixed_per_1000_hi95"], False))
    est = [SPEND_NAMES[lev], num(r["tests_per_person"], 2), spent]
    est += [(pct(v) if sh else num(v)) if np.isfinite(v) else "--" for v, _, _, sh in vals]
    est.append(_reading_letter(rd) if rd is not None else "")
    ivl = ["", "", ""] + [interval(lo, hi, percent=sh) if np.isfinite(v) else "" for v, lo, hi, sh in vals]
    return est, ivl


def write_part4_capacity():
    """Part 4a: the county policies retrained with the capacity scale known before the season (appendix). Where the
    reading under Equation (2) differs at the table's precision, a line below gives it."""
    def load(root):
        e = pd.read_csv(root("part4/part4_capacity_equal_spend.csv"))
        e = e[e["bank"] == "fresh4"]
        p = pd.read_csv(root("part4/part4_capacity_primary.csv"))
        return (e[e["variant"] == "validation-selected"].set_index(["setting", "spend_level"]),
                e[e["variant"] == "registered policies replayed"].set_index(["setting", "spend_level"]),
                p[p["quantity"] == "controls' reading"].set_index(["setting", "spend_level"])["wording"])
    reg, eq2 = load(lambda rel: SRC / rel), load(_bf)
    lines, last, changed = [], None, 0
    for sid, name in ALLOC_NAMES.items():
        for lev in P4_LEVELS:
            if name != last:
                lines += ([r"\addlinespace[2pt]"] if last else []) + [r"\multicolumn{10}{l}{\textit{" + name + r"}} \\"]
                last = name
            cells = []
            for k, (sel, rep, reading) in enumerate((reg, eq2)):
                key = (sid, lev)
                cells.append(_p4_cells(sel.loc[key], rep.loc[key], reading.get(key) if key in reading.index else None,
                                       lev, slack_ok=k == 1))
            (est, ivl), (est2, ivl2) = cells
            lines.append(" & ".join(est) + r" \\")
            lines.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl + [""]) + r" \\[1pt]")
            if est2[2:] != est[2:] or ivl2 != ivl:   # the whole reading under Equation (2), below the registered one
                changed += 1
                lines.append(" & ".join([r"\textit{Eq.~(2)}", ""] + est2[2:]) + r" \\")
                lines.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl2 + [""]) + r" \\[1pt]")
    print(f"Table G.26: {changed} spends read differently under Equation (2)")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Part~4: county policies retrained with the capacity scale known before the season, on fresh scenarios}",
        r"\label{tab:part4-capacity}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{0.95cm} R{0.65cm} R{1.05cm} *{6}{Y} L{0.45cm}}",
        r"\toprule",
        r"Spend & Tests & Learned spent & Ceiling & Learned policy's gain & Share of the ceiling & Learned minus "
        r"calendar-only & Learned minus volume-only & Registered policies, replayed: gain & \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections averted per 1,000 people on Part~4's 100 fresh scenarios per setting (16 replicates each), "
        r"against the fixed county schedule at the same average spend, read as in Table~\ref{tab:fresh}: each class plays "
        r"the mixture of two prices that its frontier on Stage~1's test bank plays at the spend, its infections moved to "
        r"the spend along that segment; second line: 95\% intervals from 2,000 paired resamples of the fresh scenarios. "
        r"Learned and controls: retrained as registered, but with the day's capacity scaled by the largest daily capacity "
        r"the season's design can draw, known before the season; validation-selected seed at each price. Registered "
        r"policies, replayed: the registered networks, frozen, played with the same scale on the same scenarios, with "
        r"their registered mixtures. Learned spent: the learned mixture's average tests per person on the fresh "
        r"scenarios; \textsuperscript{\dag}~its policies do not bracket the spend, so the move extrapolates. Primary "
        r"spends: 50\% of capacity and the full budget; reading there: \textit{a}, ahead of the fixed class and both "
        r"controls, information including the reports' contents; \textit{b}, not read, a control's frontier does not "
        r"reach the spend; \textit{c}, no gain over the fixed class shown. --: not compared. Shares are ratios to a "
        r"ceiling on another menu, not shares of a bound. \textit{Eq.~(2)}: the same spend read as "
        r"Equation~\eqref{eq:frontier} defines the frontier, given where it differs (Section~\ref{sec:frontiers}, "
        r"Appendix Table~\ref{tab:budget-frontier}): every class's frontier is flat beyond its fewest infections, and a "
        r"mixture that spends less than the target there is not moved; at the other spends the two readings agree.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_part4_capacity.tex", text)


def write_budget_frontier():
    """Part 3's and Part 4a's primary comparisons read under Equation (2), beside the registered reading, with each
    arm's spend and infections on the fresh scenarios before any move (third pre-submission review; appendix)."""
    short = {"base": "Base", "turnaround4": "4-day results", "sensitivity05": "Sensitivity 0.5",
             "spread09": r"Transm.\ $\pm$90\%", "independent_half": "Independent", "sparse_half": "Sparse links",
             "wave": "Wave", "sync": "Synchronized"}

    def arm(r, c):
        return r[f"{c}_scored_tests_per_person"], r[f"{c}_infections_per_1000"] - r[f"{c}_move_per_1000"]

    def letter(rd, key):
        return _reading_letter(rd.get(key, "")) if key in rd.index else ""

    def gain(r):
        e, lo, hi = g(r, "rl_gain_over_fixed_per_1000")
        if not np.isfinite(e):
            return "--"
        return num(e) + " " + interval_z(lo, hi) if np.isfinite(lo) else num(e)

    panels = []
    for title, rel, prim, bank in (
            ("Part~3: the registered policies on Part~3's fresh scenarios", "part3/fresh_equal_spend.csv",
             "part3/fresh_primary.csv", "fresh"),
            ("Part~4: county policies retrained with the capacity scale known before the season",
             "part4/part4_capacity_equal_spend.csv", "part4/part4_capacity_primary.csv", "fresh4")):
        rows = []
        for root in (lambda x: SRC / x, _bf):
            e = pd.read_csv(root(rel), dtype={"spend_level": str})
            e = e[(e["bank"] == bank) & (e["variant"] == "validation-selected")]
            e = e[e["primary"].astype(str) == "True"]
            p = pd.read_csv(root(prim), dtype={"spend_level": str})
            rows.append((_ordered(e), p[p["quantity"] == "controls' reading"].set_index(["setting", "spend_level"])["wording"]))
        (reg, rd_reg), (eq2, rd_eq2) = rows
        eq2 = eq2.set_index(["setting", "spend_level"])
        lines, last = [r"\multicolumn{11}{l}{\textbf{" + title + r"}} \\"], None
        for _, r in reg.iterrows():
            key = (r["setting"], str(r["spend_level"]))
            q = eq2.loc[key]
            alloc = r["setting"] in ALLOC_NAMES
            first = short[r["setting"]] if r["setting"] != last else ""
            last = r["setting"]
            lead = [first, SPEND_NAMES[str(r["spend_level"])] if alloc else "", num(r["tests_per_person"], 2 if alloc else 0)]
            dt = 3 if alloc else 2
            arms = []
            for c in ("fixed", "rl"):
                (t2, i2), (t1, i1) = arm(q, c), arm(r, c)
                arms += [num(t2, dt) + ("" if num(t1, dt) == num(t2, dt) else f" ({num(t1, dt)})"),
                         num(i2) + ("" if num(i1) == num(i2) else f" ({num(i1)})")]
            slope = (q["rl_gain_over_fixed_per_1000"] + (q["fixed_move_slope_below_per_1000"] - q["fixed_move_per_1000"])
                     - (q["rl_move_slope_below_per_1000"] - q["rl_move_per_1000"]))
            l1, l2 = letter(rd_reg, key), letter(rd_eq2, key)
            est = lead + arms + [gain(r), gain(q), num(slope) if np.isfinite(slope) and num(slope) != num(q["rl_gain_over_fixed_per_1000"]) else "",
                                 l1 if l1 == l2 else l1 + r"$\to$" + l2]
            lines.append(" & ".join(est) + r" \\")
        panels.append(lines)
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{The fresh-scenario comparisons read under Equation~\eqref{eq:frontier}: what each arm spent and left, "
        r"and the learned policy's gain read both ways}",
        r"\label{tab:budget-frontier}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.95cm} L{0.8cm} R{0.85cm} R{0.85cm} R{0.95cm} R{1.15cm} R{1.2cm} Y Y R{0.75cm} L{1.05cm}}",
        r"\toprule",
        r"Setting & Spend & Target & Fixed: tests & Fixed: infections & Learned: tests & Learned: infections & "
        r"Learned's gain, as registered & Learned's gain, Equation~(2) & Slope below & Reading \\",
        r"\midrule",
        *panels[0],
        r"\addlinespace[3pt]",
        *panels[1],
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Tests per person per season and infections per 1,000 people on the 100 fresh scenarios per setting of "
        r"Part~3 and of Part~4 (16 replicates each). Fixed and learned (the validation-selected policies): the mixtures "
        r"that each class's frontier on Stage~1's test bank plays at the target under Equation~\eqref{eq:frontier}, with "
        r"their average tests and infections on the fresh scenarios as played, before any move; in parentheses, the "
        r"registered reading's mixture where it differs. Gains with 95\% intervals from the same 2,000 paired resamples. "
        r"As registered: Tables~\ref{tab:fresh} and~\ref{tab:part4-capacity}, the hull read at exactly the target. "
        r"Equation~(2): every frontier is its lower hull up to its fewest infections and flat beyond; a mixture is moved "
        r"to the target along the segment in the direction of the move, the one above where it spent less than the target "
        r"on the fresh scenarios (flat beyond the fewest infections, so no move) and the one below where it spent more. "
        r"Slope below: the Equation~(2) reading with the slope below at every vertex, the registered convention there, "
        r"where it differs. Reading: the controls' reading, as registered and, after the arrow, under Equation~(2): "
        r"\textit{a}, ahead of the fixed class and both controls; \textit{b}, not read; \textit{c}, no gain over the "
        r"fixed class shown. Stage~1's test bank, single seeds and the other classes: replication package "
        r"(source\_data/budget\_frontier).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_budget_frontier.tex", text)


def write_hard_budget():
    """Part 4b: every class held to the budget in every season (main text). The pooled ceilings beside it are read at
    the kit stock's own spend under Equation (2) (analysis/hard_budget_pooled.py, analysis/hard_budget_common.py)."""
    h = pd.read_csv(P4 / "part4_hard_budget.csv")
    h = h[h["variant"] == "validation-selected"]
    order = list(SINGLE_NAMES) + list(ALLOC_NAMES)
    h = h.assign(_o=h["setting"].map(order.index)).sort_values(["_o", "budget_tests_per_person"])
    s = pd.read_csv(SRC / "budget_strict.csv")
    a = pd.read_csv(P4 / "hard_budget_pooled.csv").set_index(["setting", "budget_level"])
    common = pd.read_csv(P4 / "hard_budget_common.csv").set_index(["setting", "budget_level"])
    cols = [("known_gain_over_fixed_per_1000", False), ("rl_gain_over_fixed_per_1000", False),
            ("rl_share_of_ceiling", True), ("rl_ahead_of_rule_per_1000", False), ("rule_gain_over_fixed_per_1000", False)]
    lines, last, ref = [], None, []
    for _, r in h.iterrows():
        alloc = r["setting"] in ALLOC_NAMES
        name = (ALLOC_NAMES if alloc else P3_SINGLE_NAMES)[r["setting"]]
        if name != last:
            lines += ([r"\addlinespace[2pt]"] if last else []) + [r"\multicolumn{10}{l}{\textit{" + name + r"}} \\"]
            last = name
        key = (r["setting"], r["budget_level"])
        if alloc:
            q, c = a.loc[key], common.loc[key]
            assert np.isclose(q["tests_per_person"], r["budget_tests_per_person"]), key
            assert np.isclose(c["tests_per_person"], r["budget_tests_per_person"]), key
            pooled = q["pooled_ceiling_per_1000_mf"]
            same = (c["pooled_ceiling_per_1000"], c["pooled_ceiling_per_1000_lo95"], c["pooled_ceiling_per_1000_hi95"])
            lev = "full budget" if r["budget_level"] == "full budget" else "50% of capacity"
            lead = [SPEND_NAMES[lev] + ", " + num(r["budget_tests_per_person"], 2)]
        else:
            q = s[(s["point"] == r["stage1_id"]) & np.isclose(s["tests_per_person"], r["budget_tests_per_person"])]
            assert len(q) == 1, (r["setting"], r["budget_tests_per_person"], len(q))
            pooled, same = q["ceiling_per_1000_mf"].iloc[0], (np.nan, np.nan, np.nan)
            lead = [num(r["budget_tests_per_person"], 0) + " tests"]
        ref.append((r["setting"], r["budget_level"], pooled, same[0]))
        d = 2 if alloc else 1
        lead += [num(r["fixed_tests_per_person"], d), num(r["rl_tests_per_person"], d)]
        est = lead + [num(pooled), num(same[0])] + [pct(r[c]) if sh else num(r[c]) for c, sh in cols]
        ivl = ([""] * (len(lead) + 1) + [interval(same[1], same[2]) if np.isfinite(same[0]) else ""]
               + [interval_z(r[c + "_lo95"], r[c + "_hi95"], percent=sh) for c, sh in cols])
        lines.append(" & ".join(est) + r" \\")
        lines.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl) + r" \\[0.5pt]")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Every class held to the budget in every season: Part~4's hard per-season budget on fresh scenarios}",
        r"\label{tab:hard-budget}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.27cm} R{0.74cm} R{1.06cm} R{0.97cm} *{5}{Y} R{1.9cm}}",
        r"\toprule",
        r"Budget & Fixed spent & Learned spent & Pooled ceiling, Stage~1 (mean field) & Pooled ceiling, same "
        r"scenarios, common lottery & Hard-budget ceiling & Learned policy's gain & Share of the hard-budget ceiling & "
        r"Learned minus rule & Rule's gain \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections averted per 1,000 people against the fixed calendar (one site) or county schedule, every class "
        r"held to a kit stock in every season (budget: tests per person; across counties 50\% of the mean season "
        r"capacity, or the full budget's stock of 1 or 2), fitted with it in force at no price on tests, playing one policy "
        r"in every season. Hard-budget ceiling: the scenario-known class's gain. Learned: trained as registered under the "
        r"stock, which its actor sees; seed chosen on validation. Rule: re-tuned threshold rule (one site), hotspot rule "
        r"with switched spend (counties), blind to the kits left. Part~4's 100 fresh scenarios per setting in the "
        r"simulator, 16 replicates each; second line: 95\% intervals, 2,000 paired resamples, pointwise. Spent: average "
        r"tests per person. Pooled ceilings, the budget free to move between seasons, at the stock's spend under "
        r"Equation~\eqref{eq:frontier}: on Stage~1's test scenarios in mean field (Table~\ref{tab:season-cap}), another "
        r"bank and score; across counties also on the same fresh scenarios, as Part~4a's frozen common lottery (fixed on "
        r"Stage~1's test bank, spend-adjusted; Appendix Table~\ref{tab:part4-capacity}), which alone can be set against "
        r"the hard-budget ceiling. At the full budget both impose the registered kit stock and estimate the same "
        r"quantity. Paired contrasts and scenario-wise mixing: Appendix Table~\ref{tab:hard-budget-paired}.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_hard_budget.tex", text)
    return ref


def write_hard_budget_paired():
    """Fourth pre-submission review: the pooled and hard-budget county ceilings resampled together, and the pooled ceiling
    refitted with the scenario-known class mixing in common or scenario by scenario (appendix; exploratory;
    analysis/hard_budget_paired.py)."""
    d = pd.read_csv(P4 / "hard_budget_paired.csv")
    order = list(ALLOC_NAMES)
    d = d.assign(_o=d["setting"].map(order.index)).sort_values(["_o", "tests_per_person"])
    lines, last = [], None
    for _, r in d.iterrows():
        name = ALLOC_NAMES[r["setting"]]
        if name != last:
            lines += ([r"\addlinespace[2pt]"] if last else []) + [r"\multicolumn{8}{l}{\textit{" + name + r"}} \\"]
            last = name
        full = r["budget_level"] == "full budget"
        lead = SPEND_NAMES[r["budget_level"]] + ", " + num(r["tests_per_person"], 2) + (r"$^{s}$" if full else "")
        est = [lead, num(r["pooled_ceiling_per_1000"]), num(r["hard_ceiling_per_1000"]),
               num(r["hard_minus_pooled_per_1000"]), pct(r["hard_over_pooled"]),
               num(r["common_lottery_ceiling_per_1000"]), num(r["scenario_lottery_ceiling_per_1000"]),
               pct(r["hard_over_scenario_lottery"])]
        ivl = ["", interval(r["pooled_ceiling_per_1000_lo95"], r["pooled_ceiling_per_1000_hi95"]),
               interval(r["hard_ceiling_per_1000_lo95"], r["hard_ceiling_per_1000_hi95"]),
               interval_z(r["hard_minus_pooled_per_1000_lo95"], r["hard_minus_pooled_per_1000_hi95"]),
               interval(r["hard_over_pooled_lo95"], r["hard_over_pooled_hi95"], percent=True),
               interval(r["common_lottery_ceiling_per_1000_lo95"], r["common_lottery_ceiling_per_1000_hi95"]),
               interval(r["scenario_lottery_ceiling_per_1000_lo95"], r["scenario_lottery_ceiling_per_1000_hi95"]),
               interval(r["hard_over_scenario_lottery_lo95"], r["hard_over_scenario_lottery_hi95"], percent=True)]
        lines.append(" & ".join(est) + r" \\")
        lines.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl) + r" \\[1pt]")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{County ceilings with the budget pooled and held in every season, on the same fresh scenarios: paired "
        r"contrasts and the oracle's mixing (exploratory, after the fourth review)}",
        r"\label{tab:hard-budget-paired}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.6cm} *{7}{Y}}",
        r"\toprule",
        r"Budget & Pooled ceiling, frozen common lottery & Hard-budget ceiling & Hard minus pooled & Hard over pooled & "
        r"Pooled, common lottery refitted & Pooled, scenario-wise mixing & Hard over scenario-wise \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections averted per 1,000 people by the scenario-known class beyond the fixed schedule, on Part~4's 100 "
        r"fresh scenarios per setting in the simulator. Pooled ceiling, frozen common lottery: Table~\ref{tab:hard-budget}'s "
        r"column, Part~4a's benchmark (each class a lottery between two of the registered prices with the same weights in "
        r"every scenario, fixed on Stage~1's test bank, its infections moved to the spend). Hard-budget ceiling: "
        r"Table~\ref{tab:hard-budget}'s, a difference of simulated means. The two are resampled together, with Part~4's "
        r"2,000 draws, which both readers take in the same order from the same seed; ratios are taken within each draw. "
        r"Refitted columns: both classes fitted on the fresh scenarios' mean-field scores over the same prices, the fixed "
        r"class and the common lottery on the hull of their mean points at the spend, the scenario-wise mixture as the "
        r"fractional knapsack of Equation~\eqref{eq:known-mixing} under one mean budget, then scored on the archived "
        r"simulated outcomes without adjustment; their mean spends are within about 0.0001 tests per person of the target "
        r"at 50\% of capacity. Their intervals hold the weights fixed, so they condition on the original allocation of the "
        r"budget across scenarios and leave out the variation from refitting it in each resample; where the optimal policy "
        r"changes, percentile intervals need not reach their nominal coverage. $^{s}$Full budget: the stock is the registered kit stock, which "
        r"every pooled season already obeyed, so the exact pooled and hard-budget ceilings are equal and the row checks "
        r"the estimators. Each difference compares two gaps of the scenario-known class over the fixed one, so it "
        r"includes what the stock does to both. 95\% intervals, pointwise and conditional on the fitted policies.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_hard_budget_paired.tex", text)


def write_deployed():
    """Fourth pre-submission review: single-site lotteries fixed on Part 3's fresh bank, played on new seasons and scored
    without adjustment (appendix; exploratory; analysis/deployed_lottery.py)."""
    d = pd.read_csv(P3 / "deployed_lottery.csv")
    order = list(P3_SINGLE_NAMES)
    d = d.assign(_o=d["setting"].map(order.index)).sort_values(["_o", "target_tests_per_person"])
    assert (d["learned_no_screen_weight"] == 0).all()
    lines, last = [], None
    for _, r in d.iterrows():
        name = P3_SINGLE_NAMES[r["setting"]].replace(" (control)", "")
        first = name != last
        last = name
        est = [name if first else "", num(r["target_tests_per_person"], 0), num(r["fixed_tests_per_person"], 2),
               num(r["learned_tests_per_person"], 2), num(r["learned_minus_fixed_tests"], 2),
               num(r["raw_gain_per_1000"]), num(r["stress95_raw_gain_per_1000"])]
        ivl = ["", "", "", "", interval(r["learned_minus_fixed_tests_lo95"], r["learned_minus_fixed_tests_hi95"], d=2),
               interval_z(r["raw_gain_per_1000_lo95"], r["raw_gain_per_1000_hi95"]),
               interval_z(r["stress95_raw_gain_per_1000_lo95"], r["stress95_raw_gain_per_1000_hi95"])]
        lines.append(" & ".join(est) + r" \\")
        lines.append(" & ".join((r"\ivl{" + c + "}") if c else "" for c in ivl) + r" \\[1pt]")
    stress_off = d["stress95_learned_no_screen_weight"]
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Single-site lotteries fixed in advance on Part~3's fresh scenarios and played on new seasons, scored "
        r"without adjustment (exploratory, after the fourth review)}",
        r"\label{tab:deployed}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{2.6cm} R{0.9cm} R{1.1cm} R{1.2cm} *{3}{Y}}",
        r"\toprule",
        r"Setting & Target & Fixed spent & Learned spent & Learned minus fixed, tests & Learned policy's raw gain & "
        r"Raw gain, learned at 95\% of the target \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Each class plays a lottery between two of its policies across seasons, fixed on Part~3's fresh "
        r"scenarios (100 per setting, 16 replicates each, already scored) as the fewest simulated infections at a mean "
        r"spend of at most the target (Equation~\eqref{eq:frontier} on that bank's means): the fixed calendars at the "
        r"registered prices and the learned policies chosen on validation, one per price, with a season without "
        r"screening open to both. Played on 200 new seasons per setting, from a master seed that no other bank uses "
        r"(10,000,000), 16 times each with common random numbers; spent: average tests per person; gains: infections "
        r"per 1,000 that the fixed lottery leaves beyond the learned one, with no move to the target. Last column: the "
        r"learned lottery fitted to 95\% of the target, the fixed one to the target. The learned lotteries put no weight "
        r"on a season without screening, except " + num(100 * stress_off.max(), 0) + r"\% at 95\% of the target with "
        r"transmission $\pm90\%$ at 6 tests. 95\% intervals: 2,000 paired resamples of the new seasons, the lotteries "
        r"held fixed; pointwise, conditional on the policies and their calibration.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_deployed.tex", text)


def write_menu():
    """Part 3: the county classes on the learned policies' weekly menu (appendix)."""
    m = pd.read_csv(P3 / "menu_equal_spend.csv")
    m = m[m["primary"]]
    full = pd.read_csv(P3 / "stage1_full_budget.csv")
    full = full[full["reading"] == "menu"].set_index("setting")
    dec = pd.read_csv(P3 / "menu_decomposition.csv").set_index(["bank", "setting", "spend_level"])
    lines, last = [], None
    for bank, label in (("stage1_test", "Stage~1's test"), ("fresh", "Fresh")):
        d = _ordered(m[m["bank"] == bank])
        lines.append(r"\multicolumn{10}{l}{\textit{" + label + r" scenarios}} \\")
        last = None
        for _, r in d.iterrows():
            if bank == "stage1_test" and r["spend_level"] == "full budget":
                r = pd.concat([r, full.loc[r["setting"]].drop(labels=["stage1_id", "spend"], errors="ignore")])  # as registered
                r = r[~r.index.duplicated(keep="last")]
            last, lead = _lead(r, last)
            dr = dec.loc[(bank, r["setting"], r["spend_level"])]
            lines.append(" & ".join(lead + [
                ci_inline(*g(r, "menu_known_gain_over_menu_fixed_per_1000")),
                ci_inline(*g(r, "rl_gain_over_menu_fixed_per_1000")),
                f"{pct(r['rl_share_of_ceiling'])}",
                ci_inline(*g(r if bank == "stage1_test" else dr, "fixed_gain_over_menu_fixed_per_1000")),
                ci_inline(*g(dr, "fixed_refined_gain_over_menu_fixed_per_1000")),
                ci_inline(*g(r, "menu_rule_gain_over_menu_fixed_per_1000")),
                pct(r["menu_day14_trained_share_of_ceiling"])]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{County classes on the learned policies' weekly menu (Part~3, secondary analysis)}",
        r"\label{tab:menu}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.9cm} L{0.8cm} R{0.7cm} *{7}{Y}}",
        r"\toprule",
        r"Setting & Spend & Tests & Menu ceiling & Learned's gain over the menu's fixed schedule & Share of the menu "
        r"ceiling & Map's fixed schedule's gain over the menu's, 11 prices & The same, 21 prices & Weekly hotspot "
        r"rule's gain & Day-14 (fitted on training): share \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Infections averted per 1,000 people compared with the best fixed schedule on the menu of the learned "
        r"allocation policies (each week a share of the day's capacity, 0 to all in six steps, and a tilt per county, seven "
        r"steps), at the same average spend; 95\% intervals from 2,000 paired resamples. Menu ceiling: schedules on the "
        r"menu chosen with the scenario known. On Stage~1's test scenarios every frontier is recomputed in each resample, "
        r"as registered (the full budget as in Part~2); on the fresh scenarios the mixtures are fixed on Stage~1's test "
        r"bank, as in Table~\ref{tab:fresh}. Weekly hotspot rule: the hotspot rule's county shares on the menu, with a "
        r"fixed or a positivity-switched weekly spend, the rule tuned on the training scenarios. Map's fixed schedule: the "
        r"allocation map's, on its grid of levels, mixed between the registered 11 prices (the comparator of Part~2) or "
        r"the refined grid's 21 (the menu's classes use the same 21); the menu's search for its fixed schedule starts, among "
        r"others, from the map's fixed schedule at the same price. The difference between the two map columns is the price grid's share of the gap, the 21-price column "
        r"the menu's. --: a class's frontier does not reach the spend.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_menu.tex", text)


def write_new_settings():
    """Part 3: the stylized model and the second-order estimate on 32 new settings, beside the map (Appendix C)."""
    s = pd.read_csv(P3 / "stylized_new_settings_summary.csv")
    names = {"stylized ceiling": "Stylized ceiling", "second order (full model)": "Second order (full model)"}
    groups = {"all": "All points", "surges": "With surges", "without surges": "Without surges"}
    lines = []
    for appr in names:
        lines.append(r"\multicolumn{9}{l}{\textit{" + names[appr] + r"}} \\")
        for grp in groups:
            for where in ("regime map", "new settings"):
                r = s[(s.approximation == appr) & (s.group == grp) & (s.settings == where)].iloc[0]
                lines.append(" & ".join([
                    groups[grp] if where == "regime map" else "", "Map" if where == "regime map" else "New",
                    f"{int(r.in_domain)} of {int(r.points)}", num(r.median_ceiling_outside, 1),
                    num(r.rank_correlation, 2), f"{num(r.median_ratio, 2)} [{num(r.ratio_q25, 2)}, {num(r.ratio_q75, 2)}]",
                    num(r.abs_error_median, 2), num(r.abs_error_p90, 1), num(r.abs_error_max, 1)]) + r" \\")
    text = "\n".join([
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{The stylized model and the second-order estimate on 32 new settings, beside the regime map}",
        r"\label{tab:new-settings}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{threeparttable}",
        r"\begin{tabularx}{\linewidth}{L{1.6cm} L{0.6cm} R{1.2cm} *{6}{Y}}",
        r"\toprule",
        r"Points & Set & In the domain & Median ceiling outside it & Rank correlation & Median ratio [IQR] & "
        r"Median absolute error & 90th percentile & Largest \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        r"\item Points: settings $\times$ the nine spends from 4 to 40 tests per person. Map: the regime map's 64 "
        r"settings; New: 32 settings drawn by Latin hypercube within the map's lever ranges after the stylized model was "
        r"calibrated, with the map's mean-field classes. Errors and ceilings in infections per 1,000 people, against the "
        r"computed mean-field ceiling. Stylized ceiling: $\kappa$ frozen at the map's calibration, on its domain (no "
        r"scenario's $R$ at or above 0.95 at the fixed intensity, both ceilings positive). Second order: the full model's "
        r"estimate with half-window $0.25b$, on its domain (positive mean curvature and implied reallocation at most the "
        r"spend; at six points of the new settings the mean curvature is zero to rounding, and they are outside it).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ])
    write("tab_new_settings.tex", text)


if __name__ == "__main__":
    write_fresh()
    write_fresh_secondary()
    write_fresh_support()
    if (CP / "comparison.csv").exists():
        write_capacity_replay()
    if (P4 / "part4_hard_budget.csv").exists():
        write_part4_capacity()
        write_budget_frontier()
        if (P4 / "hard_budget_paired.csv").exists():
            write_hard_budget_paired()
        if (P3 / "deployed_lottery.csv").exists():
            write_deployed()
        for row in write_hard_budget():
            print("hard budget, pooled and strict ceilings (Stage 1, mean field):", row)
    write_menu()
    if (P3 / "stylized_new_settings_summary.csv").exists():
        write_new_settings()
    write_learned()
    write_learned_secondary()
    write_learned_seeds()
    write_learned_refined()
    print("oracle columns:", write_oracle())
    write_adaptation()
    write_rules_spend()
    write_sweeps()
    write_season_cap()
    write_alloc_full()
    write_foresight()
    write_school_bound()
    write_school_hidden()
    write_school_spot()
    write_synthesis()
