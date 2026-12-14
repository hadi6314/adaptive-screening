"""The calendar-only control with a season-long no-screen option, at one site with transmission uncertain to +-90%
(Section 8.7; fourth pre-submission review, 13 December 2026). Exploratory: added after the fourth review, not pre-registered;
the registered readings stay as registered.

The calendar-only control trained at one site with transmission uncertain to +-90% (spread09) spends at least 9.808 tests
per person on Stage 1's test bank, so its frontier does not reach the pre-registered spends of 6 and 8 tests, and the
learned policy's lead over it is not read there (Table 9). A calendar-only programme can also choose not to screen for a
whole season. This script adds that one policy to the control's library (its scores on Stage 1's test bank and on Part
3's fresh bank are those of the fixed class's calendar that never screens) and reads the learned policy's lead over the
enlarged control exactly as Part 3 reads its comparisons (voa.rl.frozen.compare_frozen: mixtures fixed on Stage 1's
test bank, scored on the fresh bank and moved to the spend, with Part 3's resamples), under both frontier readings.

Writes source_data/part3/control_no_screen.csv.

Usage:
    PYTHONPATH=src python -P analysis/control_no_screen.py rl=RLS.json controls=CTRL.json \
        fresh=FRESH.json regime_map=RM1.json,RM2.json regime_map_rules=RR1.json
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

from fresh_compare import control_pairs, learned_pairs, load, stage1_single  # noqa: E402
from voa import regimemap as rm  # noqa: E402
from voa.rl.frozen import compare_frozen, mixture, verdict  # noqa: E402
from voa.rl.settings import SINGLE  # noqa: E402

SETTING, SPENDS = "spread09", (6.0, 8.0)


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    registered = [r for r in load(opts["rl"], "no")["results"] if not r.get("oracle")]
    controls = load(opts["controls"], "no")["results"]
    fresh = load(opts["fresh"], "no")
    maps = [load(p) for p in opts["regime_map"].split(",")]
    rules = load(opts["regime_map_rules"])
    cls = stage1_single(maps, rules, fresh, SINGLE[SETTING], {"static_calendars": {}, "rules": {}})
    fit_rl, score_rl, _ = learned_pairs(registered, fresh, SETTING)
    cal_fit, cal_score = control_pairs(controls, SETTING, "calendar")
    (fi, ft), (si, st) = cls["fixed"]
    zero = np.flatnonzero((ft.max(axis=1) == 0) & (st.max(axis=1) == 0))
    if zero.size == 0:
        raise SystemExit("the fixed class has no calendar that never screens on both banks")
    z = int(zero[0])
    plus_fit = (np.vstack([cal_fit[0], fi[z]]), np.vstack([cal_fit[1], ft[z]]))
    plus_score = (np.vstack([cal_score[0], si[z]]), np.vstack([cal_score[1], st[z]]))
    out = []
    for reading in ("registered", "budget"):
        rm.FRONTIER = reading
        fit = {"fixed": cls["fixed"][0], "known": cls["known"][0], "rl": fit_rl, "calendar": cal_fit,
               "calendar_plus": plus_fit}
        score = {"fixed": cls["fixed"][1], "known": cls["known"][1], "rl": score_rl, "calendar": cal_score,
                 "calendar_plus": plus_score}
        rows = compare_frozen(fit, score, list(SPENDS), pairs=(("rl", "calendar"), ("rl", "calendar_plus")))
        for b, row in zip(SPENDS, rows):
            m = mixture(*plus_fit, b)
            off = (1.0 - m.phi if m.k1 == plus_fit[0].shape[0] - 1 else m.phi if m.k2 == plus_fit[0].shape[0] - 1
                   else 0.0) if m is not None else float("nan")
            lead = "rl_ahead_of_calendar_plus_per_1000"
            out.append({"setting": SETTING, "tests_per_person": b, "frontier_reading": reading,
                        "calendar_least_spend_stage1": float(cal_fit[1].mean(axis=1).min()),
                        "registered_lead_over_calendar_per_1000": row["rl_ahead_of_calendar_per_1000"],
                        "lead_over_calendar_with_no_screen_per_1000": row[lead],
                        "lead_lo95": row[f"{lead}_lo95"], "lead_hi95": row[f"{lead}_hi95"],
                        "reading": verdict(row[lead], row[f"{lead}_lo95"], row[f"{lead}_hi95"]),
                        "no_screen_weight": off, "mix_calendar_plus": row["mix_calendar_plus"],
                        "learned_gain_over_fixed_per_1000": row["rl_gain_over_fixed_per_1000"],
                        "calendar_plus_scored_tests_per_person": row["calendar_plus_scored_tests_per_person"]})
            print(f"{reading:10s} {b:.0f} tests: no-screen weight {off:.3f}, lead {row[lead]:.1f} "
                  f"[{row[f'{lead}_lo95']:.1f}, {row[f'{lead}_hi95']:.1f}] ({out[-1]['reading']}); "
                  f"registered lead {row['rl_ahead_of_calendar_per_1000']}; learned gain {row['rl_gain_over_fixed_per_1000']:.1f}")
    path = HERE.parent / "source_data" / "part3" / "control_no_screen.csv"
    pd.DataFrame(out).to_csv(path, index=False, float_format="%.7g")
    print(f"{len(out)} rows -> {path}")


if __name__ == "__main__":
    main(sys.argv)
