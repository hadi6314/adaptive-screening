"""The pooled county ceiling on Part 4's fresh scenarios, in the simulator, at the hard budget's own spends
(Table 10; third pre-submission review, 13 December 2026).

Table 10 sets the hard-budget ceiling, scored on Part 4's fresh scenarios in the simulator, beside the pooled
ceiling. The pooled ceiling of hard_budget_pooled.py is on Stage 1's test scenarios in mean field, another bank and
another score, so the two cannot be subtracted. Across counties Part 4a scored the pooled classes on the same fresh
scenarios as Part 4b (the fixed schedules and the scenario-known schedules searched on each fresh scenario, which
the capacity scale does not touch). This script reads them as Part 4a does (voa.rl.frozen.compare_frozen: the fixed
mixture fixed on Stage 1's test bank and moved to the spend along its segment, 2,000 paired resamples of the fresh
scenarios with Part 4's seed), at the hard budget's own spends: half the mean season capacity, and the kit stock of
the full budget (1 or 2 tests per person), which no class spends on average, so that every frontier is read as
Equation (2) defines it (voa.regimemap.FRONTIER = "budget"). The pooled and hard-budget ceilings are then on one
bank and one score.

Writes source_data/part4/hard_budget_common.csv: setting, budget level, tests per person, the pooled ceiling per
1,000 with its 95% interval, and the fixed and scenario-known classes' spends and infections on the fresh scenarios.

Usage:
    PYTHONPATH=src python -P analysis/hard_budget_common.py classes=CAPCLS.json \
        allocation_map=AM1.json,AM2.json
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

from voa import regimemap as rm  # noqa: E402

rm.FRONTIER = "budget"

from fresh_compare import REG_ALLOC, _at, load, pooled, sim, stack  # noqa: E402
from voa.part4 import BOOT4_SEED  # noqa: E402
from voa.rl.frozen import compare_frozen  # noqa: E402
from voa.rl.settings import ALLOC  # noqa: E402


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    c4run = load(opts["classes"], "no")
    if c4run["options"]["part"] != "capacity":
        raise SystemExit("classes= must be Part 4a's classes run (part capacity)")
    maps = [load(p, "no") for p in opts["allocation_map"].split(",")]
    hard = pd.read_csv(HERE.parent / "source_data" / "part4" / "part4_hard_budget.csv")
    hard = hard[hard["variant"] == "validation-selected"]
    out = []
    for setting, sid in ALLOC.items():
        rows = pooled(maps, "setting", sid)
        prices = [float(r["price"]) for r in rows]
        c4 = {round(float(r["price"]), 12): r for r in c4run["results"] if r["setting"] == setting}
        reg = _at(prices, REG_ALLOC)
        cls = {ours: (stack([sim(rows[i]["classes"][ours]) for i in reg]),
                      stack([sim(c4[round(prices[i], 12)]["classes"][ours]) for i in reg]))
               for ours in ("fixed", "known")}
        h = hard[hard["setting"] == setting].sort_values("budget_tests_per_person")
        nums = [float(b) for b in h["budget_tests_per_person"]]
        res = compare_frozen({c: v[0] for c, v in cls.items()}, {c: v[1] for c, v in cls.items()}, nums,
                             pairs=(), n_boot=2000, seed=BOOT4_SEED)
        for (_, r), b, row in zip(h.iterrows(), nums, res):
            out.append({"setting": setting, "stage1_id": sid, "budget_level": r["budget_level"], "tests_per_person": b,
                        **{k: row[k] for k in ("known_gain_over_fixed_per_1000", "known_gain_over_fixed_per_1000_lo95",
                                               "known_gain_over_fixed_per_1000_hi95", "fixed_infections_per_1000",
                                               "known_infections_per_1000", "fixed_scored_tests_per_person",
                                               "known_scored_tests_per_person", "fixed_move_per_1000",
                                               "known_move_per_1000", "mix_fixed")}})
    path = HERE.parent / "source_data" / "part4" / "hard_budget_common.csv"
    pd.DataFrame(out).rename(columns=lambda k: k.replace("known_gain_over_fixed", "pooled_ceiling")).to_csv(
        path, index=False, float_format="%.6g")
    print(f"{len(out)} rows -> {path}")


if __name__ == "__main__":
    main(sys.argv)
