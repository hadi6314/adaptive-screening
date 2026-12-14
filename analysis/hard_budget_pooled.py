"""The pooled county ceilings at the hard budget's own spends (Table 10; third pre-submission review, 13 December 2026).

Table 10 sets each class's gain under Part 4's hard per-season budget beside the pooled ceiling, the scenario-known
class's gain when the budget need only hold on average over seasons. At one site the two are read at the same spend.
Across counties the pooled ceiling was read at the allocation map's registered spends (half the mean season capacity,
and the full budget, the largest spend that every class reaches: 0.990 to 1.979 tests per person), while the kit stock
of the hard budget is the budget itself (0.495 to 2.00). This script reads the pooled ceiling at the kit stock's own
spend, on Stage 1's test scenarios in mean field with the map's 2,000 resamples, with every frontier read as the
manuscript's Equation (2) defines it (voa.regimemap.FRONTIER = "budget"): above a class's fewest infections a larger
budget buys nothing, so the pooled ceiling at 2.00 is defined although no class spends that much on average. The
pooled ceiling and the hard-budget ceiling remain on different scenario banks and scores (Stage 1's test scenarios in
mean field; Part 4's fresh scenarios in the simulator), so their difference is not a decomposition.

Writes source_data/part4/hard_budget_pooled.csv: setting, budget level, the kit stock's tests per person, and the
pooled ceiling per 1,000 with its 95% interval.

Usage:
    PYTHONPATH=src python -P analysis/hard_budget_pooled.py allocation_map=AM1.json,AM2.json
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import season_cap as sc  # noqa: E402  (the map's arrays and resampling weights)

s1, rm = sc.s1, sc.rm


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    rm.FRONTIER = "budget"
    a_ = s1.allocation_arrays(opts["allocation_map"].split(","))
    W = s1.weights(20261208)
    aa = a_["aarr"]
    h = pd.read_csv(HERE.parent / "source_data" / "part4" / "part4_hard_budget.csv")
    h = h[(h["variant"] == "validation-selected") & h["stage1_id"].isin(a_["si_"])]
    rows = []
    for _, r in h.iterrows():
        i, b = a_["si_"][r["stage1_id"]], float(r["budget_tests_per_person"])
        ft, fj = aa[("fixed", "mf")]["tests"][i], aa[("fixed", "mf")]["inf"][i]
        kt, kj = aa[("known", "mf")]["tests"][i], aa[("known", "mf")]["inf"][i]
        F = np.array([float(rm.at_spend(ft @ W[:, c], fj @ W[:, c], b)) for c in range(W.shape[1])])
        K = s1.known_frontier(kt, kj, W, [b])[0][:, 0]
        e, lo, hi = s1.est(1000 * (F - K)[None, :])
        rows.append({"setting": r["setting"], "stage1_id": r["stage1_id"], "budget_level": r["budget_level"],
                     "tests_per_person": b, "pooled_ceiling_per_1000_mf": float(e[0]),
                     "pooled_ceiling_per_1000_mf_lo95": float(lo[0]), "pooled_ceiling_per_1000_mf_hi95": float(hi[0])})
    out = HERE.parent / "source_data" / "part4" / "hard_budget_pooled.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.5f")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv)
