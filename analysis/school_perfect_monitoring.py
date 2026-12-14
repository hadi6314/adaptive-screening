"""Perfect monitoring at school size, for the note of the school table (Section 8.3).

The policy sees the true infection state each morning (analysis only, ``voa.crnsim.run(state_policy=...)``) and
screens the whole roster on every operating day on which anyone is infectious and not isolated. It is scored by the
balanced loss of the belief-state comparison (the school regimes' normalizers and weights 0.4, 0.3, 0.3) in the
individual-level simulator, on each school regime's 100 test scenarios with 16 replicates of fixed uniforms each
(seed 20261204, the belief-bound runs' seed), and the 95% interval comes from 2,000 resamples of the scenarios.
It is a feasible full-information policy, so it shows how much seeing the state is worth; it is not a bound on
report-driven policies. Writes source_data/school_perfect_monitoring.csv. Needs the study's repository (package
``voa``) on the Python path, and numpy:

    PYTHONPATH=<repo>/src python analysis/school_perfect_monitoring.py
"""

from __future__ import annotations

import csv
import pathlib

import numpy as np

from voa import crnsim
from voa.crnsim import I_, crn_loss, make_paths
from voa.regimes import STAGE1_ZETA, regime_banks

HERE = pathlib.Path(__file__).resolve().parent.parent
REGIMES = ("school_1000", "school_1000_wide_surge")
SCENARIOS, REPLICATES, SEED, RESAMPLES = 100, 16, 20261204, 2000


def anyone_infectious(day, counts):
    """Screen the full roster on days when someone is infectious and not isolated (state I)."""
    return counts[..., I_] > 0


def score(regime: str) -> np.ndarray:
    """(scenarios, replicates) balanced losses of perfect monitoring, in chunks of ten scenarios (memory)."""
    test = regime_banks(regime)[1]
    loss = np.empty((SCENARIOS, REPLICATES))
    for chunk in np.array_split(np.arange(SCENARIOS), 10):
        bank = make_paths(test, np.repeat(chunk, REPLICATES), np.tile(np.arange(REPLICATES), len(chunk)), master_seed=SEED)
        out = crnsim.run(bank, state_policy=anyone_infectious)
        loss[chunk] = np.asarray(crn_loss(out, STAGE1_ZETA[regime])).reshape(len(chunk), REPLICATES)
    return loss


def main():
    rows = []
    rng = np.random.default_rng(SEED)
    for regime in REGIMES:
        per_scenario = score(regime).mean(axis=1)
        boot = per_scenario[rng.integers(0, SCENARIOS, (RESAMPLES, SCENARIOS))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"regime": regime, "policy": "perfect monitoring (screen whenever anyone is infectious)",
                     "mean_balanced_loss": f"{per_scenario.mean():.5f}", "ci95_low": f"{lo:.5f}", "ci95_high": f"{hi:.5f}",
                     "scenarios": SCENARIOS, "replicates": REPLICATES, "seed": SEED})
        print(f"{regime}: {per_scenario.mean():.4f} [{lo:.4f}, {hi:.4f}]")
    with open(HERE / "source_data" / "school_perfect_monitoring.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
