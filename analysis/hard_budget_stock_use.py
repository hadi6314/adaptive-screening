"""The learned policies' use of the kit stock, run by run (Table 10, Section 8.8; fourth pre-submission review, 13 December
2026). Exploratory: added after the fourth review, not pre-registered.

Part 4b stored each learned policy's scores as scenario means of 16 replicates, rounded to seven significant digits,
and recorded the share of runs that use up the stock only for the classes of Stage 1. This script replays each
validation-selected learned policy of Part 4b, frozen, on Part 4's fresh bank under the same kit stock, with the
simulator seed of the registered scoring (voa.rl.part4.hard_budget_task), and records for every run its tests and the
kits it started with. It first checks that the replay reproduces the stored scenario means.

Writes source_data/part4/hard_budget_stock_use.csv: setting, budget, the selected seed, the largest difference from the
stored scores, the largest tests of any run minus its kit stock (in tests; at most 0 means no run exceeded its stock),
the share of runs that use up the stock, and the mean tests per person.

Replay tolerance (fifth pre-submission review): the stored scores carry seven significant digits, so in the reference
environment (x86-64 Linux, Python 3.13.18, NumPy 2.5.1, PyTorch 2.15.0 on the CPU) the replay reproduces every stored
scenario mean to a relative 5e-7. NumPy promises the same random stream only on the same build and machine, and on
another processor a single floating-point edge case in a sampler shifts every later draw, so the scores of the runs
can differ by sampling noise (on an arm64 Mac the fifth review found 1 to 7%). The script writes its results in any
case, then prints a warning for each budget whose replay differs from the stored infections or tests by more than a
relative REPLAY_RTOL and exits with status 3.

Usage:
    PYTHONPATH=src python -P analysis/hard_budget_stock_use.py learned=HARDLEARNED.json
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent

from voa import capacity, part4  # noqa: E402
from voa.fastsim import simulate  # noqa: E402
from voa.rl import tasks  # noqa: E402
from voa.rl.agent import LearnedPolicy  # noqa: E402
from voa.rl.compare import select_by_validation  # noqa: E402
from voa.rl.part4 import _net  # noqa: E402

REPS = 16
REPLAY_RTOL = 1e-6  # relative; the stored scores are rounded to seven significant digits


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    run = json.load(open(opts["learned"]))
    learned = [r for r in run["results"] if r.get("part") == "hard_budget"]
    torch.set_num_threads(1)
    out, outside = [], []
    for setting, levels in part4.HARD_BUDGETS.items():
        for level in levels:
            mine = [dict(r, price=0.0) for r in learned if r["setting"] == setting and str(r["level"]) == str(level)]
            chosen = select_by_validation(mine, setting)
            if len(chosen) != 1:
                raise SystemExit(f"{setting} {level}: {len(chosen)} selected policies")
            r = chosen[0]
            kind, _, _ = tasks.resolve(setting)
            b = part4.budget(setting, level)
            ctx = capacity.scale("preseason") if kind == "allocation" else contextlib.nullcontext()
            with ctx:
                fresh = part4.hard_budget(part4.fresh_bank(setting), b)
                S, M = fresh.shape[0], fresh.population.shape[1]
                net = _net(r, M)
                s = simulate(fresh.replicate(REPS), LearnedPolicy(net, mode="greedy"),
                             np.random.default_rng([part4.FRESH4_EVAL_SEED, 1]))
            N = fresh.population.sum(axis=1).astype(float)
            inf = s.infections.reshape(S, REPS).mean(1) / N
            tests = s.screens.reshape(S, REPS) / N[:, None]
            stored_inf, stored_tests = (np.asarray(r["fresh4"][k], float) for k in ("sim_inf", "sim_tests"))
            kits = np.repeat(fresh.kits.astype(float), REPS)
            excess = s.screens.astype(float) - kits
            row = {"setting": setting, "level": str(level), "kind": kind,
                   "budget_tests_per_person": part4.kits_per_person(fresh), "learned_seed": int(r["seed"]),
                   "replay_max_rel_diff_infections": float(np.max(np.abs(inf - stored_inf) / np.maximum(stored_inf, 1e-12))),
                   "replay_max_abs_diff_tests_per_person": float(np.max(np.abs(tests.mean(1) - stored_tests))),
                   "runs": int(S * REPS), "max_tests_minus_stock": float(excess.max()),
                   "runs_over_stock": int(np.sum(excess > 0)),
                   "share_runs_stock_used_up": float(np.mean(s.remaining_kits == 0)),
                   "mean_tests_per_person": float(tests.mean()),
                   "mean_share_of_stock_used": float(np.mean(s.screens / kits))}
            out.append(row)
            rel_tests = float(np.max(np.abs(tests.mean(1) - stored_tests) / np.maximum(stored_tests, 1e-12)))
            if max(row["replay_max_rel_diff_infections"], rel_tests) > REPLAY_RTOL:
                outside.append(f"{setting} {level}: infections {row['replay_max_rel_diff_infections']:.1e}, "
                               f"tests {rel_tests:.1e}")
            print(f"{setting:17s} {str(level):5s} seed {row['learned_seed']} rel diff {row['replay_max_rel_diff_infections']:.1e} "
                  f"max over stock {row['max_tests_minus_stock']:.0f} used up {100 * row['share_runs_stock_used_up']:.1f}% "
                  f"of {row['runs']} runs, mean spend {row['mean_tests_per_person']:.4f} ({100 * row['mean_share_of_stock_used']:.1f}% of stock)",
                  flush=True)
    path = HERE.parent / "source_data" / "part4" / "hard_budget_stock_use.csv"
    pd.DataFrame(out).to_csv(path, index=False, float_format="%.7g")
    print(f"{len(out)} rows -> {path}")
    if outside:
        for line in outside:
            print(f"WARNING: replay differs from the stored scores by more than {REPLAY_RTOL:g} (relative): {line}",
                  file=sys.stderr)
        print("The replay is exact only in the reference environment (see the docstring and README.md).",
              file=sys.stderr)
        raise SystemExit(3)
    print(f"Every replay reproduces the stored scores to within {REPLAY_RTOL:g} (relative).")


if __name__ == "__main__":
    main(sys.argv)
