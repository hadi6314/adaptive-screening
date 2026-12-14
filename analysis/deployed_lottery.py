"""What deployed mixtures spend and avert: the single-site learned and fixed classes, their mixtures fixed on Part 3's
fresh bank and played on new seasons, scored without any adjustment (Section 8.7; fourth pre-submission review, 13 December
2026). Exploratory: added after the fourth review, not pre-registered; it replaces none of the registered readings.

Part 3 reads each class at a pre-registered spend with a mixture fixed on Stage 1's test bank and moves its fresh
infections to the spend along that bank's segment, so its gains are spend-adjusted. Here each class instead plays a
lottery between two of its policies across seasons, fixed in advance and scored as it would be deployed:

- calibration on Part 3's fresh bank (100 seasons per setting, 16 replicates each, already scored): for each class, the
  mixture of two of its policies with the fewest simulated infections at a mean spend of at most the target (the
  frontier of Equation (2) on that bank's means). The classes are the registered ones, the fixed calendars at the
  registered prices and the learned policies chosen on validation, one per price; both may also not screen for a
  whole season (the fixed class's calendar that never screens);
- scoring on new seasons: 200 per setting drawn from the setting's design with master seed NEW_SEED, which no other
  bank uses, each played 16 times with simulator seed SIM_SEED (common random numbers across policies). Each class's
  infections and tests per person are the lottery's expectation, (1 - phi) times its first policy's plus phi times its
  second's, scenario by scenario; differences are raw, with no move to the target;
- uncertainty: 2,000 paired resamples of the new seasons (seed BOOT_SEED), the mixtures held fixed: intervals are
  pointwise and conditional on the policies and their calibration;
- a stress test: the learned class calibrated to 95% of the target, the fixed class to the target.

Writes source_data/part3/deployed_lottery.csv.

Replay tolerance (fifth pre-submission review): before playing the new seasons the script replays one policy of each class on
Part 3's fresh bank and compares it with the archived scenario scores, which carry seven significant digits; in the
reference environment (x86-64 Linux, Python 3.13.18, NumPy 2.5.1, PyTorch 2.15.0 on the CPU) every replay reproduces
them to a relative 5e-7. NumPy promises the same random stream only on the same build and machine, and on another
processor a single floating-point edge case in a sampler shifts every later draw, so scenario scores can differ by
sampling noise (on an arm64 Mac the fifth review found up to 17%; no mean raw gain moved by more than 0.26 per 1,000).
The script writes its results in any case, then prints a warning for each setting whose replay differs by more than a
relative REPLAY_RTOL and exits with status 3.

Usage:
    PYTHONPATH=src python -P analysis/deployed_lottery.py rl=RLS.json fresh=FRESH.json \
        regime_map=RM1.json,RM2.json regime_map_rules=RR1.json
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

from fresh_compare import REG_SINGLE, _at, learned_pairs, load, pooled, stage1_single  # noqa: E402
from voa import freshbank, regimemap as rm  # noqa: E402
from voa import policies as P  # noqa: E402
from voa.fastsim import simulate  # noqa: E402
from voa.rl.agent import LearnedPolicy  # noqa: E402
from voa.rl.frozen import mixture  # noqa: E402
from voa.rl.part4 import _net  # noqa: E402
from voa.rl.settings import SINGLE  # noqa: E402

rm.FRONTIER = "budget"
NEW_SEED, N_NEW, REPS = 10_000_000, 200, 16  # training banks use 7,000,000+, validation 6,000,000, Part 3 8,000,000, Part 4 9,000,000
SIM_SEED, BOOT_SEED, N_BOOT = 20261216, 20261217, 2000
TARGETS = {"base": (4.0, 6.0, 8.0), "turnaround4": (8.0, 12.0, 16.0), "sensitivity05": (4.0, 6.0, 8.0),
           "spread09": (6.0, 8.0)}  # the pre-registered single-site spends
STRESS = 0.95
REPLAY_RTOL = 1e-6  # relative; the archived scores are rounded to seven significant digits


def interval(x):
    return tuple(float(v) for v in np.quantile(np.asarray(x, float), [0.025, 0.975]))


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    registered = [r for r in load(opts["rl"], "no")["results"] if not r.get("oracle")]
    fresh = load(opts["fresh"], "no")
    maps = [load(p) for p in opts["regime_map"].split(",")]
    rules = load(opts["regime_map_rules"])
    torch.set_num_threads(1)
    out = []
    for setting, targets in TARGETS.items():
        t0 = time.time()
        pid = SINGLE[setting]
        cls = stage1_single(maps, rules, fresh, pid, {"static_calendars": {}, "rules": {}})
        fixed_cal_i, fixed_cal_t = cls["fixed"][1]  # Part 3's fresh bank: (P, S)
        rows = pooled(maps, "point", pid)
        reg = _at([float(r["price"]) for r in rows], REG_SINGLE)
        calendars = [rows[i]["static_calendar_days"] for i in reg]
        zero = [k for k in range(fixed_cal_t.shape[0]) if fixed_cal_t[k].max() == 0 and len(calendars[k]) == 0]
        if not zero:
            raise SystemExit(f"{setting}: the fixed class has no calendar that never screens")
        z = zero[0]
        _, (rl_i, rl_t), chosen = learned_pairs(registered, fresh, setting)
        lib = {"fixed": (fixed_cal_i, fixed_cal_t),
               "learned": (np.vstack([rl_i, fixed_cal_i[z]]), np.vstack([rl_t, fixed_cal_t[z]]))}
        n_rl = rl_i.shape[0]  # the learned library's last row is the season without screening
        mixes = {(c, b, s): mixture(*lib[c], s * b) for c in lib for b in targets for s in (1.0, STRESS)}
        need = sorted({(c, k) for (c, _, _), m in mixes.items() if m is not None for k in (m.k1, m.k2)})
        def policy_of(c, k, T):
            if c == "fixed" or k == n_rl:
                days = np.zeros(T, bool)
                if c == "fixed":
                    days[np.asarray(calendars[k], int)] = True
                return P.ScreeningDays(days)
            return LearnedPolicy(_net(chosen[k], 1), mode="greedy")

        def play_on(bank, c, k, seed):
            S, T, _ = bank.shape
            N = bank.population.sum(axis=1).astype(float)
            s = simulate(bank.replicate(REPS), policy_of(c, k, T), np.random.default_rng([seed, 1]))
            return s.infections.reshape(S, REPS).mean(1) / N, s.screens.reshape(S, REPS).mean(1) / N

        # the replay reproduces Part 3's archived scores on its fresh bank (one policy of each class)
        part3 = freshbank.fresh_test_bank(pid)
        check = {}
        for c in ("fixed", "learned"):
            k = next(k for cc, k in need if cc == c and not (c == "learned" and k == n_rl))
            i, t = play_on(part3, c, k, freshbank.FRESH_EVAL_SEED)
            check[c] = float(max(np.max(np.abs(i - lib[c][0][k]) / lib[c][0][k]),
                                 np.max(np.abs(t - lib[c][1][k]) / np.maximum(lib[c][1][k], 1e-12))))
        bank = freshbank.single_bank(rm.design()[0][pid], N_NEW, NEW_SEED)
        S = bank.shape[0]
        played = {(c, k): play_on(bank, c, k, SIM_SEED) for c, k in need}
        rng = np.random.default_rng(BOOT_SEED)
        draws = [rng.integers(0, S, S) for _ in range(N_BOOT)]

        def outcome(c, b, s):
            m = mixes[(c, b, s)]
            (i1, t1), (i2, t2) = played[(c, m.k1)], played[(c, m.k2)]
            return (1 - m.phi) * i1 + m.phi * i2, (1 - m.phi) * t1 + m.phi * t2, m

        for b in targets:
            fi, ft, mf = outcome("fixed", b, 1.0)
            row = {"setting": setting, "stage1_id": pid, "target_tests_per_person": b,
                   "replay_check_fixed_max_rel_diff": check["fixed"], "replay_check_learned_max_rel_diff": check["learned"],
                   "fixed_tests_per_person": float(ft.mean()), "fixed_infections_per_1000": 1000 * float(fi.mean()),
                   "fixed_mix": f"{mf.k1},{mf.k2},{mf.phi:.6g}"}
            for s, tag in ((1.0, ""), (STRESS, "stress95_")):
                li, lt, ml = outcome("learned", b, s)
                gain = 1000 * (fi - li)
                spend = lt - ft
                row.update({f"{tag}learned_target": s * b, f"{tag}learned_tests_per_person": float(lt.mean()),
                            f"{tag}learned_infections_per_1000": 1000 * float(li.mean()),
                            f"{tag}raw_gain_per_1000": float(gain.mean()),
                            f"{tag}raw_gain_per_1000_lo95": interval([gain[ix].mean() for ix in draws])[0],
                            f"{tag}raw_gain_per_1000_hi95": interval([gain[ix].mean() for ix in draws])[1],
                            f"{tag}learned_minus_fixed_tests": float(spend.mean()),
                            f"{tag}learned_minus_fixed_tests_lo95": interval([spend[ix].mean() for ix in draws])[0],
                            f"{tag}learned_minus_fixed_tests_hi95": interval([spend[ix].mean() for ix in draws])[1],
                            f"{tag}learned_no_screen_weight": float((1 - ml.phi) * (ml.k1 == n_rl) + ml.phi * (ml.k2 == n_rl)),
                            f"{tag}learned_mix": f"{ml.k1},{ml.k2},{ml.phi:.6g}"})
            out.append(row)
            print(f"{setting:14s} {b:4.0f}: fixed spent {row['fixed_tests_per_person']:.3f}, learned spent "
                  f"{row['learned_tests_per_person']:.3f}, raw gain {row['raw_gain_per_1000']:.1f} "
                  f"[{row['raw_gain_per_1000_lo95']:.1f}, {row['raw_gain_per_1000_hi95']:.1f}], spend diff "
                  f"{row['learned_minus_fixed_tests']:.3f} [{row['learned_minus_fixed_tests_lo95']:.3f}, "
                  f"{row['learned_minus_fixed_tests_hi95']:.3f}] | 95%: {row['stress95_raw_gain_per_1000']:.1f} "
                  f"[{row['stress95_raw_gain_per_1000_lo95']:.1f}, {row['stress95_raw_gain_per_1000_hi95']:.1f}], "
                  f"no-screen {row['stress95_learned_no_screen_weight']:.3f}", flush=True)
        print(f"  {setting}: {len(need)} policies played in {time.time() - t0:.0f} s; replay of Part 3's scores: "
              f"largest relative difference {check['fixed']:.1e} (fixed), {check['learned']:.1e} (learned)", flush=True)
    path = HERE.parent / "source_data" / "part3" / "deployed_lottery.csv"
    pd.DataFrame(out).to_csv(path, index=False, float_format="%.7g")
    print(f"{len(out)} rows -> {path}")
    outside = sorted({(r["setting"], c, r[f"replay_check_{c}_max_rel_diff"]) for r in out for c in ("fixed", "learned")
                      if r[f"replay_check_{c}_max_rel_diff"] > REPLAY_RTOL})
    if outside:
        for setting, c, diff in outside:
            print(f"WARNING: the {c} replay of Part 3's scores in {setting} differs by {diff:.1e}, more than "
                  f"{REPLAY_RTOL:g} (relative)", file=sys.stderr)
        print("The replay is exact only in the reference environment (see the docstring and README.md).",
              file=sys.stderr)
        raise SystemExit(3)
    print(f"Every replay reproduces Part 3's archived scores to within {REPLAY_RTOL:g} (relative).")


if __name__ == "__main__":
    main(sys.argv)
