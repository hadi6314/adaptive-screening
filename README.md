# Estimating the gains from adaptive epidemic screening

Code, data and analysis scripts for the paper *Estimating the gains from adaptive epidemic screening at equal testing:
ceilings, rules and learned policies* (Hadi Moheb-Alizadeh, 2026).

The study asks how much a screening programme can gain by adapting to what it learns during a season, compared with
the best fixed calendar or schedule **at the same average number of tests**. It computes that gain's ceiling (the gain
of policies chosen with the season's scenario known in advance), what early information keeps of it, and how much
tuned threshold and hotspot rules and pre-registered reinforcement-learning policies capture, in two tasks: when to
screen one large site, and where to screen across ten linked counties.

## Contents

| Path | What it holds |
|---|---|
| `src/voa/` | The Python package: the batched stochastic simulator and its mean-field counterpart, the seeded scenario banks, the searches for fixed, scenario-known and day-14 policies, the belief-state relaxation, the threshold and hotspot rules, and the learned policies (`voa.rl`: recurrent actor-critics trained with PPO). |
| `tests/` | The package's tests. |
| `scripts/` | The cluster runs (the two maps, the school-size bounds, the training of the learned policies, the fresh scenarios and controls, Part 4) and the registered comparisons (`rl_compare.py`, `fresh_compare.py`, `part4_compare.py`). |
| `databricks/run_script.py` | The notebook that ran one script of `scripts/` on the cluster. |
| `docs/` | The pre-registration of the learned-policy comparison (`stage2_preregistration.md`, Parts 1 to 4), the record of its commits and runs (`stage2_registration_record.md`), and a note on the capacity scale. |
| `raw_inputs/` | The raw outputs of the 23 cluster runs that the paper reads, xz-compressed (230 MB; 549 MB unpacked), with the trained weights of every learned policy and control. `MANIFEST.csv` gives each file's size and SHA-256 before and after compression, the command that made it and the scripts that read it. |
| `analysis/` | The scripts that turn the raw outputs into the result files, tables and figures; `analysis/reproduce.sh` runs them in order. |
| `source_data/` | The result files behind every table and figure (CSV, JSON, NPZ), and the ten counties' sizes with their provenance. |
| `results/meanfield_bounds.json` | The mean-field bounds of the static schedules (`scripts/meanfield_bounds.py`), where `tests/test_regimemap.py` and `scripts/hidden_scenario_ceilings.py` read them; a copy of `source_data/meanfield_bounds.json`. |
| `tables/`, `figures/` | The paper's tables (LaTeX, written by `analysis/make_tables.py`) and figures, as generated. |
| `validation/` | The check of the batched simulator against the reference kernel of the project it was rebuilt from. That kernel is not public, so this script cannot be run from this repository; it is included as a record of the check. |

## Installation

The package needs Python 3.10 or later and NumPy; the learned policies need PyTorch (the CPU build is enough); the
analysis scripts need pandas, SciPy, matplotlib and Pillow. The versions used for the paper:

```
python -m pip install -e ".[test]" numpy==2.5.1 pandas==3.0.5 scipy==1.18.1 matplotlib==3.11.2 pillow==13.0.0
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # learned policies and replays
```

| | Cluster runs (Databricks, one 64-core node, 62 workers) | Analysis |
|---|---|---|
| Python | 3.12 (Databricks runtime) | 3.13.18 |
| NumPy | 2.5.1 (the notebook installs it; every run file records it, and the scripts check it) | 2.5.1 |
| PyTorch | 2.15.0, CPU (learned policies only) | 2.15.0, CPU (only to replay or retrain policies) |
| pandas, SciPy, matplotlib, Pillow | not used | 3.0.5, 1.18.1, 3.11.2, 13.0.0 |

## Quick checks

From the repository root:

```
python -m pytest tests                                 # the package's tests
python -P analysis/unpack_raw_inputs.py               # unpacks raw_inputs/ into raw_inputs/json/ and checks every SHA-256
PYTHONPATH=src python -P analysis/make_tables.py      # rewrites tables/ from source_data/
```

One scheduler test starts a multiprocessing forkserver, which needs a local socket. Without PyTorch the tests of the
learned policies are skipped.

## Reproducing the results

```
bash analysis/reproduce.sh
```

rebuilds `source_data/`, `tables/` and `figures/` from the raw outputs, in order, and replaces the shipped files, so
`git status` and `git diff` show anything that differs. It takes about seven hours on two cores, most of it the replay of
the county policies with the capacity scale known before the season, the ceilings under a budget held in each season
(`analysis/season_cap.py`) and the rerun of every analysis with the budget read as an upper limit
(`analysis/budget_frontier_rerun.sh`). Each script's docstring gives its own command and running time.

Three limits on byte-for-byte reproduction:

- `analysis/capacity_replay.py` writes `replay_policies.csv` and `replay_rules.csv` a row at a time as its two workers
  finish, so a rerun gives the same rows, possibly in another order.
- OpenBLAS, the linear-algebra library under NumPy, chooses its code path by processor, which can move a last printed
  digit (with `OPENBLAS_CORETYPE=Haswell`, one mean-field value in `source_data/capacity_preseason/allocation_map.csv`
  reads 609.6348 instead of 609.6347 per 1,000).
- Simulated scores replay exactly only in the reference environment: x86-64 Linux, Python 3.13.18, NumPy 2.5.1 and
  PyTorch 2.15.0 on the CPU. NumPy promises the same random stream only on the same build and machine, and on another
  processor a single floating-point edge case in one of its samplers shifts every later draw (on an arm64 Mac,
  mean-field scores and the learned policies' decisions were unchanged, but scenario-level simulated scores moved by 1
  to 17%). The two scripts that replay learned policies run by run (`hard_budget_stock_use.py`, `deployed_lottery.py`)
  compare their replay with the archived scores at a relative tolerance of 1e-6; beyond it they still write their
  results, print a warning and exit with status 3, and `reproduce.sh` finishes the rebuild and then reports them.

`reproduce.sh` does not rebuild these files, which were computed in the study's analysis notebook and are shipped as
data: `school_scenario_known_paths.csv` (the scenario-known calendar's score on each school-size path, an input of
`analysis/school_contrasts.py`), `meanfield_contrasts.csv` and `stage1_contrasts.csv` (contrasts of earlier regimes),
and the checks `search_restarts.csv`, `allocation_search_restarts.csv`, `allocation_meanfield_check.csv`,
`low_spend_rule_trace.csv`, `luck_channels_scenario17.csv`, `belief_bound_pilot_school_1000.csv`,
`belief_bound_pilot_continuation_school_1000.csv`, `stage2/rl_convergence_check.csv` and
`stage2_allocation/rl_allocation_training_check.csv`, and `school_spot_checks.csv`. `meanfield_bounds.json` and
`hidden_scenario_ceilings.json` are written by `scripts/meanfield_bounds.py` and `scripts/hidden_scenario_ceilings.py`,
which are run on their own (each script's docstring gives its command).

## Running the experiments again

Every cluster run is one script of `scripts/`, run on one node by `databricks/run_script.py` (which installs NumPy
2.5.1 and, for the learned policies, PyTorch 2.15.0) or locally with `PYTHONPATH=src`. The `made_by` column of
`raw_inputs/MANIFEST.csv` gives each run's exact command. The scenario banks are generated from fixed seeds, and the
tests check them against `src/voa/data/registered_bank_checksums.json`. On one 64-core node with 62 workers the regime
map took 2.4 hours, its refinement 2.2 hours and the allocation map 1.19 hours; the learned policies trained in 56
minutes at one site and in 1.9 hours across the ten counties.

## From the paper to the files

| Result | Files in `source_data/` | Made by |
|---|---|---|
| The ceiling, the day-14 class and the tuned rules at one site (the regime map) | `regime_map.csv`, `regime_map_equal_spend.csv`, `regime_map_estimates.npz`, `fixed_family.json`, `stage1_checks.json` | `analysis/fixed_family.py`, `analysis/stage1_maps.py` |
| The same across ten counties (the allocation map) | `allocation_map.csv`, `allocation_equal_spend.csv`, `allocation_map_estimates.npz` | `analysis/stage1_maps.py` |
| A budget held in each season: scenario-wise mean budget, strict check, spread of spend over seasons | `season_cap.csv`, `season_cap_allocation.csv`, `season_spend_quantiles.csv`, `season_cap_summary.json`, `budget_strict.csv`, `budget_strict_allocation.csv`, `budget_seasons.csv` | `analysis/season_cap.py`, `analysis/budget_strict.py` |
| The stylized model and the second-order formula against the map, and on 32 new settings | `stylized_vs_regime_map.csv`, `marginal_value_vs_regime_map.csv`, `part3/stylized_vs_new_settings.csv`, `part3/marginal_value_vs_new_settings.csv` | `analysis/stylized_model.py`, `analysis/marginal_value_check.py`, `analysis/stylized_new_settings.py` |
| Foresight: the day-14 class fitted on training scenarios; surges whose week is hidden | `part3/day14_trained_regime.csv`, `part3/day14_trained_allocation.csv`, `hidden_scenario_ceilings.json` | `analysis/day14_trained_maps.py`, `scripts/hidden_scenario_ceilings.py` |
| The school-size benchmark | `school_belief_bound_contrasts.csv`, `school_hidden_scenario_contrasts.csv`, `school_perfect_monitoring.csv`, `school_spot_checks.csv` | `analysis/school_contrasts.py`, `analysis/school_perfect_monitoring.py` |
| Learned policies as registered (Parts 1 and 2) | `stage2/`, `stage2_allocation/`; against the refined maps: `stage2_refined_sensitivity.csv`, `stage2_season_spend.csv` | `scripts/rl_compare.py`, `analysis/stage2_refined.py` |
| Fresh scenarios, frozen mixtures and controls (Part 3) | `part3/` | `scripts/fresh_compare.py`, `analysis/part3_stage1_full.py`, `analysis/fresh_support.py`, `analysis/control_no_screen.py`, `analysis/deployed_lottery.py` |
| Capacity scale known before the season | `capacity_preseason/` | `analysis/capacity_replay.py`, `analysis/capacity_corrected.py` |
| Retrained policies and a hard per-season budget (Part 4) | `part4/` | `scripts/part4_compare.py`, `analysis/hard_budget_pooled.py`, `analysis/hard_budget_common.py`, `analysis/hard_budget_paired.py`, `analysis/hard_budget_stock_use.py` |
| Every frontier read with the budget as an upper limit | `budget_frontier/` (`changes.csv`, `summary.json` and every changed file) | `analysis/budget_frontier_rerun.sh`, `analysis/budget_frontier.py` |
| Site sizes | `county_sizes.csv`, `county_sizes_provenance.md`, `county_sizes_manifest.json` | public NCES data (see the provenance note) |
| Tables and figures | `tables/`, `figures/` | `analysis/make_tables.py`, `analysis/stage1_figures.py`, `analysis/fig_stylized.py`, `analysis/stage2_figures.py` |

Comments and docstrings in the scripts cite sections, tables and appendices of a longer draft of the paper; the table
above links results to files independently of that numbering.

## Pre-registration

The comparison of learned policies was pre-registered in four parts (`docs/stage2_preregistration.md`); each part was
committed with the code that runs and compares it before its runs, and `docs/stage2_registration_record.md` records the
commits, approvals and runs. Both documents are kept here as registered. The dated history they cite (commits and pull
requests) is in the study's development repository, which is available to editors and reviewers on request. Paths in
the two documents follow the development layout: the package's folders are at the root of this repository, and the
scripts they place in the manuscript folder's `scripts/` are in `analysis/` here. The referee reports they mention are
reviews of the draft obtained before submission. Labels such as `revealed run (PR #5)` in the school-size contrast
files name pull requests of that repository.

Two run files were renamed for this repository, and a storage path recorded in their options (three occurrences) was
replaced by `<output_dir>/`: `ce2a936a-fresh_bank_scores_workers-62_rl_single-6cd3f3496a_20261211T171137Z.json` and
`part4_learned_part-capacity_registered-95edc66d96_20261212T171128Z_1.json`. No result depends on it; the sizes and
hashes in `MANIFEST.csv` and in the check files are those of the files as shipped here.

## Licence

The code is released under the MIT licence (`LICENSE`). The data, documentation, tables and figures are released under
the Creative Commons Attribution 4.0 International licence (`LICENSE-DATA.md`). The site sizes are derived from the
National Center for Education Statistics' 2019–20 Common Core of Data, a public-domain source.

## Citation

Moheb-Alizadeh, H. (2026). Estimating the gains from adaptive epidemic screening at equal testing: ceilings, rules and
learned policies. Manuscript. Code and data: https://github.com/hadi6314/adaptive-screening

`CITATION.cff` gives the same in machine-readable form.
