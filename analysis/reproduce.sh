#!/usr/bin/env bash
# Rebuild the manuscript's result tables, tables and figures from the cluster runs' raw outputs.
#
#   bash analysis/reproduce.sh            (from anywhere; about seven hours on two cores, most of it the capacity
#                                         replay, season_cap.py and the rerun with the budget as an upper limit)
#
# Needs Python 3.12 or later with NumPy 2.5.1, pandas, SciPy, matplotlib and Pillow (README.md lists the versions
# used), and LaTeX for the PDF. PyTorch 2.15.0 (CPU) is needed only for the steps that play learned policies again: the
# capacity replay, the hard-budget stock replay and the deployed lotteries; every other step compares the learned
# policies from their recorded scores.
# Outputs go to source_data/, tables/ and figures/, replacing the shipped files; compare them with git or a copy. The
# replay's copies of the run files go to build/capacity_replay/ (about 250 MB).
# Not rebuilt here (made in the study's analysis notebook, listed in README.md): the scenario-known calendar's scores on
# each school-size path (shipped as source_data/school_scenario_known_paths.csv), the exploratory checks and the
# earlier-regime contrasts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="python -P"
# The two replays added after the fourth review exit with status 3 when they finish but their replay of the archived
# scores differs by more than the tolerance (a relative 1e-6), as it can outside the reference environment
# (README.md); the rebuild then carries on and reports them at the end.
FLAGGED=""
replayed() {
  local status=0
  $PY "$@" || status=$?
  if [ "$status" -eq 3 ]; then FLAGGED="$FLAGGED $(basename "$1")"; elif [ "$status" -ne 0 ]; then exit "$status"; fi
}

$PY analysis/unpack_raw_inputs.py                       # raw_inputs/json/, checked against raw_inputs/MANIFEST.csv
J=raw_inputs/json
RM1=$J/542831a6-regime_map_workers-62_20261205T144154Z.json
RM2=$J/b2f2ad75-regime_map_workers-62_prices-3.535534e-05-7.071068e-05-0.0001414214-0.0002828427-0.0005656854-0.001131371-0.002262742-0.004525483-0.009050967-0.01810193-0.03620387-0.07240773-0.1448155_20261208T2.json
RR1=$J/83e92105-regime_map_rules_workers-62_20261206T183339Z.json
RR2=$J/4827106f-regime_map_rules_workers-62_prices-3.535534e-05-7.071068e-05-0.0001414214-0.0002828427-0.0005656854-0.001131371-0.002262742-0.004525483-0.009050967-0.01810193-0.03620387-0.07240773-0.1448155_2026.json
AM1=$J/d79a2138-allocation_map_workers-62_20261206T202336Z.json
AM2=$J/e0fecac4-allocation_map_workers-62_prices-0.001767767-0.003535534-0.007071068-0.01414214-0.02828427-0.05656854-0.1131371-0.2262742-0.4525483-0.9050967_20261209T071024Z.json
RLS=$J/rl_map_settings-single_workers-62_20261207T175638Z.json
RLA=$J/rl_map_settings-allocation_workers-62_20261207T230456Z.json

# Stage 1: the fixed class completed by the nested family, then the two maps (Sections 6.2, 8.1-8.5, 8.7)
$PY analysis/fixed_family.py regime_map=$RM1,$RM2 workers=2
$PY analysis/stage1_maps.py source_data regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 allocation_map=$AM1,$AM2 \
    known=scenario fixed=source_data/fixed_family.json
# the ceiling with a per-season cap and the spread of spend over seasons (Sections 6.2 and 8.1)
$PY analysis/season_cap.py regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 fixed=source_data/fixed_family.json workers=2
# the stylized model and the second-order formula against the map (Sections 5 and 8.2, Appendix C)
$PY analysis/stylized_model.py
$PY analysis/marginal_value_check.py
# Stage 2 as registered: every class from the first runs, at doubling prices, with common mixing (Section 8.6)
$PY scripts/rl_compare.py source_data/stage2 rl=$RLS regime_map=$RM1 regime_map_rules=$RR1 allocation_map=$AM1
$PY scripts/rl_compare.py source_data/stage2_allocation rl=$RLA regime_map=$RM1 regime_map_rules=$RR1 allocation_map=$AM1
# Stage 2 against the refined classes, paired by scenario (sensitivity analysis, Section 8.6)
$PY analysis/stage2_refined.py rl=$RLS,$RLA regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 allocation_map=$AM1,$AM2 \
    fixed=source_data/fixed_family.json
# Part 3 of the registration (Sections 6.6, 8.3, 8.7; Appendix): the registered comparison on the fresh scenarios, run
# once as committed with Part 3, then the full-budget rows on Stage 1's test banks read as registered (the reported
# deviation), the day-14 class fitted on training on both maps, and the stylized model on the 32 new settings
MENU=$J/6693e4d2-allocation_menu_map_workers-62_20261210T181156Z.json
D14=$J/dfa342a3-day14_trained_workers-62_20261210T191845Z.json
CTRL=$J/rl_map_controls-calendar-volume_fresh-yes_workers-62_20261211T074956Z_1.json
DRAWS=$J/c763d577-regime_draws_workers-62_20261211T123136Z.json
FRESH=$J/ce2a936a-fresh_bank_scores_workers-62_rl_single-6cd3f3496a_20261211T171137Z.json
$PY scripts/fresh_compare.py source_data/part3 rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU \
    regime_map=$RM1,$RM2 regime_map_rules=$RR1 allocation_map=$AM1,$AM2
$PY analysis/part3_stage1_full.py source_data/part3 rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU allocation_map=$AM1,$AM2
$PY analysis/day14_trained_maps.py source_data/part3 day14=$D14 regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 \
    allocation_map=$AM1,$AM2 fixed=source_data/fixed_family.json
$PY analysis/stylized_new_settings.py source_data/part3 draws=$DRAWS regime_map=$RM1 workers=2
# The second pre-submission review (Sections 6.2, 8.1, 8.5, 8.7 and 8.8, the budget table and three appendix tables):
# the budget held strictly in each season, and season by season in the simulator; the fresh mixtures' spend support and
# the county price-grid and menu decomposition; the county learned policies, controls and daily rules replayed, frozen,
# with the capacity scale known before the season (voa.capacity), and the registered analyses on the replayed scores
$PY analysis/budget_strict.py regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 fixed=source_data/fixed_family.json workers=2
$PY analysis/budget_strict.py regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 fixed=source_data/fixed_family.json \
    part=seasons workers=2
$PY analysis/budget_strict.py allocation_map=$AM1,$AM2 workers=2
$PY analysis/fresh_support.py source_data/part3 rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU \
    regime_map=$RM1,$RM2 regime_map_rules=$RR1 allocation_map=$AM1,$AM2
REPLAY=build/capacity_replay
$PY analysis/capacity_replay.py $REPLAY rl=$RLA controls=$CTRL fresh=$FRESH allocation_map=$AM1,$AM2 workers=2
$PY analysis/capacity_corrected.py replay=$REPLAY rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU \
    regime_map=$RM1,$RM2 regime_map_rules=$RR1 allocation_map=$AM1,$AM2 refined_rules=$RR2,$RR1 \
    fixed=source_data/fixed_family.json
# Part 4 of the registration (Sections 6.6 and 8.8, Table 10, Appendix Table G.26): the four runs read once by the
# comparison committed with Part 4, with its one-line fix to a check (Appendix F)
P4L=$J/part4_learned_part-capacity_registered-95edc66d96_20261212T171128Z_1.json
P4H=$J/part4_learned_part-hard_budget_workers-62_20261212T215242Z.json
P4C=$J/a551e067-part4_classes_part-capacity_workers-62_20261212T231948Z.json
P4B=$J/963d409d-part4_classes_part-hard_budget_workers-62_20261213T070728Z.json
$PY scripts/part4_compare.py source_data/part4 learned=$P4L,$P4H classes=$P4C,$P4B \
    allocation_map=$AM1,$AM2 registered=$RLA boot=2000
# the school-size contrasts and the Stage 2 figures, first made in the analysis notebook
$PY analysis/school_contrasts.py belief=$J/e235cdb2-belief_bounds_school_1000_workers-62_20261204T070018Z.json,$J/92b2ed8b-belief_bounds_school_1000_wide_surge_workers-62_20261204T095517Z.json \
    hidden=$J/3006d1e4-hidden_belief_bounds_school_1000_workers-62_revealed--1_20261204T192023Z.json,$J/7847eafd-hidden_belief_bounds_school_1000_wide_surge_hide-level_workers-62_paths_per_task-1_checkpoint-8_20261204T211526Z.json,$J/5c0172fc-hidden_belief_bounds_school_1000_wide_surge_hide-week_workers-62_paths_per_task-1_checkpoint-8_20261204T230529Z.json
$PY analysis/stage2_figures.py rl_single=$RLS rl_allocation=$RLA regime_map=$RM1 regime_map_rules=$RR1 allocation_map=$AM1
# perfect monitoring at school size (Table 3's note)
$PY analysis/school_perfect_monitoring.py
# The third pre-submission review (Sections 6.1, 6.7 and 8.6 to 8.8; Tables 9 to 11, Appendix Tables G.26 and G.27): the
# pooled ceilings at the hard budget's own spends, on Stage 1's test scenarios and on Part 4's fresh scenarios, and
# every analysis above rerun with the budget read as an upper limit (Equation (2)) in build/budget_frontier, compared
# with the registered readings in source_data/budget_frontier
$PY analysis/hard_budget_pooled.py allocation_map=$AM1,$AM2
$PY analysis/hard_budget_common.py classes=$P4C allocation_map=$AM1,$AM2
bash analysis/budget_frontier_rerun.sh
# The fourth pre-submission review (Sections 8.7 and 8.8; Table 10, Appendix Tables G.28 and G.29), exploratory: the pooled and
# hard-budget county ceilings resampled together, with the oracle's mixing refitted; the hard-budget learned policies
# replayed run by run (PyTorch); the calendar-only control with a season without screening; single-site lotteries
# fixed on Part 3's fresh banks and played on new seasons (PyTorch)
$PY analysis/hard_budget_paired.py classes=$P4C hard=$P4B allocation_map=$AM1,$AM2
replayed analysis/hard_budget_stock_use.py learned=$P4H
$PY analysis/control_no_screen.py rl=$RLS controls=$CTRL fresh=$FRESH regime_map=$RM1,$RM2 regime_map_rules=$RR1
replayed analysis/deployed_lottery.py rl=$RLS fresh=$FRESH regime_map=$RM1,$RM2 regime_map_rules=$RR1
# tables and figures
$PY analysis/make_tables.py
$PY analysis/stage1_figures.py figures
$PY analysis/fig_stylized.py figures
if [ -n "$FLAGGED" ]; then
  echo "Rebuilt, but these replays differ from the archived scores by more than the tolerance:$FLAGGED" >&2
  echo "Scenario scores replay exactly only in the reference environment (README.md)." >&2
  exit 3
fi
