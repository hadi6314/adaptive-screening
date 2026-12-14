#!/usr/bin/env bash
# Rerun the analyses of analysis/reproduce.sh with every frontier read as Equation (2) defines it (the budget as an
# upper limit: voa.regimemap.FRONTIER = "budget"; third pre-submission review, 13 December 2026), in a scratch copy of the
# package under build/budget_frontier, then compare its result files with the registered ones.
#
#   bash analysis/budget_frontier_rerun.sh       (after analysis/reproduce.sh, which unpacks the raw outputs and
#                                                 replays the county policies into build/capacity_replay; about three
#                                                 hours on two cores)
#
# Writes source_data/budget_frontier/: every result file whose readings change, at its path, with changes.csv (one
# row per changed reading, registered and Equation (2) side by side) and summary.json. The registered reading stays
# the code's default: run with VOA_FRONTIER=registered (or unset), the same steps reproduce the shipped files.
set -euo pipefail
cd "$(dirname "$0")/.."
TOP=$PWD
EQ2=$TOP/build/budget_frontier
rm -rf "$EQ2"
mkdir -p "$EQ2/raw_inputs"
cp -R src scripts analysis "$EQ2"/
mkdir -p "$EQ2/source_data"
cp -R source_data/. "$EQ2/source_data"/
rm -rf "$EQ2/source_data/budget_frontier"
ln -s "$TOP/raw_inputs/json" "$EQ2/raw_inputs/json"
cd "$EQ2"
export PYTHONPATH="$PWD/src" VOA_FRONTIER=budget PYTHONHASHSEED=0
PY="python -P"
J=raw_inputs/json
RM1=$J/542831a6-regime_map_workers-62_20261205T144154Z.json
RM2=$J/b2f2ad75-regime_map_workers-62_prices-3.535534e-05-7.071068e-05-0.0001414214-0.0002828427-0.0005656854-0.001131371-0.002262742-0.004525483-0.009050967-0.01810193-0.03620387-0.07240773-0.1448155_20261208T2.json
RR1=$J/83e92105-regime_map_rules_workers-62_20261206T183339Z.json
RR2=$J/4827106f-regime_map_rules_workers-62_prices-3.535534e-05-7.071068e-05-0.0001414214-0.0002828427-0.0005656854-0.001131371-0.002262742-0.004525483-0.009050967-0.01810193-0.03620387-0.07240773-0.1448155_2026.json
AM1=$J/d79a2138-allocation_map_workers-62_20261206T202336Z.json
AM2=$J/e0fecac4-allocation_map_workers-62_prices-0.001767767-0.003535534-0.007071068-0.01414214-0.02828427-0.05656854-0.1131371-0.2262742-0.4525483-0.9050967_20261209T071024Z.json
RLS=$J/rl_map_settings-single_workers-62_20261207T175638Z.json
RLA=$J/rl_map_settings-allocation_workers-62_20261207T230456Z.json
MENU=$J/6693e4d2-allocation_menu_map_workers-62_20261210T181156Z.json
D14=$J/dfa342a3-day14_trained_workers-62_20261210T191845Z.json
CTRL=$J/rl_map_controls-calendar-volume_fresh-yes_workers-62_20261211T074956Z_1.json
DRAWS=$J/c763d577-regime_draws_workers-62_20261211T123136Z.json
FRESH=$J/ce2a936a-fresh_bank_scores_workers-62_rl_single-6cd3f3496a_20261211T171137Z.json
P4L=$J/part4_learned_part-capacity_registered-95edc66d96_20261212T171128Z_1.json
P4H=$J/part4_learned_part-hard_budget_workers-62_20261212T215242Z.json
P4C=$J/a551e067-part4_classes_part-capacity_workers-62_20261212T231948Z.json
P4B=$J/963d409d-part4_classes_part-hard_budget_workers-62_20261213T070728Z.json
REPLAY=$TOP/build/capacity_replay

$PY analysis/stage1_maps.py source_data regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 allocation_map=$AM1,$AM2 \
    known=scenario fixed=source_data/fixed_family.json
$PY analysis/season_cap.py regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 fixed=source_data/fixed_family.json workers=2
$PY analysis/stylized_model.py
$PY analysis/marginal_value_check.py
$PY scripts/rl_compare.py source_data/stage2 rl=$RLS regime_map=$RM1 regime_map_rules=$RR1 allocation_map=$AM1
$PY scripts/rl_compare.py source_data/stage2_allocation rl=$RLA regime_map=$RM1 regime_map_rules=$RR1 allocation_map=$AM1
$PY analysis/stage2_refined.py rl=$RLS,$RLA regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 allocation_map=$AM1,$AM2 \
    fixed=source_data/fixed_family.json
$PY scripts/fresh_compare.py source_data/part3 rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU \
    regime_map=$RM1,$RM2 regime_map_rules=$RR1 allocation_map=$AM1,$AM2
$PY analysis/part3_stage1_full.py source_data/part3 rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU allocation_map=$AM1,$AM2
$PY analysis/day14_trained_maps.py source_data/part3 day14=$D14 regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 \
    allocation_map=$AM1,$AM2 fixed=source_data/fixed_family.json
$PY analysis/stylized_new_settings.py source_data/part3 draws=$DRAWS regime_map=$RM1 workers=2
$PY analysis/budget_strict.py regime_map=$RM1,$RM2 regime_map_rules=$RR2,$RR1 fixed=source_data/fixed_family.json workers=2
$PY analysis/budget_strict.py allocation_map=$AM1,$AM2 workers=2
$PY analysis/fresh_support.py source_data/part3 rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU \
    regime_map=$RM1,$RM2 regime_map_rules=$RR1 allocation_map=$AM1,$AM2
$PY analysis/capacity_corrected.py "replay=$REPLAY" rl=$RLS,$RLA controls=$CTRL fresh=$FRESH menu=$MENU \
    regime_map=$RM1,$RM2 regime_map_rules=$RR1 allocation_map=$AM1,$AM2 refined_rules=$RR2,$RR1 \
    fixed=source_data/fixed_family.json
$PY scripts/part4_compare.py source_data/part4 learned=$P4L,$P4H classes=$P4C,$P4B \
    allocation_map=$AM1,$AM2 registered=$RLA boot=2000

cd "$TOP"
VOA_FRONTIER=registered PYTHONPATH="$PWD/src" python -P analysis/budget_frontier.py "eq2=$EQ2/source_data"
