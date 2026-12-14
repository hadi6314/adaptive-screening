# Stage 2 pre-registration: record of approvals, commits and runs

`stage2_preregistration.md` in this folder is the registered file as approved (the copy shipped with the 9 December
draft was the 7 December draft and has been replaced). The dates in its header are the author's local dates (UTC+03:30);
every time below is in UTC, from the commits and merges of the study's repository (GitHub `hadi6314/adaptive-screening`,
private) and from the start times in the cluster runs' file names.

| When (UTC) | What | Commit |
|---|---|---|
| 2026-12-07 10:24:07 | Part 1 (single site) of the pre-registration committed, approved before its final runs | `91bf729` |
| 2026-12-07 11:07:48 | Dated correction, before the final runs: the networks' starting weights seeded from the task's seed | `b707445` |
| 2026-12-07 14:35:37 | Pull request #11 merged: Stage 2 code with Part 1 registered | `b6cbcec` |
| 2026-12-07 17:40:34 | Pull request #12 merged: cluster notebook installs PyTorch before Python restarts (the first cluster attempt had failed in setup, training no policy) | `f5d8f2f` |
| 2026-12-07 17:56:38 | Single-site cluster run started (`rl_map_settings-single_workers-62_20261207T175638Z.json`) | |
| 2026-12-07 21:32:17 | Part 2 (allocation) of the pre-registration committed, "approved 8 December" in local time (01:02, 8 December, UTC+03:30) | `3751826` |
| 2026-12-07 22:45:12 | Pull request #13 merged: allocation code with Part 2 | `b0a86d4` |
| 2026-12-07 23:04:56 | Allocation cluster run started (`rl_map_settings-allocation_workers-62_20261207T230456Z.json`) | |
| 2026-12-08 07:31:28 | Pull request #14 merged: README with the allocation results | `0a79d47` |
| 2026-12-10 08:51:46 | Part 3 (fresh scenarios, frozen comparisons and two controls, in answer to the first referee report) committed with its code, proposed for approval | `fa161f0` |
| 2026-12-10 17:48:17 | Pull request #15 merged: Part 3 approved, with its code and the five jobs' commands | `623e93e` |
| 2026-12-10 18:11:56 | Run 1 of Part 3 started: classes on the learned menu (`allocation_menu_map_workers-62_20261210T181156Z.json`) | |
| 2026-12-10 19:18:45 | Run 2: the day-14 class fitted on training (`day14_trained_workers-62_20261210T191845Z.json`) | |
| 2026-12-11 07:49:56 | Run 3: the two controls (`rl_map_controls-calendar-volume_fresh-yes_workers-62_20261211T074956Z.json`, uploaded with the suffix `_1`) | |
| 2026-12-11 12:31:36 | Run 4: 32 new settings (`regime_draws_workers-62_20261211T123136Z.json`) | |
| 2026-12-11 17:11:37 | Run 5, last: the fresh scenarios (`fresh_bank_scores_workers-62_rl_single-Volumes-…_20261211T171137Z.json`) | |
| 2026-12-12 14:33:12 | Pull request #16 merged: the capacity scale (`voa.capacity`), whose default is the registered scale | `d06c145` |
| 2026-12-12 16:23:56 | Part 4 (the capacity scale known before the season and a hard per-season budget, in answer to the second referee report) committed with its code in four commits to 16:30:37, proposed for approval | `2219542` |
| 2026-12-12 16:43:11 | Pull request #17 merged: Part 4 approved, with its code and the four jobs' commands | `4c5322e` |
| 2026-12-12 17:11:28 | Run 1 of Part 4: county policies and controls retrained with the pre-season scale, and the registered policies replayed (`part4_learned_part-capacity_registered-Volumes-…_20261212T171128Z.json`, uploaded with the suffix `_1`) | |
| 2026-12-12 21:52:42 | Run 2: learned policies under the hard budget (`part4_learned_part-hard_budget_workers-62_20261212T215242Z.json`) | |
| 2026-12-12 23:19:48 | Run 3: county classes with the pre-season scale (`part4_classes_part-capacity_workers-62_20261212T231948Z.json`) | |
| 2026-12-13 07:07:28 | Run 4, last: classes under the hard budget (`part4_classes_part-hard_budget_workers-62_20261213T070728Z.json`) | |
| 2026-12-13 08:35:26 | The comparison's one-line fix to a check, with which it had run (deviation), committed for pull request #18 | `eaf7f6f` |
| 2026-12-13 09:43:25 | Pull request #18 merged: the comparison's fix (current `main`) | `1fd7164` |

Pilot runs, scored on the same Stage 1 test banks before each registration, informed the training budget, the prices, the
allocation design and the warm start; the registration discloses them, with their numbers, and no pilot policy was used.
The raw outputs of every run, with every trained policy's weights, are in `raw_inputs/` with their SHA-256 hashes
(`raw_inputs/MANIFEST.csv`); `code/voa_snapshot/` holds the code that trained and compared them: `main` at `1fd7164`,
the merge of pull request #18 (head `eaf7f6f`), which is `main` at `4c5322e` (Part 4, merged from pull request #17)
with the comparison's one-line fix. Part 4 added files only; `main` before it, `d06c145`, is Part 3's code (`623e93e`, whose Stage 2 code
paths are those of the runs of 7 December; Part 3 added to them) with the capacity scale of pull request #16 (head
`3510de0`), whose default reproduces every run.

Part 3's runs were checked only for completeness and failed tasks until all five had finished (every task finished:
84, 398, 312, 864 and 200); the comparison (`scripts/fresh_compare.py`, committed with Part 3) and the secondary
analyses were then run once, on 12 December. One deviation, reported in the manuscript (Appendix, "The third part"):
on Stage 1's test scenarios at the county settings' full budget, the committed script held the budget at its sample
value instead of recomputing it in each resample, and a last-digit difference between two averages left the class that
sets it unread; `scripts/part3_stage1_full.py` (manuscript folder) reads those rows as registered.

Two points of wording, raised by the second referee report (12 December) and corrected in the manuscript:
- The registration says that until all of Part 3's runs had finished, "nothing is scored on them and no result on them
  is looked at". The runs did compute their scores on the fresh banks, as the registered code does (the controls' run
  and the fresh-scenario run); none was looked at, and the outputs were checked only for completeness, until all five
  had finished.
- Secondary analysis 3 lists the training-fitted day-14 class at the four single-site Stage 2 points "also at 4, 6, 8
  and 12" tests per person. The price file committed with Part 3's code (`src/voa/data/day14_trained_prices.json`)
  fixed prices around each point's own registered spends ("4, 6, 8 or 12"), and those are the spends read.

After the runs, the second referee report found that every registered county learned policy, both controls and the
daily hotspot rules scaled the day's capacity by the season's largest daily capacity, known only when the season ends.
Pull request #16 (head `3510de0`), merged into `main` on 12 December 2026 at 14:33:12 UTC as `d06c145`, adds
`voa.capacity`, whose default keeps the registered scale; the manuscript's
`scripts/capacity_replay.py` replays those policies, frozen, with a scale known before the season, and
`scripts/capacity_corrected.py` runs the registered analyses on the replayed scores (`source_data/capacity_preseason/`).
The registered results are reported as registered, beside the replay.

Part 4, approved by merging pull request #17 at 16:43:11 UTC on 12 December, 28 minutes before its first run, answers
the second report's two remaining points: the county policies and controls retrained, and the rules retuned, with the
capacity scale known before the season; and every class fitted under a hard per-season budget. Its runs were checked
only for completeness and failed tasks until all four had finished (every task finished: 220, 57, 84 and 19; every run
recorded Part 4's fresh banks, master seed 9,000,000, and NumPy 2.5.1; run 1 recorded the registered allocation run
file's SHA-256, which matches). The comparison (`scripts/part4_compare.py`, committed with Part 4) then ran once, on
13 December. One deviation, reported in the manuscript (Section 8.8 and Appendix, "The fourth part"): the committed
script stopped, before computing any reading, at a check that records whether each retuned rule differs from the map's,
because the switched-spend rule's tuned parameters have 5 entries at some prices and 7 at others; the check now counts a
different length as a difference (pull request #18, with a test that fails on the committed check; merged on
13 December at 09:43:25 UTC as `1fd7164`), and no reading depends on it. The registered budget check raises 12 flags,
for the learned policy at 50% of capacity in three county settings (the selected policy and every seed): they are
rounding flags, since the learned runs store each scenario's mean spend over 16 replicates rounded to seven significant
digits, so a scenario whose every run used exactly its kit stock is recorded up to 1.4e-8 tests per person above it.
The outputs are in `source_data/part4/`.

After the runs, the third referee report (13 December) found that the registered analyses read each frontier at
exactly the spend, rising segments included, and not above the largest spend, where the manuscript's Equation (2)
defines the frontier with the budget as an upper limit. Nothing registered was changed. Pull request #19 adds a switch,
`VOA_FRONTIER`, whose default is the registered reading; with `VOA_FRONTIER=budget` every analysis was rerun from the
same raw outputs, resamples and seeds (`scripts/budget_frontier_rerun.sh`), and every changed reading is reported beside
the registered one (`source_data/budget_frontier/`; manuscript Sections 6.1, 6.7 and 8.6 to 8.8, Appendix Table G.27,
Appendix F). Two further additions are not registered either: Table 10's pooled ceilings read at the hard budget's own
spends, on Stage 1's test scenarios and, across counties, on Part 4's fresh scenarios (`scripts/hard_budget_pooled.py`,
`scripts/hard_budget_common.py`); and a regression test that fixes what the school-size penalty is (pull request #20). None of
these touches a registered reading. Both pull requests were merged on 13 December 2026, #20 at 18:22:54 UTC (`1340697`)
and #19 at 18:23:07 UTC (`2673e45`); `main` at `2673e45` holds the code snapshot.

After the fourth referee report (13 December), four exploratory analyses were added, none registered and none
replacing a registered reading; they read archived outputs or replay frozen policies, and no policy was trained:
paired contrasts of the pooled and hard-budget county ceilings, with the pooled ceiling refitted with the
scenario-known class mixing in common or scenario by scenario (`scripts/hard_budget_paired.py`); the 19
validation-selected learned policies of Part 4b replayed run by run on Part 4's fresh banks to record their use of the
kit stock (`scripts/hard_budget_stock_use.py`); the calendar-only control at one site with transmission uncertain to
±90% with a season without screening added to its library (`scripts/control_no_screen.py`); and single-site
lotteries fixed on Part 3's fresh banks and played on 200 new seasons per setting, drawn with master seed 10,000,000,
which no other bank uses, simulator seed 20261216 and resampling seed 20261217 (`scripts/deployed_lottery.py`).
