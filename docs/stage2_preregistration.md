# Stage 2 pre-registration: learned policies where adapting pays

*Part 1, single site: approved by the author on 7 December 2026, before its final runs, and committed with the code that trains and scores the policies (`src/voa/rl/`, `scripts/rl_map.py`, `scripts/rl_compare.py`). Any later change is reported in the Stage 2 report as a deviation, with its reason.*

*Correction, 7 December 2026, after the approval and before the final runs: the networks' starting weights were drawn before the task's seed was set, and PyTorch seeds each new process at random, so a task could not be rerun to the same policy, as "Stopping and deviations" below requires. The starting weights now come from the task's seed (`voa.rl.tasks.rl_task`), with a test that a task run twice gives the same policy. Nothing else changed.*

*Part 2, allocation: the amendment "Part 2: allocation" below, proposed on 7 December 2026 and approved by the author on 8 December 2026, before its runs, and committed with the code that trains its policies. Part 1's final runs had been completed and compared when it was approved; they did not change it.*

*Part 3, fresh scenarios and controls: the amendment "Part 3" below, proposed on 10 December 2026 in answer to the first referee report, with the code that runs and compares it. It takes effect when the author approves it, before any of its runs; merging the pull request that carries it records the approval. Parts 1 and 2 had been run, compared and written up when it was proposed; their registered results stand as they are.*

*Part 4, the capacity scale and a hard per-season budget: the amendment "Part 4" below, proposed on 12 December 2026 in answer to the second referee report, with the code that runs and compares it. It takes effect when the author approves it, before any of its runs; merging the pull request that carries it records the approval. Parts 1 to 3 had been run, compared and written up when it was proposed, and so had the second report's replay of the registered county policies with the capacity scale known before the season; their registered results stand as they are.*

## Question

Stage 1 measured, on fixed banks of test scenarios, how many infections screening could avert by adapting to its own reports. The ceiling compares calendars or schedules chosen with the scenario known in advance against the best fixed calendar or schedule, at equal average spend. Stage 1 also measured how much of the ceiling tuned threshold rules capture. In the settings below the ceiling is material, and the rules capture little of it or do worse than the fixed policy. Stage 2 asks how much of the ceiling a policy learned from the same reports captures there.

## Settings

**Part 1.** Single site, 178,793 people (Stage 1 regime-map points; 100 test scenarios each). Stage 1's ceiling and the re-tuned rule's gain over the fixed calendar, per 1,000 people, in the simulator at the primary spends:

| Setting | Stage 1 point | Primary spends (tests per person per season) | Ceiling | Re-tuned rule's gain |
|---|---|---|---|---|
| base | p000 | 4, 6, 8 | 55.7, 20.2, 10.7 | −86.3, −46.9, −2.4 |
| turnaround4: results after 4 days | p028 | 8, 12, 16 | 123.3, 61.5, 33.1 | +7.6, −8.1, −8.2 |
| sensitivity05: test sensitivity 0.5 | p029 | 4, 6, 8 | 120.7, 85.6, 57.8 | −39.9, −47.0, −17.2 |
| spread09: transmission ±90% (control) | p011 | 6, 8 | 201.8, 125.7 | +110.1, +99.9 |

Base is also read at 16 tests, where the ceiling is small (1.7 per 1,000) and the rule falls behind (−0.3): a check, not a primary comparison. spread09 is the control: there the re-tuned rule captures 55% and 80% of the ceiling, so a learned policy should do at least as well. It is also read at 16 tests.

**Part 2** (registered by the amendment below). Allocation, ten counties, 361,144 people (Stage 1 allocation settings; 100 test scenarios each), at 50% of the season's capacity and at the full budget, with 25% and 75% of capacity also reported:

| Setting | Stage 1 setting | Budget | Ceiling at 50% / full | Tuned switching rule's gain at 50% / full |
|---|---|---|---|---|
| independent_half | a00 | half the registered (0.99 tests per person) | 34.5 / 49.4 | +0.6 / +3.6 |
| sparse_half | a03 | half the registered | 75.0 / 70.0 | −19.8 / +2.3 |
| wave: travelling wave | a10 | registered (1.98) | 49.0 / 18.5 | −58.9 / −44.5 |
| sync: synchronized | a13 | registered | 47.9 / 7.2 | −21.6 / −8.4 |

## Policies compared

- **Learned (new).** A recurrent actor-critic trained by PPO for each setting, price per test and seed (below).
- **Stage 1's classes, unchanged**, on the same test scenarios with the same simulator streams and 16 replicates per scenario:
  - *fixed*: one calendar for every season;
  - *known*: one calendar per test scenario, chosen with the scenario known (the ceiling);
  - *day-14*: one calendar common to all scenarios for 14 days, then one per scenario;
  - *rule*: the threshold rule of Stage 1's headline, re-tuned over the extended family. Stage 1's original threshold grid is reported as secondary.

## What the learned policy sees and does

- **Sees** each morning only what an operator would have: its results as they arrive (volume, positives, positivity, whether a result came in), confirmations due, the past week's positivity and confirmations, the last positivity and how old it is, its own tests and the gap since its last screen, and the day, operating days left, capacity and kits.
- **Does not see** roster counts (the legacy roster reveals silent recoveries), any latent epidemic state, or the scenario's parameters, except in the oracle check below.
- **Does:** on each operating day, decides whether to screen the whole roster, through a distribution over gaps between screens (1–30 operating days, or never). It screens once the operating days since its last screen reach the gap. A fixed gap of g operating days reproduces the calendar that screens every g-th operating day, so every record of the policy is a calendar, and the scenario-known calendars bound it.
- **Critic** (training only): also sees the scenario's parameters: weekly transmission and importation, and the initial exposed and infectious shares.
- **Reward:** −(infections + price × tests) each day, per person; no discounting.

## Training

- **Data:** fresh seasons drawn from each setting's design at every iteration (master seeds from 7,000,000 upward, distinct from Stage 1's banks). Checkpoints are chosen on a validation bank of 200 fresh seasons (master seed 6,000,000), the same for every run of a setting. The test bank is used once, to score the final policies.
- **PPO:** 512 seasons per iteration, 500 iterations; 4 epochs over minibatches of 128 seasons; learning rate 3 × 10⁻⁴ (Adam); clip 0.2; GAE λ 0.95; value-loss weight 0.5; entropy weight from 0.01 down to 0.001; gradient-norm clip 0.5; no further epoch after one whose average KL divergence from the collecting policy exceeds 0.03; recurrent networks with 64 hidden units. Returns are scaled by the spread of the first batch's returns.
- **Checkpoint:** the iteration with the lowest priced loss on the validation bank (4 replicates per scenario), checked every 10 iterations, including iteration 0, the initial policy (screening every 5th operating day).
- **Prices per test** (Stage 1's prices, whose policies bracket the spends compared; doubling): base 0.0008–0.1024 (8 prices); turnaround4 0.0016–0.0512 (6); sensitivity05 0.0016–0.1024 (7); spread09 0.0004–0.0256 (7).
- **Seeds:** 0, 1 and 2 at every setting and price: 84 policies, plus 9 for the oracle check. A seed sets the network's starting weights, its training seasons and its sampled actions.
- **Software:** NumPy 2.5.1, PyTorch 2.15.0 (CPU), one thread per run. The registered budget is `voa.rl.tasks.BUDGET["cadence"]`; the run is `scripts/rl_map.py OUT.json settings=single`.

## Primary comparison

1. **The learned class.** At each setting and price, the policy is the seed with the lowest priced loss on the validation bank, scored after training with 16 replicates per scenario (ties: the lowest seed). The test bank plays no part in this choice.
2. **Equal spend.** Each class's frontier is the lower convex hull of its policies' average (tests, infections) points on the test bank. At a spend between two frontier points the class mixes those two policies across seasons. Every class, the learned one included, is read at the primary spends.
3. **Quantities**, per 1,000 people, at each primary spend:
   - the learned policy's gain over the fixed class (infections averted);
   - its share of the ceiling (that gain over the known class's);
   - its lead over the tuned rule, and over the day-14 class.
4. **Uncertainty.** 95% intervals from 2,000 resamples of the 100 test scenarios (seed 20261207), the same resample for every class, with every frontier recomputed in each resample (Stage 1's method). Where fewer than 95% of resamples reach a spend, the estimate has no interval and counts as neither ahead nor behind; where a frontier does not reach the spend at all, that comparison is reported as not made.
5. **Wording.** *Ahead* or *behind* when the 95% interval of a difference lies above or below zero; otherwise *no clear difference*. All primary comparisons are reported, whatever their sign; there is no correction for multiple comparisons. The intervals cover the test scenarios, not training: spread across seeds is reported separately.

The comparison is `scripts/rl_compare.py` as committed with this file (tested on synthetic files with known answers).

## Secondary analyses

- The learned class per seed (each seed's own policies at every price), at the same spends: how much training luck moves the result.
- Base at 16 tests and spread09 at 16 tests; the original threshold grid.
- **Oracle check:** policies whose actor also sees the scenario's parameters, trained the same way at base 0.0016 and 0.0128 and turnaround4 0.0064 (seeds 0–2; the validation-selected seed). Each is read at its own spend against the frontiers there, beside the plain policy trained at the same price. If an oracle policy captures less than 80% of the ceiling at its spend, the plain policy's shortfall there is read as at least partly a limit of training, not only of what the reports reveal.
- `rl_map.csv`: every policy's validation and test results, and Stage 1's classes at the same price.

## Stopping and deviations

- A task that fails is rerun unchanged (training is deterministic given its seed). Tasks that cannot be run are reported as missing, and the comparisons that need them are not made.
- If PPO stalls in a setting (the learned policy is behind the fixed class at every primary spend), an evolution-strategies search over the same networks may be tried afterwards. It would be reported as exploratory, outside the pre-registered comparison.
- Nothing else about training, selection or comparison changes after the final runs start.

## Pilot, disclosed

Before this registration, a pilot trained policies in the cloud workspace and scored them on the test banks, so some numbers of the final comparison have been seen in preliminary form, at fewer iterations. Pilot policies are not used: every final policy is trained from scratch.

- **Single site** (seed 0 unless stated): base at 0.0016 and 0.0008 per test, seeds 0 and 1, 250 iterations; base at 0.0512, 500 iterations; the oracle at base 0.0016, 250 iterations; spread09 at 0.0128, 250 iterations. The best checkpoint came at or near the 250th (last) iteration in three of the four runs at 0.0008 and 0.0016 per test (the fourth at the 60th) and in the control, and at the 100th of 500 at 0.0512; hence 500 iterations. At its own spend, every single-site policy was ahead of the fixed calendar and of the re-tuned rule; the oracle captured 68% of the ceiling at base 0.0016.
- **Allocation:** the independent (half budget) and travelling-wave settings at 0.04 per test. The first design (a level per county, capped together at the capacity) could not learn the spend: while the other counties asked for more than the capacity, no one county's choice changed it. The second design (spend plus county tilts, weekly steps) learns in the travelling wave, slowly; at 150 iterations the independent setting had not left its initial policy. After 500 iterations it was level with Stage 1's tuned rule in the independent setting, and in the travelling wave ahead of that rule but behind the fixed schedule.

The pilot set the training budget, the prices (which bracket the registered spends) and the allocation design. It did not choose the settings, spends, classes or statistics: those follow Stage 1's results and methods and the approved plan.

## Part 2: allocation (amendment of 7 December 2026)

Part 2 follows Part 1 in everything not stated here.

**Settings and spends.** The four allocation settings of the table above (Stage 1's allocation map, cluster run of 6 December; 100 test scenarios each), each read at 50% of the season's capacity and at the full budget (the largest spend every class reaches). 25% and 75% of capacity are reported as secondary.

**Stage 1's classes**, on the same test scenarios with the same simulator streams and 16 replicates per scenario:
- *fixed*: one weekly county schedule for every season;
- *known*: one schedule per test scenario, chosen with the scenario known (the ceiling);
- *day-14*: one schedule common to all scenarios for 14 days, then one per scenario;
- *rule*: the tuned hotspot rule with a spend switched on the region's reported positivity (Stage 1's headline rule). The hotspot rule with a fixed daily spend is reported as secondary.

**What the learned policy sees and does.**
- **Sees**, for every county, the records listed for Part 1 (its results as they arrive, positivity, confirmations, its own tests and the gaps between them), their mean over the ten counties, the day, operating days, capacity and kits, and which county it is (a one-hot code). In the registered design a county's seasonal timing is set by its place in the list, the same in every season, and Stage 1's fixed schedules use it; the network, whose weights the counties share, can only use it if it knows which county is which.
- **Does:** at the start of each week, chooses the share of each operating day's capacity to spend (0, ⅛, ¼, ½, ¾ or all of it) and a tilt for every county (0, ¼, ½, 1, 2, 4 or 8), held for the week. The spend is shared in proportion to tilt × population and turned into tests as Stage 1's schedules turn their asks into tests. Every record of the policy is a weekly county schedule, so the scenario-known schedules bound it, up to their grid of levels.
- **Critic and reward** as in Part 1, with the reward summed over each week (the network steps once a week).

**Training.**
- **Warm start.** Before PPO, the network imitates Stage 1's fixed schedule at the task's price, which Stage 1 fitted on its training scenarios (`src/voa/data/stage1_fixed_schedules.json`, copied from the cluster run's output with its SHA-256). Each week of the schedule is mapped to the nearest actions (`voa.rl.warmstart.schedule_actions`); in the pilot settings at 0.04 per test, playing them raises the priced loss on the validation bank by 0.1 and 0.6 per 1,000 people over the schedule's own. The actor is fitted to those actions by cross-entropy with label smoothing 0.12 (about 0.9 on each demonstrated action, so that PPO explores near the schedule), and the critic to their returns: 1,500 Adam steps (learning rate 10⁻³) on 256 demonstration seasons drawn for this purpose. The checkpoint at iteration 0 is the imitating policy.
- **PPO** as in Part 1, except 256 seasons per iteration and 1,000 iterations. In the pilot the best checkpoint came at the 490th and the 500th of 500 iterations, and Part 1's budget doubled the pilot's in the same case.
- **Prices per test:** independent_half and sparse_half 0.02–0.64 (6 prices); wave and sync 0.01–0.32 (6).
- **Seeds:** 0, 1 and 2: 72 policies, plus 6 for the oracle check (independent_half and wave at 0.04, seeds 0–2).
- **Software** as in Part 1. The budget is `voa.rl.tasks.BUDGET["allocation"]`; the run is `scripts/rl_map.py OUT.json settings=allocation`.

**Primary comparison, secondary analyses, stopping and deviations** as in Part 1, at the spends above. The oracle policies are read at their own spends, with the same 80% rule.

**Pilot, disclosed** (seed 0, 0.04 per test, 500 iterations of 256 seasons, in the independent setting at half budget and the travelling wave; test bank at the policy's own spend, 95% intervals over the test scenarios):
- *First design*, a level per county capped together at the capacity: could not learn the spend.
- *Second design*, the spend and tilts above, without the county code: in the travelling wave, 15.7 (6.8 to 26.4) infections per 1,000 behind the fixed schedule and 36.2 ahead of the rule; in the independent setting, 1.8 (−0.8 to 4.5) ahead of the rule.
- *With the county code:* in the travelling wave, 1.5 (−4.9 to 8.2) ahead of the fixed schedule, 5% of the ceiling; in the independent setting, 3.1 (−1.3 to 7.4) ahead of the fixed schedule and 1.0 (−1.2 to 3.2) behind the rule.
- *With the warm start, label smoothing 0.5* (stopped at about 190 iterations): the sampled policy changed several counties' tilts in most weeks, and the greedy policy lost the schedule in the independent setting, going back to the population shares of the default start (validation loss 553 per 1,000, against 542 for the fixed schedule).
- *With the warm start, label smoothing 0.12* (the design above, at 500 iterations): in the travelling wave, 8.6 (6.6 to 11.1) ahead of the fixed schedule, 57.3 (47.5 to 67.6) ahead of the rule, 30% (25 to 38%) of the ceiling; in the independent setting, 10.1 ahead of the fixed schedule (no interval: in more than 5% of resamples the fixed frontier does not reach the policy's spend, the full budget), 6.5 (4.4 to 8.7) ahead of the rule, about 20% of the ceiling.

The pilot chose the county code, the warm start, its smoothing and the budget, by validation loss at these two settings and one price; its test-bank numbers above have been seen. It did not choose the settings, spends, classes or statistics.

## Part 3: fresh scenarios, frozen comparisons and two controls (amendment of 10 December 2026)

Part 3 follows Parts 1 and 2 in everything not stated here. It answers two questions of the first referee report about the registered comparison:

- **Held out from what?** Every class was scored on Stage 1's test banks. The scenario-known and day-14 classes were searched on them, the pilots were scored on them, and each frontier mixed two prices' policies with weights read from them. Part 3 scores every class again on fresh scenarios that nothing has touched, with each mixture fixed beforehand.
- **Design or information?** A policy trained by PPO might beat the fixed class with a better calendar or schedule found without using reports, and on a full-roster screen it can read the season from its own test volumes, since the number tested is the eligible roster. Part 3 trains two controls that see less.

It also registers four secondary analyses that the report asked for: the day-14 class with its first two weeks fitted on training scenarios, the county classes on the learned policies' own weekly menu, the controls on Stage 1's test banks, and the stylized model on new settings.

**Fresh test banks.** For each of the eight Stage 2 settings, 100 seasons drawn from the setting's design as its other banks are drawn (same days, operating days and populations), from master seed 8,000,000. No earlier bank uses it: Stage 1's banks have their own seeds, the training seasons start at 7,000,000 and the validation banks at 6,000,000 (`voa.freshbank`). Every class is simulated on them with the same random numbers (seed 20261211), with 16 replicates per scenario. Until all of Part 3's runs have finished, nothing is scored on them and no result on them is looked at.

**The classes on the fresh banks.** Each class keeps everything that was fitted elsewhere:
- *fixed*, and the *tuned rules* (one site: the threshold rule re-tuned over the extended family; counties: the hotspot rules with switched and with fixed spend): refitted on Stage 1's training banks with the maps' code, seeds and settings, which reproduces the maps' calendars, schedules and rule parameters. The comparison checks that they are identical; any difference is a deviation.
- *known*: one calendar or schedule per fresh scenario, searched on that scenario as Stage 1 searched its test scenarios. The ceiling belongs to the scenarios.
- *day-14*: its common first two weeks fitted on Stage 1's 200 training scenarios rather than on test scenarios (`voa.regimemap.learn14_root`, `voa.allocmap.learn14_prefix`), then one calendar or schedule per fresh scenario.
- *learned*: the registered policies, as trained, played greedily.
- *calendar-only* and *volume-only*: the controls below.

They are scored at the prices of the registered comparison: 14 single-site and 11 county prices (doubling) for Stage 1's classes, and the registered prices for the learned policies. The fresh-bank job also scores Stage 1's classes at the maps' half-step prices (27 and 21 prices in all), for a secondary analysis.

**Controls.** Two classes trained exactly as the registered learned policies: same settings, prices, seeds (0, 1 and 2), budget, warm start (counties), checkpoint choice and choice of one seed per price on the validation bank. Only what the actor sees differs. The critic, used only in training, sees what it saw before.
- *Calendar-only* sees the date, whether the day is an operating day, the season's progress, the operating days left and the day's capacity. For each site it sees whether results came back yesterday and in the past week, how long ago they last did, the days and operating days since its own last screen, and the site's population share; in the county settings it also sees the county code. All of this follows from the calendar and the actor's own orders, and none of it depends on the epidemic (county capacities vary between seasons, independently of it). At one site, where the capacity is the same in every season, its greedy play is one calendar for every season: a fixed policy found by training rather than by Stage 1's search.
- *Volume-only* sees the same, plus the number of results that came back (per site), its own tests so far (per site and in total) and the kits left. On a full-roster screen the number tested is the eligible roster, which falls as positives are isolated, so the volumes carry part of what the reports carry.
- Neither sees positives, positivity or confirmations. The feature lists are `voa.rl.features.CALENDAR_SITE`, `CALENDAR_GLOBAL`, `VOLUME_SITE` and `VOLUME_GLOBAL`.
- The run is `scripts/rl_map.py OUT.json controls=calendar,volume fresh=yes`: 156 policies per control, 312 in all. Each is scored on Stage 1's test bank, as the registered policies were, and on the fresh bank.

**Mixtures fixed in advance.** At a spend b, a class's frontier on Stage 1's test bank is the registered one: the lower convex hull of its policies' averages over the 100 test scenarios. It mixes two of the class's policies, with weight φ on the second, and the slope of that segment is the class's local price there. Both are read on Stage 1's test bank, before anything is scored on the fresh bank (`voa.rl.frozen`). On the fresh bank, the class plays the same two policies with the same weight. Its average spend T there differs from b by sampling, so its infections are moved to b along that segment: I_b = I + slope × (b − T). Where b is a frontier point, the class plays that policy alone, with the slope of the segment below it (above it, at the first point). The county settings' full budget is the registered value: the largest spend that every registered class reached on Stage 1's test bank. A class whose frontier there does not reach b is not compared at b.

Read on Stage 1's test bank, this gives the registered estimates. On the fresh bank no frontier is fitted, so nothing is chosen on the scenarios that score the classes.

**Primary comparison**, on the fresh banks, at the 19 registered primary spends: base at 4, 6 and 8 tests per person; turnaround4 at 8, 12 and 16; sensitivity05 at 4, 6 and 8; spread09 at 6 and 8; and each county setting at 50% of capacity and at the full budget. At each spend:
1. the learned class's gain over the fixed class, in infections per 1,000 people (the registered quantity);
2. its share of the ceiling (that gain divided by the known class's);
3. its lead over the calendar-only control, per 1,000;
4. its lead over the volume-only control, per 1,000.

95% intervals come from 2,000 resamples of the 100 fresh scenarios (seed 20261213). The same resample serves every class, and the mixtures, slopes and spends are held fixed. The three differences are worded as in Part 1: *ahead* or *behind* when the 95% interval lies above or below zero, otherwise *no clear difference*. All 76 readings are reported, whatever their sign, with no correction for multiple comparisons. As before, the intervals cover the test scenarios, not training; the seeds' spread is reported separately.

**Reading the controls** (fixed now; at each primary spend):
- The learned policy's advantage is credited to *information* only where it is ahead of both the fixed class and the calendar-only control.
- It is credited to *the reports' contents* (positives, positivity, confirmations) beyond the policy's own volumes only where it is also ahead of the volume-only control.
- Where it is ahead of the fixed class but not clearly ahead of the calendar-only control, its advantage is not shown to need information. A calendar or schedule that training found and Stage 1's search did not, or the action menu, could explain it; the calendar-only control's own gain over the fixed class (secondary) indicates which.
- Where it is ahead of the calendar-only control but not of the volume-only control, what it uses is available from its own test volumes, which a programme that screens its whole roster records. The text will say so rather than credit the reports.
- The count of each outcome over the 19 spends is reported beside the list. Settings are not pooled.

**Secondary analyses**
1. *On the fresh banks*, read as above: the learned class's lead over the tuned rule and over the day-14 class; each control's gain over the fixed class and share of the ceiling; the learned class and each control per training seed (each seed's own policies, with mixtures from that seed's frontier on Stage 1's test bank); and Stage 1's fixed and known classes over the maps' 27 and 21 prices (the refined grid), with the learned class's share of that ceiling. The day-14 class uses the registered day-14 class's mixtures: the same two prices, weight and slope.
2. *On Stage 1's test banks*, read as registered (every frontier recomputed in each resample): the controls beside the registered classes, at the registered spends.
3. *The day-14 class with its first two weeks fitted on the training bank*, on the maps (`scripts/day14_trained.py`): at every regime-map point at 16 tests per person (and at the four Stage 2 points also at 4, 6, 8 and 12), and at every allocation setting at the full budget (and at the four Stage 2 settings also at 25, 50 and 75% of capacity). Its prices bracket those spends on the maps' day-14 frontiers (`src/voa/data/day14_trained_prices.json`). It is read on Stage 1's test banks as the maps read their day-14 class (the manuscript's replication script `stage1_maps.py`) and reported beside it: its gain over the fixed class, its share of the ceiling, and what fitting the first two weeks on training rather than on test scenarios costs. It is not read where its frontier does not reach a spend.
4. *The county classes on the learned policies' menu* (`scripts/allocation_menu_map.py`): at the four Stage 2 county settings and the allocation map's 21 prices, the fixed schedule, the scenario-known schedules, the day-14 schedules (first two weeks fitted in sample and on training) and a weekly hotspot rule on the menu (fixed and switched spend, tuned on the training bank). They are read on Stage 1's test banks as the registered comparison reads Stage 1's classes, and on the fresh banks as above. Reported: the learned policies' gains as shares of the menu's own ceiling (the same actions), beside the registered ratios to the map's ceiling; what the menu costs a fixed schedule; and the weekly rule beside the daily one.
5. *The stylized model on new settings* (`scripts/regime_draws.py`): 32 settings drawn by Latin hypercube within the regime map's ranges (`voa.regimemap.random_points`, seed 20261212). Transmission centre 0.16–0.40 and spread 0–0.9; importation surges in about 60% of settings, 2.5- to 30-fold, in 25–100% of seasons, starting within windows of 1–11 weeks; turnaround 0–4 days; sensitivity 0.5–0.95. Each has 200 training and 100 test scenarios. At the map's 27 prices it gets the map's fixed, scenario-known and day-14 calendars, in mean field, found as the map finds them. Their ceilings are read at the map's nine spends (4 to 40 tests per person) as the published map reads its mean-field ceilings (the manuscript's `stage1_maps.py`, with the nested family of its `fixed_family.py`). They are compared with the stylized ceiling, with κ frozen at the map's calibration (1.999; the manuscript's `stylized_model.py`, unchanged), on its domain (no scenario's R at or above 0.95 at the fixed intensity, and both ceilings positive). They are also compared with the full model's second-order estimate (the manuscript's `marginal_value_check.py`, half-window 0.25 b), on its domain (implied reallocation at most the spend). Reported beside the same quantities on the map, overall and with and without surges: how many points fall in each domain, the ceilings outside it, rank correlations, median ratios with interquartile ranges, and absolute errors (median, 90th percentile, largest). No threshold is set; the text will compare the new settings' numbers with the map's.

**Runs, stopping and deviations.**
- Five jobs, with Parts 1 and 2's software (NumPy 2.5.1; PyTorch 2.15.0 for the learned policies; one thread per task): `scripts/allocation_menu_map.py`, `scripts/day14_trained.py`, `scripts/rl_map.py controls=calendar,volume fresh=yes`, `scripts/regime_draws.py`, and last `scripts/fresh_bank_scores.py`, which reads the registered Stage 2 run files.
- A task that fails is rerun unchanged. Tasks that cannot be run are reported as missing, and the comparisons that need them are not made.
- Until all five jobs have finished, their outputs are checked only for completeness and failed tasks. The comparison and the secondary analyses are then run once. Nothing about the runs, classes or comparisons changes after the first job starts; any change is reported as a deviation, with its reason.

The comparison is `scripts/fresh_compare.py` (with `voa.rl.frozen`) as committed with this amendment, tested on synthetic files with known answers. The menu classes are compared there too; the day-14 and stylized secondaries use the manuscript's replication scripts named above, unchanged except for reading the new runs.

**Pilot, disclosed.**
- No class has been scored on a fresh bank, and none of the 32 new settings has been solved. The code's tests build the fresh banks only to check that they have the maps' calendars and are new seasons, and the emulation of the Databricks notebook built them while scoring no policy. Every other test and every timing pilot used stand-in banks (other master seeds), a stand-in county setting (a18) or a point of another design.
- *Day-14 with the first two weeks fitted on training*, on Stage 1's test banks, at full size, to time the job and check the code against the maps. At base (p000) at 0.0016 per test, the fixed and in-sample day-14 classes reproduced the map's results to the last digit; the trained prefix chose the same first-fortnight screening days (days 0, 3 and 8) and a priced loss of 46.958 per 1,000 against 46.956 in sample. In the travelling wave (a10) at 0.04, the fixed and in-sample classes again reproduced the map; the trained prefix chose the in-sample first two weeks, with a priced loss of 338.149 per 1,000 against 338.134.
- *The controls* have been trained only in the unit tests, with tiny budgets.
- *The registered policies*, re-scored on Stage 1's test banks with the changed code, reproduce the cluster's scores (largest relative difference 3 × 10⁻⁷).
- *Timing pilots*, on stand-ins only: one menu task at a county setting outside Part 3 (a18, the travelling wave with a local surge, at 0.04 per test: 34 minutes on one core); fresh-bank tasks on stand-in banks drawn from another master seed, at the base point (0.0016: 15 minutes) and in the travelling wave (0.04: 24 minutes), whose refitted fixed calendar, schedule and rules were the maps' own, bit for bit; and the new-settings task at a published map point (the base point at 0.0016: 4.5 minutes), where it reproduced the map's mean-field classes bit for bit.

These pilots chose none of Part 3's settings, spends, classes, controls, statistics or reading rules.

## Part 4: the capacity scale known before the season, and a hard per-season budget (amendment of 12 December 2026)

Part 4 follows Parts 1 to 3 in everything not stated here. It answers two points of the second referee report:

- **The capacity scale.** Across counties the registered learned policies, both controls and the daily hotspot rules divided each day's capacity by the season's largest daily capacity, which is known only when the season ends (`voa.capacity`). The second report's replay played the registered policies, frozen, with a scale known before the season, the largest daily capacity that the season's design can draw, and no primary reading changed. Part 4a retrains the county policies and controls, and retunes the county rules, with that scale, and reads them on new fresh scenarios.
- **A hard per-season budget.** The first revision's "cap on every season's spend" held each scenario's spend to the target only as the average of a mixture of two calendars, so that a season playing the costlier one spends more (the manuscript now calls it a scenario-wise mean budget); the strict check added beside it, every season within the target, is a diagnostic of the ceiling only. Part 4b fits every class, the learned policies among them, under a budget that no season can exceed, and compares them.

**Fresh test banks of Part 4.** For each of the eight Stage 2 settings, 100 seasons drawn from the setting's design as Part 3's fresh banks are drawn (`voa.part4.fresh_bank`), from master seed 9,000,000, which no earlier bank uses: Stage 1's banks have their own seeds, the training seasons start at 7,000,000, the validation banks use 6,000,000 and Part 3's fresh banks 8,000,000 (each bank's random streams are hashed from its master seed). Every class is simulated on them with the simulator seed 20261214, common to all classes, with 16 replicates per scenario. Both parts are read on them. The runs compute every class's scores on them, as the registered code does; until all four of Part 4's jobs have finished, the outputs are checked only for completeness and failed tasks, and no score on them is looked at.

**Part 4a: the capacity scale (the four county settings).**
- *Retrained:* the registered county policies (four settings, six prices, seeds 0, 1 and 2: 72) and both controls (144), each trained exactly as registered in Parts 2 and 3 (settings, prices, seeds, budget, warm start, checkpoint chosen on the validation bank, one seed per price chosen there), except that the actor's capacity input is divided by the largest daily capacity that the season's design can draw (`voa.capacity.scale("preseason")`; on the 25 county settings' test banks a median 0.4%, at most 5.1%, above the season's largest). Each is scored on Stage 1's test bank, as registered, and on Part 4's fresh bank. Not retrained: the oracle policies, and the single-site policies, whose capacity is the same on every operating day, so that the two scales agree.
- *Retuned:* the hotspot rules with switched and with fixed spend, at the allocation map's 21 prices, on Stage 1's training bank with the map's code, seeds and grids, under the pre-season scale; scored on Stage 1's test bank with the map's simulator streams, where their mixtures are fixed, and on Part 4's fresh bank.
- *Stage 1's other county classes* use only each day's capacity, so the scale does not change them: the fixed schedule refitted on the training bank (the map's; the comparison checks that it is identical), the day-14 class with its first two weeks fitted on the training bank, and the scenario-known schedules searched on each fresh scenario, as in Part 3 (`voa.part4.capacity_classes_task`).
- *Reading:* Part 3's, unchanged (`voa.rl.frozen`). At a spend, each class's mixture of two prices' policies, its weight and its slope are fixed on Stage 1's test bank: the retrained policies' and controls' test-bank scores, the retuned rules', and the allocation map's for the other classes. The class plays the same mixture on Part 4's fresh bank, its infections moved to the spend along that slope. The spends are Part 3's: 25, 50 and 75% of capacity (of the mean season capacity of Stage 1's test bank), and the full budget, the largest spend that every one of the fixed, known and day-14 classes, the two rules and the learned class reaches on Stage 1's test bank.
- *Primary comparison:* at the eight primary county spends (each setting at 50% of capacity and at the full budget), Part 3's four quantities: the learned class's gain over the fixed class, its share of the ceiling, and its leads over the calendar-only and the volume-only controls. 95% intervals come from 2,000 resamples of the 100 fresh scenarios (seed 20261215), the same resample for every class, with the mixtures, slopes and spends held fixed; the differences are worded as in Part 1, and the controls are read by Part 3's rules. All 32 readings are reported, whatever their sign, with no correction for multiple comparisons.
- *Support,* reported with every reading: each class's average spend on the fresh bank, and whether the two policies of the learned class's mixture bracket the spend there. A reading whose two policies do not bracket the spend is an extrapolation along the fitted segment, and is marked as one.
- *Secondary:* the learned class's lead over the retuned switched-spend rule and over the day-14 class; the learned class and each control per training seed; every class re-interpolated on the fresh bank's own frontiers (the lower convex hull of its policies' fresh-bank averages, recomputed in each resample: a reading chosen on the scenarios that score it); Stage 1's test bank read as registered; and the registered county policies, frozen, replayed with the pre-season scale on Part 4's fresh bank with their registered mixtures, beside the retrained ones, which shows what retraining changes.

**Part 4b: a hard per-season budget (all eight settings).**
- *The budget* is the season's kit stock: b tests per person in every season means floor(b × population) kits (`voa.part4.hard_budget`). Every class's tests on a day are limited by the kits left (the calendars and rules in `voa.policies`, mean field, the learned policies' actions), and the simulator stops with an error on any day that would exceed them, so no season spends more than b, whatever the class does. A class may spend less.
- *The budgets* are the 19 registered primary spends: base at 4, 6 and 8 tests per person; turnaround4 at 8, 12 and 16; sensitivity05 at 4, 6 and 8; spread09 at 6 and 8; and each county setting at 50% of capacity (half the mean season capacity of Stage 1's test bank: 0.4954, 0.4955, 0.9896 and 0.9878 tests per person in independent_half, sparse_half, wave and sync) and at the full budget (the registered kit stock and capacities, unchanged: 1 test per person in the two half-budget settings, 2 in the others; the registered kit stock already capped every season there).
- *Objective:* infections only (price 0). The budget is the constraint; nothing else is priced.
- *The classes*, each fitted with the budget's kit stock in force and scored on Part 4's fresh bank with the same kit stock; the county classes under the pre-season capacity scale (`voa.part4.hard_budget_classes_task`, `voa.rl.part4.hard_budget_task`):
  - *fixed:* the static calendar (one site) or fixed schedule (counties) that the maps' search finds on Stage 1's training bank, from Part 3's starts;
  - *known:* on each fresh scenario, the calendar or schedule searched with the scenario known, as Part 3 searches it, the fixed and day-14 ones among the candidates. The hard-budget ceiling is the fixed class's infections minus the known class's;
  - *day-14* (secondary): its first two weeks fitted on Stage 1's training bank, then one calendar or schedule per fresh scenario, as in Part 3;
  - *rule:* one site: the threshold rule re-tuned over the extended family; counties: the hotspot rule with switched spend (with fixed spend, secondary); tuned on Stage 1's training bank with the maps' code, seeds and grids;
  - *learned:* trained as registered (Parts 1 and 2: budget, PPO settings, checkpoint chosen on the validation bank; counties: the warm start), with every training, validation and test season under the budget's kit stock, at price 0: the reward is minus the infections. Its actor sees what the registered actor sees, among it its kits left as a share of its kits at the start, now the share of the budget left. The county policies first imitate the hard-budget fixed schedule above, computed within the task on Stage 1's training bank (`voa.part4.hard_budget_fixed_schedule`). Seeds 0, 1 and 2 at each budget: 57 policies; one per budget is chosen by the fewest validation infections (ties: the lowest seed).
  No class mixes policies across seasons: each plays one policy, feasible in every season, so no frontier or mixture is needed, and nothing but the known class is fitted on the fresh scenarios.
- *Primary comparison:* at each of the 19 budgets, on Part 4's fresh bank: the learned policy's gain over the fixed class and its lead over the rule, per 1,000 people, with 95% intervals from 2,000 paired resamples of the 100 fresh scenarios (seed 20261215), worded as in Part 1; and its share of the hard-budget ceiling, not worded (`voa.part4.compare_hard`). All 38 worded readings are reported, whatever their sign, with no correction for multiple comparisons; the intervals cover the fresh scenarios, not training.
- *Checks,* reported: every class's largest tests per person in any season and replicate (at most the budget), the share of seasons that used the whole budget, and each class's average spend.
- *Secondary:* each seed's policy; the day-14 class; the rule's gain over the fixed class; the county rule with fixed spend; and, in the manuscript, the hard-budget ceiling beside its strict check and pooled ceiling at the same spends. The rules are tuned under the kit stock but do not see the kits left; the learned policy does. Where it leads the rule, the text will say that seeing the budget left may account for part of the lead.

**Runs, stopping and deviations.**
- Four jobs, with Parts 1 to 3's software (NumPy 2.5.1; PyTorch 2.15.0 for the learned policies; one thread per task), in any order:
  1. `scripts/part4_learned.py OUT.json part=capacity registered=PATH`, with PATH the registered allocation run file of 7 December: 216 policies and 4 replays;
  2. `scripts/part4_learned.py OUT.json part=hard_budget`: 57 policies;
  3. `scripts/part4_classes.py OUT.json part=capacity`: 84 tasks;
  4. `scripts/part4_classes.py OUT.json part=hard_budget`: 19 tasks.
  From the registered runs' and Part 3's timings, about 250, 50, 40 and 7 core-hours: on the 62-worker cluster, about 4.5, 1.5, 1 and 1 hours.
- A task that fails is rerun unchanged. Tasks that cannot be run are reported as missing, and the comparisons that need them are not made.
- Until all four jobs have finished, their outputs are checked only for completeness and failed tasks. The comparison, `scripts/part4_compare.py` as committed with this amendment (tested on synthetic files with known answers), is then run once, with the four outputs, the allocation map's two run files and, for the replay, the registered allocation run file. It checks that every run scored Part 4's fresh banks. Nothing about the runs, classes or comparisons changes after the first job starts; any change is reported as a deviation, with its reason.

**Pilot, disclosed.**
- No class has been scored on Part 4's fresh banks. The tests build them only to check that they are new seasons of the settings' designs.
- Every task of Part 4 has run only in the code's tests and in smoke runs of the job scripts, with tiny budgets (one iteration of four seasons, eight training scenarios, three fresh scenarios) on stand-in fresh banks (master seed 1,234,567, `voa.part4.STANDIN_SEED`); as the tasks do, these tiny policies were also scored on Stage 1's validation and test banks. Their numbers were not used.
- Seen before this amendment: the second report's replay of the registered county policies with the pre-season scale (on Stage 1's test banks and Part 3's fresh banks) and the manuscript's strict check of the ceiling. They chose none of Part 4's settings, budgets, classes, statistics or reading rules, which follow Parts 1 to 3. The run-time estimates above come from earlier runs' timings, not from new pilots.

## Outputs

- `rl_map.csv`, `rl_equal_spend.csv` and `rl_oracle_check.csv`, written by `scripts/rl_compare.py` from the cluster run's output and Stage 1's results;
- figures: the learned policy's gain over the fixed calendar against the rule's and the ceiling at every setting and spend; learning curves; the oracle check;
- `REPORT.md`, with every deviation;
- Part 3: `fresh_primary.csv`, `fresh_equal_spend.csv`, `menu_equal_spend.csv` and `fresh_checks.json`, written by `scripts/fresh_compare.py`; the day-14 and stylized tables of its secondary analyses; and the manuscript's revision, which reports Part 3 beside Parts 1 and 2.
- Part 4: `part4_capacity_primary.csv`, `part4_capacity_equal_spend.csv`, `part4_hard_budget.csv` and `part4_checks.json`, written by `scripts/part4_compare.py`; and the manuscript's revision, which reports Part 4 beside Parts 1 to 3.

Left out of Part 3: independent training batches (new seeds), so the comparisons stay conditional on the fitted policies; certified bounds (a dual bound on the scenario-known loss, exact inner minima at school size).

Left out of Part 4: independent training batches and certified bounds, as before; the oracle policies; the classes on the learned policies' menu on the new banks; rules that see the budget left; and single-site policies retrained with the pre-season scale, which there agrees with the registered one.

Left out of Stage 2: learned policies for school-size sites, partial-roster rules, budget-aware rules, and the manuscript rewrite.
