# Capacity scale (second pre-submission review, 12 December 2026)

`src/voa/capacity.py` sets how a policy scales a day's screening capacity.

## What the registered runs did

Every registered run (Stage 1's maps, Stage 2 and Part 3 of `docs/stage2_preregistration.md`) divided a day's capacity
by the season's largest daily capacity:

- the learned policies' `capacity` feature (`voa.rl.features`), which both Part 3 controls keep;
- the daily spend of the hotspot rules, `policies._spend_from_fraction` (`Hotspot`, `HotspotWhen` and `StaticShares`;
  the last is used only in a diagnostics script).

In the ten-county task the daily capacities are drawn independently each day, so the season's largest is known only
when the season ends: those policies saw a little of the season's future capacity, and are not strictly report-driven.
At a single site the capacity is the same on every operating day, and nothing changes. The county schedules
(`allocmap`, `allocmenu`) and the weekly hotspot rule on the learned menu use only the day's capacity and are not
affected.

## The two scales

- `"season_max"` (the default) keeps the registered scale, so every registered result reproduces bit for bit.
- `"preseason"` uses the largest daily capacity that the season's design can draw, known before the season: the bank's
  `meta["capacity_ceiling"]`, which `scenario_factory.build_bank` records from the design (the upper end of the
  capacity fraction times the population) and `allocmap.apply` scales with the capacity. On the 25 county settings'
  test banks it is a median 0.4% (at most 5.1%) above the season's largest daily capacity.

Choose the scale for a whole evaluation:

```python
from voa import capacity

with capacity.scale("preseason"):
    ...  # simulate, evaluate or train
```

## Tests

`tests/test_capacity_scale.py` checks that the default reproduces the registered scale exactly, that the pre-season
ceiling bounds every day's capacity, that single-site policies are unchanged, that the scale is restored after the
`with` block, and that under the pre-season scale neither the rules' daily spend nor the learned actor's and the
controls' actions depend on a later day's capacity, while under the registered scale they do.

## Replay

The manuscript's replication package (`scripts/capacity_replay.py`) plays every registered county learned policy,
both controls and every tuned daily hotspot rule again, frozen, on the same seasons with the same simulator seeds and
replicates, once with the registered scale (which reproduces the registered scores) and once with the pre-season
scale, and reruns the registered analyses on the replayed scores. Nothing is retrained or refitted.
