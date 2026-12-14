"""The Stage 2 settings, prices, oracle points and seeds: what ``scripts/rl_map.py`` trains and
``scripts/rl_compare.py`` reads. Plain constants, so the comparison runs without PyTorch."""

SINGLE = {"base": "p000", "turnaround4": "p028", "sensitivity05": "p029", "spread09": "p011"}
ALLOC = {"independent_half": "a00", "sparse_half": "a03", "wave": "a10", "sync": "a13"}
# Prices per test at which each setting is trained: Stage 1's prices whose policies bracket the
# spends compared (single site: base at 4-8 tests per person and 16 as a check, turnaround4 at
# 8-16, sensitivity05 at 4-8, spread09 at 6-8 and 16; allocation: from the full budget down to
# about a quarter of it).
PRICES = {
    "base": (0.0008, 0.0016, 0.0032, 0.0064, 0.0128, 0.0256, 0.0512, 0.1024),
    "turnaround4": (0.0016, 0.0032, 0.0064, 0.0128, 0.0256, 0.0512),
    "sensitivity05": (0.0016, 0.0032, 0.0064, 0.0128, 0.0256, 0.0512, 0.1024),
    "spread09": (0.0004, 0.0008, 0.0016, 0.0032, 0.0064, 0.0128, 0.0256),
    # Stage 1's classes spend the whole half budget up to 0.04 per test and little from 0.32
    # (sparse: 0.64); at the registered budget, the whole of it up to 0.01-0.02 and little from 0.32.
    "independent_half": (0.02, 0.04, 0.08, 0.16, 0.32, 0.64),
    "sparse_half": (0.02, 0.04, 0.08, 0.16, 0.32, 0.64),
    "wave": (0.01, 0.02, 0.04, 0.08, 0.16, 0.32),
    "sync": (0.01, 0.02, 0.04, 0.08, 0.16, 0.32),
}
# The oracle check: the actor also told the scenario, at one or two prices per task.
ORACLE = (("base", 0.0016), ("base", 0.0128), ("turnaround4", 0.0064), ("independent_half", 0.04), ("wave", 0.04))
SEEDS = (0, 1, 2)
