"""Stage 1 diagnostics for the ten-site allocation task (registered design).

  V_static : best static share rule (uses only known structure: populations and
             network weights) and spend fraction, tuned on a fresh training bank
  V_rule   : best tuned reactive hotspot rule (observable reports only)
  V_scen   : scenario-clairvoyant static shares: per scenario, choose among the
             static menu plus shares proportional to each site's no-screening
             burden in that scenario (knowing where the outbreak will be);
             choice made on selection replicates, scored on fresh replicates
Reported overall and by network regime on the registered 100-scenario test bank.

Usage: python scripts/allocation_base_diagnostics.py OUT.json
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np

from voa import policies as P
from voa.diagnostics import evaluate_policy, paired_diff, summarize
from voa.fastsim import simulate
from voa.scen import fresh_bank, registered_bank, registered_design, registered_normalizers

OUT = sys.argv[1]
ZETA = registered_normalizers("allocation")
R_EVAL = 16
rng = np.random.default_rng(20261205)
t0 = time.time()

test = registered_bank("allocation", "test")
design = registered_design("allocation")
train = fresh_bank(design, n_cases=40, master_seed=33_2026_1203, split="training")
regimes = np.array(test.meta["regimes"])
S = test.shape[0]


class ParamStatic(P.StaticShares):
    """shares ∝ population^a × (in-strength + 0.05·mean)^b, fixed spend fraction."""

    def __init__(self, a, b, fraction):
        super().__init__(rule="param", fraction=fraction, name=f"static_a{a}_b{b}_f{fraction}")
        self.a, self.b = a, b

    def reset(self, sc):
        pop = sc.population.astype(float)
        ins = sc.raw_influence.sum(axis=1)
        ins = ins / np.maximum(ins.mean(axis=1, keepdims=True), 1e-12)
        ins = np.where(np.isfinite(ins), ins, 1.0)
        s = pop ** self.a * (ins + 0.05) ** self.b
        self.fixed_shares = s / s.sum(axis=1, keepdims=True)
        super().reset(sc)


class BurdenShares(P.StaticShares):
    """Clairvoyant static shares ∝ (site burden)^g, burden given per scenario row."""

    def __init__(self, burden, g, fraction=1.0):
        super().__init__(rule="burden", fraction=fraction, name=f"burden_g{g}")
        self.burden, self.g = burden, g

    def reset(self, sc):
        s = np.maximum(self.burden[sc.scenario_index], 1.0) ** self.g
        self.fixed_shares = s / s.sum(axis=1, keepdims=True)
        super().reset(sc)


def tune(cands, sc, reps_screen=2, reps_final=8, top_k=6):
    s1 = [evaluate_policy(sc, c, reps_screen, rng, ZETA)[0].mean() for c in cands]
    top = [cands[i] for i in np.argsort(s1)[:top_k]]
    s2 = [evaluate_policy(sc, c, reps_final, rng, ZETA)[0].mean() for c in top]
    return top[int(np.argmin(s2))], float(min(s2))


static_menu = [ParamStatic(a, b, f) for a, b, f in itertools.product([0.0, 0.5, 1.0], [0.0, 1.0], [0.5, 0.75, 1.0])]
best_static, _ = tune(static_menu, train)
hot_menu = []
for pw, cw, ex, tw, f in itertools.product([0.0, 0.5, 1.0, 2.0], [0.0, 1.0, 2.0, 4.0], [0.5, 1.0, 2.0], [0.0, 1.0], [0.75, 1.0]):
    if pw == cw == tw == 0.0:
        continue
    hot_menu.append(P.Hotspot(pw, cw, ex, tw, f, name=f"hotspot_p{pw}_c{cw}_e{ex}_t{tw}_f{f}"))
best_hot, _ = tune(hot_menu, train)
print("tuned:", best_static.name, best_hot.name, round(time.time() - t0), "s", flush=True)

L, res = {}, {"zeta": ZETA, "r_eval": R_EVAL, "policies": {}}


def score(name, pol, sc=test):
    L[name], out = evaluate_policy(sc, pol, R_EVAL, rng, ZETA)
    res["policies"][name] = {**summarize(L[name]), "infections": float(out.infections.mean()),
                             "uipd": float(out.uipd.mean()), "screens": float(out.screens.mean())}


score("never_screen", P.NeverScreen())
score("registered_static_raw_in_strength", P.StaticShares("raw_in_strength", 1.0))
score("registered_hotspot", P.Hotspot(0.5, 2.0, 1.0, 1.0, 1.0))
score("tuned_static", best_static)
score("tuned_hotspot", best_hot)
res["tuned_static"], res["tuned_hotspot"] = best_static.name, best_hot.name

# clairvoyant static: site burden under no screening in this scenario (16 reps)
out_never = simulate(test.replicate(16), P.NeverScreen(), rng)
burden = out_never.site_infections.reshape(S, 16, -1).mean(axis=1)
menu = {f"static::{c.name}": c for c in static_menu}
for g in (0.5, 1.0, 2.0):
    for f in (0.75, 1.0):
        menu[f"burden_g{g}_f{f}"] = BurdenShares(burden, g, f)
sel = {}
for name, pol in menu.items():
    sel[name] = evaluate_policy(test, pol, 8, rng, ZETA)[0].mean(axis=1)  # selection replicates
names = list(menu)
choice = np.argmin(np.stack([sel[n] for n in names]), axis=0)
scored = {}
for j in np.unique(choice):
    scored[names[j]] = evaluate_policy(test, menu[names[j]], R_EVAL, rng, ZETA)[0]  # fresh replicates
L["scenario_clairvoyant_static"] = np.stack([scored[names[c]][s] for s, c in enumerate(choice)])
res["policies"]["scenario_clairvoyant_static"] = summarize(L["scenario_clairvoyant_static"])
res["clairvoyant_choice_counts"] = {names[j]: int((choice == j).sum()) for j in np.unique(choice)}

ref = "tuned_static"
res["contrasts_vs_tuned_static"] = {k: paired_diff(L[k], L[ref]) for k in L if k != ref}
res["by_regime"] = {}
for rg in sorted(set(regimes)):
    m = regimes == rg
    res["by_regime"][rg] = {k: float(L[k][m].mean()) for k in L}
    res["by_regime"][rg]["hotspot_minus_static"] = paired_diff(L["tuned_hotspot"][m], L[ref][m])
    res["by_regime"][rg]["clairvoyant_minus_static"] = paired_diff(L["scenario_clairvoyant_static"][m], L[ref][m])
res["seconds"] = time.time() - t0
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
for k, v in res["contrasts_vs_tuned_static"].items():
    print(f"{k:38s} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
for rg, v in res["by_regime"].items():
    print(rg, "hotspot-static", round(v["hotspot_minus_static"]["diff"], 4), v["hotspot_minus_static"]["ci95"],
          "clairvoyant-static", round(v["clairvoyant_minus_static"]["diff"], 4))
print("seconds", round(res["seconds"]))
