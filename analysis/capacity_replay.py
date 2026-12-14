"""The county policies replayed with a capacity scale known before the season (second pre-submission review, comment 2).

Every registered county policy that used the season's largest daily capacity is played again, frozen, on the same
seasons with the same simulator seeds and replicates, once with the registered scale (which must reproduce the
registered scores) and once with the pre-season scale of ``voa.capacity`` (the largest daily capacity the design can
draw, scaled with the budget):
- the Stage 2 learned county policies (all prices and seeds) and the two controls, on Stage 1's test banks (simulator
  seed 20261206) and on Part 3's fresh banks (seed 20261211), 16 replicates per season;
- the county map's tuned daily hotspot rules (fixed spend and switching) at all 25 settings and 21 prices on Stage 1's
  test banks (seed 20261206), and at the four Stage 2 settings on the fresh banks.
Nothing is refitted: the networks' weights, the rules' parameters, the validation choice of checkpoints and seeds stay
as registered. The county schedules and the weekly rule on the learned menu use only the day's capacity and are not
replayed.

Writes to OUT_DIR:
- replay_policies.csv: per policy and bank, whether the registered scale reproduced the registered scores, the share
  of its weekly decisions (over seasons and replicates) that change, and its mean infections and tests per person
  under each scale;
- replay_rules.csv: the same for the rules (their daily asks, not decisions, change);
- corrected/: copies of the registered run files with the replayed policies' scores in place of the registered ones,
  for the registered analysis scripts to read unchanged (scripts/rl_compare.py, scripts/fresh_compare.py,
  analysis/part3_stage1_full.py, analysis/stage1_maps.py).

Usage (from the repository root; needs PyTorch):
    PYTHONPATH=src python -P analysis/capacity_replay.py OUT_DIR rl=ALLOC.json controls=CONTROLS.json \\
        fresh=FRESH.json allocation_map=E.json,F.json [workers=2] [only=policies|rules]
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from voa import allocmap, capacity, freshbank
from voa.fastsim import simulate
from voa.rl import agent, ppo, tasks
from voa.rl.settings import ALLOC

R = tasks.EVAL_REPS
G = {}


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def _bank(sid, which):
    if which == "test":
        return allocmap.setting_banks(allocmap.design()[sid])[1]
    return freshbank.fresh_test_bank(sid)


def _play(policy, bank, seed, learned):
    S = bank.shape[0]
    out = simulate(bank.replicate(R), policy, np.random.default_rng([seed, 1]))
    N = bank.population.sum(axis=1).astype(float)
    inf, tests = out.infections.reshape(S, R).mean(1) / N, out.screens.reshape(S, R).mean(1) / N
    acts = np.stack(policy.actions) if learned else None
    return inf, tests, acts


def policy_job(job):
    import torch
    torch.set_num_threads(1)
    e = G["entries"][job["k"]]
    sid = ALLOC[e["setting"]]
    net = agent.make_net("allocation", 10, False, e["config"]["hidden"], e.get("control"))
    ppo.weights_from_json(net, e["weights"])
    rows, scores = [], {}
    for which, seed in (("test", tasks.ALLOC_EVAL_SEED), ("fresh", tasks.FRESH_EVAL_SEED)):
        bank = G["banks"][(sid, which)]
        reg = job["registered"].get(which)
        if reg is None:
            continue
        i0, t0, a0 = _play(agent.LearnedPolicy(net, mode="greedy", record=True), bank, seed, True)
        with capacity.scale("preseason"):
            i1, t1, a1 = _play(agent.LearnedPolicy(net, mode="greedy", record=True), bank, seed, True)
        changed = (a0 != a1).any(axis=2)
        rows.append({"setting": e["setting"], "price": e["price"], "seed": e["seed"], "policy": e.get("control") or "learned",
                     "bank": which, "reproduced": bool(np.allclose(i0, reg[0], rtol=2e-6, atol=1e-9)
                                                       and np.allclose(t0, reg[1], rtol=2e-6, atol=1e-9)),
                     "decisions_changed": float(changed.mean()), "first_decision_changed": float(changed[0].mean()),
                     "seasons_with_a_change": float(changed.any(axis=0).mean()),
                     "inf_registered": float(i0.mean()), "inf_preseason": float(i1.mean()),
                     "tests_registered": float(t0.mean()), "tests_preseason": float(t1.mean())})
        scores[which] = {"sim_inf": _r(i1), "sim_tests": _r(t1)}
    return job["k"], rows, scores


def same_budgets(bank, g) -> bool:
    """Whether the rule's daily budget, min(spend, the day's capacity), is the same under both scales on every operating
    day of every season: the rule's spend enters only there (kits never bind before), so the seasons are then identical."""
    fractions = [g[4]] if len(g) == 5 else [g[4], g[5]]
    cap = bank.capacity[:, bank.operating]
    a = capacity.spend_scale(bank)
    with capacity.scale("preseason"):
        b = capacity.spend_scale(bank)
    for f in fractions:
        sa, sb = np.rint(f * a).astype(np.int64), np.rint(f * b).astype(np.int64)
        if not np.array_equal(np.minimum(sa[:, None], cap), np.minimum(sb[:, None], cap)):
            return False
    return True


def rule_job(job):
    sid, which, seed, params = job["sid"], job["which"], job["seed"], job["params"]
    bank = G["banks"][(sid, which)]
    rows, scores = [], {}
    for name, g in params.items():
        reg = job["registered"][name]
        row = {"setting": sid, "price": job["price"], "rule": name, "bank": which}
        if same_budgets(bank, g):
            i = np.asarray(reg[0], float).mean()
            t = np.asarray(reg[1], float).mean()
            rows.append({**row, "same_daily_budgets": True, "reproduced": "", "inf_registered": i, "inf_preseason": i,
                         "tests_registered": t, "tests_preseason": t})
            continue
        if job.get("check"):  # the registered scale, to check that it reproduces the registered scores
            i0, t0, _ = _play(allocmap.rule_policy(g), bank, seed, False)
            ok = bool(np.allclose(i0, reg[0], rtol=2e-6, atol=1e-9) and np.allclose(t0, reg[1], rtol=2e-6, atol=1e-9))
        else:
            i0, t0, ok = np.asarray(reg[0], float), np.asarray(reg[1], float), ""
        with capacity.scale("preseason"):
            i1, t1, _ = _play(allocmap.rule_policy(g), bank, seed, False)
        rows.append({**row, "same_daily_budgets": False, "reproduced": ok, "inf_registered": float(i0.mean()),
                     "inf_preseason": float(i1.mean()), "tests_registered": float(t0.mean()), "tests_preseason": float(t1.mean())})
        scores[name] = {"sim_inf": _r(i1), "sim_tests": _r(t1)}
    return job["tag"], rows, scores


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.7g}" if isinstance(v, float) else v) for k, v in r.items()})


def main(argv):
    out_dir = argv[1]
    o = dict(a.split("=", 1) for a in argv[2:])
    workers, only = int(o.get("workers", 2)), o.get("only", "all")
    os.makedirs(os.path.join(out_dir, "corrected"), exist_ok=True)
    t_start = time.time()
    rla, ctrl, fresh = json.load(open(o["rl"])), json.load(open(o["controls"])), json.load(open(o["fresh"]))
    ams = [json.load(open(p)) for p in o["allocation_map"].split(",")]
    sids = sorted({r["setting"] for m in ams for r in m["results"]})
    G["banks"] = {(sid, "test"): _bank(sid, "test") for sid in sids}
    G["banks"].update({(sid, "fresh"): _bank(sid, "fresh") for sid in ALLOC.values()})

    # the learned county policies and the controls, with their registered scores on both banks
    learned_fresh = {}
    for r in fresh["results"]:
        if r["map"] == "learned" and r["setting"] in ALLOC:
            for p in r["policies"]:
                learned_fresh[(r["setting"], round(float(p["price"]), 12), int(p["seed"]))] = p
    entries, jobs = [], []
    for src, rows in (("rl", rla["results"]), ("controls", ctrl["results"])):
        for e in rows:
            if e["setting"] not in ALLOC or e.get("oracle"):
                continue
            reg = {"test": (e["test"]["sim_inf"], e["test"]["sim_tests"])}
            if src == "controls" and "fresh" in e:
                reg["fresh"] = (e["fresh"]["sim_inf"], e["fresh"]["sim_tests"])
            if src == "rl":
                p = learned_fresh.get((e["setting"], round(float(e["price"]), 12), int(e["seed"])))
                if p is not None:
                    reg["fresh"] = (p["fresh"]["sim_inf"], p["fresh"]["sim_tests"])
            entries.append(e)
            jobs.append({"k": len(entries) - 1, "src": src, "registered": reg})
    G["entries"] = entries

    # the county map's tuned rules (Stage 1's test banks) and the fresh-bank job's rules (fresh banks)
    seed_map = ams[0]["options"]["seed"]
    rjobs = []
    for mi, m in enumerate(ams):
        for ri, r in enumerate(m["results"]):
            if "rules" not in r:
                continue
            rjobs.append({"tag": ("map", mi, ri), "sid": r["setting"], "which": "test", "seed": seed_map, "price": r["price"],
                          "params": {k: r["rules"][k] for k in ("hotspot", "hotspot_when")},
                          "registered": {k: (r["classes"][k]["sim_inf"], r["classes"][k]["sim_tests"]) for k in ("hotspot", "hotspot_when")}})
    for ri, r in enumerate(fresh["results"]):
        if r["map"] == "allocation" and "rules" in r:
            rjobs.append({"tag": ("fresh", 0, ri), "sid": r["setting"], "which": "fresh", "seed": tasks.FRESH_EVAL_SEED,
                          "price": r["price"], "params": {k: r["rules"][k] for k in ("hotspot", "hotspot_when")},
                          "registered": {k: (r["classes"][k]["sim_inf"], r["classes"][k]["sim_tests"]) for k in ("hotspot", "hotspot_when")}})
    for n, j in enumerate(rjobs):  # the registered scale is replayed for every tenth rule task, as a check
        j["check"] = n % 10 == 0
    if int(o.get("limit", 0)):  # a pilot: the first few policies and rule tasks only
        jobs, rjobs = jobs[: int(o["limit"])], rjobs[: int(o["limit"])]
    print(f"{len(jobs)} county policies, {len(rjobs)} rule tasks; banks built in {time.time() - t_start:.0f} s", flush=True)

    prow, rrow = [], []
    with mp.get_context("fork").Pool(workers) as pool:
        if only in ("all", "policies"):
            for n, (k, rows, scores) in enumerate(pool.imap_unordered(policy_job, jobs, chunksize=1)):
                prow += rows
                e = entries[k]
                e["test"] = scores["test"]
                if "fresh" in scores:
                    if jobs[k]["src"] == "controls":
                        e["fresh"] = scores["fresh"]
                    else:
                        learned_fresh[(e["setting"], round(float(e["price"]), 12), int(e["seed"]))]["fresh"] = scores["fresh"]
                if n % 20 == 0:
                    print(f"  policies {n + 1}/{len(jobs)} [{time.time() - t_start:.0f} s]", flush=True)
        if only in ("all", "rules"):
            for n, (tag, rows, scores) in enumerate(pool.imap_unordered(rule_job, rjobs, chunksize=4)):
                rrow += rows
                src = ams[tag[1]] if tag[0] == "map" else fresh
                for name, s in scores.items():
                    src["results"][tag[2]]["classes"][name].update(s)
                if n % 100 == 0:
                    print(f"  rules {n + 1}/{len(rjobs)} [{time.time() - t_start:.0f} s]", flush=True)
    if prow:
        write_csv(os.path.join(out_dir, "replay_policies.csv"), prow)
    if rrow:
        write_csv(os.path.join(out_dir, "replay_rules.csv"), rrow)
    note = {"capacity_scale": "preseason", "replayed_by": "analysis/capacity_replay.py",
            "note": "scores of the county policies and rules replayed with the pre-season capacity scale (voa.capacity)"}
    for d, path in ((rla, o["rl"]), (ctrl, o["controls"]), (fresh, o["fresh"])):
        d["capacity_replay"] = note
        with open(os.path.join(out_dir, "corrected", os.path.basename(path)), "w") as fh:
            json.dump(d, fh, separators=(",", ":"))
    for m, path in zip(ams, o["allocation_map"].split(",")):
        m["capacity_replay"] = note
        with open(os.path.join(out_dir, "corrected", os.path.basename(path)), "w") as fh:
            json.dump(m, fh, separators=(",", ":"))
    bad = [r for r in prow + rrow if r["reproduced"] is False]
    print(f"done in {time.time() - t_start:.0f} s; {len(prow)} policy rows, {len(rrow)} rule rows; not reproduced: {len(bad)}")


if __name__ == "__main__":
    main(sys.argv)
