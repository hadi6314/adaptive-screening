"""The fixed class with the nested family's calendars added, for the single-site regime map.

At each of the regime map's 64 settings the searched fixed calendars (one per price, from the cluster runs) are
joined by the 81 calendars of the nested family of Section 8.2 (one screening day added at a time, each the day that
most lowers the training scenarios' mean infections in mean field). The fixed class becomes the calendars with the
least priced loss on the 200 training scenarios at some price per test: the vertices of the lower convex hull of
the union's training points (mean tests per person, mean infections per person; mean field), from the least spend
to the fewest infections. Family calendars on that hull are scored on the 100 test scenarios in mean field and in
the stochastic simulator, with the cluster's replicates and random streams (16 replicates per scenario, generator
seeded [seed, 1], common to every class and price), so their scores pair with the other classes'. Searched
calendars keep the cluster's scores.

Writes source_data/fixed_family.json: per setting, the class's members in order of training spend, each either a
searched calendar (with the prices at which the search found it) or a family calendar (its number of screening days,
its days, and its per-scenario scores). Needs the study's repository on the Python path (package ``voa``), numpy, and
the regime-map runs:

    PYTHONPATH=<repo>/src python analysis/fixed_family.py regime_map=A.json,B.json [workers=2]
"""

from __future__ import annotations

import json
import os
import runpy
import sys
import time
from multiprocessing import get_context

import numpy as np

import voa.policies as Pol
import voa.regimemap as rm
from voa.fastsim import simulate
from voa.meanfield import simulate_mf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILY = runpy.run_path(os.path.join(HERE, "analysis", "marginal_value_check.py"), run_name="family")["nested_family"]


def _r(x):
    return [float(f"{v:.7g}") for v in np.asarray(x, float).ravel()]


def train_hull(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of the lower convex hull's vertices from the least spend to the fewest infections (ties in spend keep
    the fewer infections), in order of spend."""
    h = rm.lower_hull(x, y)
    k = int(np.argmin(y[h]))
    return np.asarray(h[:k + 1], int)


def one_point(job: dict) -> dict:
    t0 = time.time()
    pid, searched, seed, reps, n_train, n_test = (job[k] for k in ("point", "searched", "seed", "reps", "n_train", "n_test"))
    points, _ = rm.design()
    train, test = rm.point_banks(points[pid], n_train, n_test)
    T = test.shape[1]
    N = float(test.population[0, 0])
    S = test.shape[0]
    fam = FAMILY(train)
    # the union: searched calendars (deduplicated, with the prices that found each) and the family's
    cals, src = [], []
    for price, days in sorted(searched.items()):
        c = np.zeros(T, bool)
        c[np.asarray(days, int)] = True
        hit = next((i for i, d in enumerate(cals) if np.array_equal(d, c)), None)
        if hit is None:
            cals.append(c)
            src.append({"source": "searched", "prices": [price]})
        else:
            src[hit]["prices"].append(price)
    for n, c in enumerate(fam):
        if not any(np.array_equal(d, c) for d in cals):
            cals.append(c)
            src.append({"source": "family", "days": n})
    cals = np.array(cals)
    o = simulate_mf(train, cals[:, None, :])
    xt, yt = o.screens.mean(1) / float(train.population[0, 0]), o.infections.mean(1) / float(train.population[0, 0])
    h = train_hull(xt, yt)
    members = []
    for i in h:
        m = dict(src[i], train_tests=float(xt[i]), train_inf=float(yt[i]))
        if m["source"] == "family":
            cal = np.tile(cals[i], (S, 1))
            mf = simulate_mf(test, cal)
            s = simulate(test.replicate(reps), Pol.ScreeningDays(np.repeat(cal, reps, axis=0)), np.random.default_rng([seed, 1]))
            m.update(calendar_days=[int(d) for d in np.flatnonzero(cals[i])], mf_inf=_r(mf.infections / N), mf_tests=_r(mf.screens / N),
                     sim_inf=_r(s.infections.reshape(S, reps).mean(1) / N), sim_tests=_r(s.screens.reshape(S, reps).mean(1) / N))
        members.append(m)
    return {"point": pid, "members": members, "candidates": len(cals),
            "searched_dropped": sum(1 for i, s_ in enumerate(src) if s_["source"] == "searched" and i not in set(h)),
            "seconds": time.time() - t0}


def main(argv):
    opts = dict(a.split("=", 1) for a in argv[1:])
    paths = opts["regime_map"].split(",")
    runs = [json.load(open(p_)) for p_ in paths]
    o0 = runs[0]["options"]
    for R in runs:
        assert all(R["options"][k] == o0[k] for k in ("seed", "reps", "n_train", "n_test")), "runs differ in their options"
    searched = {}
    for R in runs:
        for r in R["results"]:
            searched.setdefault(r["point"], {})[float(r["price"])] = r["static_calendar_days"]
    jobs = [{"point": p_, "searched": searched[p_], "seed": o0["seed"], "reps": o0["reps"], "n_train": o0["n_train"],
             "n_test": o0["n_test"]} for p_ in sorted(searched)]
    t0 = time.time()
    workers = int(opts.get("workers", 2))
    out = []
    with get_context("fork").Pool(workers) as pool:
        for res in pool.imap(one_point, jobs):
            out.append(res)
            nf = sum(m["source"] == "family" for m in res["members"])
            print(f"{res['point']}: {len(res['members'])} fixed calendars ({nf} from the family, "
                  f"{res['searched_dropped']} searched dropped), {res['seconds']:.0f} s [{time.time() - t0:.0f} s]", flush=True)
    payload = {"inputs": [os.path.basename(p_) for p_ in paths], "options": {k: o0[k] for k in ("seed", "reps", "n_train", "n_test")},
               "prices": sorted({float(r["price"]) for R in runs for r in R["results"]}), "points": out,
               "seconds": time.time() - t0}
    dest = os.path.join(HERE, "source_data", "fixed_family.json")
    with open(dest, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print(f"wrote {dest} ({os.path.getsize(dest) / 1e6:.1f} MB) in {time.time() - t0:.0f} s")
    return payload


if __name__ == "__main__":
    main(sys.argv)
