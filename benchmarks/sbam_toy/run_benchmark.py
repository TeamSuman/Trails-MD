"""SBAM Phase 1 head-to-head: committor-guided spawning vs pure PathGennie.

Both policies integrate identical overdamped Langevin dynamics on the same
potential with the same step budget; they differ only in how they choose where
to launch the next segments. Two questions, per the Phase 1 plan:

* SPEED  -- MD steps until the first lineage-connected A->B arrival
            (stride-resolution detection for both policies).
* PATHS  -- distinct saddle channels discovered within a fixed budget
            (Wolfe-Quapp only: its two channels are the canonical diversity
            test; Muller-Brown has a single channel).

Usage:  python benchmarks/sbam_toy/run_benchmark.py [--seeds N] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from baseline import run_pathgennie  # noqa: E402  (same directory)

from trails_md.toy.campaign import lineage_path, run_committor_campaign
from trails_md.toy.potentials import MullerBrown, WolfeQuapp

WQ_SOURCE = [[-1.55, -0.8], [1.1, 1.85]]
WQ_TARGET = [[0.75, 1.5], [-1.86, -1.1]]
_MB_A, _MB_B = MullerBrown.minima["A"], MullerBrown.minima["B"]
MB_SOURCE = [[_MB_A[0] - 0.25, _MB_A[0] + 0.25], [_MB_A[1] - 0.25, _MB_A[1] + 0.25]]
MB_TARGET = [[_MB_B[0] - 0.2, _MB_B[0] + 0.2], [_MB_B[1] - 0.2, _MB_B[1] + 0.2]]

SYSTEMS = {
    "wolfe_quapp": dict(
        potential=WolfeQuapp(), source=WQ_SOURCE, target=WQ_TARGET,
        dt=0.002, kT=1.0, stride=5, segment_steps=250, n_walkers=12,
        budget=750_000, committor_cells=80,
    ),
    "muller_brown": dict(
        potential=MullerBrown(), source=MB_SOURCE, target=MB_TARGET,
        dt=0.001, kT=2.0, stride=5, segment_steps=400, n_walkers=12,
        budget=1_440_000, committor_cells=80,
    ),
}

PG_SIGMA = 0.1  # PathGennie selection temperature (their example default)


def classify_wq_channel(path: np.ndarray) -> str:
    """'left' or 'right' saddle channel of a Wolfe-Quapp A->B path.

    The two saddles sit at x = -1.02 and x = +0.94, both near y = 0. Classify
    by the mean x over the path's *final barrier transit*: the stretch between
    its last visit to the upper basin region (y > 0.5) and its first entry into
    the lower basin region (y < -0.5) after that. Recrossings earlier in the
    path are irrelevant to which channel the productive transit used. Falls
    back to the closest approach to y = 0 for paths that never leave the
    barrier region.
    """
    y = path[:, 1]
    below = np.flatnonzero(y < -0.5)
    if below.size:
        first_below = int(below[0])
        above = np.flatnonzero(y[:first_below] > 0.5)
        start = int(above[-1]) if above.size else 0
        window = path[start : first_below + 1]
        transit = window[np.abs(window[:, 1]) < 0.5]
        if len(transit):
            return "left" if transit[:, 0].mean() < 0 else "right"
    i = int(np.argmin(np.abs(y)))
    return "left" if path[i, 0] < 0 else "right"


def committor_speed(cfg, seed):
    n_iter = cfg["budget"] // (cfg["n_walkers"] * cfg["segment_steps"])
    r = run_committor_campaign(
        potential=cfg["potential"], source=cfg["source"], target=cfg["target"],
        n_walkers=cfg["n_walkers"], segment_steps=cfg["segment_steps"],
        stride=cfg["stride"], n_iterations=n_iter, dt=cfg["dt"], kT=cfg["kT"],
        seed=seed, stop_on_hit=True, committor_cells=cfg["committor_cells"],
    )
    return r.first_hit.total_steps if r.first_hit else None


def pathgennie_speed(cfg, seed):
    r = run_pathgennie(
        cfg["potential"], cfg["source"], cfg["target"],
        budget_steps=cfg["budget"], tau1=cfg["segment_steps"],
        tau2=cfg["segment_steps"], max_trial=cfg["n_walkers"], sigma=PG_SIGMA,
        dt=cfg["dt"], kT=cfg["kT"], stride=cfg["stride"], seed=seed,
        collect_paths=False, stop_on_hit=True,
    )
    return r["first_hit_steps"]


def committor_diversity(cfg, seed):
    n_iter = cfg["budget"] // (cfg["n_walkers"] * cfg["segment_steps"])
    r = run_committor_campaign(
        potential=cfg["potential"], source=cfg["source"], target=cfg["target"],
        n_walkers=cfg["n_walkers"], segment_steps=cfg["segment_steps"],
        stride=cfg["stride"], n_iterations=n_iter, dt=cfg["dt"], kT=cfg["kT"],
        seed=seed, stop_on_hit=False, committor_cells=cfg["committor_cells"],
    )
    channels = [classify_wq_channel(lineage_path(r, h)) for h in r.hits]
    return {"n_hits": len(channels), "channels": sorted(set(channels)),
            "counts": {c: channels.count(c) for c in set(channels)}}


def pathgennie_diversity(cfg, seed):
    r = run_pathgennie(
        cfg["potential"], cfg["source"], cfg["target"],
        budget_steps=cfg["budget"], tau1=cfg["segment_steps"],
        tau2=cfg["segment_steps"], max_trial=cfg["n_walkers"], sigma=PG_SIGMA,
        dt=cfg["dt"], kT=cfg["kT"], stride=cfg["stride"], seed=seed,
        collect_paths=True, stop_on_hit=False,
    )
    channels = [classify_wq_channel(p) for p in r["paths"]]
    return {"n_hits": len(channels), "channels": sorted(set(channels)),
            "counts": {c: channels.count(c) for c in set(channels)},
            "runs": r["runs"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results.json"))
    args = ap.parse_args()

    results = {"speed": {}, "diversity": {}, "config": {
        k: {kk: vv for kk, vv in v.items() if kk != "potential"}
        for k, v in SYSTEMS.items()
    }, "pg_sigma": PG_SIGMA, "seeds": args.seeds}

    for name, cfg in SYSTEMS.items():
        results["speed"][name] = {"committor": [], "pathgennie": []}
        for seed in range(args.seeds):
            t0 = time.time()
            c = committor_speed(cfg, seed)
            t1 = time.time()
            p = pathgennie_speed(cfg, seed)
            t2 = time.time()
            results["speed"][name]["committor"].append(c)
            results["speed"][name]["pathgennie"].append(p)
            print(f"[speed {name} seed {seed}] committor={c} ({t1-t0:.0f}s) "
                  f"pathgennie={p} ({t2-t1:.0f}s)", flush=True)

    results["diversity"]["wolfe_quapp"] = {"committor": [], "pathgennie": []}
    cfg = SYSTEMS["wolfe_quapp"]
    for seed in range(args.seeds):
        t0 = time.time()
        c = committor_diversity(cfg, seed)
        t1 = time.time()
        p = pathgennie_diversity(cfg, seed)
        t2 = time.time()
        results["diversity"]["wolfe_quapp"]["committor"].append(c)
        results["diversity"]["wolfe_quapp"]["pathgennie"].append(p)
        print(f"[divers seed {seed}] committor={c['counts']} ({t1-t0:.0f}s) "
              f"pathgennie={p['counts']} runs={p['runs']} ({t2-t1:.0f}s)", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
