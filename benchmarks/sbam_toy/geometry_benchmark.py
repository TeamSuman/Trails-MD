"""Do the geometry-derived spawn terms earn their defaults?

Each toy landscape presents exactly the failure mode its term targets:

* DeadEndWells + trap penalty (escape-fraction based): a ~10 kT dead-end well
  off the A->B path. Metrics: MD steps to the first connected B arrival, and
  the fraction of respawns launched inside the trap box (wasted budget).
* EntropicCorridor + anisotropy bonus: a flat channel with isotropic side
  pockets (committor silent early). Metric: steps to first B arrival.
  The mechanism study already showed channel/pocket anisotropy overlap at
  k-means resolution; this measures the end-to-end consequence.

Usage: python benchmarks/sbam_toy/geometry_benchmark.py [--seeds N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from trails_md.msm.committor import in_box
from trails_md.toy.campaign import run_committor_campaign
from trails_md.toy.potentials import DeadEndWells, EntropicCorridor

DEADEND = dict(
    potential=DeadEndWells(),
    source=[[-2.5, -1.45], [-0.5, 0.5]],
    target=[[1.45, 2.5], [-0.5, 0.5]],
    trap_box=[[-0.5, 0.5], [-1.7, -0.8]],
    n_walkers=10, segment_steps=300, stride=5, n_iterations=100,
    dt=0.002, kT=1.0, committor_cells=50,
)
CORRIDOR = dict(
    potential=EntropicCorridor(),
    source=[[0.0, 0.7], [-0.45, 0.45]],
    target=[[5.3, 6.0], [-0.45, 0.45]],
    trap_box=None,
    n_walkers=10, segment_steps=300, stride=5, n_iterations=150,
    dt=0.002, kT=1.0, committor_cells=50,
)


def run(cfg, seed, **knobs):
    r = run_committor_campaign(
        potential=cfg["potential"], source=cfg["source"], target=cfg["target"],
        n_walkers=cfg["n_walkers"], segment_steps=cfg["segment_steps"],
        stride=cfg["stride"], n_iterations=cfg["n_iterations"], dt=cfg["dt"],
        kT=cfg["kT"], seed=seed, stop_on_hit=True,
        committor_cells=cfg["committor_cells"], **knobs,
    )
    budget = cfg["n_iterations"] * cfg["n_walkers"] * cfg["segment_steps"]
    steps = r.first_hit.total_steps if r.first_hit else budget
    trap_frac = None
    if cfg["trap_box"] is not None:
        respawns = np.asarray(r.seg_starts[cfg["n_walkers"]:])  # after iter 0
        if len(respawns):
            trap_frac = float(in_box(respawns, cfg["trap_box"]).mean())
    return steps, r.first_hit is None, trap_frac


def compare(name, cfg, knob, seeds):
    out = {}
    for label, value in (("on", None), ("off", 0.0)):
        knobs = {} if value is None else {knob: value}
        rows = [run(cfg, s, **knobs) for s in range(seeds)]
        steps = [r[0] for r in rows]
        out[label] = {
            "steps": steps,
            "censored": sum(r[1] for r in rows),
            "trap_frac": [r[2] for r in rows],
        }
        tf = [r[2] for r in rows if r[2] is not None]
        print(f"{name} {knob}={label}: median steps={np.median(steps):.0f} "
              f"censored={out[label]['censored']}"
              + (f" trap-spawn frac={np.mean(tf):.3f}" if tf else ""), flush=True)
    on, off = out["on"]["steps"], out["off"]["steps"]
    wins = sum(a < b for a, b in zip(on, off, strict=False))
    print(f"  -> {knob} on wins {wins}/{seeds} seeds "
          f"(medians {np.median(on):.0f} vs {np.median(off):.0f})\n", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    args = ap.parse_args()
    results = {
        "deadend_trap_penalty": compare("deadend", DEADEND, "trap_penalty", args.seeds),
        "corridor_w_geometry": compare("corridor", CORRIDOR, "w_geometry", args.seeds),
    }
    # For the corridor arm, "on" must force the experimental term on (its
    # default is now 0): rerun with an explicit 0.5.
    print("corridor w_geometry=0.5 (explicit):", flush=True)
    rows = [run(CORRIDOR, s, w_geometry=0.5) for s in range(args.seeds)]
    results["corridor_w_geometry"]["on_explicit"] = {
        "steps": [r[0] for r in rows], "censored": sum(r[1] for r in rows)}
    print(f"  median={np.median([r[0] for r in rows]):.0f} "
          f"censored={sum(r[1] for r in rows)}", flush=True)
    Path(__file__).with_name("geometry_results.json").write_text(
        json.dumps(results, indent=2))
    print("wrote geometry_results.json")


if __name__ == "__main__":
    main()
