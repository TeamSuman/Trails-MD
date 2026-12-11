"""Sub-optimal-CV discovery benchmark driver (WTMetaD on bad CVs vs low-knowledge arms).

    python benchmarks/toy/badcv_run.py                 # the reduced matrix that was run locally (<= ~1 h on 4 cores)
    python benchmarks/toy/badcv_run.py --full          # the full matrix (cluster; sizes below), same code path
    python benchmarks/toy/badcv_run.py --print-config  # dump the matrix as JSON and exit

Results: benchmarks/toy/results/badcv/runs/<landscape>__<method>__s<seed>.json (existing files are skipped, so a
run can be resumed). Analysis: benchmarks/toy/badcv_summary.py."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOW = ["trailsmd_density_gen", "trailsmd_fps_gen", "least_counts_gen", "fps_gen", "pathgennie_gen"]
FULL_SWEEP = [f"{b}_h{h}" for b in (10, 30) for h in (1, 2)]


def wt(kind, sweep):
    return [f"wtmetad_cv_{kind}_bf{s}" for s in sweep]


def cfgs(kinds, true_sweep, bad_sweep):
    out = []
    for k in kinds:
        out += wt(k, true_sweep if k == "true" else bad_sweep)
    return out


DEF2 = ["10_h1", "30_h2"]  # reduced sweep used for the reference / expensive cells
# landscape -> (budget, seeds, methods); reduced (what was run locally)
REDUCED = {
    "muller_brown_hot": (1_000_000, 5, cfgs(["true", "partial", "rotated", "pca_start"], DEF2, FULL_SWEEP) + LOW
                         + ["wtmetad_true_cvs_fair"]),  # exact-hill reference implementation (grid-vs-exact check)
    "hidden_barrier_mb": (5_000_000, 3, cfgs(["true", "partial", "pca_start"], DEF2, FULL_SWEEP) + LOW
                          + ["trailsmd_density_obs"]),
    "mechanism_switch": (6_000_000, 3, cfgs(["true", "partial", "pca_start"], DEF2, FULL_SWEEP) + LOW),
    "many_basin": (1_000_000, 3, cfgs(["true", "pca_start"], ["10_h1"], FULL_SWEEP) + LOW),
    "embedded_switches": (1_500_000, 3, cfgs(["true", "pca_start"], DEF2, DEF2) + LOW + ["trailsmd_density_obs"]),
    # optional, ported from claude/project-thread-d9c8zr @ ec6dc89 (2-D: pca_start would be a rotation of the full space, skipped)
    "decoy_trap": (2_000_000, 3, cfgs(["true", "partial"], DEF2, FULL_SWEEP) + LOW),
}
# full matrix for a cluster run: 20 seeds, 4 x budgets, the whole sweep for every CV (incl. true)
FULL = {
    "muller_brown_hot": (4_000_000, 20, cfgs(["true", "partial", "rotated", "pca_start"], FULL_SWEEP, FULL_SWEEP) + LOW),
    "hidden_barrier_mb": (20_000_000, 10, cfgs(["true", "partial", "pca_start"], FULL_SWEEP, FULL_SWEEP) + LOW
                          + ["trailsmd_density_obs"]),
    "mechanism_switch": (24_000_000, 10, cfgs(["true", "partial", "pca_start"], FULL_SWEEP, FULL_SWEEP) + LOW),
    "many_basin": (4_000_000, 10, cfgs(["true", "pca_start"], FULL_SWEEP, FULL_SWEEP) + LOW),
    "embedded_switches": (6_000_000, 10, cfgs(["true", "pca_start"], FULL_SWEEP, FULL_SWEEP) + LOW
                          + ["trailsmd_density_obs"]),
    "decoy_trap": (8_000_000, 10, cfgs(["true", "partial"], FULL_SWEEP, FULL_SWEEP) + LOW),
}
MAX_FRAMES = 40000  # scoring resolution (the bench default 6000 is too coarse for edge detection here)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--print-config", action="store_true")
    ap.add_argument("--landscapes", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="badcv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = FULL if a.full else REDUCED
    if a.landscapes:
        cfg = {k: v for k, v in cfg.items() if k in a.landscapes}
    if a.print_config:
        print(json.dumps({k: dict(budget=v[0], seeds=v[1], methods=v[2]) for k, v in cfg.items()}, indent=1))
        return 0
    from trails_md.toy import bench

    outdir = Path(a.out or bench.RESULTS) / a.tag
    (outdir / "runs").mkdir(parents=True, exist_ok=True)
    tasks = []
    for ln, (budget, seeds, methods) in cfg.items():
        for m in methods:
            for s in range(seeds):
                p = outdir / "runs" / f"{ln}__{m}__s{s}.json"
                if not p.exists():
                    tasks.append((ln, m, s, budget, "overdamped", str(p), MAX_FRAMES, False))

    def cost(t):  # crude: WTMetaD (esp. exact-mode 5-D and 4-D grids) first, then the spawners
        m, b = t[1], t[3]
        return -(b * (3.0 if m.startswith("wtmetad") else 1.0) * (4.0 if t[0] in ("many_basin", "embedded_switches") else 1.0))

    tasks.sort(key=cost)
    print(f"{len(tasks)} runs -> {outdir}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (ln, m, s, dt) in enumerate(pool.imap_unordered(bench._run_one, tasks, chunksize=1), 1):
            if i % 10 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] {time.time() - t0:.0f}s  last: {ln} {m} s{s} ({dt:.1f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
