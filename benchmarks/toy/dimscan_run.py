"""Dimension-scan discovery benchmark driver (no-knowledge arms vs count-based respawning as the number of observed
coordinates D grows). BUILT, NOT RUN AT SCALE: see docs/work_report/preregistration_dimscan.md.

    python benchmarks/toy/dimscan_run.py --stage A --print-config          # matrix as JSON
    python benchmarks/toy/dimscan_run.py --stage B --count                 # number of runs
    python benchmarks/toy/dimscan_run.py --stage B --workers 32 --out DIR  # run (resumable: finished JSONs are skipped)
    python benchmarks/toy/dimscan_run.py --stage B --shard 3/64 ...        # Slurm array task 3 of 64 (round-robin on a fixed order)
    python benchmarks/toy/dimscan_run.py --stage pilot ...                 # 1-seed pilot cells (D = 2, 6, 20) used for budgets / core-hours

Results: <out>/<stage>/runs/<landscape>__<method>__s<seed>.json (written atomically; existing files are skipped).
Seeds 0-4 are the TUNING seeds (best sweep configuration chosen by KM time-to-all-basins), seeds 5-9 the EVALUATION seeds
(``dimscan_summary.py``). Every arm runs all 10 seeds. Seeds 0-4 are used only for selection (best sweep configuration of a swept arm; best of the
three spawners); every comparison is reported on seeds 5-9 (all-10-seed numbers are given as a sensitivity check).

Stage A: hidden_barrier_mb, mechanism_switch, many_basin at the badcv (reduced local run) budgets, all arms.
Stage B: slowfast_d2_D{2,3,4,5,6,8,12,20,50}_{a,b,c} (``--ds 3`` adds the d_s = 3 family), budgets from STAGE_B_BUDGET.
PLUMED arms (pbmetad_*, opes_*) are run in a fresh worker process per task (maxtasksperchild=1): libtorch autograd inside PLUMED
aborts if the torch Python module is loaded in the same process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SWEEP = [f"bf{b}_h{h}" for b in (10, 30) for h in (1, 2)]
TUNE_SEEDS = list(range(5))
EVAL_SEEDS = list(range(5, 10))
N_SEEDS = 10
MAX_FRAMES = 40000
D_SCAN = (2, 3, 4, 5, 6, 8, 12, 20, 50)
MODES = ("a", "b", "c")

SPAWNERS = ["trailsmd_density_gen", "trailsmd_fps_gen", "least_counts_gen"]
PLUMED_ARMS = [f"pbmetad_{s}" for s in SWEEP] + ["opes_pca", "opes_tica"]
NP_ARMS = [f"pbmetad_np_{s}" for s in SWEEP]  # in-house numpy PBMetaD (cross-check of the PLUMED arm)
WT_ALL = [f"wtmetad_cv_all_{s}" for s in SWEEP]
WT_TRUE = [f"wtmetad_cv_true_{s}" for s in SWEEP]  # reference only (knows the slow CVs)
WT_BAD = {k: [f"wtmetad_cv_{k}_{s}" for s in SWEEP] for k in ("partial", "pca_start")}
SAME_INFO = {k: [f"trailsmd_density_{k}", f"trailsmd_fps_{k}"] for k in ("partial", "pca_start")}

# Stage A: landscape -> (budget, bad-CV kinds available)
STAGE_A = {
    "hidden_barrier_mb": (5_000_000, ("partial", "pca_start")),
    "mechanism_switch": (6_000_000, ("partial", "pca_start")),
    "many_basin": (1_000_000, ("pca_start",)),
}
#: Stage B budget (total walker-steps) per (d_s, mode), from the local pilots (see the pre-registration):
#: 10 x the reference (WTMetaD on the true slow CVs, KM time-to-all-basins ~3.5e4-5.6e4, D-independent) would be
#: 3.5e5-5.6e5, BELOW the time the spawners need even at D = 2 (7e5-1.4e6 over 5 seeds), so the budget is raised to
#: 3e6 = about 2-3 x the slowest pilot spawner time and long enough for plain MD to finish in some seeds (mode b).
#: d_s = 3 (three sequential flips) is scaled by ~3 and NOT piloted.
STAGE_B_BUDGET = {(2, "a"): 3_000_000, (2, "b"): 3_000_000, (2, "c"): 3_000_000,
                  (3, "a"): 10_000_000, (3, "b"): 10_000_000, (3, "c"): 10_000_000}


def arms_stage_a(ln, with_np=True):
    kinds = STAGE_A[ln][1]
    arms = ["plain_md"] + WT_ALL + [f"pbmetad_{s}" for s in SWEEP] + ["opes_pca", "opes_tica"] + SPAWNERS
    if with_np:
        arms += NP_ARMS
    for k in kinds:
        arms += WT_BAD[k] + SAME_INFO[k]
    return arms


def arms_stage_b(with_np=False):
    return ["plain_md"] + WT_ALL + [f"pbmetad_{s}" for s in SWEEP] + ["opes_pca", "opes_tica"] + SPAWNERS + WT_TRUE \
        + (NP_ARMS if with_np else [])


def build(stage, ds=(2,), with_np=None):
    """list of (landscape, method, seed, budget)."""
    out = []
    if stage == "A":
        for ln, (b, _) in STAGE_A.items():
            out += [(ln, m, s, b) for m in arms_stage_a(ln, True if with_np is None else with_np) for s in range(N_SEEDS)]
    elif stage == "B":
        for d in ds:
            for D in D_SCAN:
                if D < d:
                    continue
                for mode in MODES:
                    ln, b = f"slowfast_d{d}_D{D}_{mode}", STAGE_B_BUDGET[(d, mode)]
                    out += [(ln, m, s, b) for m in arms_stage_b(bool(with_np)) for s in range(N_SEEDS)]
    elif stage == "pilot":
        for D in (2, 6, 20):
            ln, b = f"slowfast_d2_D{D}_a", PILOT_BUDGET
            out += [(ln, m, 0, b) for m in PILOT_ARMS]
    else:
        raise ValueError(stage)
    return out


PILOT_BUDGET = 3_000_000
PILOT_ARMS = ["plain_md", "wtmetad_cv_true_bf10_h1", "wtmetad_cv_all_bf10_h1", "pbmetad_np_bf10_h1", "pbmetad_bf10_h1", "opes_pca",
              "opes_tica", "trailsmd_density_gen", "trailsmd_fps_gen", "least_counts_gen"]


def _run_one(task):
    import numpy as np

    from trails_md.toy.baselines import ALL_METHODS
    from trails_md.toy.harness import metrics, pathway
    from trails_md.toy.landscapes import make_landscape

    ln, method, seed, budget, path = task
    t0 = time.time()
    land = make_landscape(ln)
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(ln.encode()), zlib.crc32(method.encode())]))
    err = None
    try:
        rec = ALL_METHODS[method](land, budget, rng, scheme="overdamped", keep_obs=False, seed=seed)
    except ImportError as e:  # PLUMED not installed here: record nothing (the job is re-run where PLUMED exists)
        return ln, method, seed, time.time() - t0, f"SKIPPED (import): {e}"
    t1 = time.time()
    summ = metrics.summarize(rec, land, budget=budget, max_frames=MAX_FRAMES)
    pw = pathway.pathway_summary(rec, land)
    nb = summ["n_basins"]
    fv = np.array([np.inf if v is None else v for v in summ["first_visit"]])
    out = dict(landscape=ln, method=method, seed=seed, scheme="overdamped", wall_run=t1 - t0, wall_score=time.time() - t1,
               n_segments=len(rec), params=rec.params, t_all=float(np.sort(fv)[-1]) if np.isfinite(fv).all() else None,
               tuning_seed=bool(seed < 5), n_hills=rec.params.get("n_hills"), **summ, pathway=pw)
    p = Path(path)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, p)
    return ln, method, seed, time.time() - t0, err


def cost(t):
    ln, m, s, b = t
    c = float(b)
    if m.startswith("pbmetad") or m.startswith("opes"):
        c *= 4.0
    if m.startswith("wtmetad_cv_all") and "D" in ln:
        c *= 1 + int(ln.split("_D")[1].split("_")[0]) / 10
    return -c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "pilot"], required=True)
    ap.add_argument("--ds", type=int, nargs="+", default=[2])
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "toy" / "results" / "dimscan"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard", default=None, help="i/N: this task runs every N-th run of the fixed task order, starting at i")
    ap.add_argument("--no-plumed", action="store_true", help="skip pbmetad_<sweep>/opes_* (PLUMED arms), e.g. on a machine without PLUMED")
    ap.add_argument("--np", dest="with_np", action="store_true", default=None, help="include numpy PBMetaD in stage B")
    ap.add_argument("--landscapes", nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--budget", type=int, default=None, help="override the budget of every run (pilots)")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--print-config", action="store_true")
    a = ap.parse_args(argv)
    tasks = build(a.stage, tuple(a.ds), a.with_np)
    if a.no_plumed:
        tasks = [t for t in tasks if not (t[1].startswith("opes_") or (t[1].startswith("pbmetad_") and not t[1].startswith("pbmetad_np")))]
    if a.landscapes:
        tasks = [t for t in tasks if t[0] in a.landscapes]
    if a.arms:
        tasks = [t for t in tasks if t[1] in a.arms]
    if a.seeds is not None:
        tasks = [t for t in tasks if t[2] in a.seeds]
    if a.budget:
        tasks = [(ln, m, s, a.budget) for ln, m, s, _ in tasks]
    tasks.sort(key=lambda t: (cost(t), t[0], t[1], t[2]))  # deterministic order (needed for --shard)
    if a.shard:
        i, n = (int(v) for v in a.shard.split("/"))
        tasks = tasks[i::n]
    if a.print_config:
        print(json.dumps(dict(n=len(tasks), landscapes=sorted({t[0] for t in tasks}), arms=sorted({t[1] for t in tasks}),
                              budgets={t[0]: t[3] for t in tasks}), indent=1))
        return 0
    outdir = Path(a.out) / a.stage
    (outdir / "runs").mkdir(parents=True, exist_ok=True)
    todo = [(ln, m, s, b, str(outdir / "runs" / f"{ln}__{m}__s{s}.json")) for ln, m, s, b in tasks]
    todo = [t for t in todo if not Path(t[4]).exists()]
    if a.count:
        print(len(tasks), "runs,", len(todo), "not yet done")
        return 0
    print(f"{len(todo)} runs to do ({len(tasks) - len(todo)} done) -> {outdir}", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(a.workers, maxtasksperchild=1) as pool:
        for i, (ln, m, s, dt, err) in enumerate(pool.imap_unordered(_run_one, todo, chunksize=1), 1):
            if err or i % 20 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {time.time() - t0:.0f}s  {ln} {m} s{s} ({dt:.1f}s) {err or ''}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
