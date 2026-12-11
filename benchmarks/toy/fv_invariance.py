"""Roux-2021-style invariance checks of the FV atlas rates (docs/fv_atlas_spec.md section 4).

Rates must not depend on algorithmic knobs: Omega size ``c_omega``, sync interval ``sync_steps``,
detection interval ``check_every``. Each variant is run on the same landscapes/seeds as the default
and every (edge, seed) rate is compared with the default's: pass = |k - k_def| <= 2 sqrt(s^2 + s_def^2)
with s the Gamma-posterior standard deviation ((hi - lo) / 3.92). Overdamped only.

    python benchmarks/toy/fv_invariance.py --quick      # muller_brown_hot, c_omega in {1, 2, 4}, 3 seeds, 2e7 steps
    python benchmarks/toy/fv_invariance.py              # full sweep (double_well_1d_h6, muller_brown_hot, mechanism_switch; 5 seeds)

Burn-in (tau_dec vs 2 tau_dec) is checked inside the driver (flag ``nonstationary``), not here.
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
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VARIANTS = {  # name -> FVConfig overrides
    "default": {},
    "c1": dict(c_omega=1.0), "c4": dict(c_omega=4.0),
    "sync50": dict(sync_steps=50), "sync200": dict(sync_steps=200),
    "check1": dict(check_every=1),
}
QUICK = dict(landscapes={"muller_brown_hot": 20_000_000}, variants=["default", "c1", "c4"], seeds=3)
FULL = dict(landscapes={"double_well_1d_h6": 10_000_000, "muller_brown_hot": 20_000_000,
                        "mechanism_switch": 400_000_000},
            variants=["default", "c1", "c4", "sync50", "sync200", "check1"], seeds=5)


def _run(task):
    name, variant, seed, budget, path = task
    from trails_md.toy.baselines import BASELINES
    from trails_md.toy.harness import fv_metrics
    from trails_md.toy.landscapes import LANDSCAPES
    from trails_md.toy.truth.rates import rate_truth

    t0 = time.time()
    land = LANDSCAPES[name]()
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode()), zlib.crc32(variant.encode())]))
    rec = BASELINES["fv_atlas_obs"](land, budget, rng, scheme="overdamped", seed=seed, **VARIANTS[variant])
    rt = rate_truth(land, cache_dir=ROOT / "benchmarks" / "toy" / "cache")
    edges = fv_metrics.fv_edge_table(rec.extra, rt)
    out = dict(landscape=name, variant=variant, seed=seed, budget=budget, wall=time.time() - t0,
               edges={f"{a}->{b}": list(map(float, v)) for (a, b), v in edges.items()},
               exact={f"{a}->{b}": float(rt.K[a, b]) for a in range(len(rt.K)) for b in range(len(rt.K)) if a != b},
               certified=rec.extra["certified"], p_escape=rec.extra["p_escape"], steps_used=int(rec.steps_used))
    Path(path).write_text(json.dumps(out))
    return name, variant, seed


def _sd(v):
    return max((v[2] - v[1]) / 3.92, 1e-12)


def summarize(outdir: Path):
    runs = [json.loads(p.read_text()) for p in sorted((outdir / "runs").glob("*.json"))]
    by = {(r["landscape"], r["variant"], r["seed"]): r for r in runs}
    lines = ["# FV rate invariance (variant vs default, 2 sigma)", "",
             "| landscape | variant | (edge, seed) pairs | within 2 sigma | median log10(k_var/k_def) | median |log10 err| vs exact |",
             "|---|---|---|---|---|---|"]
    verdict = {}
    for ln in sorted({r["landscape"] for r in runs}):
        for var in sorted({r["variant"] for r in runs if r["landscape"] == ln} - {"default"}):
            ok, ratios, errs = [], [], []
            for (l, v, s), r in by.items():
                d = by.get((ln, "default", s))
                if l != ln or v != var or d is None:
                    continue
                for e, x in r["edges"].items():
                    errs.append(abs(np.log10(x[0] / r["exact"][e])))
                    if e in d["edges"]:
                        y = d["edges"][e]
                        ok.append(abs(x[0] - y[0]) <= 2 * np.hypot(_sd(x), _sd(y)))
                        ratios.append(np.log10(x[0] / y[0]))
            frac = float(np.mean(ok)) if ok else float("nan")
            verdict[(ln, var)] = frac
            lines.append(f"| {ln} | {var} | {len(ok)} | {frac:.2f} | {np.median(ratios) if ratios else float('nan'):+.3f} | "
                         f"{np.median(errs) if errs else float('nan'):.3f} |")
    allok = [f for f in verdict.values() if np.isfinite(f)]
    lines += ["", f"pass criterion: >= 0.80 of (edge, seed) pairs within 2 sigma. "
                  f"Overall: {'PASS' if allok and min(allok) >= 0.8 else 'FAIL'} (min {min(allok) if allok else float('nan'):.2f})"]
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = QUICK if a.quick else FULL
    seeds = a.seeds or cfg["seeds"]
    outdir = Path(a.out or ROOT / "benchmarks" / "toy" / "results" / ("fv_invariance_quick" if a.quick else "fv_invariance"))
    (outdir / "runs").mkdir(parents=True, exist_ok=True)
    tasks = [(ln, v, s, b, str(outdir / "runs" / f"{ln}__{v}__s{s}.json"))
             for ln, b in cfg["landscapes"].items() for v in cfg["variants"] for s in range(seeds)
             if a.force or not (outdir / "runs" / f"{ln}__{v}__s{s}.json").exists()]
    if tasks:
        from trails_md.toy.landscapes import LANDSCAPES
        from trails_md.toy.truth.rates import rate_truth
        for ln in cfg["landscapes"]:
            rate_truth(LANDSCAPES[ln](), cache_dir=ROOT / "benchmarks" / "toy" / "cache")
        t0 = time.time()
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_run, tasks), 1):
                print(f"[{i}/{len(tasks)}] {time.time() - t0:.0f}s {r}", flush=True)
    summarize(outdir)


if __name__ == "__main__":
    main()
