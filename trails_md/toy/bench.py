"""Benchmark CLI: ``python -m trails_md.toy.bench --landscapes ... --methods ... --seeds 20 --budget N``.

One JSON per (landscape, method, seed) under ``benchmarks/toy/results/<tag>/runs/``; afterwards
``summary.md`` and ``summary.csv`` are (re)built from every JSON in that directory, so a run can be
resumed or extended (existing JSON is skipped unless ``--force``). Parallel over all tasks with
multiprocessing."""

from __future__ import annotations

import os

# one BLAS thread per worker process: the pool already uses every CPU (must precede the numpy import)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# repo-root benchmarks/toy/results (kept out of the installed package)
RESULTS = Path(__file__).resolve().parents[2] / "benchmarks" / "toy" / "results"
CACHE = Path(__file__).resolve().parents[2] / "benchmarks" / "toy" / "cache"  # exact-rate truth caches
QUICK_LANDSCAPES = ["muller_brown", "mechanism_switch", "embedded_switches"]


def _landscape_names():
    from trails_md.toy.landscapes import FV_ONLY, LANDSCAPES
    # test fixtures, FV-only landscapes and the Devergne reproduction model are not part of the default "all"
    return [n for n in LANDSCAPES if n not in FV_ONLY and n != "devergne_2d"]


def _run_one(task):
    from trails_md.toy.baselines import ALL_METHODS as BASELINES
    from trails_md.toy.harness import metrics
    from trails_md.toy.landscapes import make_landscape

    name, method, seed, budget, scheme, path, max_frames, do_rw = task
    t0 = time.time()
    land = make_landscape(name)
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode()), zlib.crc32(method.encode())]))
    rec = BASELINES[method](land, budget, rng, scheme=scheme, keep_obs=False, seed=seed)
    t1 = time.time()
    summ = metrics.summarize(rec, land, budget=budget, max_frames=max_frames)
    extra_out = {}
    if rec.extra or method == "plain_md":
        from trails_md.toy.harness import config, fv_metrics
        from trails_md.toy.truth.rates import rate_truth

        rt = rate_truth(land, cache_dir=CACHE)
        if rec.extra:
            extra_out["fv"] = fv_metrics.fv_scores(rec, land, rt, summ=summ)
        elif rt is not None:  # oracle plain-MD rate MLE (biased methods have no unbiased rate estimate)
            extra_out["md_rates"] = fv_metrics.md_rate_estimate(rec, rt, dt=config.default_dt(land))
    out = dict(landscape=name, method=method, seed=seed, scheme=scheme, wall_run=t1 - t0,
               wall_score=time.time() - t1, n_segments=len(rec), params=rec.params, **summ, **extra_out)
    if do_rw:
        from trails_md.toy.harness import reweight

        t2 = time.time()
        out["reweight"] = reweight.analyze(rec, land, seed=seed)
        out["wall_reweight"] = time.time() - t2
    Path(path).write_text(json.dumps(out))
    return name, method, seed, time.time() - t0


def _fmt_iqr(v):
    v = np.asarray(v, float)
    return f"{np.median(v):.1f} [{np.percentile(v, 25):.1f}, {np.percentile(v, 75):.1f}]"


def summarize_dir(outdir: Path):
    from trails_md.toy.harness.metrics import km_median_first_visit

    runs = [json.loads(p.read_text()) for p in sorted((outdir / "runs").glob("*.json"))]
    groups: dict = {}
    for r in runs:
        groups.setdefault((r["landscape"], r["method"]), []).append(r)
    rows = []
    for (ln, m), rs in sorted(groups.items()):
        fv = np.array([[np.inf if v is None else v for v in r["first_visit"]] for r in rs])
        budget = rs[0]["budget"]
        km = km_median_first_visit(fv, budget)
        er = [r["edge_recall"] for r in rs if r["edge_recall"] is not None]
        rows.append(dict(
            landscape=ln, method=m, n_seeds=len(rs), budget=budget, n_basins=rs[0]["n_basins"],
            found_median=float(np.median([r["n_found"] for r in rs])),
            found_q25=float(np.percentile([r["n_found"] for r in rs], 25)),
            found_q75=float(np.percentile([r["n_found"] for r in rs], 75)),
            found_mean=float(np.mean([r["n_found"] for r in rs])),
            edge_recall_mean=float(np.mean(er)) if er else None,
            revisit_mean=float(np.mean([r["revisit"] for r in rs])),
            above_cap_mean=float(np.mean([r["above_cap"] for r in rs])),
            km_median_first_visit=";".join("inf" if not np.isfinite(k) else f"{k:.0f}" for k in km),
            wall_run_mean=float(np.mean([r["wall_run"] for r in rs])),
        ))
    if not rows:
        return rows
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Baseline benchmark summary", "",
             "basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap "
             "fraction: mean over seeds (`-` = landscape has no truth edges).", "",
             "| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        er = "-" if r["edge_recall_mean"] is None else f"{r['edge_recall_mean']:.2f}"
        lines.append(f"| {r['landscape']} | {r['budget']:.2e} | {r['n_seeds']} | {r['method']} | "
                     f"{r['found_median']:.0f} [{r['found_q25']:.0f}, {r['found_q75']:.0f}] / {r['n_basins']} | "
                     f"{er} | {r['revisit_mean']:.2f} | {r['above_cap_mean']:.3f} |")
    lines += ["", "## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)", ""]
    for r in rows:
        ks = r["km_median_first_visit"].split(";")
        shown = ", ".join(f"{i}:{k}" for i, k in enumerate(ks[:8])) + (" ..." if len(ks) > 8 else "")
        lines.append(f"- {r['landscape']} / {r['method']}: {shown}")
    lines += _fv_section(groups)
    lines += _reweight_section(groups, outdir)
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    return rows


def _med_iqr(v, nd=2):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "-"
    return f"{np.median(v):.{nd}f} [{np.percentile(v, 25):.{nd}f}, {np.percentile(v, 75):.{nd}f}]"


def _fv_section(groups):
    """FV/atlas table: rows for FV-atlas runs (``fv``) and plain-MD oracle rates (``md_rates``)."""
    rows = []
    with_fv = {ln for (ln, _), rs in groups.items() if any("fv" in r for r in rs)}
    for (ln, m), rs in sorted(groups.items()):
        if ln not in with_fv:  # landscapes without an FV run are not part of this table
            continue
        fv = [r["fv"] for r in rs if "fv" in r]
        md = [r["md_rates"] for r in rs if r.get("md_rates")]
        src = fv if fv else md
        mean = lambda v: "-" if not v else f"{np.mean(v):.2f}"  # noqa: E731
        cov = [x["rate_coverage95"] for x in src if x.get("rate_coverage95") is not None]
        err = [x["rate_log10_err"] for x in src if x.get("rate_log10_err") is not None]
        row = [ln, m, str(len(rs)), _med_iqr([r["n_found"] for r in rs], 0) + f" / {rs[0]['n_basins']}",
               _med_iqr(err) if err else "n/a", mean(cov)]
        if fv:
            rec_ = [x["channel_recall"] for x in fv if x.get("channel_recall") is not None]
            cert = [x["certified"] for x in fv]
            fc = [x["false_cert"] for x in fv if x.get("false_cert") is not None]
            lr = [x["log10_p_ratio"] for x in fv if x.get("log10_p_ratio") is not None]
            stc = [x["steps_to_certify"] for x in fv if x.get("steps_to_certify")]
            row += [mean(rec_), mean(cert), mean(fc), _med_iqr(lr) if lr else "-",
                    f"{np.median(stc):.2e} ({len(stc)}/{len(fv)})" if stc else "-",
                    mean([x["probe_frac"] for x in fv]), mean([x["settle_frac"] for x in fv]),
                    ", ".join(f"{k}:{sum(1 for x in fv if k in x['flag_counts'])}"
                              for k in sorted({k for x in fv for k in x["flag_counts"]})) or "-"]
        else:
            row += ["n/a"] * 8
        rows.append(row)
    if not rows:
        return []
    out = ["", "## FV / atlas: rates, certification, cost", "",
           "States found: median [IQR] true basins visited. Rate error: median over seeds of the per-run median "
           "|log10(k_hat/k_exact)| over edges with >= 5 events (FV: atlas rates; plain_md: oracle MLE with core "
           "lumping; `n/a`: biased methods give no unbiased rates). Coverage95: fraction of such edges whose "
           "95 % interval contains the exact rate. Channel recall: exact channels with k*T_s >= 3 found. "
           "Certified / false-cert: fraction of runs. log10(p_claim/p_true): median [IQR] (>= 0 is conservative). "
           "Cost to certify: median steps (certified runs / runs). probe/settle: fraction of the budget.", "",
           "| landscape | method | seeds | states found | rate err | coverage95 | channel recall | certified | "
           "false cert | log10(p_claim/p_true) | cost to certify | probe frac | settle frac | flags (runs) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _reweight_section(groups, outdir):
    """Median [IQR] table of post-hoc reweighting / crude-MSM scores (runs carrying a 'reweight' entry)."""
    keys = ["macro_recovered", "macro_spurious", "macro_n", "pop_err_frames", "pop_err_msm", "fes_rmse", "ess_frac"]
    rows, out = [], []
    for (ln, m), rs in sorted(groups.items()):
        rs = [r for r in rs if "reweight" in r]
        if not rs:
            continue
        row = dict(landscape=ln, method=m, n_seeds=len(rs), n_basins=rs[0]["n_basins"], weights=rs[0]["reweight"]["weights"],
                   found=_med_iqr([r["n_found"] for r in rs], 0))
        for sp in ("true", "obs"):
            for k in keys:
                row[f"{sp}_{k}"] = _med_iqr([r["reweight"][sp].get(k) for r in rs], 0 if k.startswith("macro") else 3)
        rows.append(row)
    if not rows:
        return []
    import csv as _csv
    with open(outdir / "reweight_summary.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out += ["", "## Post-hoc reweighting + crude MSM (median [Q1, Q3] over seeds)", "",
            "weights: RiteWeight (unbiased methods) or WTMetaD final-bias. MSM: k-means microstates, lag 1 frame, spectral "
            "lumping. rec/spur = true basins matched by a macrostate (>=70 % weighted purity) / unmatched macrostates. "
            "popTV = total-variation error of basin populations (reweighted frames | MSM stationary); FES = RMSE in kT over "
            "sampled bins with exact F < 10 kT (d<=3; `-` otherwise).", ""]
    for sp, title in (("true", "MSM / FES on true CVs"), ("obs", "MSM / FES on observed features")):
        out += [f"### {title}", "",
                "| landscape | method | seeds | basins found | macro rec | macro spur | popTV frames | popTV MSM | FES RMSE | ESS frac |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['landscape']} | {r['method']} | {r['n_seeds']} | {r['found']} / {r['n_basins']} | "
                       f"{r[sp + '_macro_recovered']} | {r[sp + '_macro_spurious']} | {r[sp + '_pop_err_frames']} | "
                       f"{r[sp + '_pop_err_msm']} | {r[sp + '_fes_rmse']} | {r[sp + '_ess_frac']} |")
        out.append("")
    return out


def main(argv=None):
    from trails_md.toy.baselines import BASELINES, SOTA_ARMS
    from trails_md.toy.harness import config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--landscapes", nargs="+", default=None, help="names or 'all'; append @deepest to start in the deepest basin")
    ap.add_argument("--methods", nargs="+", default=None, help="names or 'all'")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--budget", type=float, default=None, help="steps for every landscape (default: per-landscape table)")
    ap.add_argument("--scheme", default="overdamped", choices=["overdamped", "baoab"])
    ap.add_argument("--tag", default=None, help="results subdirectory (default 'quick' or 'default')")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="2 seeds, small budget, 3 landscapes (CI smoke)")
    ap.add_argument("--force", action="store_true", help="rerun even if the JSON exists")
    ap.add_argument("--seeds-for", nargs="*", default=[], metavar="LANDSCAPE=N", help="per-landscape seed override")
    ap.add_argument("--max-frames", type=int, default=config.BENCH_MAX_FRAMES)
    ap.add_argument("--reweight", action="store_true", help="also run harness.reweight.analyze on every run")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--fv-budgets", action="store_true",
                    help="use the FV benchmark budget table (config.FV_BUDGET) and, without --landscapes/--methods, "
                         "its landscapes and methods")
    ap.add_argument("--fv-quick", action="store_true",
                    help="FV quick mode: double_well_1d_h5@3e6, muller_brown_hot@1e7, hidden_barrier_mb_control@2e7; "
                         "3 seeds; fv_atlas_obs, plain_md, wtmetad_true_cvs (tag fv_quick)")
    ap.add_argument("--out", default=None, help="results root (default benchmarks/toy/results)")
    a = ap.parse_args(argv)

    lands = a.landscapes
    table = None
    if a.fv_quick:
        table = config.FV_QUICK_BUDGET
        lands = lands or list(table)
        a.methods = a.methods or config.FV_QUICK_METHODS
        a.seeds, a.tag = (3 if a.seeds == 20 else a.seeds), a.tag or "fv_quick"
    elif a.fv_budgets:
        table = config.FV_BUDGET
        lands = lands or list(table)
        a.methods = a.methods or config.FV_METHODS
        a.tag = a.tag or "fv_full"
    if not lands or lands == ["all"]:
        lands = QUICK_LANDSCAPES if (a.quick and not a.landscapes) else _landscape_names()
    methods = list(BASELINES) if (not a.methods or a.methods == ["all"]) else a.methods
    for n in methods:
        if n not in BASELINES and n not in SOTA_ARMS:
            ap.error(f"unknown method {n}")
    seeds = 2 if a.quick else a.seeds
    over = {} if (a.quick or table is not None) else dict(config.BENCH_SEEDS_OVERRIDE) if a.budget is None else {}
    over.update({k: int(v) for k, v in (s.split("=") for s in a.seeds_for)})
    tag = a.tag or ("quick" if a.quick else "default")
    outdir = Path(a.out or RESULTS) / tag
    (outdir / "runs").mkdir(parents=True, exist_ok=True)

    tasks = []
    for ln in lands:
        if a.budget is not None:
            budget = int(a.budget)
        elif table is not None:
            budget = int(table[ln])
        elif a.quick:
            budget = config.QUICK_BUDGET
        else:
            base = ln.partition('@')[0]
            budget = int(config.BENCH_BUDGET.get(base) or config.FV_BUDGET[base])
        for m in methods:
            for s in range(min(over.get(ln.partition('@')[0], seeds), seeds)):
                p = outdir / "runs" / f"{ln}__{m}__s{s}.json"
                if a.force or not p.exists():
                    tasks.append((ln, m, s, budget, a.scheme, str(p), a.max_frames, a.reweight))
    if not a.summary_only and tasks and any(m.startswith(("fv_", "wtmetad_fv")) or m == "plain_md" for m in methods):
        # build (and cache) exact rate truths once in the parent so workers do not each recompute the 3-D grids
        from trails_md.toy.landscapes import LANDSCAPES
        from trails_md.toy.truth.rates import rate_truth
        for ln in sorted({t[0] for t in tasks}):
            t0 = time.time()
            rate_truth(LANDSCAPES[ln](), cache_dir=CACHE)
            print(f"rate truth {ln}: {time.time() - t0:.1f}s", flush=True)
    if not a.summary_only and tasks:
        # slowest method first so the pool stays busy
        order = {"fv_atlas_obs": -1, "fv_atlas_true": -1, "wtmetad_fv": -1, "wtmetad_fv_obs": -1, "mechanism_switch": 0, "wtmetad_true_cvs": 0, "fps": 1, "least_counts": 2, "pathgennie_escape": 3, "plain_md": 4}
        tasks.sort(key=lambda t: (order.get(t[1], 9), -t[3]))
        print(f"{len(tasks)} runs -> {outdir}", flush=True)
        t0 = time.time()
        with Pool(a.workers, maxtasksperchild=1) as pool:  # fresh process per run: see plumed_bridge (torch)
            for i, (ln, m, s, dt) in enumerate(pool.imap_unordered(_run_one, tasks, chunksize=1), 1):
                if i % 20 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}] {time.time() - t0:.0f}s  last: {ln} {m} s{s} ({dt:.1f}s)", flush=True)
    rows = summarize_dir(outdir)
    print(f"summary: {outdir / 'summary.md'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
