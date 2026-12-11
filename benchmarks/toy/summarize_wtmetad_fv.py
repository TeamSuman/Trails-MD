"""Tables for benchmarks/toy/results/wtmetad_fv/summary.md from the run JSONs in runs/.
usage: python benchmarks/toy/summarize_wtmetad_fv.py > tables.md"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "wtmetad_fv" / "runs"
LANDS = ["hidden_barrier_mb", "hidden_barrier_mb_control", "muller_brown_hot", "golf_course_6", "mechanism_switch"]
METHODS = ["plain_md", "wtmetad_true_cvs", "fv_atlas_obs", "fv_atlas_true", "wtmetad_fv_obs", "wtmetad_fv"]
SWEEP = ["wtmetad_fv_f10", "wtmetad_fv", "wtmetad_fv_f50"]
COMBO = ("wtmetad_fv", "wtmetad_fv_obs", "wtmetad_fv_f10", "wtmetad_fv_f50")
P_UNFLOORED = 1e-9

runs = defaultdict(dict)
for p in sorted(glob.glob(str(ROOT / "*.json"))):
    r = json.load(open(p))
    runs[(r["landscape"], r["method"])][r["seed"]] = r


def med(v, nd=2):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return "-" if not v else f"{np.median(v):.{nd}f}"


def mean(v, nd=2):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return "-" if not v else f"{np.mean(v):.{nd}f}"


def fvs(rs):
    return [r["fv"] for r in rs if "fv" in r]


def err_cov(rs):
    src = fvs(rs) or [r["md_rates"] for r in rs if r.get("md_rates")]
    return ([x.get("rate_log10_err") for x in src], [x.get("rate_coverage95") for x in src])


def table(lands, methods, seeds=None):
    out = ["| landscape | method | seeds | states found (median, min) / basins | rate log10 err (median) | coverage95 (mean) | "
           "certified | false cert | median log10(p_claim/p_true), p_true>1e-9 (n) | steps to certify (median, certified) | "
           "cost split of steps_used: phase1 / dephase+qsd / probe / settle |", "|" + "---|" * 11]
    for ln in lands:
        for m in methods:
            d = runs.get((ln, m), {})
            rs = [d[s] for s in sorted(d) if seeds is None or s < seeds]
            if not rs:
                continue
            f = fvs(rs)
            nf = [r["n_found"] for r in rs]
            e, c = err_cov(rs)
            row = [ln, m, str(len(rs)), f"{med(nf, 1)}, {min(nf)} / {rs[0]['n_basins']}", med(e), mean(c)]
            if f:
                unf = [x["log10_p_ratio"] for x in f if x.get("p_true") is not None and x["p_true"] > P_UNFLOORED]
                fc = [x["false_cert"] for x in f if x.get("false_cert") is not None]
                stc = [x["steps_to_certify"] for x in f if x.get("steps_to_certify")]
                tot = lambda k: mean([x.get(k, 0.0) for x in f])  # noqa: E731
                row += [f"{sum(x['certified'] for x in f)}/{len(f)}", f"{sum(fc)}/{len(fc)}" if fc else "-",
                        f"{med(unf)} ({len(unf)})", f"{np.median(stc):.2e}" if stc else "-",
                        f"{tot('phase1_frac')} / {mean([x.get('dephase_frac', 0) + x.get('qsd_frac', 0) for x in f])} / "
                        f"{tot('probe_frac')} / {tot('settle_frac')}"]
            else:
                row += ["n/a"] * 5
            out.append("| " + " | ".join(row) + " |")
    return out


def paired(lands):
    out = ["| landscape | seeds | wtmetad_true_cvs found | wtmetad_fv found | wtmetad_fv_obs found | fv_atlas_true found | fv_atlas_obs found | "
           "combo >= WTMetaD (per seed, wtmetad_fv / _obs) |", "|" + "---|" * 8]
    for ln in lands:
        w = runs.get((ln, "wtmetad_true_cvs"), {})
        cells, ok = [], {}
        for m in ("wtmetad_true_cvs", "wtmetad_fv", "wtmetad_fv_obs", "fv_atlas_true", "fv_atlas_obs"):
            d = runs.get((ln, m), {})
            cells.append("-" if not d else ",".join(str(d[s]["n_found"]) for s in sorted(d)))
        for m in ("wtmetad_fv", "wtmetad_fv_obs"):
            d = runs.get((ln, m), {})
            sh = [s for s in d if s in w]
            ok[m] = f"{sum(d[s]['n_found'] >= w[s]['n_found'] for s in sh)}/{len(sh)}" if sh else "-"
        n = len(runs.get((ln, "wtmetad_fv"), {}))
        out.append(f"| {ln} | {n} | " + " | ".join(cells) + f" | {ok['wtmetad_fv']} / {ok['wtmetad_fv_obs']} |")
    return out


def pooled():
    out = ["| pool | runs | certified | false certs | median log10 ratio, p_true>1e-9 (n) | rate err median | coverage95 mean |", "|---|---|---|---|---|---|---|"]
    for m in METHODS[2:]:
        f, e, c = [], [], []
        for ln in LANDS:
            rs = list(runs.get((ln, m), {}).values())
            f += fvs(rs)
            ee, cc = err_cov(rs)
            e += ee
            c += cc
        if not f:
            continue
        unf = [x["log10_p_ratio"] for x in f if x.get("p_true") is not None and x["p_true"] > P_UNFLOORED]
        fc = [x["false_cert"] for x in f if x.get("false_cert") is not None]
        out.append(f"| {m} | {len(f)} | {sum(x['certified'] for x in f)} | {sum(fc)}/{len(fc)} | {med(unf)} ({len(unf)}) | {med(e)} | {mean(c)} |")
    return out


def seeds_info():
    out = ["| landscape | method | n_seeds (mean) | atlas modelled states (mean) |", "|---|---|---|---|"]
    for ln in LANDS:
        for m in COMBO[:2]:
            rs = list(runs.get((ln, m), {}).values())
            f = fvs(rs)
            if not f:
                continue
            out.append(f"| {ln} | {m} | {mean([x.get('n_seeds') for x in f], 1)} | {mean([x['n_states_active'] + x['n_unsettled'] for x in f], 1)} |")
    return out


if __name__ == "__main__":
    print("## Per-landscape side by side\n")
    print("\n".join(table(LANDS, METHODS)))
    print("\n## States found per seed (same seed index across methods)\n")
    print("\n".join(paired(LANDS)))
    print("\n## Pooled over landscapes with FV scores\n")
    print("\n".join(pooled()))
    print("\n## Seeds and atlas states\n")
    print("\n".join(seeds_info()))
    print("\n## f sweep, hidden_barrier_mb, seeds 0-2\n")
    print("\n".join(table(["hidden_barrier_mb"], SWEEP, seeds=3)))
