"""Before/after RiteWeight-fix comparison on the true-CV benchmark (seeds 0-9).

before: benchmarks/toy/results/trailsmd_true_cv (RiteWeight as in Trails-MD 1.2.0 pre-fix)
after : benchmarks/toy/results/trailsmd_true_cv_rwfix (same seeds, fixed RiteWeight)
Prints median [IQR] of true-CV FES RMSE (kT), popTV (frames), ESS fraction. WTMetaD uses
final-bias reweighting, not RiteWeight, so it is a control: before == after.
"""
import glob, json, sys
import numpy as np
from pathlib import Path

R = Path(__file__).parent / "results"
LANDS = ["muller_brown", "wolfe_quapp", "hidden_barrier_mb"]
METHODS = ["trailsmd_density_true", "trailsmd_fps_true", "wtmetad_true_cvs"]
KEYS = [("fes_rmse", "FES RMSE"), ("pop_err_frames", "popTV"), ("ess_frac", "ESS")]


def load(tag, l, m):
    out = {}
    for s in range(10):
        p = R / tag / "runs" / f"{l}__{m}__s{s}.json"
        out[s] = json.loads(p.read_text())
    return out


def stat(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return "-"
    return f"{np.median(v):.3f} [{np.percentile(v,25):.3f},{np.percentile(v,75):.3f}]"


rows = ["| landscape | method | metric | before | after |", "|---|---|---|---|---|"]
for l in LANDS:
    for m in METHODS:
        b, a = load("trailsmd_true_cv", l, m), load("trailsmd_true_cv_rwfix", l, m)
        assert all(b[s]["n_found"] == a[s]["n_found"] for s in b), "simulations differ"
        for k, name in KEYS:
            rows.append(f"| {l} | {m} | {name} | "
                        f"{stat(r['reweight']['true'][k] for r in b.values())} | "
                        f"{stat(r['reweight']['true'][k] for r in a.values())} |")
print("\n".join(rows))
