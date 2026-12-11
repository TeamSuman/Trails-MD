"""Are the basins that trailsmd_density_* finds genuine? Re-run one seed (same RNG derivation as bench.py, so the
run is bit-identical to results/density_check/runs/*__s<seed>.json) and score, per true basin label:
  - n_frames / n_segments: scored frames inside the basin and distinct segments that visit it,
  - budget_share: fraction of the budget spent there (sum of frame weights),
  - max_run_frames: longest run of consecutive frames inside the basin within one segment (dwell, not a touch),
  - e_min_kT: lowest V - V_min(truth minimum) in the basin (V at frames, in kT),
  - dist_to_min: distance from the frame closest to the true minimum, in latent units.
Basin labels come from ``land.basin_of(latent x)`` (truth), not from the observation map, so a label counted as
found is a true basin of the latent landscape. Writes results/density_check/distinctness_<landscape>_<method>_s<seed>.json.
usage: python benchmarks/toy/density_distinctness.py LANDSCAPE METHOD SEED BUDGET"""
import json
import os
import sys
import zlib
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trails_md.toy.baselines import BASELINES  # noqa: E402
from trails_md.toy.harness import metrics  # noqa: E402
from trails_md.toy.landscapes import LANDSCAPES  # noqa: E402


def main(name, method, seed, budget):
    land = LANDSCAPES[name]()
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode()), zlib.crc32(method.encode())]))
    rec = BASELINES[method](land, budget, rng, scheme="overdamped", keep_obs=False, seed=seed)
    from trails_md.toy.harness import config
    sc = metrics._scored(rec, land, max_frames=config.BENCH_MAX_FRAMES)
    mins = land.truth().minima
    out = {"landscape": name, "method": method, "seed": seed, "budget": budget, "basins": []}
    for b, m in enumerate(mins):
        idx = np.nonzero(sc.label == b)[0]
        if len(idx) == 0:
            out["basins"].append({"label": b, "found": False})
            continue
        seg, fr = sc.seg[idx], sc.frame[idx]
        runs, best, cur = 0, 0, 0
        prev = (-1, -2)
        for s, f in zip(seg, fr):  # frames are stored in (segment, frame) order
            cur = cur + 1 if (s == prev[0] and f == prev[1] + 1) else 1
            best = max(best, cur)
            prev = (s, f)
        x = sc.x[idx]
        d = np.linalg.norm(x - m.x[None], axis=1)
        out["basins"].append(dict(
            label=b, found=True, n_frames=int(len(idx)), n_segments=int(len(np.unique(seg))),
            budget_share=float(sc.w[idx].sum() / sc.w.sum()), max_run_frames=int(best),
            e_min_kT=float((land.energy(x).min() - m.energy) / land.kT), dist_to_min=float(d.min()),
            first_visit=float(sc.t[idx].min())))
    p = ROOT / "benchmarks" / "toy" / "results" / "density_check" / f"distinctness_{name}_{method}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1))
    print(p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(float(sys.argv[4])))
