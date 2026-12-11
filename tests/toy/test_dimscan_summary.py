"""Held-out selection and bootstrap CIs of benchmarks/toy/dimscan_summary.py on synthetic run JSONs."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dimscan_summary", ROOT / "benchmarks" / "toy" / "dimscan_summary.py")
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)

B = 1_000_000


def put(d, ln, method, seed, t_all, nb=4, found=None):
    fv = [0.0] + [t_all * f if t_all is not None else None for f in (0.3, 0.6)] + [t_all]
    found = nb if t_all is not None else 2
    if t_all is None:
        fv = [0.0, 1e5, None, None]
    r = dict(landscape=ln, method=method, seed=seed, first_visit=fv, n_found=found, n_basins=nb, budget=B, wall_run=1.0,
             edge_recall=0.5, pathway=dict(stitched_edge_recall=0.75, saddle_crossed_unbiased=0.5, barrier_err_mean_abs=0.4))
    (d / "runs").mkdir(parents=True, exist_ok=True)
    (d / "runs" / f"{ln}__{method}__s{seed}.json").write_text(json.dumps(r))


def synth(d, ln="slowfast_d2_D6_a", rng=None):
    rng = rng or np.random.default_rng(0)
    for s in range(10):
        put(d, ln, "plain_md", s, None)  # never finds all
        # config X looks best on tuning seeds (0-4) but is bad on evaluation seeds; config Y is steady
        put(d, ln, "wtmetad_cv_all_bf10_h1", s, 2e5 * (1 + 0.05 * rng.random()) if s < 5 else 9e5)
        put(d, ln, "wtmetad_cv_all_bf30_h2", s, 6e5 * (1 + 0.05 * rng.random()))
        put(d, ln, "opes_pca", s, 7e5 * (1 + 0.05 * rng.random()))
        put(d, ln, "trailsmd_density_gen", s, 1e5 * (1 + 0.1 * rng.random()))
        put(d, ln, "trailsmd_fps_gen", s, 3e5 * (1 + 0.1 * rng.random()))
        put(d, ln, "least_counts_gen", s, None)


def test_held_out_selection_and_win(tmp_path):
    synth(tmp_path)
    g = ds.load(tmp_path)
    res = ds.analyze_landscape(g, "slowfast_d2_D6_a")
    F = res["families"]
    assert F["WTMetaD-all"]["config"] == "wtmetad_cv_all_bf10_h1"  # chosen on tuning seeds
    assert F["WTMetaD-all"]["km"] == 9e5  # reported on the evaluation seeds, where it is worse than bf30_h2
    assert F["best spawner"]["config"].startswith("density (all)")
    r = F["WTMetaD-all"]["ratio_vs_best_spawner"]
    assert 7 < r["point"] < 10 and r["ci"][0] > 1
    assert F["plain MD"]["km"] == np.inf and F["best spawner"]["plain_over_spawner"]["point"] == np.inf
    v = res["verdict_cell"] = ds.verdict_for_cell(res)
    assert v["win"] is True and v["beats_plain"] and not v["pb_or_opes_within_2x"]


def test_no_win_when_a_bias_arm_is_close(tmp_path):
    synth(tmp_path)
    for s in range(10):
        put(tmp_path, "slowfast_d2_D6_a", "opes_pca", s, 1.5e5)  # within 2x of the spawner
    res = ds.analyze_landscape(ds.load(tmp_path), "slowfast_d2_D6_a")
    v = ds.verdict_for_cell(res)
    assert v["win"] is False and "OPES-explore PCA" in v["pb_or_opes_within_2x"]


def test_bootstrap_ci_brackets_point_and_report_writes(tmp_path):
    synth(tmp_path)
    g = ds.load(tmp_path)
    runs = [g[("slowfast_d2_D6_a", "trailsmd_density_gen")][s] for s in range(5, 10)]
    rng = np.random.default_rng(0)
    lo, hi = ds.ci(ds.boot_km(runs, B, rng))
    km = ds.km_all(runs, B)
    assert lo <= km <= hi and hi < 1.2e5
    ds.scan_report(g, tmp_path / "s.md", tmp_path / "s.json")
    txt = (tmp_path / "s.md").read_text()
    assert "slowfast d_s = 2, mode (a)" in txt and "WIN" in txt
    assert json.loads((tmp_path / "s.json").read_text())["slowfast_d2_D6_a"]["verdict_cell"]["win"] is True
