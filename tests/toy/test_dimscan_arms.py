"""Dimension-scan arms: numpy PBMetaD, TICA, same-information spawner views, registry. PLUMED arms are skipped
(unless a PLUMED kernel is configured) and are meant to be run on skynet / Baryon."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from trails_md.toy.baselines import ALL_METHODS, DIMSCAN_ARMS
from trails_md.toy.baselines.opes_explore_tica import tica_components, tica_lines
from trails_md.toy.baselines.pbmetad import PBBias, plumed_pbmetad_lines
from trails_md.toy.landscapes import make_landscape


def _has_plumed():
    k = os.environ.get("PLUMED_KERNEL") or os.environ.get("TRAILS_TOY_PLUMED_KERNEL")
    try:
        import importlib.util

        have_py = importlib.util.find_spec("plumed") is not None
    except Exception:
        have_py = False
    return bool(k) and os.path.exists(k) and have_py


def test_registry_names():
    for n in ("pbmetad_bf10_h1", "pbmetad_np_bf30_h2", "opes_pca", "opes_tica", "trailsmd_density_partial",
              "trailsmd_fps_pca_start", "wtmetad_cv_all_bf10_h2", "trailsmd_density_gen", "plain_md", "opes_explore_pca"):
        assert n in ALL_METHODS
    assert len([k for k in DIMSCAN_ARMS if k.startswith("pbmetad")]) == 8


def test_modules_import_without_plumed():
    code = ("import sys; import trails_md.toy.baselines as b; assert 'plumed' not in sys.modules; "
            "assert 'torch' not in sys.modules; print(len(b.ALL_METHODS))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2])))
    assert r.returncode == 0, r.stderr[-1500:]


def test_pbmetad_np_force_is_gradient_of_total_bias():
    land = make_landscape("slowfast_d2_D4_a")
    b = PBBias(land, w0=1.0, bias_factor=10.0)
    rng = np.random.default_rng(0)
    for _ in range(40):
        b.deposit(land.bounds[0] + (land.bounds[1] - land.bounds[0]) * rng.random((1, 4)) * 0.5 + 0.3 * land.start_state())
    x = land.start_state()[None] + 0.1 * rng.standard_normal((5, 4))
    f = b.force(x)
    h = 1e-5
    fd = np.stack([-(b.total(x + h * e) - b.total(x - h * e)) / (2 * h) for e in np.eye(4)], 1)
    # force is -grad of the combined bias up to linear-interpolation error of the 1-D grids
    assert np.abs(f - fd).max() < 0.05 * max(1e-3, np.abs(fd).max()) + 1e-3
    assert b.n_hills == 40 and b.V.min() >= 0


def test_pbmetad_np_runs_and_labels():
    land = make_landscape("slowfast_d2_D3_a")
    rec = ALL_METHODS["pbmetad_np_bf10_h1"](land, 40_000, np.random.default_rng(0), keep_obs=False)
    assert rec.steps_used == 40_000 and rec.params["code"].startswith("in-house numpy") and rec.params["n_hills"] > 10


def test_wtmetad_all_uses_exact_hills_above_4d_and_runs():
    land = make_landscape("slowfast_d2_D6_b")
    rec = ALL_METHODS["wtmetad_cv_all_bf10_h1"](land, 32_000, np.random.default_rng(0), keep_obs=False)
    assert rec.params["bias_mode"] == "exact" and rec.params["cv_name"] == "all" and rec.steps_used == 32_000


def test_tica_recovers_slow_direction():
    rng = np.random.default_rng(0)
    T = 20000
    slow = np.zeros(T)
    for t in range(1, T):  # AR(1) with long memory, small variance
        slow[t] = 0.99 * slow[t - 1] + 0.05 * rng.standard_normal()
    fast = rng.standard_normal((T, 3)) * 3.0  # large-variance white noise (PCA would pick these)
    X = np.column_stack([slow, fast])
    mu, W, ev = tica_components(X, 1, 5)
    assert abs(W[0, 0]) / np.linalg.norm(W[:, 0]) > 0.95 and ev[0] > 0.9
    lines, args, ev2 = tica_lines(X, 2, 5)
    assert args == "ic0,ic1" and any(l.startswith("ic0: COMBINE") for l in lines)


def test_plumed_input_lines_are_well_formed():
    land = make_landscape("slowfast_d2_D5_a")
    lines, m = plumed_pbmetad_lines(land, "/tmp/x", 10.0, 1.0, 0.05, 500)
    assert m == 5 and lines[0] == "UNITS NATURAL" and any(l.startswith("f1: POSITION ATOM=2 NOPBC") for l in lines)
    pb = [l for l in lines if l.startswith("pb: PBMETAD")][0]
    for key in ("ARG=f0.x,f0.y,f0.z,f1.x,f1.y", "SIGMA=", "HEIGHT=1", "PACE=500", "BIASFACTOR=10", "GRID_MIN=", "GRID_MAX=", "GRID_BIN=", "FILE="):
        assert key in pb, key
    assert len(pb.split("SIGMA=")[1].split()[0].split(",")) == 5


@pytest.mark.parametrize("name", ["trailsmd_density_partial", "trailsmd_fps_partial", "trailsmd_density_pca_start"])
def test_same_information_spawners_see_only_the_bad_cv(name):
    land = make_landscape("hidden_barrier_mb")
    rec = ALL_METHODS[name](land, 20_000, np.random.default_rng(0), keep_obs=False)
    assert rec.steps_used == 20_000
    assert rec.params["features"].startswith("cv:")


def test_cvview_blocks_true_cvs_and_partial_uses_xy():
    from trails_md.toy.baselines.dimscan import CVView

    land = make_landscape("hidden_barrier_mb")
    v = CVView(land, "partial")
    x = land.start_state()[None]
    assert v.observe(x).shape == (1, 2) and np.allclose(v.observe(x), x[:, :2])
    with pytest.raises(RuntimeError):
        v.true_cvs(x)


@pytest.mark.skipif(not _has_plumed(), reason="PLUMED (python wrapper + PLUMED_KERNEL) not configured; run on skynet/Baryon")
@pytest.mark.parametrize("arm", ["pbmetad_bf10_h1", "opes_pca", "opes_tica"])
def test_plumed_arms_run(arm):
    code = ("import numpy as np; from trails_md.toy.landscapes import make_landscape; from trails_md.toy.baselines import ALL_METHODS; "
            f"rec = ALL_METHODS['{arm}'](make_landscape('slowfast_d2_D4_a'), 30000, np.random.default_rng(0), keep_obs=False); "
            "assert rec.steps_used == 30000; print(rec.params.get('code'))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2])))
    assert r.returncode == 0, r.stderr[-2000:]
