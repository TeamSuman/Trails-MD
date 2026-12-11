"""Smoke tests for the SOTA blind-exploration arms (authors' code behind optional dependencies)."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from trails_md.toy.baselines import SOTA_ARMS as BASELINES
from trails_md.toy.landscapes import make_landscape


def _has_plumed_torch():
    k = os.environ.get("PLUMED_KERNEL") or os.environ.get("TRAILS_TOY_PLUMED_KERNEL")
    return bool(k) and os.path.exists(k) and shutil.which("plumed") is not None


def _fresh(stmt):
    """Run in a fresh interpreter: other tests may have imported torch (deeptime does); see plumed_bridge."""
    code = ("import numpy as np; from trails_md.toy.landscapes import make_landscape; "
            "from trails_md.toy.baselines import SOTA_ARMS; " + stmt)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2])))
    assert r.returncode == 0, r.stderr[-2000:]


def test_make_landscape_deepest_start():
    land = make_landscape("decoy_trap@deepest")
    assert land.basin_of(land.start_state()[None])[0] == 2
    assert make_landscape("decoy_trap").basin_of(make_landscape("decoy_trap").start_state()[None])[0] == 0


def test_adaptive_bandit_runs_and_respects_budget():
    pytest.importorskip("htmd.adaptive.adaptivebandit")
    land = make_landscape("muller_brown")
    rec = BASELINES["adaptive_bandit"](land, 40_000, np.random.default_rng(0), keep_obs=False)
    assert rec.steps_used == 40_000
    assert rec.params["code"] == "htmd"


@pytest.mark.skipif(not _has_plumed_torch(), reason="PLUMED with libtorch not configured")
def test_opes_explore_pca_runs():
    _fresh("rec = SOTA_ARMS['opes_explore_pca'](make_landscape('muller_brown'), 30_000, np.random.default_rng(0), "
           "keep_obs=False); assert rec.steps_used == 30_000")


@pytest.mark.skipif(not _has_plumed_torch(), reason="PLUMED with libtorch not configured")
def test_devergne_vk_runs():
    # find_spec, not import: this process drives PLUMED and must not import the torch Python module
    if importlib.util.find_spec("mlcolvar") is None:
        pytest.skip("mlcolvar (authors' fork) not installed")
    _fresh("rec = SOTA_ARMS['devergne_vk'](make_landscape('devergne_2d'), 30_000, np.random.default_rng(0), "
           "keep_obs=False, epochs=20); assert rec.steps_used == 30_000 and rec.params['lam'] > 0")
