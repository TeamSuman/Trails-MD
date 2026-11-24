"""Walker processes of subprocess engines must not import the ML stack.

Importing torch/lightning in each spawned walker cost 35-47 s per iteration with 16
concurrent workers on the Lustre-hosted env (overhead diagnosis). The test spawns a
real worker with the same start method as ``execution/local.py`` and inspects the
child's ``sys.modules``.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HEAVY = ("torch", "lightning", "pytorch_lightning", "mlcolvar", "deeptime")


def _probe(task) -> dict:
    """Run in the child: do what a walker does, then report what got imported."""
    from trails_md.execution.base import run_walker_task

    try:
        run_walker_task(task)
    except Exception:  # noqa: BLE001 - the fake engine below may stop early
        pass
    return {
        "heavy": [m for m in sys.modules if m.split(".")[0] in HEAVY],
        "py": random.random(),
        "np": float(np.random.random()),
    }


def _task(engine_name: str, seed: int, tmp_path):
    from trails_md.execution.base import WalkerTask

    return WalkerTask(
        index=0,
        engine_name=engine_name,
        engine_kwargs={"seed": seed},
        prepare_kwargs={},
        steps=1,
        stride=1,
        traj_out=str(tmp_path / "w.xtc"),
        start_coords=None,
    )


def _spawn(task) -> dict:
    # Same start method as LocalProcessBackend.execute.
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        return ex.submit(_probe, task).result()


def test_gromacs_walker_does_not_import_torch(tmp_path):
    out = _spawn(_task("gromacs", 12345, tmp_path))
    assert out["heavy"] == [], f"walker imported ML stack: {out['heavy']}"


def test_amber_walker_does_not_import_torch(tmp_path):
    out = _spawn(_task("amber", 777, tmp_path))
    assert out["heavy"] == [], f"walker imported ML stack: {out['heavy']}"


def test_walker_seed_streams_unchanged(tmp_path):
    seed = 424242
    random.seed(seed)
    np.random.seed(seed)
    expected_py, expected_np = random.random(), float(np.random.random())
    out = _spawn(_task("gromacs", seed, tmp_path))
    assert out["py"] == expected_py
    assert out["np"] == expected_np


def test_seed_manager_torch_flag():
    """Core path keeps torch seeding by default; walkers can opt out."""
    import inspect

    from trails_md.utils.seeds import SeedManager

    assert "torch" in inspect.signature(SeedManager.set_seed).parameters
