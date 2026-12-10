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
from pathlib import Path

import numpy as np
import pytest

HEAVY = ("torch", "lightning", "pytorch_lightning", "mlcolvar", "deeptime")


def _probe(task, warm: bool = False) -> dict:
    """Run in the child: do what a walker does, then report what got imported.

    The fake tasks below stop early (no system to prepare), so the exception is
    expected; what is recorded proves how far the task ran: ``built`` lists the
    engines ``EngineFactory.get`` constructed (it imports the engine module), and
    ``exc`` the exception that stopped the task."""
    from trails_md.engines.base import EngineFactory
    from trails_md.execution.base import run_walker_task

    built: list[str] = []
    real_get = EngineFactory.get.__func__

    def spy_get(cls, name, **kwargs):
        engine = real_get(cls, name, **kwargs)
        built.append(type(engine).__name__)
        return engine

    EngineFactory.get = classmethod(spy_get)
    exc = None
    try:
        run_walker_task(task, engine_cache={} if warm else None)
    except Exception as e:  # noqa: BLE001 - recorded and asserted by the tests
        exc = f"{type(e).__name__}: {e}"
    return {
        "heavy": [m for m in sys.modules if m.split(".")[0] in HEAVY],
        "py": random.random(),
        "np": float(np.random.random()),
        "built": built,
        "exc": exc,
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


def _spawn(fn, *args):
    # Same start method as LocalProcessBackend.execute.
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        return ex.submit(fn, *args).result()


def _assert_ran_to_prepare(out: dict, engine_cls: str) -> None:
    """The task built the engine (module imported) and stopped in ``prepare``
    (the fake task has no system): the import check above it is not vacuous."""
    assert out["built"] == [engine_cls], out
    assert out["exc"] is not None and "prepare" in out["exc"], out


def test_gromacs_walker_does_not_import_torch(tmp_path):
    out = _spawn(_probe, _task("gromacs", 12345, tmp_path))
    _assert_ran_to_prepare(out, "GromacsEngine")
    assert out["heavy"] == [], f"walker imported ML stack: {out['heavy']}"


def test_amber_walker_does_not_import_torch(tmp_path):
    out = _spawn(_probe, _task("amber", 777, tmp_path))
    _assert_ran_to_prepare(out, "AmberEngine")
    assert out["heavy"] == [], f"walker imported ML stack: {out['heavy']}"


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "alanine_dipeptide"


def _openmm_task(index: int, seed: int, traj_out: Path):
    from trails_md.execution.base import WalkerTask

    return WalkerTask(
        index=index,
        engine_name="openmm",
        engine_kwargs={"platform_name": "CPU", "dt": 0.002, "seed": seed},
        prepare_kwargs={
            "conf": EXAMPLE / "structure.pdb",
            "top": EXAMPLE / "structure.pdb",
            "system_file": EXAMPLE / "system.py",
        },
        steps=20,
        stride=10,
        traj_out=str(traj_out),
        start_coords=None,
    )


def _persistent_openmm_probe(tasks) -> dict:
    """Run in the child: the persistent-pool path (``local._run_one`` with
    ``warm=True``): the first walker builds and caches the engine, the second
    re-arms the cached one."""
    from trails_md.execution import local

    ok = [local._run_one(t, 0, warm=True) for t in tasks]
    return {
        "heavy": [m for m in sys.modules if m.split(".")[0] in HEAVY],
        "ok": ok,
        "cached": [type(e).__name__ for e in local._WORKER_ENGINE_CACHE.values()],
    }


def test_persistent_openmm_walker_does_not_import_torch(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    tasks = [_openmm_task(i, 100 + i, tmp_path / f"w{i}.xtc") for i in range(2)]
    out = _spawn(_persistent_openmm_probe, tasks)
    assert out["ok"] == [True, True], out
    assert out["cached"] == ["OpenMMEngine"], out
    assert all((tmp_path / f"w{i}.xtc").stat().st_size > 0 for i in range(2))
    assert out["heavy"] == [], f"persistent OpenMM walker imported: {out['heavy']}"


def test_walker_seed_streams_unchanged(tmp_path):
    seed = 424242
    random.seed(seed)
    np.random.seed(seed)
    expected_py, expected_np = random.random(), float(np.random.random())
    out = _spawn(_probe, _task("gromacs", seed, tmp_path))
    _assert_ran_to_prepare(out, "GromacsEngine")
    assert out["py"] == expected_py
    assert out["np"] == expected_np


def _seed_child(seed: int, use_torch: bool) -> dict:
    from trails_md.utils.seeds import SeedManager

    SeedManager(seed).set_seed(torch=use_torch)
    out = {"torch_imported": "torch" in sys.modules}
    if out["torch_imported"]:
        import torch

        out["torch_seed"] = int(torch.initial_seed())
    return out


def test_seed_manager_torch_flag():
    """Core path keeps torch seeding by default; walkers can opt out (each in a
    fresh child: ``set_seed`` changes process-wide torch settings)."""
    pytest.importorskip("torch")
    assert _spawn(_seed_child, 4321, True) == {"torch_imported": True, "torch_seed": 4321}
    assert _spawn(_seed_child, 4321, False) == {"torch_imported": False}


class _TorchStubEngine:
    """An in-process engine that declares ``needs_torch``: records torch's seed at
    production time (fresh build, or re-armed from the warm cache)."""

    needs_torch = True
    supports_warm_reuse = True

    def __init__(self, seed=None, **_):
        self.seed = seed

    def prepare(self, **_):
        pass

    def rearm_for_walker(self, seed):
        self.seed = seed

    def run_production(self, traj_out, **_):
        import torch

        Path(traj_out).write_text(str(int(torch.initial_seed())))
        return True


def _torch_stub_probe(tasks, warm: bool) -> list[int]:
    """Run in the child: register the stub, run the walkers, return the seed each
    one saw (warm: through one engine cache, as a persistent worker)."""
    from trails_md.engines.base import EngineFactory
    from trails_md.execution.base import run_walker_task

    EngineFactory.register("torch_stub", _TorchStubEngine)
    cache: dict | None = {} if warm else None
    seen = []
    for t in tasks:
        assert run_walker_task(t, engine_cache=cache) is True
        seen.append(int(Path(t.traj_out).read_text()))
    return seen


@pytest.mark.parametrize("warm", [False, True], ids=["fresh", "warm_cache"])
def test_needs_torch_engine_gets_torch_seeded(tmp_path, warm):
    """``needs_torch = True`` seeds torch with the walker seed, on the fresh path
    and on every re-arm of a cached engine (``_seed_torch_if_needed``)."""
    pytest.importorskip("torch")
    from trails_md.execution.base import WalkerTask

    seeds = [1111, 2222, 3333]
    tasks = [
        WalkerTask(
            index=i, engine_name="torch_stub", engine_kwargs={"seed": s},
            prepare_kwargs={}, steps=1, stride=1, traj_out=str(tmp_path / f"t{i}.txt"),
        )
        for i, s in enumerate(seeds)
    ]
    assert _spawn(_torch_stub_probe, tasks, warm) == seeds
