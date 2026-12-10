"""Failure accounting, strict failure mode and checkpoint pruning."""

from __future__ import annotations

import stat

import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_segment_lengths import (  # noqa: E402
    GMX_FRAMES,
    N_ATOMS,
    STEP,
    STRIDE,
    _fake_gromacs_runner,
    _write_topology,
)

_FILTERS = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]


def _with_filters(fn):
    for mark in _FILTERS:
        fn = mark(fn)
    return fn


def _config(tmp_path, topology, **extra):
    cfg = {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density", "walker": 3, "step": STEP, "stride": STRIDE},
        "space_mode": "tica",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
        "feature_selection": {
            "enabled": True,
            "lagtime": 2,
            "cadence": 1,
            "candidate_feature_types": ["distances", "fitted_coords"],
        },
        "outdir": str(tmp_path / "run"),
    }
    cfg.update(extra)
    return cfg


def _topology(tmp_path):
    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    return topology


def _log_rows(outdir):
    lines = (outdir / "output.log").read_text().splitlines()
    header = next(ln for ln in lines if ln.startswith("iteration\t")).split("\t")
    rows = [ln.split("\t") for ln in lines if ln and ln[0].isdigit()]
    return header, [dict(zip(header, r, strict=True)) for r in rows]


@_with_filters
def test_strict_failure_raises(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    core = TrailsMDCore(_config(tmp_path, topology, strict_failures=True, min_success_fraction=0.5))
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, GMX_FRAMES, [True, False, True]),
    )
    with pytest.raises(RuntimeError, match=r"strict_failures.*iteration 0.*walker\(s\) \[1\]"):
        core.run_iteration([None, None, None])


@_with_filters
def test_strict_flag_reaches_the_engine(tmp_path, monkeypatch):
    """The engine's own recovery path can only be disabled if it is told to."""
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    seen = {}

    def runner(*, engine_kwargs, **_):
        seen.update(engine_kwargs)
        return [False, False, False]

    monkeypatch.setattr(core_mod, "run_iteration_parallel", runner)
    core = TrailsMDCore(_config(tmp_path, topology, strict_failures=True))
    with pytest.raises(RuntimeError):
        core.run_iteration([None, None, None])
    assert seen.get("strict_failures") is True


@_with_filters
def test_nonstrict_counts_failure_in_output_log(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    core = TrailsMDCore(_config(tmp_path, topology, min_success_fraction=0.5))
    out = None
    for results in ([True, False, True], [True, True, True], [False, True, True]):
        monkeypatch.setattr(
            core_mod, "run_iteration_parallel", _fake_gromacs_runner(topology, GMX_FRAMES, results)
        )
        out = core.run_iteration(out["walkers"] if out else [None, None, None])

    header, rows = _log_rows(core.outdir)
    # n_failed closes the 1.1 columns; 1.2.0 columns are appended after it.
    assert header.index("n_failed") == 15
    assert [r["failed_walkers"] for r in rows] == ["1", "0", "1"]
    # n_failed is CUMULATIVE over the run.
    assert [r["n_failed"] for r in rows] == ["1", "1", "2"]


def test_failed_gromacs_scratch_quarantined(tmp_path):
    from trails_md.engines.gromacs import GromacsEngine

    fake = tmp_path / "fake_gmx"
    # grompp succeeds (writes its -o file), mdrun fails after leaving scratch.
    fake.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = grompp ]; then\n'
        '  while [ $# -gt 0 ]; do [ "$1" = -o ] && touch "$2"; shift; done\n'
        "  exit 0\n"
        "fi\n"
        'echo "mdrun exploded" >&2\n'
        "exit 1\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    top = tmp_path / "a.top"
    gro = tmp_path / "a.gro"
    top.write_text("; top\n")
    gro.write_text("t\n1\n    1ALA     CA    1   0.000   0.000   0.000\n   1.0 1.0 1.0\n")
    engine = GromacsEngine(gromacs_executable=str(fake))
    engine.prepare(conf=gro, top=top)

    iter_dir = tmp_path / "iter_3"
    ok = engine.run_production(
        run_index=2,
        start_coords=str(gro),
        steps=10,
        traj_out=iter_dir / "iteration_3_2.xtc",
        stride=5,
        device_index=-1,
    )
    assert ok is False
    quarantine = iter_dir / "failed_walker_2"
    assert quarantine.is_dir()
    moved = sorted(p.name for p in quarantine.iterdir())
    assert "_run_2.tpr" in moved and "_start_2.gro" in moved and "_md_2.mdp" in moved
    # Nothing of the failed walker is left loose in iter_k/.
    assert [p.name for p in iter_dir.iterdir()] == ["failed_walker_2"]


def test_strict_flag_makes_openmm_engine_fail_not_recover():
    from trails_md.engines.openmm import OpenMMEngine

    assert OpenMMEngine(strict_failures=True).strict_failures is True
    assert OpenMMEngine().strict_failures is False


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "default"])
def test_openmm_failed_production_strict_fails_default_recovers(
    tmp_path, monkeypatch, caplog, strict
):
    """Item 4.4: the OpenMM failure branch itself, on a real CPU system. A
    production step that raises fails the walker under strict_failures (False, no
    trajectory, no recovery); by default the segment is replaced by a minimised
    restart (True, a full trajectory and a ``.recovered`` marker the core counts in
    n_failed)."""
    import logging
    from pathlib import Path

    pytest.importorskip("openmm")
    import MDAnalysis as mda
    from openmm import OpenMMException
    from openmm.app import Simulation

    from trails_md.engines.openmm import OpenMMEngine

    example = Path(__file__).resolve().parents[1] / "examples" / "alanine_dipeptide"
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    steps, stride = 20, 10
    calls: list[int] = []
    real_step = Simulation.step

    def flaky_step(self, n):
        calls.append(n)
        if n == steps and len([c for c in calls if c == steps]) == 1:
            raise OpenMMException("Particle coordinate is NaN (injected)")
        return real_step(self, n)

    monkeypatch.setattr(Simulation, "step", flaky_step)
    engine = OpenMMEngine(platform_name="CPU", dt=0.002, seed=7, strict_failures=strict)
    engine.prepare(
        conf=example / "structure.pdb", top=example / "structure.pdb",
        system_file=example / "system.py",
    )
    traj = tmp_path / "iteration_0_0.xtc"
    with caplog.at_level(logging.WARNING):
        ok = engine.run_production(
            run_index=0, start_coords=None, steps=steps, traj_out=traj, stride=stride,
            device_index=0,
        )
    recovered = Path(f"{traj}.recovered")
    if strict:
        assert ok is False
        assert not traj.exists() and not recovered.exists()
        assert "Refusing to recover" in caplog.text
        assert calls.count(steps) == 1  # no second (recovery) production attempt
    else:
        assert ok is True
        assert recovered.exists() and "injected" in recovered.read_text()
        assert "attempting reinitialize+recovery" in caplog.text
        assert calls.count(steps) == 2
        u = mda.Universe(str(example / "structure.pdb"), str(traj))
        assert len(u.trajectory) == steps // stride


def _save_ckpts(manager, iterations):
    history = {}
    for it in iterations:
        history[it] = {"spawn_indices": [it], "payload": it}
        manager.save(
            iteration=it,
            space_model=None,
            scaler={"s": it},
            bin_state={"b": it},
            history=history,
            sampler_state={"it": it},
        )
    return history


def test_checkpoint_keep_prunes_old(tmp_path):
    """Pruning keeps the newest N and the kept set stays loadable with full history."""
    from trails_md.checkpoints.manager import CheckpointManager

    manager = CheckpointManager(str(tmp_path / "ck"), keep=2)
    history = _save_ckpts(manager, range(5))

    left = sorted(p.name for p in (tmp_path / "ck").glob("iter_*"))
    assert left == ["iter_3", "iter_4"]
    assert manager.latest_iteration() == 4
    for it in (3, 4):  # both survivors reconstruct the FULL history up to themselves
        _, _, bins, hist, state = manager.load(it)
        assert bins == {"b": it} and state == {"it": it}
        assert sorted(hist) == list(range(it + 1))
        assert hist == {k: v for k, v in history.items() if k <= it}


def test_checkpoint_keep_none_keeps_everything(tmp_path):
    from trails_md.checkpoints.manager import CheckpointManager

    manager = CheckpointManager(str(tmp_path / "ck"))
    _save_ckpts(manager, range(5))
    assert len(list((tmp_path / "ck").glob("iter_*"))) == 5


def test_checkpoint_keep_rejects_nonpositive(tmp_path):
    from pydantic import ValidationError

    from trails_md.config import TrailsMDConfig

    base = {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density"},
        "outdir": str(tmp_path),
    }
    with pytest.raises(ValidationError, match="checkpoint_keep"):
        TrailsMDConfig(**base, checkpoint_keep=0)


@_with_filters
def test_resume_from_newest_kept_checkpoint(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    cfg = _config(tmp_path, topology, checkpoint_keep=2)
    core = TrailsMDCore(cfg)
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, GMX_FRAMES, [True, True, True]),
    )
    out = None
    for _ in range(5):
        out = core.run_iteration(out["walkers"] if out else [None, None, None])

    ckdir = core.outdir / "checkpoints"
    assert sorted(p.name for p in ckdir.glob("iter_*")) == ["iter_3", "iter_4"]

    resumed = TrailsMDCore(cfg, resume=True)
    latest = resumed.latest_checkpoint_iteration()
    assert latest == 4
    resumed.restore_checkpoint(latest)
    assert resumed.iteration == 5
    assert sorted(resumed.history) == [0, 1, 2, 3, 4]
    assert len(resumed.resume_walkers()) == 3
