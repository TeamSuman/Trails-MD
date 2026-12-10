"""Resume equivalence and resume safety (1.2.0, items 2.5, 2.8, 2.10, 2.12, 2.14,
2.17, 2.18 and the checkpoint half of 3.3).

A resumed run must continue exactly as the uninterrupted run would have:

- 2.18: the pruned feature memory is checkpointed as the history iterations it
  holds (``sampler_state["feature_memory_iterations"]``), not rebuilt from the
  whole history and re-pruned in one draw;
- 2.17: restored memory keeps the dtype of the live memory (float32 features), not
  float64;
- the global Python/NumPy/torch RNG state is restored.

Resume safety: changed settings are reported (``strict_resume`` refuses), a
checkpoint is written after iteration 0 whatever ``checkpoint_freq`` is, a run
that died in iteration 0 restarts without manual clean-up, the failure count comes
from the checkpoint (no double count) and includes OpenMM's recovered segments,
checkpoint pruning never leaves a half-deleted ``iter_*`` directory, the outdir
guard sees checkpoints and logged rows, ``check_config`` writes nothing, a torn
last ``output.log`` line is dropped and an entry without features keeps its
projection on restore.
"""

# Fixtures are imported from test_phase2_resume by name (F811 on their use).
# ruff: noqa: F811
from __future__ import annotations

import logging
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("deeptime")
torch = pytest.importorskip("torch")

from tests.test_phase2_resume import (  # noqa: E402,F401  (fixtures by name)
    FAILS,
    OPENMM_FRAMES,
    RAGGED,
    _ckpts,
    _config,
    _Killed,
    _logged,
    _rows,
    _runner,
    _use_runner,
    no_engine,
    topology,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]

PRE_1_2_WARNING = "resume from pre-1.2 checkpoint: feature memory rebuilt; not bit-equivalent"

# 3 walkers x 20 frames per entry and a 100-frame budget: at most 5 entries, so the
# memory is pruned (a seed_manager.rng draw) from iteration 5 on.
PRUNING = dict(checkpoint_freq=2, max_adaptive_memory_frames=100, retrain_freq=2)


def _drive(core, n):
    records = []
    for _ in range(n):
        iteration = core.iteration
        out = core.run_iteration([None] * 3)
        records.append(
            {
                "iteration": iteration,
                "spawn": [int(i) for i in out["spawn_indices"]],
                "memory": [np.array(m, copy=True) for m in core.feature_memory],
            }
        )
    return records


def _sampler_state_path(outdir, iteration):
    return Path(outdir) / "checkpoints" / f"iter_{iteration}" / "sampler_state.pkl"


def _edit_sampler_state(outdir, iteration, drop=()):
    path = _sampler_state_path(outdir, iteration)
    state = pickle.loads(path.read_bytes())
    for key in drop:
        state.pop(key, None)
    path.write_bytes(pickle.dumps(state))
    return state


# --------------------------------------------------------------------------- #
# 2.18 / 2.17: feature memory restored exactly
# --------------------------------------------------------------------------- #


def test_resume_after_pruning_matches_uninterrupted(tmp_path, topology, monkeypatch):
    """Restore at 6 (after pruning at 5 and 6): iterations 7-8 as uninterrupted."""
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    straight = TrailsMDCore(_config(tmp_path, topology, name="straight", **PRUNING))
    ref = {r["iteration"]: r for r in _drive(straight, 9)}

    cfg = _config(tmp_path, topology, **PRUNING)
    first = TrailsMDCore(cfg)
    _drive(first, 7)
    assert _ckpts(first.outdir)[-1] == 6
    live = [np.array(m, copy=True) for m in first.feature_memory]
    live_kept = getattr(first, "feature_memory_iterations", None)
    del first

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(6)
    # The restored memory is the live one (1.1: [71,71,50,71,71] became 5 x 71).
    assert [len(m) for m in resumed.feature_memory] == [len(m) for m in live]
    for got, exp in zip(resumed.feature_memory, live, strict=True):
        assert np.array_equal(got, exp)
    assert resumed.feature_memory_iterations == live_kept
    for rec in _drive(resumed, 2):
        want = ref[rec["iteration"]]
        assert len(rec["memory"]) == len(want["memory"]), rec["iteration"]
        for got, exp in zip(rec["memory"], want["memory"], strict=True):
            assert got.dtype == exp.dtype
            assert np.array_equal(got, exp), rec["iteration"]
        assert rec["spawn"] == want["spawn"], rec["iteration"]


def test_restore_keeps_feature_memory_dtype(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, checkpoint_freq=1)
    core = TrailsMDCore(cfg)
    _drive(core, 3)
    live = [np.array(m, copy=True) for m in core.feature_memory]
    assert all(m.dtype == np.float32 for m in live)

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(2)
    assert [m.dtype for m in resumed.feature_memory] == [m.dtype for m in live]
    for got, exp in zip(resumed.feature_memory, live, strict=True):
        assert np.array_equal(got, exp)


def test_resume_from_pre_1_2_checkpoint_warns_and_rebuilds(
    tmp_path, topology, monkeypatch, caplog
):
    """A checkpoint without the kept-iteration list: old rebuild, one WARNING."""
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, **PRUNING)
    core = TrailsMDCore(cfg)
    _drive(core, 7)
    _edit_sampler_state(
        core.outdir, 6, drop=("feature_memory_iterations", "feature_segment_lengths")
    )

    resumed = TrailsMDCore(cfg, resume=True)
    with caplog.at_level(logging.WARNING):
        resumed.restore_checkpoint(6)
    hits = [r for r in caplog.records if PRE_1_2_WARNING in r.getMessage()]
    assert len(hits) == 1
    # The old rebuild: whole history, pruned to the 5-entry budget, float32 kept.
    assert len(resumed.feature_memory) == 5
    assert all(m.dtype == np.float32 for m in resumed.feature_memory)
    assert len(resumed.feature_memory_iterations) == 5
    _drive(resumed, 1)  # and the run continues


def test_kept_memory_iteration_missing_from_history_falls_back(
    tmp_path, topology, monkeypatch, caplog
):
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, **PRUNING)
    core = TrailsMDCore(cfg)
    _drive(core, 7)
    state = pickle.loads(_sampler_state_path(core.outdir, 6).read_bytes())
    state["feature_memory_iterations"] = [*state["feature_memory_iterations"][:-1], 99]
    _sampler_state_path(core.outdir, 6).write_bytes(pickle.dumps(state))

    resumed = TrailsMDCore(cfg, resume=True)
    with caplog.at_level(logging.WARNING):
        resumed.restore_checkpoint(6)
    assert any(
        "99" in r.getMessage() and "not bit-equivalent" in r.getMessage()
        for r in caplog.records
    )
    assert len(resumed.feature_memory) == 5


def test_restore_restores_global_rng_state(tmp_path, topology, monkeypatch):
    """Python / NumPy / torch global streams continue as in the uninterrupted run."""
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, checkpoint_freq=1)
    core = TrailsMDCore(cfg)
    # Move every global stream away from its freshly seeded state first, so a
    # restore that is skipped (fresh seeding only) cannot pass by coincidence.
    random.random()
    np.random.rand(3)
    torch.rand(3)
    core.run_iteration([None] * 3)  # checkpoint 0 captures the global state here
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    resumed = TrailsMDCore(cfg, resume=True)  # __init__ reseeds the global RNG
    resumed.restore_checkpoint(0)
    got = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert got == expected


# --------------------------------------------------------------------------- #
# 2.5: settings changed at resume
# --------------------------------------------------------------------------- #


def _first_run(tmp_path, topology, monkeypatch, **extra):
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, checkpoint_freq=1, **extra)
    core = TrailsMDCore(cfg)
    _drive(core, 2)
    return cfg


def _changed(cfg, **top):
    import copy

    new = copy.deepcopy(cfg)
    new.update(top)
    return new


def test_resume_warns_on_changed_settings(tmp_path, topology, monkeypatch, caplog):
    from trails_md.core import TrailsMDCore

    cfg = _first_run(tmp_path, topology, monkeypatch)
    new = _changed(cfg, retrain_freq=3, checkpoint_keep=4)
    new["adaptive_model"] = {**cfg["adaptive_model"], "epochs": 7}
    # Spelled differently, same directory: not a change.
    new["outdir"] = os.path.join(cfg["outdir"], "..", Path(cfg["outdir"]).name)
    new["execution"] = {"walltime": "12:00:00"}

    resumed = TrailsMDCore(new, resume=True)
    with caplog.at_level(logging.WARNING):
        resumed.restore_checkpoint(1)
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    hits = [m for m in msgs if "differ from checkpoint" in m]
    assert len(hits) == 1, msgs
    text = hits[0]
    assert "retrain_freq: 1 -> 3" in text
    assert "adaptive_model.epochs: 50 -> 7" in text
    for ignored in ("outdir", "checkpoint_keep", "execution.walltime"):
        assert ignored not in text
    # The run goes on with the new settings.
    assert resumed.config.retrain_freq == 3

    caplog.clear()
    same = TrailsMDCore(cfg, resume=True)
    with caplog.at_level(logging.WARNING):
        same.restore_checkpoint(1)
    assert not [r for r in caplog.records if "differ from checkpoint" in r.getMessage()]


def test_strict_resume_refuses(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _first_run(tmp_path, topology, monkeypatch)
    log_before = (Path(cfg["outdir"]) / "output.log").read_text()
    new = _changed(cfg, retrain_freq=3, strict_resume=True)
    new["adaptive_model"] = {**cfg["adaptive_model"], "lagtime": 3}

    resumed = TrailsMDCore(new, resume=True)
    with pytest.raises(ValueError, match=r"strict_resume") as info:
        resumed.restore_checkpoint(0)
    assert "retrain_freq: 1 -> 3" in str(info.value)
    assert "adaptive_model.lagtime: 2 -> 3" in str(info.value)
    # Refused before anything was rewritten (row 1 is newer than checkpoint 0).
    assert (Path(cfg["outdir"]) / "output.log").read_text() == log_before

    # Only ignored keys changed: strict resume proceeds.
    ok = _changed(cfg, strict_resume=True, checkpoint_keep=3)
    TrailsMDCore(ok, resume=True).restore_checkpoint(1)


def test_strict_resume_default_is_a_single_constant():
    from trails_md import config as config_mod
    from trails_md.config import TrailsMDConfig

    assert config_mod.STRICT_RESUME_DEFAULT is False
    assert TrailsMDConfig.model_fields["strict_resume"].default is (
        config_mod.STRICT_RESUME_DEFAULT
    )


# --------------------------------------------------------------------------- #
# 3.3 (checkpoint half): iteration 0 is always checkpointed; a run that died in
# iteration 0 restarts without manual clean-up.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("freq", [0, 3])
def test_iteration0_checkpoint_always_written(tmp_path, topology, monkeypatch, no_engine, freq):
    from trails_md import cli

    cfg = _config(tmp_path, topology, checkpoint_freq=freq)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    _, done = cli.run(cfg, 2)
    assert done == 2
    outdir = tmp_path / "run"
    ckpts = _ckpts(outdir)
    assert ckpts[0] == 0
    # freq 0: only iteration 0; freq 3: iteration 0 and the final checkpoint (1).
    assert ckpts == ([0] if freq == 0 else [0, 1])
    _, rows = _rows(outdir)
    assert rows[0]["checkpoint_dir"].endswith("checkpoints/iter_0")
    # Resumable from it.
    _, done = cli.run(cfg, 1, resume="latest")
    assert done == 1


def test_failed_iteration0_restarts_without_cleanup(tmp_path, topology, monkeypatch, no_engine):
    """A walker failure in iteration 0 (no checkpoint, no row): rerun as is."""
    from trails_md import cli

    def dying(*, outdir, iteration, **_):
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "iteration_0_0.xtc").write_bytes(b"partial")
        raise _Killed("node lost in iteration 0")

    cfg = _config(tmp_path, topology)
    _use_runner(monkeypatch, dying)
    with pytest.raises(_Killed):
        cli.run(cfg, 2)
    outdir = tmp_path / "run"
    assert (outdir / "iter_0").is_dir() and _ckpts(outdir) == []

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    _, done = cli.run(cfg, 2)  # the same command again: no FileExistsError
    assert done == 2
    assert _logged(outdir) == [0, 1]
    backups = sorted(outdir.glob("incomplete_*"))
    assert len(backups) == 1
    assert (backups[0] / "iter_0" / "iteration_0_0.xtc").read_bytes() == b"partial"


def _data_rows(path):
    return [ln for ln in Path(path).read_text().splitlines() if ln[:1].isdigit()]


def test_failed_first_attempt_after_refit_is_moved_completely(
    tmp_path, topology, monkeypatch, no_engine, caplog
):
    """Killed after the iteration-0 refit, before its output.log row: the rerun
    holds exactly what a clean run holds; the attempt's files are in the backup.
    (Reviewer probe, fix round 1: 1.2.0 first left a stale refit_log row.)"""
    from trails_md import cli
    from trails_md.core import TrailsMDCore

    real = TrailsMDCore._append_iteration_log
    calls = {"n": 0}

    def dying(self, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _Killed("walltime kill before the iteration-0 row")
        return real(self, **kw)

    monkeypatch.setattr(TrailsMDCore, "_append_iteration_log", dying)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology)
    with pytest.raises(_Killed):
        cli.run(cfg, 2)
    outdir = tmp_path / "run"
    left = sorted(p.name for p in outdir.iterdir())
    assert "refit_log.tsv" in left and "refit_0_saliency.npz" in left
    stale_refit = (outdir / "refit_log.tsv").read_bytes()

    with caplog.at_level(logging.WARNING):
        _, done = cli.run(cfg, 2)
    assert done == 2
    monkeypatch.setattr(TrailsMDCore, "_append_iteration_log", real)
    cli.run(_config(tmp_path, topology, name="clean"), 2)
    clean = tmp_path / "clean"
    for name in ("refit_log.tsv", "output.log"):
        got = [r.split("\t")[0] for r in _data_rows(outdir / name)]
        assert got == [r.split("\t")[0] for r in _data_rows(clean / name)], name
    assert _logged(outdir) == [0, 1]

    backups = sorted(outdir.glob("incomplete_*"))
    assert len(backups) == 1
    moved = sorted(p.name for p in backups[0].iterdir())
    assert moved == [
        "iter_0", "output.log", "provenance.json", "refit_0_saliency.npz", "refit_log.tsv"
    ]
    assert (backups[0] / "refit_log.tsv").read_bytes() == stale_refit
    assert (outdir / ".run.lock").exists()  # the lock stays where it is
    hits = [r.getMessage() for r in caplog.records if "moved its leftovers" in r.getMessage()]
    assert len(hits) == 1
    assert str(backups[0]) in hits[0]
    for name in moved:
        assert name in hits[0]


def test_iteration_dirs_beyond_iter0_are_refused(tmp_path, topology, monkeypatch, no_engine):
    """iter_0..iter_2 with no row and no checkpoint cannot be a run that completed
    no iteration: refused, nothing moved. (Reviewer probe, fix round 1.)"""
    from trails_md import cli

    outdir = tmp_path / "run"
    for k in range(3):
        (outdir / f"iter_{k}").mkdir(parents=True)
        (outdir / f"iter_{k}" / f"iteration_{k}_0.xtc").write_bytes(b"data")
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    with pytest.raises(FileExistsError, match=r"iter_1.*iter_2"):
        cli.run(_config(tmp_path, topology), 1)
    assert not list(outdir.glob("incomplete_*"))
    assert sorted(p.name for p in outdir.iterdir() if p.name.startswith("iter_")) == [
        "iter_0", "iter_1", "iter_2"
    ]


def test_first_attempt_next_to_unknown_files_is_refused(tmp_path, topology, monkeypatch, no_engine):
    from trails_md import cli

    outdir = tmp_path / "run"
    (outdir / "iter_0").mkdir(parents=True)
    (outdir / "refit_log.tsv").write_text("iteration\tx\n0\t1\n")
    (outdir / "mdlogs").mkdir()  # not written by TRAILS-MD
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    with pytest.raises(FileExistsError, match=r"mdlogs/"):
        cli.run(_config(tmp_path, topology), 1)
    assert not list(outdir.glob("incomplete_*"))
    assert (outdir / "iter_0").is_dir() and (outdir / "refit_log.tsv").exists()


# --------------------------------------------------------------------------- #
# 2.8: failure count
# --------------------------------------------------------------------------- #


def _dup_row(outdir, iteration):
    log = Path(outdir) / "output.log"
    lines = log.read_text().splitlines()
    out = []
    for ln in lines:
        out.append(ln)
        if ln.split("\t", 1)[0] == str(iteration):
            out.append(ln)  # as a resume by a version without truncation left it
    log.write_text("\n".join(out) + "\n")


@pytest.mark.parametrize("state", ["checkpointed", "pre_1_2"])
def test_cumulative_failed_not_double_counted(tmp_path, topology, monkeypatch, state):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=2, min_success_fraction=0.5)
    _use_runner(monkeypatch, _runner(topology, RAGGED, fail=FAILS))  # walker 2 fails in it 1
    core = TrailsMDCore(cfg)
    _drive(core, 4)
    _, rows = _rows(core.outdir)
    assert [r["n_failed"] for r in rows] == ["0", "1", "1", "1"]
    _dup_row(core.outdir, 1)
    if state == "pre_1_2":
        _edit_sampler_state(core.outdir, 2, drop=("n_failed",))

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(2)
    assert resumed._cumulative_failed() == 1
    _drive(resumed, 1)
    _, rows = _rows(core.outdir)
    assert rows[-1]["iteration"] == "3" and rows[-1]["n_failed"] == "1"


def test_recovered_segments_counted_in_n_failed(tmp_path, topology, monkeypatch, caplog):
    """An OpenMM segment recovered by a minimised restart counts as a failure."""
    from trails_md.core import TrailsMDCore

    inner = _runner(topology, [OPENMM_FRAMES] * 3)

    def runner(*, outdir, iteration, **kw):
        results = inner(outdir=outdir, iteration=iteration, **kw)
        if iteration == 0:
            (outdir / "iteration_0_1.xtc.recovered").write_text("NaN at step 10\n")
        return results

    _use_runner(monkeypatch, runner)
    cfg = _config(tmp_path, topology)
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.WARNING):
        _drive(core, 2)
    _, rows = _rows(core.outdir)
    assert [r["failed_walkers"] for r in rows] == ["0", "0"]
    assert [r["n_failed"] for r in rows] == ["1", "1"]
    assert any("recovered" in r.getMessage() and "[1]" in r.getMessage() for r in caplog.records)

    # The count survives a resume: it comes from the checkpoint, since the
    # failed_walkers column does not hold recovered segments.
    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(0)
    _drive(resumed, 1)
    _, rows = _rows(core.outdir)
    assert [r["n_failed"] for r in rows] == ["1", "1"]


def test_openmm_recovery_writes_marker(tmp_path):
    """The non-strict recovery path leaves ``<traj>.recovered`` beside the trajectory."""
    from trails_md.engines.openmm import OpenMMEngine

    class _Ctx:
        def __getattr__(self, name):
            return lambda *a, **k: None

    class _Sim:
        def __init__(self):
            self.context = _Ctx()
            self.reporters = []
            self.currentStep = 0
            self.calls = 0

        def step(self, n):
            self.calls += 1
            if self.calls == 1:
                raise ValueError("Particle coordinate is NaN")

        def minimizeEnergy(self):
            pass

    engine = OpenMMEngine()
    engine.positions = np.zeros((3, 3))
    engine.temperature = 300.0  # set by prepare() in a real run
    engine._create_simulation = lambda device_index: setattr(engine, "simulation", _Sim())
    engine._write_gpu_binding_marker = lambda *a, **k: None
    engine._trajectory_reporter = lambda traj, stride: object()
    traj = tmp_path / "iteration_0_1.xtc"
    stale = tmp_path / "iteration_0_2.xtc"
    (tmp_path / "iteration_0_2.xtc.recovered").write_text("old\n")

    assert engine.run_production(1, None, 10, traj, 5, -1) is True
    marker = Path(str(traj) + ".recovered")
    assert marker.exists() and "NaN" in marker.read_text()

    # A clean run removes a stale marker of an earlier attempt at the same path.
    engine._create_simulation = lambda device_index: setattr(
        engine, "simulation", type("S", (_Sim,), {"step": lambda self, n: None})()
    )
    assert engine.run_production(2, None, 10, stale, 5, -1) is True
    assert not Path(str(stale) + ".recovered").exists()


# --------------------------------------------------------------------------- #
# 2.10: checkpoint prune
# --------------------------------------------------------------------------- #


def _save(manager, iterations, history=None):
    history = {} if history is None else history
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


def test_prune_interrupted_leaves_no_partial_dir(tmp_path, monkeypatch):
    import trails_md.checkpoints.manager as mgr_mod
    from trails_md.checkpoints.manager import CheckpointManager

    root = tmp_path / "ck"
    manager = CheckpointManager(str(root), keep=2)
    history = _save(manager, [0, 1])
    real_rmtree = mgr_mod.shutil.rmtree

    def dying_rmtree(path, *a, **k):
        # Delete one file, then die (walltime kill in the middle of the removal).
        victim = sorted(p for p in Path(path).rglob("*") if p.is_file())[0]
        victim.unlink()
        raise _Killed(f"killed while removing {path}")

    monkeypatch.setattr(mgr_mod.shutil, "rmtree", dying_rmtree)
    with pytest.raises(_Killed):
        _save(manager, [2], history)
    monkeypatch.setattr(mgr_mod.shutil, "rmtree", real_rmtree)

    # No half-deleted iter_0 under its own name: only complete checkpoints remain.
    assert sorted(p.name for p in root.glob("iter_*")) == ["iter_1", "iter_2"]
    _, _, _, hist, _ = manager.load(2)
    assert sorted(hist) == [0, 1, 2]
    # The next save finishes the interrupted removal.
    _save(manager, [3], history)
    # Pruned deltas are kept (moved, not rewritten) in history_archive/.
    assert sorted(p.name for p in root.iterdir()) == ["history_archive", "iter_2", "iter_3"]
    _, _, _, hist, _ = manager.load(2)
    assert sorted(hist) == [0, 1, 2]


def test_prune_keep_one(tmp_path):
    from trails_md.checkpoints.manager import CheckpointManager

    root = tmp_path / "ck"
    manager = CheckpointManager(str(root), keep=1)
    history = _save(manager, range(4))
    assert sorted(p.name for p in root.iterdir()) == ["history_archive", "iter_3"]
    _, _, bins, hist, state = manager.load(3)
    assert bins == {"b": 3} and state == {"it": 3}
    assert hist == history


def test_prune_keep_more_than_count(tmp_path):
    from trails_md.checkpoints.manager import CheckpointManager

    root = tmp_path / "ck"
    manager = CheckpointManager(str(root), keep=5)
    _save(manager, range(3))
    assert manager.prune(5) == []
    assert sorted(p.name for p in root.iterdir()) == ["iter_0", "iter_1", "iter_2"]
    for it in range(3):
        assert sorted(manager.load(it)[3]) == list(range(it + 1))


# --------------------------------------------------------------------------- #
# 2.12: outdir guard and check_config
# --------------------------------------------------------------------------- #


def _minimal(outdir):
    return {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density"},
        "outdir": str(outdir),
    }


def _tree(root):
    return sorted(
        (str(p.relative_to(root)), p.is_dir(), None if p.is_dir() else p.read_bytes())
        for p in root.rglob("*")
    )


def test_outdir_guard_checkpoints_only(tmp_path):
    from trails_md import cli
    from trails_md.core import TrailsMDCore

    # checkpoints/ holding a checkpoint, nothing else.
    a = tmp_path / "a"
    (a / "checkpoints" / "iter_2").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="checkpoints"):
        TrailsMDCore(_minimal(a))
    assert not (a / "output.log").exists()
    TrailsMDCore(_minimal(a), resume=True)  # resuming is allowed

    # output.log holding a logged iteration, nothing else.
    b = tmp_path / "b"
    TrailsMDCore(_minimal(b))
    with (b / "output.log").open("a") as handle:
        handle.write("0\t" + "\t".join(["1"] * 15) + "\n")
    with pytest.raises(FileExistsError, match="output.log"):
        TrailsMDCore(_minimal(b))

    # Header-only output.log and an empty checkpoints/ (a run that stopped before
    # any MD, e.g. in preflight): not used, a fresh run starts.
    c = tmp_path / "c"
    TrailsMDCore(_minimal(c))
    assert (c / "checkpoints").is_dir()
    TrailsMDCore(_minimal(c))

    # check_config writes nothing into a used outdir (nor creates a new one).
    d = tmp_path / "d"
    (d / "iter_0").mkdir(parents=True)
    (d / "iter_0" / "iteration_0_0.xtc").write_bytes(b"x")
    before = _tree(d)
    with pytest.raises(RuntimeError, match="Preflight"):
        cli.check_config(_minimal(d))
    assert _tree(d) == before
    e = tmp_path / "e"
    with pytest.raises(RuntimeError, match="Preflight"):
        cli.check_config(_minimal(e))
    assert not e.exists()


# --------------------------------------------------------------------------- #
# 2.14 (resume halves): torn output.log line; entries without features
# --------------------------------------------------------------------------- #

_COLS_1_1 = (
    "iteration\trunner_s\tanalysis_s\ttotal_s\tsuccessful_walkers\tfailed_walkers\t"
    "frames_this_iteration\tcumulative_frames\toccupied_bins\ttotal_bins\t"
    "exploration_fraction\tspawn_indices\tcvs_file\ttrajectory_dir\tcheckpoint_dir\tn_failed"
)
_COLS_1_2 = _COLS_1_1 + "\tmin_image_A_min\tfrac_image_contact"


def _row(it, n_cols, failed=0):
    cells = [str(it), "1.0", "0.5", "1.5", "3", str(failed), "60", str(60 * (it + 1)),
             "4", "64", "0.06250000", "[0, 1, 2]", "c", "t", "NA", str(failed)]
    cells += ["12.500", "0.000000"][: n_cols - len(cells)]
    return "\t".join(cells)


@pytest.mark.parametrize("layout", ["1.1", "1.2"])
@pytest.mark.parametrize("torn", ["1", "11\t3.2\t0.4", "last-field"])
def test_truncate_output_log_torn_line(tmp_path, caplog, layout, torn):
    """A row cut short by a kill is dropped on restore, whatever it starts with."""
    from trails_md.core import TrailsMDCore

    core = TrailsMDCore(_minimal(tmp_path / "run"))
    cols = _COLS_1_1 if layout == "1.1" else _COLS_1_2
    n = len(cols.split("\t"))
    if torn == "last-field":  # every field present, the last one cut short
        torn = _row(11, n)[:-1]
    lines = ["# Trails-MD run log", cols] + [_row(it, n, failed=it % 2) for it in range(11)]
    # Iteration 11's row was being appended when the job died: no newline, and
    # "1" is the first character of "11".
    core.output_log.write_text("\n".join(lines) + "\n" + torn)

    with caplog.at_level(logging.WARNING):
        core._truncate_output_log(10)
    text = core.output_log.read_text()
    assert text.endswith("\n")
    data = [ln for ln in text.splitlines() if ln[:1].isdigit()]
    assert [ln.split("\t", 1)[0] for ln in data] == [str(i) for i in range(11)]
    assert all(len(ln.split("\t")) == n for ln in data)
    assert any("torn" in r.getMessage() for r in caplog.records)
    assert core._cumulative_failed() == 5  # rows 1,3,5,7,9


def test_truncate_output_log_rejects_overlong_row(tmp_path, caplog):
    """A row with MORE fields than the header -- a torn row with the next row glued
    on (``trails-md-log --append`` before 1.2.0's final fix) -- is torn, not a row
    of the iteration its first field names."""
    from trails_md.core import TrailsMDCore

    core = TrailsMDCore(_minimal(tmp_path / "run"))
    n = len(_COLS_1_2.split("\t"))
    glued = _row(4, n)[:9] + _row(4, n)  # "4\t1.0\t0." + a whole row 4
    assert len(glued.split("\t")) > n and glued.split("\t")[0] == "4"
    lines = ["# Trails-MD run log", _COLS_1_2] + [_row(it, n) for it in range(4)] + [glued]
    core.output_log.write_text("\n".join(lines) + "\n")

    with caplog.at_level(logging.WARNING):
        core._truncate_output_log(10)
    data = [ln for ln in core.output_log.read_text().splitlines() if ln[:1].isdigit()]
    assert [ln.split("\t", 1)[0] for ln in data] == ["0", "1", "2", "3"]
    assert all(len(ln.split("\t")) == n for ln in data)
    assert any("torn" in r.getMessage() for r in caplog.records)


def test_resume_older_moves_newer_checkpoints_aside(
    tmp_path, topology, monkeypatch, no_engine, caplog
):
    """2.19 (b): ``--resume 2`` while checkpoints 4 and 6 exist moves them into
    checkpoints/abandoned_<UTC>/ (under the run lock, nothing deleted), so a later
    ``--resume latest`` continues the resumed branch instead of loading the stale
    checkpoint 6 of the abandoned one."""
    from trails_md import cli

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, checkpoint_freq=2)
    outdir = tmp_path / "run"
    _, done = cli.run(cfg, 7)  # iterations 0-6
    assert done == 7 and _ckpts(outdir) == [0, 2, 4, 6]

    with caplog.at_level(logging.WARNING):
        _, done = cli.run(cfg, 1, resume="2")  # as argparse passes it; runs 3
    assert done == 1
    assert _ckpts(outdir) == [0, 2, 3]  # 3: the final checkpoint
    aside = sorted((outdir / "checkpoints").glob("abandoned_*"))
    assert len(aside) == 1
    assert sorted(p.name for p in aside[0].iterdir()) == ["iter_4", "iter_6"]
    assert (aside[0] / "iter_6" / "format_version").exists()  # moved intact
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(aside[0].name in m and "iter_4" in m and "iter_6" in m for m in warned), warned
    assert _logged(outdir) == [0, 1, 2, 3]

    _, done = cli.run(cfg, 1, resume="latest")  # continues from 3, not from stale 6
    assert done == 1
    assert _logged(outdir) == [0, 1, 2, 3, 4]
    assert _ckpts(outdir) == [0, 2, 3, 4]


def test_restore_keeps_projection_without_features(tmp_path, topology, monkeypatch, caplog):
    """An entry saved without features (old checkpoint) cannot be re-projected: it
    keeps its stored projection instead of leaving the spawning pool."""
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, checkpoint_freq=1)
    core = TrailsMDCore(cfg)
    _drive(core, 3)
    delta = core.outdir / "checkpoints" / "iter_0" / "history.pkl"
    part = pickle.loads(delta.read_bytes())
    part[0].pop("features")
    stored = np.array(part[0]["projection"], copy=True)
    assert part[0]["space_version"] != core.adaptive_space_version
    delta.write_bytes(pickle.dumps(part))

    resumed = TrailsMDCore(cfg, resume=True)
    with caplog.at_level(logging.WARNING):
        resumed.restore_checkpoint(2)
    assert resumed.history[0]["projection"] is not None
    np.testing.assert_array_equal(resumed.history[0]["projection"], stored)
    assert any("no stored features" in r.getMessage() for r in caplog.records)


# =========================================================================== #
# Task 8b: run hygiene -- node preflight (3.3), provenance (3.4), the mdrun
# thread-count fallback (2.13), GROMACS quarantine (2.9), the random arm's
# saliency refit_index (2.14) and the short-segment warning (3.6).
# =========================================================================== #

_FAKE_SRUN = r'''#!{python}
"""Fake srun: runs the step locally. FAKE_SRUN_BAD="<node>:<mode>" breaks one node:
outdir (outdir not visible there), engine (binary missing there), hang, down."""
import os, subprocess, sys, time
argv = sys.argv[1:]
node = argv[argv.index("-w") + 1]
with open(os.environ["FAKE_SRUN_LOG"], "a") as fh:
    fh.write(node + "\n")
cmd = argv[argv.index("/bin/sh"):]
bad_node, _, mode = os.environ.get("FAKE_SRUN_BAD", ":").partition(":")
if node == bad_node:
    if mode == "outdir":
        cmd[4] = "/nonexistent" + cmd[4]
    elif mode == "engine":
        cmd[5:] = ["/nonexistent" + x for x in cmd[5:]]
    elif mode == "hang":
        time.sleep(120)
    elif mode == "down":
        sys.stderr.write("srun: error: Unable to create step for job: Node down\n")
        sys.exit(1)
sys.exit(subprocess.call(cmd))
'''


def _fake_srun(tmp_path):
    import stat
    import sys

    path = tmp_path / "bin" / "srun"
    path.parent.mkdir(exist_ok=True)
    path.write_text(_FAKE_SRUN.replace("{python}", sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    gmx = tmp_path / "bin" / "gmx"
    gmx.write_text("#!/bin/sh\nexit 0\n")
    gmx.chmod(gmx.stat().st_mode | stat.S_IEXEC)
    return path, gmx


def _multinode_config(tmp_path, topology, srun, gmx, **extra):
    return _config(
        tmp_path,
        topology,
        engine={
            "md_engine": "gromacs",
            "gromacs_executable": str(gmx),
            "gromacs_mdrun_launcher": [str(srun), "--nodes=1", "--ntasks=1"],
        },
        **extra,
    )


def _slurm_env(monkeypatch, tmp_path, nodelist, bad=None):
    log = tmp_path / "srun.log"
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_JOB_NODELIST", nodelist)
    monkeypatch.setenv("FAKE_SRUN_LOG", str(log))
    if bad:
        monkeypatch.setenv("FAKE_SRUN_BAD", bad)
    else:
        monkeypatch.delenv("FAKE_SRUN_BAD", raising=False)
    return log


def _md_spy(topology):
    calls = []
    inner = _runner(topology, [OPENMM_FRAMES] * 3)

    def runner(**kwargs):
        calls.append(kwargs["iteration"])
        return inner(**kwargs)

    return runner, calls


@pytest.mark.parametrize(
    ("mode", "check"),
    [("outdir", "outdir"), ("engine", "executable"), ("hang", "response"), ("down", "srun")],
)
def test_node_preflight_names_bad_node(tmp_path, topology, monkeypatch, no_engine, mode, check):
    """A node that cannot see the outdir or the binary (or hangs, or is down) stops
    the run before any MD, with a message naming the node and the failed check."""
    from trails_md import cli
    from trails_md.execution import node_preflight

    monkeypatch.setattr(node_preflight, "NODE_PREFLIGHT_TIMEOUT_S", 3.0)
    srun, gmx = _fake_srun(tmp_path)
    log = _slurm_env(monkeypatch, tmp_path, "rbcn[001-002],rbcn010", bad=f"rbcn002:{mode}")
    runner, md_calls = _md_spy(topology)
    _use_runner(monkeypatch, runner)
    cfg = _multinode_config(tmp_path, topology, srun, gmx)
    with pytest.raises(RuntimeError) as err:
        cli.run(cfg, 2)
    msg = str(err.value)
    assert "node rbcn002" in msg and f"{check} check failed" in msg, msg
    assert "rbcn001" not in msg and "rbcn010" not in msg, msg
    assert md_calls == []  # stopped before any MD
    assert not (tmp_path / "run" / "iter_0").exists()
    assert sorted(log.read_text().split()) == ["rbcn001", "rbcn002", "rbcn010"]
    leftovers = list((tmp_path / "run").glob(".trails_preflight_*"))
    assert leftovers == []


def test_node_preflight_passes_and_runs_md(tmp_path, topology, monkeypatch, no_engine, caplog):
    from trails_md import cli

    srun, gmx = _fake_srun(tmp_path)
    log = _slurm_env(monkeypatch, tmp_path, "rbcn[001-002]")
    runner, md_calls = _md_spy(topology)
    _use_runner(monkeypatch, runner)
    with caplog.at_level(logging.INFO):
        _, done = cli.run(_multinode_config(tmp_path, topology, srun, gmx), 1)
    assert done == 1 and md_calls == [0]
    assert sorted(log.read_text().split()) == ["rbcn001", "rbcn002"]
    assert any("Node preflight: 2 node(s) OK" in r.getMessage() for r in caplog.records)
    # Nothing of the check is left in the outdir.
    assert list((tmp_path / "run").glob(".trails_preflight_*")) == []


@pytest.mark.parametrize("case", ["single_node", "no_allocation", "no_srun", "openmm", "slurm_backend"])
def test_node_preflight_skipped_when_not_multinode(tmp_path, topology, monkeypatch, no_engine, case):
    from trails_md import cli

    srun, gmx = _fake_srun(tmp_path)
    log = _slurm_env(monkeypatch, tmp_path, "rbcn001" if case == "single_node" else "rbcn[001-002]",
                     bad="rbcn001:down")
    if case == "no_allocation":
        monkeypatch.delenv("SLURM_JOB_ID")
    cfg = _multinode_config(tmp_path, topology, srun, gmx)
    if case == "no_srun":
        cfg["engine"]["gromacs_mdrun_launcher"] = ["/usr/bin/env"]
    if case == "openmm":
        cfg["engine"] = {"md_engine": "openmm"}
    runner, md_calls = _md_spy(topology)
    _use_runner(monkeypatch, runner)
    if case == "slurm_backend":
        from trails_md.core import TrailsMDCore

        cfg["execution"] = {"backend": "slurm"}
        TrailsMDCore(cfg).node_preflight()
    else:
        _, done = cli.run(cfg, 1)
        assert done == 1 and md_calls == [0]
    assert not log.exists()  # srun never called


def test_expand_hostlist():
    from trails_md.execution.node_preflight import expand_hostlist

    assert expand_hostlist("rbcn[009-010,016],rbgpu001") == ["rbcn009", "rbcn010", "rbcn016", "rbgpu001"]
    assert expand_hostlist("n1") == ["n1"]
    assert expand_hostlist("a[1-3]-ib") == ["a1-ib", "a2-ib", "a3-ib"]
    with pytest.raises(ValueError):
        expand_hostlist("rbcn[01-x]")


# --------------------------------------------------------------------------- #
# 3.4: provenance in the run header
# --------------------------------------------------------------------------- #


def _shell_sha1(pkg):
    """`find trails_md -name '*.py' | LC_ALL=C sort | xargs sha1sum | sha1sum`."""
    import subprocess

    out = subprocess.run(
        "find trails_md -name '*.py' | LC_ALL=C sort | xargs sha1sum | sha1sum",
        shell=True, cwd=str(pkg.parent), capture_output=True, text=True, check=True,
    ).stdout.split()[0]
    return out


def test_provenance_json_written(tmp_path, topology, monkeypatch, no_engine, caplog):
    import json

    import trails_md
    from trails_md import cli

    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, checkpoint_freq=1)
    with caplog.at_level(logging.INFO):
        cli.run(cfg, 1)
    outdir = tmp_path / "run"
    records = json.loads((outdir / "provenance.json").read_text())
    assert isinstance(records, list) and len(records) == 1
    rec = records[0]
    pkg = Path(trails_md.__file__).resolve().parent
    assert rec["version"] == trails_md.__version__
    assert rec["trails_md_file"] == str(Path(trails_md.__file__).resolve())
    assert rec["source_sha1"] == _shell_sha1(pkg)
    assert rec["source_files"] == len(list(pkg.rglob("*.py")))
    assert "git_commit" in rec and "git_dirty" in rec
    assert rec["git_dirty"] in (None, True, False)
    if rec["git_commit"] is not None:
        assert len(rec["git_commit"]) == 40
    assert rec["thread_env"]["OMP_NUM_THREADS"] == "7"
    assert rec["gromacs_mdrun_ntomp"] is None  # openmm run
    assert rec["resume"] is None
    # The header comes before anything the run does (preflight, MD, analysis).
    msgs = [r.getMessage() for r in caplog.records]
    header = [i for i, m in enumerate(msgs) if m.startswith(f"TRAILS-MD {trails_md.__version__} from ")]
    assert header and rec["source_sha1"] in msgs[header[0]]
    md = [i for i, m in enumerate(msgs) if m.startswith(("Head node", "Head-process threads"))]
    assert md and header[0] < min(md)

    # A resume appends a record; the first is kept as it was.
    before = (outdir / "provenance.json").read_text()
    cli.run(cfg, 1, resume="latest")
    records = json.loads((outdir / "provenance.json").read_text())
    assert len(records) == 2 and records[1]["resume"] == "latest"
    assert records[0] == json.loads(before)[0]
    assert not (outdir / "provenance.json.tmp").exists()


def test_provenance_git_fields_null_without_git(tmp_path, monkeypatch):
    import shutil as _shutil

    from trails_md import provenance

    monkeypatch.setattr(_shutil, "which", lambda name: None)
    monkeypatch.setattr(provenance.shutil, "which", lambda name: None)
    assert provenance.git_info() == (None, None)


def test_provenance_unreadable_file_never_overwritten(tmp_path):
    from trails_md import provenance

    (tmp_path / "provenance.json").write_text("{not json")
    path = provenance.append_record(tmp_path, {"a": 1})
    assert (tmp_path / "provenance.json").read_text() == "{not json"
    assert path.name.startswith("provenance_") and path.exists()


def test_provenance_gromacs_ntomp_recorded(tmp_path, topology, monkeypatch, no_engine, caplog):
    import json

    from trails_md import cli

    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cfg = _config(tmp_path, topology, engine={"md_engine": "gromacs"})
    with caplog.at_level(logging.INFO):
        cli.run(cfg, 1)
    rec = json.loads((tmp_path / "run" / "provenance.json").read_text())[0]
    assert rec["gromacs_mdrun_ntomp"] == {"value": 6, "source": "OMP_NUM_THREADS"}
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("gromacs_mdrun_ntomp is not set" in m and "OMP_NUM_THREADS" in m for m in warns)

    cfg = _config(tmp_path, topology, name="b", engine={"md_engine": "gromacs", "gromacs_mdrun_ntomp": 12})
    caplog.clear()
    with caplog.at_level(logging.INFO):
        cli.run(cfg, 1)
    rec = json.loads((tmp_path / "b" / "provenance.json").read_text())[0]
    assert rec["gromacs_mdrun_ntomp"] == {"value": 12, "source": "gromacs_mdrun_ntomp"}
    assert not [r for r in caplog.records if "gromacs_mdrun_ntomp is not set" in r.getMessage()]


def test_failed_first_attempt_with_provenance_moves_aside(tmp_path, topology, monkeypatch, no_engine):
    """provenance.json of a first attempt that died in iteration 0 is moved with
    iter_0; one from an attempt stopped before MD (e.g. by the node preflight) is
    kept and the next start appends to it."""
    import json

    from trails_md import cli

    def dying(*, outdir, iteration, **_):
        outdir.mkdir(parents=True, exist_ok=True)
        raise _Killed("node lost in iteration 0")

    cfg = _config(tmp_path, topology)
    _use_runner(monkeypatch, dying)
    with pytest.raises(_Killed):
        cli.run(cfg, 1)
    outdir = tmp_path / "run"
    assert (outdir / "provenance.json").exists()
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    _, done = cli.run(cfg, 1)
    assert done == 1
    backups = sorted(outdir.glob("incomplete_*"))
    assert len(backups) == 1 and (backups[0] / "provenance.json").exists()
    assert len(json.loads((outdir / "provenance.json").read_text())) == 1

    # Stopped before MD: header-only output.log + provenance.json -> a fresh start.
    other = _config(tmp_path, topology, name="pre")
    from trails_md.core import TrailsMDCore

    def refuse(self):
        raise RuntimeError("Preflight checks failed")

    monkeypatch.setattr(TrailsMDCore, "validate_preflight", refuse)
    with pytest.raises(RuntimeError, match="Preflight"):
        cli.run(other, 1)
    monkeypatch.setattr(TrailsMDCore, "validate_preflight", lambda self: None)
    _, done = cli.run(other, 1)
    assert done == 1
    assert not list((tmp_path / "pre").glob("incomplete_*"))
    assert len(json.loads((tmp_path / "pre" / "provenance.json").read_text())) == 2


# --------------------------------------------------------------------------- #
# 2.13: mdrun thread count from an environment fallback is logged
# --------------------------------------------------------------------------- #


def test_resolve_ntomp_env_fallback_logged(monkeypatch, caplog):
    """Walker side: the fallback value is used (unchanged) and logged at DEBUG only;
    the WARNING is the head's, once per run (next test)."""
    from trails_md.engines.gromacs import GromacsEngine

    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "24")
    engine = GromacsEngine()
    assert engine.resolve_ntomp() == (5, "OMP_NUM_THREADS")
    with caplog.at_level(logging.DEBUG):
        assert engine._resolve_ntomp() == 5
        assert GromacsEngine()._resolve_ntomp() == 5
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert debug and all("OMP_NUM_THREADS" in m and "-ntomp 5" in m for m in debug)
    assert engine._mdrun_option_args()[:4] == ["-ntmpi", "1", "-ntomp", "5"]

    caplog.clear()
    monkeypatch.delenv("OMP_NUM_THREADS")
    with caplog.at_level(logging.DEBUG):
        assert GromacsEngine()._resolve_ntomp() == 24
    assert [r for r in caplog.records if "SLURM_CPUS_PER_TASK" in r.getMessage()]

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert GromacsEngine(gromacs_mdrun_ntomp=3)._resolve_ntomp() == 3
    assert GromacsEngine(gromacs_mdrun_ntomp=3).resolve_ntomp() == (3, "gromacs_mdrun_ntomp")
    assert not caplog.records
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert GromacsEngine().resolve_ntomp() == (None, "unset (mdrun chooses)")
    assert "-ntomp" not in GromacsEngine()._mdrun_option_args()


# A walker of a non-persistent local pool: a fresh process that resolves -ntomp
# (as GromacsEngine._mdrun_option_args does for each segment) and logs to stderr.
_NTOMP_WALKER = """
import logging, sys
logging.basicConfig(level=logging.DEBUG, stream=sys.stderr, format="%(levelname)s %(message)s")
from trails_md.engines.gromacs import GromacsEngine
print(" ".join(GromacsEngine()._mdrun_option_args()))
"""


def test_ntomp_env_fallback_warns_once_per_run(tmp_path, topology, monkeypatch, no_engine, caplog):
    """gromacs_mdrun_ntomp unset: exactly one WARNING per run, over several
    iterations, although every walker of every iteration (non-persistent workers:
    a new process each) resolves -ntomp from the environment; -ntomp unchanged."""
    import json
    import subprocess
    import sys

    import trails_md
    from trails_md import cli

    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    env = dict(os.environ)
    root = str(Path(trails_md.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([root, *filter(None, [env.get("PYTHONPATH")])])
    fake_md = _runner(topology, [OPENMM_FRAMES + 1] * 3)  # GROMACS writes t=0
    walker_logs: list[tuple[int, str, str]] = []

    def runner(*, walkers, iteration, **kwargs):
        for _ in walkers:
            proc = subprocess.run(
                [sys.executable, "-c", _NTOMP_WALKER],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            walker_logs.append((iteration, proc.stdout.strip(), proc.stderr))
        return fake_md(walkers=walkers, iteration=iteration, **kwargs)

    _use_runner(monkeypatch, runner)
    cfg = _config(
        tmp_path,
        topology,
        engine={"md_engine": "gromacs"},
        execution={"persistent_workers": False},
    )
    with caplog.at_level(logging.DEBUG):
        _, done = cli.run(cfg, 3)
    assert done == 3
    assert sorted({it for it, _, _ in walker_logs}) == [0, 1, 2]
    assert len(walker_logs) == 9
    assert {out for _, out, _ in walker_logs} == {"-ntmpi 1 -ntomp 6"}  # as in 1.1
    for _, _, err in walker_logs:
        assert "DEBUG GromacsEngine: engine.gromacs_mdrun_ntomp is not set" in err
        assert "WARNING" not in err and "ERROR" not in err
    head = [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING
        and ("gromacs_mdrun_ntomp" in r.getMessage() or "-ntomp" in r.getMessage())
    ]
    assert len(head) == 1, head
    assert "gromacs_mdrun_ntomp is not set" in head[0] and "OMP_NUM_THREADS" in head[0]
    rec = json.loads((tmp_path / "run" / "provenance.json").read_text())
    assert [r["gromacs_mdrun_ntomp"] for r in rec] == [{"value": 6, "source": "OMP_NUM_THREADS"}]


# --------------------------------------------------------------------------- #
# 2.9: GROMACS quarantine in a finally
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("how", ["raises", "returns_false"])
def test_quarantine_runs_on_exception(tmp_path, how):
    from trails_md.engines.gromacs import GromacsEngine

    iter_dir = tmp_path / "iter_3"
    iter_dir.mkdir()
    mine = ["_start_2.gro", "_md_2.mdp", "_mdout_2.mdp", "_run_2.tpr", "_run_2.log",
            "_traj_2.xtc", "_state_2_prev.cpt", "#_run_2.tpr.1#", "#_mdout_2.mdp.1#",
            "#_state_2_prev.cpt.2#"]
    others = ["_run_12.tpr", "#_run_12.tpr.1#", "_run_1.tpr", "iteration_3_0.xtc", "#_md_21.mdp.1#"]
    for name in mine + others:
        (iter_dir / name).write_text("x")

    engine = GromacsEngine()

    def broken(*args, **kwargs):
        if how == "raises":
            raise OSError("disk full while writing the start structure")
        return False

    engine._run_production = broken
    traj = iter_dir / "iteration_3_2.xtc"
    if how == "raises":
        with pytest.raises(OSError, match="disk full"):
            engine.run_production(2, None, 10, traj, 1, -1)
    else:
        assert engine.run_production(2, None, 10, traj, 1, -1) is False
    dest = iter_dir / "failed_walker_2"
    assert sorted(p.name for p in dest.iterdir()) == sorted(mine)
    assert sorted(p.name for p in iter_dir.iterdir() if p.is_file()) == sorted(others)


# --------------------------------------------------------------------------- #
# 2.14: random-arm saliency refit_index
# --------------------------------------------------------------------------- #


def test_random_arm_saliency_refit_index(tmp_path, topology, monkeypatch):
    """refit_<k>_saliency.npz numbers the refits 1, 2, 3, ... (the row of the refit
    in refit_log.tsv), also for the random arm whose map never changes."""
    from trails_md.core import TrailsMDCore

    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    for mode in ("random", "tica"):
        cfg = _config(tmp_path, topology, name=mode, space_mode=mode, retrain_freq=1)
        core = TrailsMDCore(cfg)
        _drive(core, 4)
        rows = [ln.split("\t")[0] for ln in core.refit_log.read_text().splitlines()[1:]]
        assert len(rows) == 4, (mode, rows)
        for position, iteration in enumerate(rows, start=1):
            z = np.load(core.outdir / f"refit_{iteration}_saliency.npz")
            assert int(z["refit_index"]) == position, (mode, iteration, int(z["refit_index"]))
        if mode == "tica":  # unchanged meaning where the map changes at every refit
            assert core.adaptive_space_version == 4


# --------------------------------------------------------------------------- #
# 3.6: short-segment warning once
# --------------------------------------------------------------------------- #


def test_short_segment_warning_once(caplog):
    from tests.test_segment_lengths import _random_walk_segments
    from trails_md.spaces import AdaptiveSpaceModel

    lengths = [21, 3, 4, 21]
    X = _random_walk_segments(lengths)
    model = AdaptiveSpaceModel("tica", lagtime=5, latent_dim=1)
    with caplog.at_level(logging.DEBUG):
        for _ in range(4):
            model.fit(X, lengths)
    msgs = [r for r in caplog.records if "shorter than lagtime" in r.getMessage()]
    assert [r.levelno for r in msgs] == [logging.WARNING] + [logging.DEBUG] * 3
    assert "2 of 4" in msgs[0].getMessage()
    # Survives the checkpoint pickle: a resumed run does not warn again.
    again = pickle.loads(pickle.dumps(model))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        again.fit(X, lengths)
    assert not [r for r in caplog.records if "shorter than lagtime" in r.getMessage()]
    # A fresh model (another run) warns again.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        AdaptiveSpaceModel("tica", lagtime=5, latent_dim=1).fit(X, lengths)
    assert len([r for r in caplog.records if "shorter than lagtime" in r.getMessage()]) == 1
