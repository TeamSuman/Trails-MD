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
    assert moved == ["iter_0", "output.log", "refit_0_saliency.npz", "refit_log.tsv"]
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
    assert sorted(p.name for p in root.iterdir()) == ["iter_2", "iter_3"]
    _, _, _, hist, _ = manager.load(2)
    assert sorted(hist) == [0, 1, 2]


def test_prune_keep_one(tmp_path):
    from trails_md.checkpoints.manager import CheckpointManager

    root = tmp_path / "ck"
    manager = CheckpointManager(str(root), keep=1)
    history = _save(manager, range(4))
    assert sorted(p.name for p in root.iterdir()) == ["iter_3"]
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
