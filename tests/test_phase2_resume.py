"""Kill-and-resume consistency of output.log, final checkpoint, strict frame
counts, single model pickle and the run lock.

The production failure path: a run checkpointing every ``checkpoint_freq``
iterations is killed and resumed with ``--resume latest``. Afterwards output.log
must hold iterations 0..N-1 exactly once each (the campaign's completion check
and ``tools/compact_run.py`` both read it), whatever point of an iteration the
kill landed on.

The kill is simulated by an exception raised from the (fake) MD runner or from
the checkpoint manager at a chosen point. A real SIGKILL leaves the same files on
disk, because every file the core writes is written atomically or appended
before the next step starts.
"""

from __future__ import annotations

import fcntl
import logging
import os
import pickle

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_segment_lengths import (  # noqa: E402
    GMX_FRAMES,
    N_ATOMS,
    STEP,
    STRIDE,
    _write_topology,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]

OPENMM_FRAMES = STEP // STRIDE  # 20: OpenMM's XTCReporter skips the t=0 frame


class _Killed(Exception):
    """Stands in for a walltime kill at a chosen point of an iteration."""


def _runner(topology, counts, fail=None, kill_at=None):
    """Fake run_iteration_parallel writing real XTCs of ``counts[walker]`` frames.

    Output depends only on (iteration, walker), so a re-run iteration writes the
    same files as the uninterrupted run. ``fail`` maps iteration -> failed walker
    indices; ``kill_at`` raises _Killed when that iteration's MD starts.
    """
    import MDAnalysis as mda

    fail = fail or {}

    def runner(*, walkers, outdir, iteration, **_):
        if kill_at is not None and iteration == kill_at:
            raise _Killed(f"killed during MD of iteration {iteration}")
        outdir.mkdir(parents=True, exist_ok=True)
        results = []
        for idx, n in enumerate(counts):
            if idx in fail.get(iteration, ()):
                results.append(False)
                continue
            rng = np.random.default_rng(1000 * iteration + idx)
            u = mda.Universe(str(topology))
            base = u.atoms.positions.copy()
            path = outdir / f"iteration_{iteration}_{idx}.xtc"
            with mda.Writer(str(path), n_atoms=N_ATOMS) as w:
                for _ in range(n):
                    u.atoms.positions = base + rng.normal(scale=0.5, size=base.shape)
                    w.write(u.atoms)
            results.append(True)
        return results

    return runner


def _config(tmp_path, topology, name="run", **extra):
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
        "outdir": str(tmp_path / name),
    }
    cfg.update(extra)
    return cfg


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


@pytest.fixture
def no_engine(monkeypatch):
    """cli.run without real input validation or engine set-up."""
    from trails_md.core import TrailsMDCore

    monkeypatch.setattr(TrailsMDCore, "validate_preflight", lambda self: None)
    monkeypatch.setattr(TrailsMDCore, "prepare", lambda self: None)
    # resume_walkers would extract positions; the fake runner ignores walkers.
    monkeypatch.setattr(
        TrailsMDCore, "resume_walkers", lambda self: [None] * self.config.spawning.walker
    )


def _use_runner(monkeypatch, runner):
    import trails_md.core as core_mod

    monkeypatch.setattr(core_mod, "run_iteration_parallel", runner)


def _rows(outdir):
    lines = (outdir / "output.log").read_text().splitlines()
    header = next(ln for ln in lines if ln.startswith("iteration\t")).split("\t")
    return header, [
        dict(zip(header, ln.split("\t"), strict=True)) for ln in lines if ln[:1].isdigit()
    ]


def _logged(outdir):
    return [int(r["iteration"]) for r in _rows(outdir)[1]]


def _ckpts(outdir):
    from trails_md.checkpoints.manager import _complete_checkpoint_iters

    return _complete_checkpoint_iters(outdir / "checkpoints")


# --------------------------------------------------------------------------- #
# 1. output.log is truncated to the restored checkpoint on resume.
# --------------------------------------------------------------------------- #

RAGGED = [21, 13, 17]
FAILS = {1: {2}, 5: {1}, 6: {0}}  # failed walkers per iteration (non-strict)


def test_restore_truncates_rows_after_checkpoint(tmp_path, topology, monkeypatch):
    """The reviewer's reproduction: run 6 iterations, restore, re-run 2."""
    from trails_md.core import TrailsMDCore

    cfg = _config(
        tmp_path, topology, checkpoint_freq=2, checkpoint_keep=2, min_success_fraction=0.5
    )
    _use_runner(monkeypatch, _runner(topology, RAGGED, fail=FAILS))
    core = TrailsMDCore(cfg)
    out = None
    for _ in range(6):
        out = core.run_iteration(out["walkers"] if out else [None] * 3)
    original_lengths = [list(x) for x in core.feature_segment_lengths]
    assert _logged(core.outdir) == [0, 1, 2, 3, 4, 5]
    assert _ckpts(core.outdir) == [2, 4]

    resumed = TrailsMDCore(cfg, resume=True)
    it = resumed.latest_checkpoint_iteration()
    resumed.restore_checkpoint(it)
    assert it == 4
    assert _logged(core.outdir) == [0, 1, 2, 3, 4]  # row 5 dropped: it is re-run
    assert resumed.feature_segment_lengths == original_lengths[: it + 1]

    walkers = [None] * 3
    for _ in range(2):
        walkers = resumed.run_iteration(walkers)["walkers"]
    assert _logged(core.outdir) == list(range(7))
    _, rows = _rows(core.outdir)
    # n_failed rebuilt from the truncated log: 1 (it 1) + 1 (it 5) + 1 (it 6).
    assert [r["n_failed"] for r in rows] == ["0", "1", "1", "1", "1", "2", "3"]


def test_restore_resets_cached_failure_count(tmp_path, topology, monkeypatch):
    """The cumulative counter cached by this instance is rebuilt after truncation."""
    from trails_md.core import TrailsMDCore

    cfg = _config(
        tmp_path, topology, checkpoint_freq=2, checkpoint_keep=2, min_success_fraction=0.5
    )
    _use_runner(monkeypatch, _runner(topology, RAGGED, fail=FAILS))
    core = TrailsMDCore(cfg)
    out = None
    for _ in range(6):
        out = core.run_iteration(out["walkers"] if out else [None] * 3)
    assert core._cumulative_failed() == 2  # cached, includes the dropped row 5
    core.restore_checkpoint(4)
    core.run_iteration([None] * 3)
    _, rows = _rows(core.outdir)
    assert [r["n_failed"] for r in rows] == ["0", "1", "1", "1", "1", "2"]


def _uninterrupted(tmp_path, topology, monkeypatch, total, **extra):
    from trails_md import cli

    cfg = _config(tmp_path, topology, name="straight", **extra)
    _use_runner(monkeypatch, _runner(topology, RAGGED, fail=FAILS))
    outdir, done = cli.run(cfg, total)
    assert done == total
    return outdir


def test_kill_and_resume_matches_uninterrupted_rows(tmp_path, topology, monkeypatch, no_engine, caplog):
    """Kill during MD of iteration 6 (last checkpoint 4, row 5 logged), resume to 8.

    What must match an uninterrupted run of the same seed: the set of rows, each
    row's walker/frame accounting and cumulative n_failed (the fake MD output is a
    function of (iteration, walker) only), the restored segment lengths, and the
    history entries up to the restored checkpoint. What need NOT match: spawn
    indices and projections of re-run iterations -- the resumed run reseeds its
    RNG and rebuilds feature memory from the checkpoint, so it is not
    bit-reproducible against the uninterrupted run.
    """
    from trails_md import cli
    from trails_md.core import TrailsMDCore

    total = 8
    extra = dict(checkpoint_freq=2, checkpoint_keep=2, min_success_fraction=0.5)
    straight = _uninterrupted(tmp_path, topology, monkeypatch, total, **extra)

    cfg = _config(tmp_path, topology, **extra)
    _use_runner(monkeypatch, _runner(topology, RAGGED, fail=FAILS, kill_at=6))
    with pytest.raises(_Killed):
        cli.run(cfg, total)
    outdir = tmp_path / "run"
    assert _logged(outdir) == [0, 1, 2, 3, 4, 5]
    assert _ckpts(outdir) == [2, 4]

    ref = TrailsMDCore(_config(tmp_path, topology, name="straight", **extra), resume=True)
    _, _, _, ref_hist, _ = ref.checkpoint_manager.load(7)

    _use_runner(monkeypatch, _runner(topology, RAGGED, fail=FAILS))
    with caplog.at_level(logging.WARNING):
        _, done = cli.run(cfg, total - 5, resume="latest")
    assert done == 3
    assert any("dropped" in r.getMessage() and "[5]" in r.getMessage() for r in caplog.records)

    assert _logged(outdir) == list(range(total))
    _, rows = _rows(outdir)
    _, ref_rows = _rows(straight)
    for key in ("successful_walkers", "failed_walkers", "frames_this_iteration", "n_failed"):
        assert [r[key] for r in rows] == [r[key] for r in ref_rows], key

    # History up to the restored checkpoint is the uninterrupted run's.
    _, _, _, hist, _ = TrailsMDCore(cfg, resume=True).checkpoint_manager.load(7)
    assert sorted(hist) == list(range(total))
    for k in range(5):  # identical runs until the kill (paths differ by outdir only)
        assert list(hist[k]["spawn_indices"]) == list(ref_hist[k]["spawn_indices"])
        np.testing.assert_allclose(hist[k]["projection"], ref_hist[k]["projection"])
        assert [f["key"] for f in hist[k]["frames"]] == [f["key"] for f in ref_hist[k]["frames"]]
    # Segment lengths: recorded per walker, failed walkers dropped.
    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(7)
    expected = [[n for i, n in enumerate(RAGGED) if i not in FAILS.get(k, ())] for k in range(total)]
    assert resumed.feature_segment_lengths == expected
    # Final checkpoint for the last iteration (7 % 2 != 0) was written.
    assert _ckpts(outdir) == [6, 7]


def test_restore_keeps_old_format_log(tmp_path, topology, monkeypatch):
    """A log without the n_failed column is truncated and appended to unchanged."""
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=2)
    _use_runner(monkeypatch, _runner(topology, [GMX_FRAMES] * 3))
    core = TrailsMDCore(cfg)
    out = None
    for _ in range(4):
        out = core.run_iteration(out["walkers"] if out else [None] * 3)
    # Rewrite as an old-format log: drop the n_failed column (and the 1.2.0 columns
    # after it) everywhere.
    log = core.outdir / "output.log"
    n_old = log.read_text().split("iteration\t", 1)[1].splitlines()[0].split("\t").index("n_failed") + 1
    lines = []
    for ln in log.read_text().splitlines():
        if ln.startswith("iteration\t") or ln[:1].isdigit():
            ln = "\t".join(ln.split("\t")[:n_old])
        lines.append(ln)
    log.write_text("\n".join(lines) + "\n")

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(2)
    header, rows = _rows(core.outdir)
    assert "n_failed" not in header
    assert [r["iteration"] for r in rows] == ["0", "1", "2"]
    resumed.run_iteration([None] * 3)
    header, rows = _rows(core.outdir)  # strict zip: no misaligned extra field
    assert [r["iteration"] for r in rows] == ["0", "1", "2", "3"]
    assert all(ln.startswith("#") or ln[:1].isdigit() or ln.startswith("iteration\t")
               for ln in log.read_text().splitlines())


# --------------------------------------------------------------------------- #
# 2. A kill inside the checkpoint save/prune window loses no row.
# --------------------------------------------------------------------------- #


def test_kill_after_marker_during_prune(tmp_path, topology, monkeypatch, no_engine):
    from trails_md import cli
    from trails_md.checkpoints.manager import CheckpointManager

    cfg = _config(tmp_path, topology, checkpoint_freq=2, checkpoint_keep=2)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    real_prune = CheckpointManager.prune

    def dying_prune(self, keep):
        if (self.checkpoint_dir / "iter_4" / "format_version").exists():
            raise _Killed("killed during prune after iter_4's marker")
        return real_prune(self, keep)

    monkeypatch.setattr(CheckpointManager, "prune", dying_prune)
    with pytest.raises(_Killed):
        cli.run(cfg, 8)
    outdir = tmp_path / "run"
    assert 4 in _ckpts(outdir)  # complete: the marker was written
    assert _logged(outdir) == [0, 1, 2, 3, 4]  # row 4 already appended

    monkeypatch.setattr(CheckpointManager, "prune", real_prune)
    _, done = cli.run(cfg, 3, resume="latest")
    assert done == 3
    assert _logged(outdir) == list(range(8))


def test_kill_before_marker_during_save(tmp_path, topology, monkeypatch, no_engine):
    """Row appended, checkpoint incomplete: resume restores the previous one."""
    import trails_md.checkpoints.manager as mgr_mod
    from trails_md import cli

    cfg = _config(tmp_path, topology, checkpoint_freq=2, checkpoint_keep=2)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    real = mgr_mod._atomic_pickle

    def dying(obj, path):
        if path.parent.name == "iter_4" and path.name == "sampler_state.pkl":
            raise _Killed("killed mid-save of iter_4")
        return real(obj, path)

    monkeypatch.setattr(mgr_mod, "_atomic_pickle", dying)
    with pytest.raises(_Killed):
        cli.run(cfg, 8)
    outdir = tmp_path / "run"
    assert _ckpts(outdir) == [0, 2]
    assert _logged(outdir) == [0, 1, 2, 3, 4]

    monkeypatch.setattr(mgr_mod, "_atomic_pickle", real)
    _, done = cli.run(cfg, 5, resume="latest")
    assert done == 5
    assert _logged(outdir) == list(range(8))


def test_log_row_records_checkpoint_dir(tmp_path, topology, monkeypatch):
    """The row is written before the save but still names the checkpoint."""
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=2)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    core = TrailsMDCore(cfg)
    out = None
    for _ in range(3):
        out = core.run_iteration(out["walkers"] if out else [None] * 3)
    _, rows = _rows(core.outdir)
    assert rows[0]["checkpoint_dir"].endswith("checkpoints/iter_0")
    assert rows[1]["checkpoint_dir"] == "NA"
    assert rows[2]["checkpoint_dir"].endswith("checkpoints/iter_2")


# --------------------------------------------------------------------------- #
# 3. The last completed iteration is always checkpointed.
# --------------------------------------------------------------------------- #


def test_final_checkpoint_written(tmp_path, topology, monkeypatch, no_engine, capsys):
    from trails_md import cli

    cfg = _config(tmp_path, topology, checkpoint_freq=5)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    _, done = cli.run(cfg, 7)
    outdir = tmp_path / "run"
    assert done == 7
    assert _ckpts(outdir) == [0, 5, 6]

    # Nothing left to do: resuming with 0 iterations does not rewrite iter_6.
    marker = outdir / "checkpoints" / "iter_6" / "format_version"
    before = marker.stat().st_mtime_ns
    _, done = cli.run(cfg, 0, resume="latest")
    assert done == 0
    assert "next iteration is 7" in capsys.readouterr().out
    assert marker.stat().st_mtime_ns == before
    assert _logged(outdir) == list(range(7))

    # Continuing works and checkpoints the new last iteration (8 % 5 != 0).
    _, done = cli.run(cfg, 2, resume="latest")
    assert done == 2
    assert _logged(outdir) == list(range(9))
    assert _ckpts(outdir) == [0, 5, 6, 8]


def test_final_checkpoint_disabled_when_freq_zero(tmp_path, topology, monkeypatch, no_engine):
    from trails_md import cli

    cfg = _config(tmp_path, topology, checkpoint_freq=0)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cli.run(cfg, 3)
    # No periodic or final checkpoint; iteration 0 is always checkpointed (1.2.0,
    # item 3.3: a run lost after iteration 0 resumes instead of starting over).
    assert _ckpts(tmp_path / "run") == [0]


def test_final_checkpoint_on_convergence_break(tmp_path, topology, monkeypatch, no_engine):
    from trails_md import cli
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=5)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    real = TrailsMDCore.run_iteration

    def converging(self, walkers):
        out = real(self, walkers)
        if self.iteration == 3:
            out["converged"] = True
        return out

    monkeypatch.setattr(TrailsMDCore, "run_iteration", converging)
    _, done = cli.run(cfg, 10)
    assert done == 3
    assert _ckpts(tmp_path / "run") == [0, 2]


# --------------------------------------------------------------------------- #
# 4. Strict mode refuses a short segment.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("engine", "good"), [("gromacs", GMX_FRAMES), ("openmm", OPENMM_FRAMES)]
)
def test_strict_short_segment_raises(tmp_path, topology, monkeypatch, engine, good):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, strict_failures=True, engine={"md_engine": engine})
    _use_runner(monkeypatch, _runner(topology, [good, good - 1, good]))
    core = TrailsMDCore(cfg)
    with pytest.raises(
        RuntimeError,
        match=rf"iteration 0: walker 1 .*expected {good} .*found {good - 1} in ",
    ):
        core.run_iteration([None] * 3)


@pytest.mark.parametrize(
    ("engine", "good"), [("gromacs", GMX_FRAMES), ("openmm", OPENMM_FRAMES)]
)
def test_strict_correct_segments_pass(tmp_path, topology, monkeypatch, engine, good):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, strict_failures=True, engine={"md_engine": engine})
    _use_runner(monkeypatch, _runner(topology, [good] * 3))
    TrailsMDCore(cfg).run_iteration([None] * 3)


def test_nonstrict_short_segment_warns(tmp_path, topology, monkeypatch, caplog):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, engine={"md_engine": "gromacs"})
    _use_runner(monkeypatch, _runner(topology, [GMX_FRAMES, 7, GMX_FRAMES]))
    with caplog.at_level(logging.WARNING):
        TrailsMDCore(cfg).run_iteration([None] * 3)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("walker 1" in m and f"expected {GMX_FRAMES} " in m and "found 7 " in m for m in msgs)


# --------------------------------------------------------------------------- #
# 5. The space model is pickled once; old two-file checkpoints still restore.
# --------------------------------------------------------------------------- #


def _tica_model():
    from trails_md.spaces import AdaptiveSpaceModel

    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(60, 4)), axis=0)
    model = AdaptiveSpaceModel("tica", lagtime=2, latent_dim=2)
    model.fit(X, [60])
    return model, X


def test_single_model_pickle_and_both_layouts_restore(tmp_path):
    from trails_md.checkpoints.manager import CheckpointManager

    model, X = _tica_model()
    expected = np.asarray(model.project(X))
    mgr = CheckpointManager(str(tmp_path / "ck"))
    mgr.save(0, model, model.scaler, {}, {0: {"spawn_indices": [0]}})
    files = sorted(p.name for p in (tmp_path / "ck" / "iter_0").iterdir())
    assert "space_model.pkl" in files and "model.pkl" not in files

    loaded, *_ = mgr.load(0)
    np.testing.assert_allclose(np.asarray(loaded.project(X)), expected)

    # Old layout: the TICA estimator was also written separately as model.pkl.
    with open(tmp_path / "ck" / "iter_0" / "model.pkl", "wb") as fh:
        pickle.dump(model.model, fh)
    loaded, *_ = mgr.load(0)
    np.testing.assert_allclose(np.asarray(loaded.project(X)), expected)


def test_save_and_prune_timings_logged(tmp_path, caplog):
    from trails_md.checkpoints.manager import CheckpointManager

    mgr = CheckpointManager(str(tmp_path / "ck"), keep=1)
    history = {}
    with caplog.at_level(logging.INFO):
        for it in range(2):
            history[it] = {"x": it}
            mgr.save(it, None, {}, {}, dict(history))
    msgs = [r.getMessage() for r in caplog.records]
    assert any("Checkpoint iter_1 saved in" in m and "bytes" in m for m in msgs)
    assert any("Pruned checkpoints [0]" in m and "bytes" in m for m in msgs)


# --------------------------------------------------------------------------- #
# 7. Run lock.
# --------------------------------------------------------------------------- #


def test_second_head_on_same_outdir_refused(tmp_path, topology, monkeypatch, no_engine):
    from trails_md import cli

    cfg = _config(tmp_path, topology)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3))
    cli.run(cfg, 1)
    lock = tmp_path / "run" / ".run.lock"
    assert lock.exists()

    fd = os.open(str(lock), os.O_RDWR)  # the "first head", still alive
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(RuntimeError, match=r"\.run\.lock"):
            cli.run(cfg, 1, resume="latest")
        assert _logged(tmp_path / "run") == [0]
        cli.check_config(cfg)  # validation does not need the lock
    finally:
        os.close(fd)

    _, done = cli.run(cfg, 1, resume="latest")  # released: the lock is free again
    assert done == 1


def test_lock_released_after_failed_run(tmp_path, topology, monkeypatch, no_engine):
    from trails_md import cli

    cfg = _config(tmp_path, topology)
    _use_runner(monkeypatch, _runner(topology, [OPENMM_FRAMES] * 3, kill_at=1))
    with pytest.raises(_Killed):
        cli.run(cfg, 3)
    fd = os.open(str(tmp_path / "run" / ".run.lock"), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # would raise if still held
    finally:
        os.close(fd)


def test_lock_file_does_not_trip_fresh_run_guard(tmp_path):
    from trails_md.core import TrailsMDCore

    outdir = tmp_path / "run"
    outdir.mkdir()
    (outdir / ".run.lock").touch()
    cfg = {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density"},
        "outdir": str(outdir),
    }
    TrailsMDCore(cfg)  # no FileExistsError
