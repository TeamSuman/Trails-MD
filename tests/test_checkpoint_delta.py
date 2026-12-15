"""Regression tests for delta-checkpointed history (save/reconstruct/resume).

History is written incrementally: each ``iter_*/history.pkl`` holds only the
entries since the previous checkpoint, and ``load`` / ``paths.load_history``
reconstruct the full history by merging the deltas. These tests cover the
round-trip, checkpoint-frequency gaps, corruption tolerance, and atomicity.
"""

from __future__ import annotations

import json
import pickle

import pytest

from trails_md.checkpoints.manager import CheckpointManager


def test_delta_history_roundtrip(tmp_path):
    mgr = CheckpointManager(str(tmp_path))
    history: dict = {}
    for it in range(4):
        history[it] = {"frames": [{"iter": it}]}
        mgr.save(it, None, {"s": it}, {"b": it}, dict(history))

    # Each delta holds exactly the one new key for that iteration.
    for it in range(4):
        with open(tmp_path / f"iter_{it}" / "history.pkl", "rb") as f:
            assert set(pickle.load(f)) == {it}

    _, scaler, bin_state, full, _ = mgr.load(3)
    assert set(full) == {0, 1, 2, 3}
    assert scaler == {"s": 3} and bin_state == {"b": 3}


def test_delta_history_with_checkpoint_gaps(tmp_path):
    # checkpoint_freq > 1: only iters 0 and 2 are written, but history accrued
    # every iteration must be fully reconstructed.
    mgr = CheckpointManager(str(tmp_path))
    mgr.save(0, None, {}, {}, {0: "a"})
    mgr.save(2, None, {}, {}, {0: "a", 1: "b", 2: "c"})

    with open(tmp_path / "iter_2" / "history.pkl", "rb") as f:
        assert set(pickle.load(f)) == {1, 2}  # delta covers the gap

    _, _, _, full, _ = mgr.load(2)
    assert full == {0: "a", 1: "b", 2: "c"}


def test_delta_history_tolerates_corrupt_delta(tmp_path):
    mgr = CheckpointManager(str(tmp_path))
    mgr.save(0, None, {}, {}, {0: "a"})
    mgr.save(1, None, {}, {}, {0: "a", 1: "b"})
    # Simulate a crash-truncated earlier delta.
    (tmp_path / "iter_0" / "history.pkl").write_bytes(b"\x80\x04truncated")

    with pytest.raises(RuntimeError):
        mgr.load(1)  # must raise by default to prevent torn history hazard

    _, _, _, full, _ = mgr.load(1, ignore_missing_history=True)
    assert 1 in full  # the newer, intact delta is still recovered with override



def test_checkpoint_writes_are_atomic(tmp_path):
    mgr = CheckpointManager(str(tmp_path))
    mgr.save(0, None, {"s": 0}, {"b": 0}, {0: "a"})
    # No leftover temp files from the atomic write+replace.
    assert not list(tmp_path.glob("iter_*/*.tmp"))


def test_paths_load_history_reconstructs_full_history(tmp_path):
    from trails_md.paths import load_history

    mgr = CheckpointManager(str(tmp_path / "checkpoints"))
    mgr.save(0, None, {}, {}, {0: {"frames": []}})
    mgr.save(1, None, {}, {}, {0: {"frames": []}, 1: {"frames": []}})

    # Reads the whole run dir; must merge deltas, not return the last window only.
    assert set(load_history(tmp_path)) == {0, 1}
    assert set(load_history(tmp_path, checkpoint=1)) == {0, 1}

    with pytest.raises(FileNotFoundError):
        load_history(tmp_path, checkpoint=99)


# --------------------------------------------------------------------------- #
# Ported from the 1.2.0 final review: unreadable history_chain.json, fsync of the
# text files, and rewriting an existing checkpoint directory.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("damage", ["empty", "truncated", "not_a_list"])
def test_reconstruct_history_refuses_unreadable_chain(tmp_path, caplog, damage):
    """An unreadable chain file used to be read as an empty chain, which silently
    skipped the integrity check."""
    import logging

    from trails_md.checkpoints.manager import reconstruct_history

    mgr = CheckpointManager(str(tmp_path))
    history: dict = {}
    for it in range(3):
        history[it] = {"it": it}
        mgr.save(it, None, {}, {}, dict(history))
    assert set(reconstruct_history(tmp_path, 2)) == {0, 1, 2}

    chain = tmp_path / "iter_2" / "history_chain.json"
    chain.write_text(
        {"empty": "", "truncated": chain.read_text()[:3], "not_a_list": '{"a": 1}'}[damage]
    )
    with pytest.raises(RuntimeError, match="history_chain.json"):
        reconstruct_history(tmp_path, 2)
    with pytest.raises(RuntimeError, match="history_chain.json"):
        mgr.load(2)

    with caplog.at_level(logging.ERROR):
        full = reconstruct_history(tmp_path, 2, ignore_missing=True)
    assert set(full) == {0, 1, 2}
    assert any(
        r.levelno == logging.ERROR and "history_chain.json" in r.getMessage()
        for r in caplog.records
    )


def test_checkpoint_text_files_are_fsynced(tmp_path, monkeypatch):
    """history_chain.json and the completion marker are fsynced before their rename."""
    import os

    events: list[tuple] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        events.append(("fsync", os.path.realpath(f"/proc/self/fd/{fd}")))
        return real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", os.path.realpath(src), str(dst)))
        return real_replace(src, dst)

    if not os.path.exists("/proc/self/fd"):
        pytest.skip("needs /proc/self/fd to name fsynced files")
    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    CheckpointManager(str(tmp_path)).save(0, None, {}, {"a": 1}, {0: 1}, sampler_state={})
    iter_dir = os.path.realpath(tmp_path / "iter_0")
    for name in ("history_chain.json", "format_version"):
        rep = next(e for e in events if e[0] == "replace" and e[2].endswith(name))
        before = [e[1] for e in events[: events.index(rep)] if e[0] == "fsync"]
        assert rep[1] in before, f"{name} renamed without fsync"
    marker = next(i for i, e in enumerate(events) if e[0] == "replace" and e[2].endswith("format_version"))
    dir_syncs = [i for i, e in enumerate(events) if e[0] == "fsync" and e[1] == iter_dir]
    assert any(i < marker for i in dir_syncs) and any(i > marker for i in dir_syncs)


class _Kill(BaseException):
    """Stands for SIGKILL (not an Exception: nothing catches it)."""


def test_save_into_complete_dir_clears_marker_first(tmp_path, monkeypatch):
    """Rewriting an existing complete iter_N removes its completion marker before
    any file is replaced, so a kill mid-rewrite leaves an incomplete checkpoint,
    never a complete-looking mix of two branches."""
    from pathlib import Path

    import trails_md.checkpoints.manager as M

    root = tmp_path / "ck"
    mgr = CheckpointManager(str(root))
    mgr.save(0, None, {"s": 0}, {"b": 0}, {0: "a"}, sampler_state={"v": "old"})
    mgr.save(2, None, {"s": "old"}, {"b": "old"}, {0: "a", 1: "b", 2: "c"}, sampler_state={"v": "old"})
    assert mgr.latest_iteration() == 2

    real = M._atomic_pickle

    def dying(obj, path):
        path = Path(path)
        if path.name == "history.pkl" and path.parent.name == "iter_2":
            raise _Kill(f"killed while writing {path}")
        return real(obj, path)

    monkeypatch.setattr(M, "_atomic_pickle", dying)
    other = CheckpointManager(str(root))
    with pytest.raises(_Kill):
        other.save(2, None, {"s": "new"}, {"b": "new"}, {0: "a", 1: "B", 2: "C"}, sampler_state={"v": "new"})
    assert pickle.loads((root / "iter_2" / "bin_state.pkl").read_bytes()) == {"b": "new"}
    assert not (root / "iter_2" / "format_version").exists()
    assert other.latest_iteration() == 0  # what --resume latest picks
    with pytest.raises(FileNotFoundError, match="incomplete"):
        other.load(2)

    monkeypatch.setattr(M, "_atomic_pickle", real)
    other.save(2, None, {"s": "new"}, {"b": "new"}, {0: "a", 1: "B", 2: "C"}, sampler_state={"v": "new"})
    _, scaler, bins, hist, state = other.load(2)
    assert (scaler, bins, state) == ({"s": "new"}, {"b": "new"}, {"v": "new"})
    assert hist == {0: "a", 1: "B", 2: "C"}


def _save_chain(mgr, iters):
    history: dict = {}
    for it in range(max(iters) + 1):
        history[it] = {"projection": it}
        if it in iters:
            mgr.save(it, None, {}, {}, dict(history))
    return history


def test_kill_during_rewrite_never_returns_holey_history(tmp_path, monkeypatch):
    """Checkpoints 0,2,4,6; resume from 2 and re-run to 4; killed while rewriting
    iter_4 after its marker was removed. iter_6 (still listing iter_4 in its chain)
    must not load a silently holey history; iter_4 is incomplete, not resumable."""
    from trails_md.checkpoints import manager as M

    mgr = CheckpointManager(str(tmp_path))
    _save_chain(mgr, {0, 2, 4, 6})
    assert set(mgr.load(6)[3]) == set(range(7))

    hist2 = dict(mgr.load(2)[3])
    hist2[3] = {"projection": "new3"}
    hist2[4] = {"projection": "new4"}
    orig = M._atomic_pickle

    def boom(obj, path):
        if path.name == "bin_state.pkl":
            raise KeyboardInterrupt
        orig(obj, path)

    monkeypatch.setattr(M, "_atomic_pickle", boom)
    with pytest.raises(KeyboardInterrupt):
        mgr.save(4, None, None, {}, hist2)
    monkeypatch.setattr(M, "_atomic_pickle", orig)

    assert not (tmp_path / "iter_4" / "format_version").exists()
    assert mgr.latest_iteration() == 6
    with pytest.raises(RuntimeError, match="missing"):
        mgr.load(6)
    # Explicit opt-in still works, and says what is missing.
    assert set(mgr.load(6, ignore_missing_history=True)[3]) <= set(range(7))
    # The last intact checkpoint before the torn one still loads.
    assert set(mgr.load(2)[3]) == {0, 1, 2}


def test_chain_lists_only_earlier_iterations(tmp_path):
    mgr = CheckpointManager(str(tmp_path))
    _save_chain(mgr, {0, 2, 4, 6})
    mgr.save(2, None, {}, {}, {0: "a", 1: "b", 2: "c"})  # rewrite older checkpoint
    chain = json.loads((tmp_path / "iter_2" / "history_chain.json").read_text())
    assert chain == [0, 2]


def test_move_newer_aside(tmp_path):
    mgr = CheckpointManager(str(tmp_path))
    _save_chain(mgr, {0, 2, 4, 6})
    (tmp_path / "iter_8").mkdir()  # torn directory of the abandoned branch
    backup = mgr.move_newer_aside(2)
    assert backup is not None and backup.parent == tmp_path
    assert backup.name.startswith("abandoned_")
    assert sorted(p.name for p in backup.iterdir()) == ["iter_4", "iter_6", "iter_8"]
    assert mgr.latest_iteration() == 2
    # Resuming from the newest checkpoint moves nothing.
    assert mgr.move_newer_aside(2) is None
    # Saving again at iteration 4 starts from a clean slate.
    mgr.save(4, None, None, {}, {k: 1 for k in range(5)})
    assert set(mgr.load(4)[3]) == set(range(5))


def test_cli_resume_does_not_move_checkpoints_itself(tmp_path, monkeypatch):
    """cli.run leaves moving newer checkpoints to ``restore_checkpoint``."""
    import types

    from trails_md import cli

    mgr = CheckpointManager(str(tmp_path / "checkpoints"))
    _save_chain(mgr, {0, 2, 4})
    calls = []

    class FakeSampler:
        checkpoint_manager = mgr
        iteration = 3

        def __init__(self, config, resume=False):
            pass

        def validate_preflight(self):
            pass

        def prepare(self):
            pass

        def restore_checkpoint(self, it, ignore_missing_history=False):
            calls.append(it)

        def resume_walkers(self):
            return []

        def finalize(self, *a, **k):
            pass

    monkeypatch.setattr("trails_md.core.TrailsMDCore", FakeSampler)
    try:
        cli.run({}, 0, resume=2)
    except Exception:  # post-run bookkeeping of the fake is irrelevant here
        pass
    assert calls == [2]
    # The move lives in restore_checkpoint (the fake does not call it); cli.run
    # must not move anything itself.
    assert mgr.latest_iteration() == 4
    assert not list((tmp_path / "checkpoints").glob("abandoned_*"))


def test_legacy_chain_listing_newer_iterations_loads(tmp_path):
    """1.1.0 checkpoints may list iterations newer than the one saved."""
    mgr = CheckpointManager(str(tmp_path))
    _save_chain(mgr, {0, 2, 4})
    (tmp_path / "iter_2" / "history_chain.json").write_text(json.dumps([0, 2, 4]))
    # iter_4 gone: the legacy chain of iter_2 still lists it.
    import shutil

    shutil.rmtree(tmp_path / "iter_4")
    assert set(mgr.load(2)[3]) == {0, 1, 2}
    # A genuinely missing older delta is still reported.
    shutil.rmtree(tmp_path / "iter_0")
    with pytest.raises(RuntimeError, match="missing"):
        mgr.load(2)


def test_real_restore_checkpoint_moves_aside_truncates_and_resumes_again(tmp_path):
    """End to end with the real restore_checkpoint: save to 6, restore 2, continue,
    resume again."""
    import types

    from trails_md.core import TrailsMDCore

    core = TrailsMDCore.__new__(TrailsMDCore)
    core.outdir = tmp_path
    core.output_log = tmp_path / "output.log"
    core.config = types.SimpleNamespace(space_mode="fixed")
    core.space_model = None
    core.spawner = None
    core.history = {}
    core.checkpoint_manager = CheckpointManager(str(tmp_path / "checkpoints"))
    core._refresh_restored_projections = lambda: None
    core.adaptive_space_version = 0
    core.msm_monitor = None
    core.retrain_controller = types.SimpleNamespace(load_state_dict=lambda state: None)

    def log(rows):
        core.output_log.write_text(
            "\n".join(["# log", "iteration\tx", *(f"{i}\t1" for i in rows)]) + "\n"
        )

    def logged():
        return [
            int(ln.split("\t")[0])
            for ln in core.output_log.read_text().splitlines()
            if ln[:1].isdigit()
        ]

    mgr = core.checkpoint_manager
    history = _save_chain(mgr, {0, 2, 4, 6})
    log(range(7))

    core.restore_checkpoint(2)
    assert core.iteration == 3
    assert mgr.latest_iteration() == 2
    moved = sorted(p.name for p in (tmp_path / "checkpoints").glob("abandoned_*/iter_*"))
    assert moved == ["iter_4", "iter_6"]
    assert logged() == [0, 1, 2]
    assert set(core.history) == {0, 1, 2}

    # Continue: re-run 3..4 and save at 4, then resume again from 4.
    core.history.update({3: {"projection": "n3"}, 4: {"projection": "n4"}})
    mgr.save(4, None, None, {}, dict(core.history))
    log(range(5))
    core.restore_checkpoint(4)
    assert core.iteration == 5
    assert logged() == [0, 1, 2, 3, 4]
    assert core.history[4] == {"projection": "n4"}
    # Nothing newer than 4: no second abandoned directory.
    assert len(list((tmp_path / "checkpoints").glob("abandoned_*"))) == 1
