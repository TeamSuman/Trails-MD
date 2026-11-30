"""Regression tests for delta-checkpointed history (save/reconstruct/resume).

History is written incrementally: each ``iter_*/history.pkl`` holds only the
entries since the previous checkpoint, and ``load`` / ``paths.load_history``
reconstruct the full history by merging the deltas. These tests cover the
round-trip, checkpoint-frequency gaps, corruption tolerance, and atomicity.
"""

from __future__ import annotations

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


def _io_spy(monkeypatch):
    """Record os.fsync (by file path) and os.replace, in call order."""
    import os

    events: list[tuple] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        try:
            events.append(("fsync", os.readlink(f"/proc/self/fd/{fd}")))
        except OSError:
            events.append(("fsync", None))
        return real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    return events


def test_checkpoint_pickles_fsynced_before_rename_marker_last(tmp_path, monkeypatch):
    """Item 4.4 (fsync paths): every pickle of a checkpoint is fsynced as its temp
    file before it is renamed into place, and the completion marker is the last
    rename of ``save`` (a torn checkpoint is never marked complete)."""
    import os

    if not os.path.exists("/proc/self/fd"):
        pytest.skip("needs /proc/self/fd to name fsynced files")
    mgr = CheckpointManager(str(tmp_path / "ck"))
    events = _io_spy(monkeypatch)
    mgr.save(iteration=0, space_model=None, scaler=None, bin_state={"a": 1},
             history={0: {"x": 1}}, sampler_state={"s": 2})
    replaces = [e for e in events if e[0] == "replace"]
    assert replaces[-1][2].endswith("format_version")
    pickles = [e for e in replaces if e[2].endswith(".pkl")]
    assert {os.path.basename(e[2]) for e in pickles} == {
        "scaler.pkl", "bin_state.pkl", "history.pkl", "sampler_state.pkl",
    }
    for e in pickles:
        i = events.index(e)
        assert ("fsync", e[1]) in events[:i], f"{e[1]} renamed without fsync"
