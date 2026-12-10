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


# --------------------------------------------------------------------------- #
# 1.2.0 final review: I1 (unreadable history_chain.json), fsync of the text
# files and the directory, 2.19 (a) rewrite of an existing checkpoint directory
# and 2.19 (b) newer checkpoints moved aside on a resume from an older one.
# --------------------------------------------------------------------------- #


def _keep2_run(root):
    """Checkpoints every 5 iterations to 20 with keep=2: iter_15 and iter_20 kept,
    the deltas of 0, 5 and 10 archived. History keys 0..20 (21)."""
    mgr = CheckpointManager(str(root), keep=2)
    history: dict = {}
    for it in range(21):
        history[it] = {"it": it}
        if it % 5 == 0:
            mgr.save(it, None, {}, {}, dict(history))
    return mgr


@pytest.mark.parametrize("damage", ["empty", "truncated"])
def test_reconstruct_history_refuses_unreadable_chain(tmp_path, caplog, damage):
    """An unreadable chain file must not silently drop the archived deltas
    (1.2.0 first returned 10 keys instead of 21, with no log line)."""
    import logging

    from trails_md.checkpoints.manager import HISTORY_ARCHIVE, reconstruct_history

    root = tmp_path / "ck"
    mgr = _keep2_run(root)
    assert sorted(p.name for p in root.glob("iter_*")) == ["iter_15", "iter_20"]
    assert sorted(p.name for p in (root / HISTORY_ARCHIVE).iterdir()) == [
        "delta_0.pkl", "delta_10.pkl", "delta_5.pkl",
    ]
    assert set(reconstruct_history(root, 20)) == set(range(21))  # intact chain

    chain = root / "iter_20" / "history_chain.json"
    chain.write_text("" if damage == "empty" else chain.read_text()[:5])
    with pytest.raises(RuntimeError, match="history_chain.json"):
        mgr.load(20)
    with pytest.raises(RuntimeError, match="history_chain.json"):
        reconstruct_history(root, 20)

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        full = reconstruct_history(root, 20, ignore_missing=True)
    assert set(full) == set(range(21))
    assert any(
        r.levelno == logging.ERROR and "history_chain.json" in r.getMessage()
        for r in caplog.records
    )
    _, _, _, loaded, _ = mgr.load(20, ignore_missing_history=True)
    assert set(loaded) == set(range(21))


def test_checkpoint_text_files_and_directory_fsynced(tmp_path, monkeypatch):
    """history_chain.json and the completion marker are fsynced before their
    rename; the checkpoint directory is fsynced before the marker is renamed in
    (the data renames are durable first) and after it (the marker is durable)."""
    import os

    if not os.path.exists("/proc/self/fd"):
        pytest.skip("needs /proc/self/fd to name fsynced files")
    mgr = CheckpointManager(str(tmp_path / "ck"))
    events = _io_spy(monkeypatch)
    mgr.save(iteration=0, space_model=None, scaler=None, bin_state={"a": 1},
             history={0: {"x": 1}}, sampler_state={"s": 2})
    iter_dir = os.path.realpath(tmp_path / "ck" / "iter_0")
    replaces = [e for e in events if e[0] == "replace"]
    for name in ("history_chain.json", "format_version"):
        e = next(e for e in replaces if e[2].endswith(name))
        i = events.index(e)
        synced = [os.path.realpath(ev[1]) for ev in events[:i] if ev[0] == "fsync" and ev[1]]
        assert os.path.realpath(e[1]) in synced, f"{name} renamed without fsync"
    marker = next(i for i, e in enumerate(events) if e[0] == "replace"
                  and e[2].endswith("format_version"))
    dir_syncs = [i for i, e in enumerate(events)
                 if e[0] == "fsync" and e[1] and os.path.realpath(e[1]) == iter_dir]
    assert any(i < marker for i in dir_syncs), "data renames not made durable first"
    assert any(i > marker for i in dir_syncs), "completion marker not made durable"
    assert len(dir_syncs) <= 3, f"{len(dir_syncs)} directory fsyncs per save"


class _Kill(BaseException):
    """Stands for SIGKILL (not an Exception: nothing catches it)."""


def test_save_into_complete_dir_clears_marker_first(tmp_path, monkeypatch):
    """2.19 (a): rewriting an existing complete iter_N (a resumed run reaching N
    again) removes its completion marker before any file is replaced, so a kill
    mid-rewrite leaves an incomplete checkpoint, never a complete-looking mix of
    two branches."""
    from pathlib import Path

    import trails_md.checkpoints.manager as M

    root = tmp_path / "ck"
    mgr = CheckpointManager(str(root))
    mgr.save(0, None, {"s": 0}, {"b": 0}, {0: "a"}, sampler_state={"v": "old"})
    mgr.save(2, None, {"s": "old"}, {"b": "old"}, {0: "a", 1: "b", 2: "c"},
             sampler_state={"v": "old"})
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
        other.save(2, None, {"s": "new"}, {"b": "new"}, {0: "a", 1: "B", 2: "C"},
                   sampler_state={"v": "new"})
    # scaler.pkl and bin_state.pkl already hold the new branch, history.pkl and
    # sampler_state.pkl the old one: the directory must not look complete.
    assert pickle.loads((root / "iter_2" / "bin_state.pkl").read_bytes()) == {"b": "new"}
    assert not (root / "iter_2" / "format_version").exists()
    assert other.latest_iteration() == 0  # what --resume latest picks
    with pytest.raises(FileNotFoundError, match="incomplete"):
        other.load(2)

    monkeypatch.setattr(M, "_atomic_pickle", real)
    other.save(2, None, {"s": "new"}, {"b": "new"}, {0: "a", 1: "B", 2: "C"},
               sampler_state={"v": "new"})
    _, scaler, bins, hist, state = other.load(2)
    assert (scaler, bins, state) == ({"s": "new"}, {"b": "new"}, {"v": "new"})
    assert hist == {0: "a", 1: "B", 2: "C"}


def test_move_newer_aside_and_prune_ignores_it(tmp_path, caplog):
    """2.19 (b), manager half: the checkpoints newer than the one resumed from
    (complete or not) move into checkpoints/abandoned_<UTC>/, unchanged; nothing
    moves when the resume point is the newest complete checkpoint; resume, history
    reconstruction and prune never see the moved directories."""
    import logging

    from trails_md.checkpoints.manager import _complete_checkpoint_iters, reconstruct_history

    root = tmp_path / "ck"
    mgr = CheckpointManager(str(root))
    history: dict = {}
    for it in range(5):
        history[it] = it
        mgr.save(it, None, {}, {}, dict(history))
    (root / "iter_5").mkdir()  # torn newer checkpoint (killed mid-save)
    (root / "iter_5" / "scaler.pkl").write_bytes(b"partial")

    assert mgr.move_newer_aside(4) is None  # 4 is the newest complete checkpoint
    assert (root / "iter_5").is_dir() and not list(root.glob("abandoned_*"))

    with caplog.at_level(logging.WARNING):
        aside = mgr.move_newer_aside(1)
    assert aside is not None and aside.parent == root
    assert aside.name.startswith("abandoned_")
    assert sorted(p.name for p in aside.iterdir()) == ["iter_2", "iter_3", "iter_4", "iter_5"]
    assert (aside / "iter_4" / "format_version").exists()  # moved intact
    assert (aside / "iter_5" / "scaler.pkl").read_bytes() == b"partial"
    msg = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert aside.name in msg and "iter_2" in msg and "iter_5" in msg
    assert _complete_checkpoint_iters(root) == [0, 1]
    assert mgr.latest_iteration() == 1
    assert reconstruct_history(root, 1) == {0: 0, 1: 1}

    before = {p.relative_to(aside): p.read_bytes() for p in aside.rglob("*") if p.is_file()}
    resumed = CheckpointManager(str(root), keep=1)
    resumed.save(2, None, {}, {}, {0: 0, 1: 1, 2: "two"})
    resumed.save(3, None, {}, {}, {0: 0, 1: 1, 2: "two", 3: "three"})
    assert _complete_checkpoint_iters(root) == [3]
    after = {p.relative_to(aside): p.read_bytes() for p in aside.rglob("*") if p.is_file()}
    assert after == before  # prune never touched the abandoned checkpoints
    assert reconstruct_history(root, 3) == {0: 0, 1: 1, 2: "two", 3: "three"}
