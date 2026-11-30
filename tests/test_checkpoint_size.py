"""Checkpoint cost (1.2.0 item 1.5): the model is stored once, pruning rewrites no
kept history, and run directories written by 1.1.0 still resume.

``tests/fixtures/run_1_1_0`` is a run directory written by the ``trails_md``
package of commit 8b1046b (1.1.0): the golden recorder's fake engine
(``tools/record_golden.py``), configuration ``density_tica`` with
``checkpoint_freq: 1`` and ``checkpoint_keep: 2``, iterations 0-5 (so the 1.1.0
pruning already made ``checkpoints/iter_4`` self-contained). Every path in it is
relative to the fixture root. It was made, on a compute node, with::

    tar -xf src_8b1046b.tar -C /tmp/fx/src     # git archive 8b1046b
    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=/tmp/fx/src \\
        python tools/make_fixture_1_1_run.py --out /tmp/fx/run_1_1_0
    cp -r /tmp/fx/run_1_1_0 tests/fixtures/run_1_1_0

(see ``tools/make_fixture_1_1_run.py``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from trails_md.checkpoints.manager import CheckpointManager, reconstruct_history

# Where pruning moves the deltas of deleted checkpoints (1.2.0, format 3).
HISTORY_ARCHIVE = "history_archive"

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "run_1_1_0"

GETSTATE_CALLS: dict[str, int] = {}


class CountingScaler:
    def __init__(self):
        self.scale = np.arange(4.0)

    def __getstate__(self):
        GETSTATE_CALLS["scaler"] = GETSTATE_CALLS.get("scaler", 0) + 1
        return self.__dict__


class CountingModel:
    """Stands in for AdaptiveSpaceModel: counts how often it is pickled."""

    def __init__(self, mode="tica"):
        self.type = mode
        self.scaler = CountingScaler()
        self.weights = np.arange(1000.0)
        self.fitted = None

    def __getstate__(self):
        GETSTATE_CALLS["model"] = GETSTATE_CALLS.get("model", 0) + 1
        return self.__dict__


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_model_pickled_once(tmp_path):
    GETSTATE_CALLS.clear()
    manager = CheckpointManager(str(tmp_path / "ck"))
    model = CountingModel()
    manager.save(0, model, model.scaler, {}, {0: {"x": 0}}, {"s": 0})
    # The model and its scaler are pickled once each: the scaler only inside the
    # model, not a second time into scaler.pkl.
    assert GETSTATE_CALLS == {"model": 1, "scaler": 1}
    loaded, scaler, _, _, _ = manager.load(0)
    assert scaler is loaded.scaler  # one object again after the restore
    assert np.array_equal(loaded.weights, model.weights)

    # Unchanged model (no refit in between): stored once on disk, the second
    # checkpoint's file is the same inode, not a second copy.
    manager.save(1, model, model.scaler, {}, {0: {"x": 0}, 1: {"x": 1}}, {"s": 1})
    first = tmp_path / "ck" / "iter_0" / "space_model.pkl"
    second = tmp_path / "ck" / "iter_1" / "space_model.pkl"
    assert os.path.samefile(first, second)
    # Re-saving iter_0 (already a link to the same inode): rename() onto it is a
    # no-op, which must not leave the temporary link behind.
    manager.save(0, model, model.scaler, {}, {0: {"x": 0}}, {"s": 0})
    assert os.path.samefile(first, second)
    assert not list((tmp_path / "ck").rglob("*.tmp"))
    # A refit changes the bytes: a new file, the old one untouched.
    before = _sha(first)
    model.weights = model.weights + 1.0
    manager.save(2, model, model.scaler, {}, {2: {"x": 2}}, {"s": 2})
    third = tmp_path / "ck" / "iter_2" / "space_model.pkl"
    assert not os.path.samefile(second, third)
    assert _sha(first) == before
    assert np.array_equal(manager.load(2)[0].weights, model.weights)
    assert np.array_equal(manager.load(1)[0].weights, model.weights - 1.0)
    # Pruning iter_0 leaves iter_1 (its link) loadable.
    manager.prune(2)
    assert np.array_equal(manager.load(1)[0].weights, model.weights - 1.0)

    # A fresh manager (resumed run) has no record: it writes, it never links blindly.
    resumed = CheckpointManager(str(tmp_path / "ck"))
    resumed.save(3, model, model.scaler, {}, {3: {"x": 3}}, {"s": 3})
    assert not os.path.samefile(third, tmp_path / "ck" / "iter_3" / "space_model.pkl")


class _Killed(BaseException):
    """A walltime kill: not an Exception, so nothing in the save path catches it."""


def test_killed_link_leaves_no_shared_tmp_write(tmp_path, monkeypatch):
    """Fix round 1 (review I1). A kill between os.link and os.replace leaves
    ``iter_1/space_model.pkl.tmp`` as a hard link to iter_0's model inside the
    incomplete iter_1. The resumed process then writes iter_1's (new) model: that
    write must go to a fresh inode, never through the stale link into iter_0."""
    import trails_md.checkpoints.manager as mgr_mod

    root = tmp_path / "ck"
    manager = CheckpointManager(str(root))
    model = CountingModel()
    model.weights = np.full(10, 1.0)
    manager.save(0, model, model.scaler, {}, {0: {"x": 0}}, {"s": 0})
    old_file = root / "iter_0" / "space_model.pkl"
    old_bytes = old_file.read_bytes()
    old_ino = old_file.stat().st_ino

    real_replace = mgr_mod.os.replace

    def dying_replace(src, dst, *a, **k):
        if str(src).endswith("space_model.pkl.tmp") and Path(src).stat().st_nlink > 1:
            raise _Killed("killed between os.link and os.replace")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(mgr_mod.os, "replace", dying_replace)
    with pytest.raises(_Killed):  # unchanged model: the link path
        manager.save(1, model, model.scaler, {}, {0: {"x": 0}, 1: {"x": 1}}, {"s": 1})
    monkeypatch.setattr(mgr_mod.os, "replace", real_replace)
    stale = root / "iter_1" / "space_model.pkl.tmp"
    assert stale.exists() and os.path.samefile(stale, old_file)  # the hazard is set up
    assert CheckpointManager(str(root)).latest_iteration() == 0  # iter_1 incomplete

    # Resumed process (no link record): iteration 1 is re-run with a new model.
    resumed = CheckpointManager(str(root))
    model.weights = np.full(10, 2.0)
    resumed.save(1, model, model.scaler, {}, {0: {"x": 0}, 1: {"x": 1}}, {"s": 1})

    assert old_file.stat().st_ino == old_ino
    assert old_file.read_bytes() == old_bytes  # iter_0's model untouched
    assert np.array_equal(resumed.load(0)[0].weights, np.full(10, 1.0))
    assert np.array_equal(resumed.load(1)[0].weights, np.full(10, 2.0))
    assert not os.path.samefile(old_file, root / "iter_1" / "space_model.pkl")
    assert not list(root.rglob("*.tmp"))


def test_model_pickled_once_torch_encoder(tmp_path):
    """The torch encoder is inside space_model.pkl; no model.pt copy of its weights."""
    torch = pytest.importorskip("torch")
    manager = CheckpointManager(str(tmp_path / "ck"))
    model = CountingModel(mode="tvae")
    torch.manual_seed(0)
    model.fitted = torch.nn.Linear(3, 2)
    manager.save(0, model, model.scaler, {}, {0: {}}, {})
    assert sorted(p.name for p in (tmp_path / "ck" / "iter_0").iterdir()) == [
        "bin_state.pkl",
        "format_version",
        "history.pkl",
        "history_chain.json",
        "sampler_state.pkl",
        "scaler.pkl",
        "space_model.pkl",
    ]
    loaded = manager.load(0)[0]
    for name, value in model.fitted.state_dict().items():
        assert torch.equal(loaded.fitted.state_dict()[name], value)


def _save_run(manager: CheckpointManager, iterations) -> dict:
    history: dict = {}
    for it in iterations:
        history[it] = {"projection": np.full((3, 2), float(it)), "trajectories": [f"t{it}"]}
        manager.save(it, None, {"s": it}, {"b": it}, dict(history), {"it": it})
    return history


def test_prune_keeps_history_bytes_identical(tmp_path):
    root = tmp_path / "ck"
    manager = CheckpointManager(str(root))
    history = _save_run(manager, range(6))
    deltas = {it: _sha(root / f"iter_{it}" / "history.pkl") for it in range(6)}
    chains = {it: _sha(root / f"iter_{it}" / "history_chain.json") for it in range(6)}

    assert manager.prune(2) == [0, 1, 2, 3]
    assert sorted(p.name for p in root.glob("iter_*")) == ["iter_4", "iter_5"]
    # Kept deltas and chains: byte-identical. Pruned deltas: moved, not rewritten.
    for it in (4, 5):
        assert _sha(root / f"iter_{it}" / "history.pkl") == deltas[it]
        assert _sha(root / f"iter_{it}" / "history_chain.json") == chains[it]
    for it in range(4):
        assert _sha(root / HISTORY_ARCHIVE / f"delta_{it}.pkl") == deltas[it]
    for it in (4, 5):
        _, _, bins, hist, state = manager.load(it)
        assert bins == {"b": it} and state == {"it": it}
        assert sorted(hist) == list(range(it + 1))
        for k in hist:
            assert np.array_equal(hist[k]["projection"], history[k]["projection"])

    # Later checkpoints chain through the archive; a second prune moves again.
    manager.keep = 2
    _save_run(manager, range(6, 8))
    assert sorted(p.name for p in root.glob("iter_*")) == ["iter_6", "iter_7"]
    assert _sha(root / HISTORY_ARCHIVE / "delta_4.pkl") == deltas[4]
    assert sorted(manager.load(7)[3]) == list(range(8))
    assert sorted(reconstruct_history(root, 6)) == list(range(7))

    # A lost archived delta is reported, not silently dropped.
    (root / HISTORY_ARCHIVE / "delta_2.pkl").rename(tmp_path / "lost.pkl")
    with pytest.raises(RuntimeError, match="chain is broken"):
        manager.load(7)


def test_prune_keeps_1_1_history_bytes_identical(tmp_path):
    """A 1.1.0 checkpoint set (fixture) is pruned by moving, never by rewriting."""
    root = tmp_path / "checkpoints"
    shutil.copytree(FIXTURE / "run" / "checkpoints", root)
    full = reconstruct_history(root, 5)
    sha = {it: _sha(root / f"iter_{it}" / "history.pkl") for it in (4, 5)}
    manager = CheckpointManager(str(root))
    assert manager.prune(1) == [4]
    assert _sha(root / "iter_5" / "history.pkl") == sha[5]
    assert _sha(root / HISTORY_ARCHIVE / "delta_4.pkl") == sha[4]
    assert sorted(manager.load(5)[3]) == sorted(full) == list(range(6))


# --------------------------------------------------------------------------- #
# Review Focus 3: a 1.1.0 run directory resumes and is read by the tools
# --------------------------------------------------------------------------- #


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture_copy(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "fx"
    shutil.copytree(FIXTURE, root)
    monkeypatch.chdir(root)
    return root


def _rows(path: Path) -> tuple[list[str], list[list[str]]]:
    lines = path.read_text().splitlines()
    header = next(ln.split("\t") for ln in lines if ln.startswith("iteration\t"))
    return header, [ln.split("\t") for ln in lines if ln[:1].isdigit()]


def test_resume_from_1_1_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("deeptime")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    import trails_md.core as core_mod
    from trails_md import log_cli
    from trails_md.core import TrailsMDCore

    _fixture_copy(tmp_path, monkeypatch)
    ck = Path("run") / "checkpoints"
    assert sorted(p.name for p in ck.iterdir()) == ["iter_4", "iter_5"]
    assert (ck / "iter_5" / "format_version").read_text().strip() == "2"
    old_deltas = {it: _sha(ck / f"iter_{it}" / "history.pkl") for it in (4, 5)}
    header_1_1, rows_1_1 = _rows(Path("run") / "output.log")
    assert len(header_1_1) == 16 and header_1_1[-1] == "n_failed"

    rg = _module("record_golden_t9", REPO / "tools" / "record_golden.py")
    gen = _module("make_fixture_t9", REPO / "tools" / "make_fixture_1_1_run.py")
    cfg = gen.fixture_config(rg)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", rg.fake_runner(Path("top.pdb")))

    core = TrailsMDCore(cfg, resume=True)
    latest = core.latest_checkpoint_iteration()
    assert latest == 5
    core.restore_checkpoint(latest)
    assert sorted(core.history) == list(range(6))
    walkers = core.resume_walkers()
    for _ in range(2):  # iterations 6 and 7
        walkers = core.run_iteration(walkers)["walkers"]
    core.save_final_checkpoint()

    # The log keeps its 1.1 layout; the resumed rows follow it.
    header, rows = _rows(Path("run") / "output.log")
    assert header == header_1_1
    assert [int(r[0]) for r in rows] == list(range(8))
    assert all(len(r) == 16 for r in rows)
    assert rows[:6] == rows_1_1
    # New checkpoints are format 3; the 1.1 deltas were moved, byte for byte.
    assert sorted(p.name for p in ck.glob("iter_*")) == ["iter_6", "iter_7"]
    assert int((ck / "iter_7" / "format_version").read_text()) == 3
    for it in (4, 5):
        assert _sha(ck / HISTORY_ARCHIVE / f"delta_{it}.pkl") == old_deltas[it]
    _, _, _, history, state = CheckpointManager(str(ck), create=False).load(7)
    assert sorted(history) == list(range(8))
    assert state["feature_memory_iterations"]  # 1.2 state written on top of 1.1

    # A second process resumes the mixed 1.1/1.2 directory.
    again = TrailsMDCore(cfg, resume=True)
    again.restore_checkpoint(again.latest_checkpoint_iteration())
    assert again.iteration == 8 and sorted(again.history) == list(range(8))

    # log_cli reads the 1.1 log: appending writes only the missing rows, in its
    # 16-column layout.
    log = Path("run") / "output.log"
    lines = log.read_text().splitlines(keepends=True)
    log.write_text("".join(lines[:-2]))  # drop the rows of 6 and 7
    args = ["--run-dir", "run", "--n-bins", "8,8", "--min-values=-5,-5", "--max-values=5,5"]
    log_cli.main([*args, "--append"])
    header, rows = _rows(log)
    assert header == header_1_1
    assert [int(r[0]) for r in rows] == list(range(8))
    assert all(len(r) == 16 for r in rows)
    assert int(rows[7][header.index("cumulative_frames")]) == sum(
        int(r[header.index("frames_this_iteration")]) for r in rows
    )
    log_cli.main([*args, "--append"])  # nothing new to add
    assert len(_rows(log)[1]) == 8


def test_1_1_fixture_read_by_compact_run(tmp_path, monkeypatch):
    """compact_run reads the 1.1 run directory: its output.log, its segments, the
    lineage from the 1.1 delta checkpoints, and prunes them through the manager.

    The full tool is not run here: its per-frame checksum folds in the XTC
    ``prec`` field, which libmdaxdr leaves undefined for files of <= 9 atoms
    (stored uncompressed; 3e-41 read back on the fixture), so verification of the
    5-atom fake-engine files fails at 8b1046b and at 1.2.0 alike (reported in the
    Task 9 report; real proteins are not affected)."""
    pytest.importorskip("MDAnalysis")
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    from tools import compact_run

    _fixture_copy(tmp_path, monkeypatch)
    run = Path("run")
    meta, rows = compact_run.read_output_log(run)
    assert sorted(rows) == list(range(6))
    iter_dirs = compact_run.scan_iter_dirs(run)
    walkers: dict[int, list[int]] = {}
    n_frames: dict[tuple[int, int], int] = {}
    for k, d in iter_dirs.items():
        segs = compact_run.scan_segments(d, k)
        assert len(segs) == int(rows[k]["successful_walkers"])
        walkers[k] = sorted(segs)
        for w, path in segs.items():
            with XTCFile(str(path)) as fh:
                n_frames[(k, w)] = len(fh.offsets)
        assert sum(n_frames[(k, w)] for w in segs) == int(rows[k]["frames_this_iteration"])
    lineage = compact_run.checkpoint_lineage(run, walkers, n_frames)
    for k in range(1, 6):  # every walker after iteration 0 has a recorded parent
        assert set(lineage[k]) == set(walkers[k])
        assert all(lineage[k][w] is not None for w in walkers[k]), (k, lineage[k])
    # --delete prunes through CheckpointManager.prune: kept delta bytes unchanged.
    ck = run / "checkpoints"
    sha5 = _sha(ck / "iter_5" / "history.pkl")
    assert CheckpointManager(str(ck)).prune(1) == [4]
    assert _sha(ck / "iter_5" / "history.pkl") == sha5
    assert compact_run.checkpoint_lineage(run, walkers, n_frames) == lineage
