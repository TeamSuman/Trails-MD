"""Trajectory lengths are kept for the whole run (1.2.0 items 1.1 and 1.2).

Mapping a global spawn index to (trajectory, frame) needs the frame count of every
pooled trajectory. In 1.1 the length cache lived on a ``FeatureExtractor`` built anew
every iteration, so each spawn step re-opened every history file: O(files) opens
per iteration, O(N^2) over a run (~300 s per iteration at 560 x 16 files in the AdK
pilot). Each open also rewrote MDAnalysis' ``.<name>_offsets.lock`` and read its
``_offsets.npz`` beside the source.

Reader opens are counted at the XDR file level (``XTCReader._file``), which every
XTC read goes through: MDAnalysis' own reader, a Universe, and the length helper.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("openmm")

pytestmark = [
    # Synthetic XTCs carry no time step; SWIG/numpy lines come from importing openmm.
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]

N_ATOMS = 5
N_WALKERS = 2
STEP, STRIDE = 100, 10  # OpenMM writes step // stride = 10 frames
N_FRAMES = STEP // STRIDE
TRAJ_RE = re.compile(r"iteration_(\d+)_(\d+)\.xtc$")


def _write_topology(path: Path) -> None:
    lines = [f"CRYST1{60.0:9.3f}{60.0:9.3f}{60.0:9.3f}  90.00  90.00  90.00 P 1           1"]
    for i in range(N_ATOMS):
        lines.append(
            f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
            f"{10.0 + 3.8 * i:8.3f}{20.0:8.3f}{20.0:8.3f}  1.00  0.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _write_xtc(path: Path, topology: Path, n_frames: int, seed: int) -> None:
    import MDAnalysis as mda

    u = mda.Universe(str(topology))
    base = u.atoms.positions.copy()
    rng = np.random.default_rng(seed)
    with mda.Writer(str(path), n_atoms=N_ATOMS) as w:
        for k in range(n_frames):
            # frame k of this file is tagged by its x offset, so it can be identified
            u.atoms.positions = base + rng.normal(scale=0.3, size=base.shape)
            u.atoms.positions[:, 0] = base[:, 0] + 0.01 * (seed * 1000 + k)
            u.dimensions = [60.0, 60.0, 60.0, 90.0, 90.0, 90.0]
            w.write(u.atoms)


def _fake_runner(topology: Path):
    def runner(*, walkers, outdir, iteration, **_):
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        for idx in range(len(walkers)):
            _write_xtc(
                outdir / f"iteration_{iteration}_{idx}.xtc",
                topology,
                N_FRAMES,
                seed=100 * iteration + idx,
            )
        return [True] * len(walkers)

    return runner


def _config(tmp_path: Path, topology: Path) -> dict:
    return {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {
            "spawn_scheme": "density",
            "walker": N_WALKERS,
            "step": STEP,
            "stride": STRIDE,
        },
        "space_mode": "pca",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
        "n_bins": [4, 4],
        "random_seed": 7,
        "retrain_freq": 2,
        "checkpoint_freq": 2,
        "outdir": str(tmp_path / "run"),
    }


@pytest.fixture
def opens(monkeypatch):
    """Every XTC file opened through MDAnalysis, as (iteration, walker) or a path."""
    from MDAnalysis.coordinates.XTC import XTCReader

    real = XTCReader._file
    seen: list[str] = []

    def counting(fname, mode="r"):
        seen.append(os.path.basename(str(fname)))
        return real(fname, mode)

    monkeypatch.setattr(XTCReader, "_file", staticmethod(counting))
    return seen


def _new_core(
    cfg: dict, topology: Path, monkeypatch, resume: bool = False, oldest: bool = False
):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    monkeypatch.setattr(core_mod, "run_iteration_parallel", _fake_runner(topology))
    core = TrailsMDCore(cfg, resume=resume)
    _spawn_from_newest_frame(core, oldest=oldest)
    return core


def _spawn_from_newest_frame(core, oldest: bool = False) -> None:
    """Every walker restarts from the last pooled frame: the newest file.

    The index lies in the last file of the pool, so mapping it walks every pooled
    trajectory's length; the target itself is a file of the current iteration.
    ``oldest``: walker 0 restarts from global frame 0 instead (the oldest file), so
    the extraction reads two different files (the second through ``load_new``).
    """

    def sample(points, n, history=None):
        n_hist = sum(
            len(np.asarray(entry["projection"]))
            for entry in (history or {}).values()
            if isinstance(entry, dict) and entry.get("projection") is not None
        )
        last = n_hist + len(points) - 1
        return ([0] if oldest else [last]) + [last] * (n - 1)

    core.spawner.sample = sample


def _files_of(names: list[str]) -> list[tuple[int, int]]:
    out = []
    for name in names:
        m = TRAJ_RE.search(name)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    return out


def _run_counting(core, walkers, opens: list[str]):
    """Run one iteration; return (result, (iteration, walker) of every XTC open)."""
    start = len(opens)
    result = core.run_iteration(walkers)
    return result, _files_of(opens[start:])


def test_length_cache_persists_across_iterations(tmp_path, monkeypatch, opens):
    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    core = _new_core(_config(tmp_path, topology), topology, monkeypatch)
    walkers = [None] * N_WALKERS
    for iteration in range(6):
        result, opened = _run_counting(core, walkers, opens)
        walkers = result["walkers"]
        assert all(it == iteration for it, _ in opened), (
            f"iteration {iteration} opened history files "
            f"{sorted({f for f in opened if f[0] != iteration})}"
        )
        # The new files were read (lengths, features, frame records, spawn target).
        assert {w for _, w in opened} == set(range(N_WALKERS))
    assert len(core._traj_lengths) == 6 * N_WALKERS
    frames, size, mtime = next(iter(core._traj_lengths.values()))
    assert frames == N_FRAMES and size > 0 and mtime > 0


def test_length_cache_survives_resume(tmp_path, monkeypatch, opens):
    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    cfg = _config(tmp_path, topology)
    first = _new_core(cfg, topology, monkeypatch)
    walkers = [None] * N_WALKERS
    for _ in range(4):
        walkers = first.run_iteration(walkers)["walkers"]
    assert first.save_final_checkpoint()  # checkpoint 3
    del first

    core = _new_core(cfg, topology, monkeypatch, resume=True)
    core.restore_checkpoint(3)
    start = len(opens)
    resumed = core.resume_walkers()
    # Iteration 3 spawned from its own newest file: only that target is opened,
    # not every history file (no re-sweep after the restore).
    assert set(_files_of(opens[start:])) <= {(3, w) for w in range(N_WALKERS)}, (
        sorted(set(_files_of(opens[start:])))
    )
    assert _files_of(opens[start:]), "the spawn target was not read"

    _, opened = _run_counting(core, resumed, opens)
    assert all(it == 4 for it, _ in opened), sorted(set(opened))
    # The lengths came from the checkpoint (iterations 0-3) plus iteration 4.
    assert len(core._traj_lengths) == 5 * N_WALKERS


def test_restore_without_traj_lengths_starts_empty(tmp_path, monkeypatch):
    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    core = _new_core(_config(tmp_path, topology), topology, monkeypatch)
    core._traj_lengths["x.xtc"] = (3, 10, 1.0)
    state = core._checkpoint_state()
    assert state["traj_lengths"] == {"x.xtc": (3, 10, 1.0)}
    state.pop("traj_lengths")
    core._restore_sampler_state(state)  # a 1.1 checkpoint
    assert core._traj_lengths == {}


def test_length_cache_invalidated_when_file_changes(tmp_path, opens):
    """A cached length is trusted only while the file's size and mtime are unchanged.

    Covers a resumed run whose files were rewritten after the checkpoint (compaction
    to protein-only, a re-run iteration, checkpoint pruning): the restored entry
    must not be returned for the new file.
    """
    from trails_md.spaces.features import FeatureExtractor

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    a, b = tmp_path / "iteration_0_0.xtc", tmp_path / "iteration_0_1.xtc"
    _write_xtc(a, topology, 10, seed=1)
    _write_xtc(b, topology, 10, seed=2)
    cache: dict = {}

    def extractor():
        return FeatureExtractor(topology=str(topology), length_cache=cache)

    assert extractor()._trajectory_length(str(a)) == 10
    assert cache[str(a)][0] == 10
    n_before = len(opens)
    assert extractor()._trajectory_length(str(a)) == 10  # a new extractor, same cache
    assert len(opens) == n_before, "a cached, unchanged file was re-opened"

    # Rewrite `a` with fewer frames (and a different mtime, as Lustre has 1 s
    # mtime resolution): the cached 10 must not be used.
    _write_xtc(a, topology, 6, seed=3)
    st = os.stat(a)
    os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    ex = extractor()
    assert ex._trajectory_length(str(a)) == 6
    assert cache[str(a)][0] == 6
    # Global index 6 is now frame 0 of `b` (it was frame 6 of `a`).
    import MDAnalysis as mda

    ref_b0 = mda.Universe(str(topology), str(b)).trajectory[0].positions.copy()
    from openmm.unit import angstrom

    got = ex.extract_positions_by_indices([str(a), str(b)], [6])[0]["positions"]
    np.testing.assert_allclose(np.asarray(got.value_in_unit(angstrom)), ref_b0, atol=1e-3)

    # Same size, new mtime (a stale entry restored from a checkpoint): re-read.
    st = os.stat(b)
    cache[str(b)] = (99, st.st_size, st.st_mtime - 10.0)
    assert extractor()._trajectory_length(str(b)) == 10
    # Same mtime, other size (e.g. a solvated length restored for a file since
    # compacted to protein-only): re-read.
    st = os.stat(b)
    cache[str(b)] = (99, st.st_size + 1, st.st_mtime)
    assert extractor()._trajectory_length(str(b)) == 10


def _offset_sidecars(root: Path) -> list[str]:
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob(".*_offsets.*")
        if p.name.endswith((".npz", ".lock"))
    )


def test_no_offset_files_written_beside_sources(tmp_path, monkeypatch):
    import MDAnalysis as mda

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    # Spawn targets in two files (oldest and newest): the second target file is
    # loaded through Universe.load_new, as with 16 walkers in production.
    core = _new_core(_config(tmp_path, topology), topology, monkeypatch, oldest=True)
    loaded: list[str] = []
    real_load_new = mda.Universe.load_new

    def counting_load_new(self, filename, *args, **kwargs):
        # Universe.__init__ calls load_new too; count only extract_positions_by_
        # indices' switch of an open Universe to the next target file.
        if hasattr(self, "_current_traj_idx"):
            loaded.append(os.path.basename(str(filename)))
        return real_load_new(self, filename, *args, **kwargs)

    monkeypatch.setattr(mda.Universe, "load_new", counting_load_new)
    walkers = [None] * N_WALKERS
    for _ in range(3):
        walkers = core.run_iteration(walkers)["walkers"]
    walkers = core.resume_walkers()  # history extraction path
    run = tmp_path / "run"
    assert list(run.glob("iter_*/iteration_*.xtc")), "no trajectories written"
    # The second spawn target of iteration 2 (and of the resume) came via load_new.
    assert "iteration_2_1.xtc" in loaded, loaded
    assert _offset_sidecars(run) == []


def test_initial_walkers_use_the_run_table(tmp_path, monkeypatch):
    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    initial = tmp_path / "initial.xtc"
    _write_xtc(initial, topology, 12, seed=5)
    cfg = _config(tmp_path, topology)
    cfg["system"]["initial_trajectory"] = str(initial)
    core = _new_core(cfg, topology, monkeypatch)
    walkers = core.generate_initial_walkers()
    assert len(walkers) == N_WALKERS
    assert core._traj_lengths[str(initial.resolve())][0] == 12


def test_truncated_first_frame_is_not_a_length(tmp_path):
    """A file cut inside its first frame raises (as 1.1's XTCReader open did).

    The XDR header scan alone counts the partial frame as one frame; 1.1 decoded
    the first frames on open and raised OSError, and ``trajectory_frame_counts``
    then fell back to the expected count.
    """
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    from trails_md.paths import trajectory_frame_counts
    from trails_md.spaces.features import FeatureExtractor

    topology = tmp_path / "top.pdb"
    _write_topology(topology)  # not read for an XTC length
    # 20 atoms: XTC compresses frames of more than 9 atoms, as in every real system;
    # the header scan counts a cut-off compressed first frame as one frame.
    good = tmp_path / "good.xtc"
    rng = np.random.default_rng(0)
    with XTCFile(str(good), "w") as fh:
        for k in range(10):
            xyz = (rng.random((20, 3)) * 5).astype(np.float32)
            fh.write(xyz, np.eye(3, dtype=np.float32) * 6, k, float(k), 1000.0)
    with XTCFile(str(good)) as fh:
        first_frame_bytes = int(fh.offsets[1])
    bad = tmp_path / "iteration_0_0.xtc"
    bad.write_bytes(good.read_bytes()[: first_frame_bytes // 2])
    with XTCFile(str(bad)) as fh:
        assert len(fh) == 1  # what the header scan alone reports
    with pytest.raises(OSError):
        FeatureExtractor(topology=str(topology))._trajectory_length(str(bad))
    assert trajectory_frame_counts([str(bad)], expected_frames=10) == [10]
    assert FeatureExtractor(topology=str(topology))._trajectory_length(str(good)) == 10
