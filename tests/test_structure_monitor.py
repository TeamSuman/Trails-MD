"""Structure monitor, triclinic-safe whole check and start-up box check (1.2.0 Task 3).

- ``min_image_distance`` / ``make_whole_chain`` against an all-images brute force in
  rectangular, dodecahedron-like and truncated-octahedron-like cells with distinct
  edge lengths (a missing corner translation or a y/z swap changes the answer);
- the per-iteration monitor flags a frame in image contact, in isolation and through
  the core loop (output.log columns, structure_monitor.npz, warning);
- the whole-molecule start-up check marks itself done only after it passed, and
  warns when there is no start structure with coordinates;
- the box-adequacy warning;
- spawn exclusion: off by default, and when on, contact frames are never spawned.
"""

from __future__ import annotations

import itertools
import logging
import math
import re

import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis")

from MDAnalysis.lib.mdamath import triclinic_box  # noqa: E402

from trails_md.spaces import features as F  # noqa: E402
try:  # absent before 1.2.0: each test then fails on its own, not at collection
    from trails_md.spaces import structure_monitor as SM  # noqa: E402
except ImportError:  # pragma: no cover
    SM = None

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*has no __module__:DeprecationWarning"),
]

# Reduced cells (rows = box vectors, A), all edge lengths distinct.
CELLS = {
    "rectangular": np.diag([50.0, 57.0, 63.0]),
    # GROMACS dodecahedron shape (c over the centre of the a-b face), stretched.
    "dodecahedron": np.array([[52.0, 0, 0], [0, 58.0, 0], [26.0, 29.0, 44.0]]),
    # GROMACS truncated-octahedron shape, stretched.
    "octahedron": np.array([[52.0, 0, 0], [17.0, 52.0, 0], [-17.0, 25.0, 45.0]]),
}


def dims(cell: str) -> np.ndarray:
    return np.asarray(triclinic_box(*CELLS[cell]), dtype=np.float64)


def brute_min_image(x: np.ndarray, matrix: np.ndarray, n: int = 2):
    """(distance, index vector) over every translation in {-n..n}^3 \\ 0, all pairs."""
    best, arg = math.inf, None
    for idx in itertools.product(range(-n, n + 1), repeat=3):
        if not any(idx):
            continue
        shift = np.asarray(idx, dtype=float) @ matrix
        d = np.linalg.norm(x[:, None, :] - (x[None, :, :] + shift), axis=-1).min()
        if d < best:
            best, arg = float(d), idx
    return best, arg


def brute_min_image_vector(v: np.ndarray, matrix: np.ndarray, n: int = 2) -> np.ndarray:
    """Shortest v + L over L in {-n..n}^3 (row-wise)."""
    grid = np.asarray(list(itertools.product(range(-n, n + 1), repeat=3)), dtype=float)
    cand = v[:, None, :] + (grid @ matrix)[None, :, :]
    k = np.linalg.norm(cand, axis=-1).argmin(axis=1)
    return cand[np.arange(len(v)), k]


def chain(n, link, span, seed):
    """Random chain: ``n`` atoms, links ``link`` A, end-to-end drift ``span`` A."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    drift = span / (n - 1)
    x = [np.zeros(3)]
    for _ in range(n - 1):
        r = rng.normal(size=3)
        r -= (r @ axis) * axis
        r *= math.sqrt(max(link**2 - drift**2, 0.0)) / np.linalg.norm(r)
        x.append(x[-1] + drift * axis + r)
    return np.asarray(x) + rng.uniform(0.0, 40.0, 3)


def wrap(x, matrix, seed):
    """GROMACS-style: every atom in the brick unit cell, then random lattice shifts."""
    frac = x @ np.linalg.inv(matrix)
    w = (frac - np.floor(frac)) @ matrix
    rng = np.random.default_rng(seed)
    k = rng.integers(-1, 2, size=(len(x), 3))
    k[rng.random(len(x)) < 0.5] = 0
    return w + k @ matrix


# ------------------------------------------------------------------ brute force
@pytest.mark.parametrize("cell", list(CELLS))
def test_whole_and_image_distance_triclinic_brute_force(cell):
    matrix, box = CELLS[cell], dims(cell)
    corner_hits, checked = 0, 0
    for seed in range(24):
        # compact globules and extended rods (the rods come close to their image)
        span = [6.0, 30.0, 40.0, 46.0][seed % 4]
        x = chain(n=30, link=3.8, span=span, seed=seed)
        w = wrap(x, matrix, seed + 100)
        out = F.make_whole_chain(w.astype(np.float32), box).astype(np.float64)
        # whole-making: every link is the minimum image of the stored link (a stored
        # link spans up to 3 cells: brick wrap plus a -1..1 shift at each end) ...
        np.testing.assert_allclose(
            np.diff(out, axis=0), brute_min_image_vector(np.diff(w, axis=0), matrix, n=4), atol=2e-3
        )
        # ... and the result is the true molecule up to one lattice translation
        shift = out[0] - x[0]
        np.testing.assert_allclose(out - shift, x, atol=5e-3)
        n = shift @ np.linalg.inv(matrix)
        np.testing.assert_allclose(n, np.rint(n), atol=1e-4)

        want, arg = brute_min_image(x, matrix, n=2)
        assert brute_min_image(x, matrix, n=3)[0] == pytest.approx(want, abs=1e-9)  # -2..2 complete
        got = SM.min_image_distance(out, box)
        assert got == pytest.approx(want, abs=2e-3), (seed, arg)
        # capped: exactly min(true, cap)
        for cap in (want - 1.0, want + 1.0, 5.0):
            assert SM.min_image_distance(out, box, cap=cap) == pytest.approx(
                min(want, cap), abs=2e-3
            )
        checked += 1
        corner_hits += all(arg)
    assert checked == 24
    if cell != "rectangular":
        # The cases really exercise translations with all three indices non-zero,
        # so an implementation that drops corner translations fails here.
        assert corner_hits >= 1


@pytest.mark.parametrize("fraction", [0.1, 0.25, 0.5])
def test_fast_whole_accepts_and_moves_exactly_as_make_whole_chain(fraction):
    """The monitor's per-frame whole-making = make_whole_chain (accept/reject, coordinates)."""
    mon = SM.StructureMonitor(np.arange(30), link_fraction=fraction)
    n_ok = n_bad = 0
    for cell in CELLS:
        for seed in range(30):
            link = [3.8, 6.0, 9.0, 13.0, 17.0, 22.0, 26.0][seed % 7]
            x = wrap(chain(n=30, link=link, span=20.0, seed=seed), CELLS[cell], seed + 7)
            x32 = x.astype(np.float32)
            fast = mon._whole_fast(x32.astype(np.float64), mon._cell(dims(cell)))
            try:
                ref = F.make_whole_chain(x32, dims(cell), link_fraction=fraction)
            except F.WholeMoleculeError:
                assert fast is None, (cell, seed)
                n_bad += 1
                continue
            assert fast is not None, (cell, seed)
            np.testing.assert_allclose(fast, ref, atol=1e-4)
            n_ok += 1
    assert n_ok and n_bad  # both branches exercised


def test_image_distance_general_triclinic_and_no_box():
    box = np.array([42.0, 46.0, 50.0, 75.0, 80.0, 65.0])
    from MDAnalysis.lib.mdamath import triclinic_vectors

    matrix = triclinic_vectors(box).astype(np.float64)
    for seed in range(6):
        x = chain(n=25, link=3.8, span=[8.0, 34.0][seed % 2], seed=seed)
        want, _ = brute_min_image(x, matrix, n=3)
        assert SM.min_image_distance(x, box) == pytest.approx(want, abs=2e-3)
    assert SM.min_image_distance(x, None) == math.inf
    assert SM.min_image_distance(x, np.zeros(6)) == math.inf


def test_lattice_vectors_complete_and_one_per_pair():
    box = dims("octahedron")
    matrix = CELLS["octahedron"]
    vecs, lengths = SM.lattice_vectors(box, 130.0)
    grid = np.asarray(list(itertools.product(range(-6, 7), repeat=3)), dtype=float)
    all_l = np.linalg.norm(grid @ matrix, axis=1)
    want = int(np.count_nonzero((all_l > 0) & (all_l <= 130.0)))
    assert 2 * len(vecs) == want
    assert np.all(np.diff(lengths) >= -1e-12)
    assert SM.shortest_lattice_vector(box) == pytest.approx(all_l[all_l > 0].min())


# ------------------------------------------------------------------ the monitor
def _peptide_universe(n_res: int):
    """ALA chain atoms N, H, CA, CB, C, O per residue (hydrogen named H)."""
    names = ["N", "H", "CA", "CB", "C", "O"]
    n = n_res * len(names)
    u = mda.Universe.empty(
        n, n_residues=n_res, atom_resindex=np.repeat(np.arange(n_res), len(names)), trajectory=True
    )
    u.add_TopologyAttr("name", names * n_res)
    u.add_TopologyAttr("resname", ["ALA"] * n_res)
    u.add_TopologyAttr("resid", np.arange(1, n_res + 1))
    u.add_TopologyAttr("segid", ["A"])
    return u


def _peptide_positions(ca: np.ndarray) -> np.ndarray:
    """Atoms of each residue placed near its C-alpha (offsets < 2 A)."""
    offsets = np.array(
        [[-1.2, 0.5, 0.0], [-1.8, 1.2, 0.3], [0, 0, 0], [0.2, -1.4, 0.6], [1.3, 0.4, 0.1], [1.6, 1.5, -0.4]]
    )
    return (ca[:, None, :] + offsets[None, :, :]).reshape(-1, 3)


def _extended_ca(n=20):
    """Zig-zag C-alpha chain along x, 3.8 A links, 43.7 A long."""
    i = np.arange(n, dtype=float)
    return np.stack([2.0 + 2.3 * i, 20.0 + 1.512 * (-1.0) ** i, np.full(n, 20.0)], axis=1)


def _frames(matrix):
    """Three frames of a 20-residue chain: compact; extended (near its x image); compact split.

    Also returns the whole versions (the split frame is the compact one, wrapped).
    """
    f0 = _peptide_positions(chain(n=20, link=3.8, span=8.0, seed=1))
    f1 = _peptide_positions(_extended_ca())
    f2 = wrap(f0, matrix, seed=5)
    return [f0, f1, f2], [f0, f1, f0]


@pytest.mark.parametrize("cell", ["rectangular", "dodecahedron"])
def test_monitor_flags_contact_frame(cell):
    matrix, box = CELLS[cell], dims(cell)
    u = _peptide_universe(20)
    mon = SM.StructureMonitor.from_universe(u, cutoff_A=10.0)
    assert len(mon.indices) == 20 * 5  # hydrogens dropped by name
    assert len(mon.ca) == 20
    frames, whole = _frames(matrix)
    truth = [brute_min_image(f[mon.indices], matrix)[0] for f in whole]
    assert truth[1] < 10.0 < truth[0]  # the fixture really has one contact frame
    mon.begin(3)
    for f in frames:
        mon.add_frame(f[mon.indices], box)
    s = mon.summary()
    assert mon.complete
    np.testing.assert_array_equal(s["contact"], [False, True, False])
    assert s["frac_image_contact"] == pytest.approx(1 / 3)
    assert s["min_image_A_min"] == pytest.approx(min(truth), abs=2e-3)  # exact
    np.testing.assert_allclose(
        s["min_image_A"], np.minimum(truth, s["cap_A"]), atol=2e-3
    )
    assert s["min_image_A"][0] == s["min_image_A"][2]  # split frame = whole frame
    assert s["rg_A"][0] == pytest.approx(s["rg_A"][2], abs=1e-3)
    assert np.all(s["max_ca_gap_A"] < 3.9)
    one = mon.frame_stats(frames[1][mon.indices], box)
    assert one["min_image_A"] == pytest.approx(truth[1], abs=2e-3)
    # without the contact frame the iteration minimum is still exact, above the cap
    mon.begin(2)
    for f in (frames[0], frames[2]):
        mon.add_frame(f[mon.indices], box)
    s = mon.summary()
    assert truth[0] > s["cap_A"]
    assert s["min_image_A_min"] == pytest.approx(truth[0], abs=2e-3)
    assert s["frac_image_contact"] == 0.0
    np.testing.assert_array_equal(s["min_image_A"], np.float32([s["cap_A"]] * 2))


@pytest.mark.parametrize("cell", list(CELLS))
def test_batched_iteration_path_equals_single_frame_path(cell):
    """add_frame (chunked, float32) = frame_stats (one frame, float64) frame by frame,
    including several contact frames per chunk and frames that cannot be made whole."""
    matrix, box = CELLS[cell], dims(cell)
    # cut-off 20 A (cap 40 A): many frames below the cap, several between cut-off and cap
    mon = SM.StructureMonitor(np.arange(30), np.arange(0, 30, 3), cutoff_A=20.0)
    frames = []
    for seed in range(150):
        link = 22.0 if seed % 17 == 5 else 3.8  # some frames break the 0.25 h bound
        span = [8.0, 30.0, 42.0, 47.0][seed % 4]  # rods close to their image
        frames.append(wrap(chain(n=30, link=link, span=span, seed=seed), matrix, seed + 3))
    mon.begin(len(frames))
    for f in frames:
        mon.add_frame(f, box)
    s = mon.summary()
    single = [mon.frame_stats(f.astype(np.float32), box) for f in frames]
    exact = np.array([d["min_image_A"] for d in single])
    bad = np.isnan(exact)
    assert bad.any() and (~bad).sum() > 100
    assert s["n_not_whole"] == int(bad.sum())
    np.testing.assert_array_equal(np.isnan(s["min_image_A"]), bad)
    np.testing.assert_allclose(s["min_image_A"][~bad], np.minimum(exact[~bad], s["cap_A"]), atol=1e-3)
    np.testing.assert_allclose(s["rg_A"][~bad], [d["rg_A"] for d in np.array(single)[~bad]], atol=1e-3)
    np.testing.assert_allclose(
        s["max_ca_gap_A"][~bad], [d["max_ca_gap_A"] for d in np.array(single)[~bad]], atol=1e-3
    )
    assert s["min_image_A_min"] == pytest.approx(np.nanmin(exact), abs=1e-3)
    assert int(s["contact"].sum()) == int(np.sum(exact[~bad] < 20.0)) >= 5  # several per chunk
    assert np.sum((exact[~bad] >= 20.0) & (exact[~bad] < s["cap_A"])) >= 5


def test_monitor_without_cutoff_does_not_judge_contact():
    box = dims("rectangular")
    mon = SM.StructureMonitor.from_universe(_peptide_universe(20))
    for f in _frames(CELLS["rectangular"])[0]:
        mon.add_frame(f[mon.indices], box)
    s = mon.summary()
    assert s["frac_image_contact"] is None
    assert not s["contact"].any()
    assert s["min_image_A_min"] < 10.0


def _write_xtc(tmp_path, u, frames, box, name="t.xtc"):
    from MDAnalysis.coordinates.XTC import XTCWriter

    path = tmp_path / name
    with XTCWriter(str(path), n_atoms=u.atoms.n_atoms) as w:
        for f in frames:
            u.atoms.positions = f.astype(np.float32)
            u.dimensions = box
            w.write(u)
    return path


def test_monitor_observes_the_feature_extraction_frames(tmp_path):
    """frame_observer: the monitor sees every frame once; a second pass is ignored."""
    cell = "dodecahedron"
    u = _peptide_universe(20)
    frames = _frames(CELLS[cell])[0]
    u.atoms.positions = frames[0].astype(np.float32)
    u.dimensions = dims(cell)
    top = tmp_path / "top.pdb"
    u.atoms.write(str(top))
    xtc = _write_xtc(tmp_path, u, frames, dims(cell))
    ref = SM.StructureMonitor.from_universe(mda.Universe(str(top)), cutoff_A=10.0)
    for f in mda.Universe(str(top), str(xtc)).trajectory:
        ref.add_frame(f.positions[ref.indices], f.dimensions)
    mon = SM.StructureMonitor.from_universe(mda.Universe(str(top)), cutoff_A=10.0)
    mon.begin(3)
    calls = []
    add = mon.add_frame
    mon.add_frame = lambda *a: (calls.append(1), add(*a))[1]
    fe = F.FeatureExtractor(str(top), "name CA", frame_observer=mon.observe)
    fe.extract_pairwise_distances([str(xtc)])
    fe.extract_fitted_coords([str(xtc)])  # second pass: ignored
    assert mon.complete and len(calls) == 3
    a, b = mon.summary(), ref.summary()
    for key in ("min_image_A", "rg_A", "max_ca_gap_A", "contact"):
        np.testing.assert_array_equal(a[key], b[key])
    assert a["frac_image_contact"] == pytest.approx(1 / 3)


def test_mdp_cutoff_parsing(tmp_path):
    mdp = tmp_path / "t.mdp"
    mdp.write_text(
        "nsteps = {steps}\nrcoulomb                = 1.2 ; comment\n"
        "rvdw-switch = 0.9\nRVDW=1.0\nrlist = 1.4\n"
    )
    assert SM.mdp_cutoff_nm(mdp) == pytest.approx(1.2)
    mdp.write_text("rcoulomb = {rc}\nnsteps = 10\n")
    assert SM.mdp_cutoff_nm(mdp) is None


# --------------------------------------------------------------- core integration
def _write_pdb(path, pos, box, names=None):
    names = names or ["CA"] * len(pos)
    lines = ["CRYST1{:9.3f}{:9.3f}{:9.3f}{:7.2f}{:7.2f}{:7.2f} P 1           1".format(*box)]
    for i, ((x, y, z), name) in enumerate(zip(pos, names, strict=True)):
        lines.append(
            f"ATOM  {i + 1:5d}  {name:<3s} ALA A{i + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


BOX = np.array([50.0, 66.0, 72.0, 90.0, 90.0, 90.0])


def _compact(seed):
    return chain(n=12, link=3.8, span=6.0, seed=seed) + 10.0


def _extended(seed):
    # 12 C-alpha atoms, 4 A apart along x (44 A): ~6 A from its x image (50 A box).
    i = np.arange(12, dtype=float)
    return np.stack([2.0 + 4.0 * i, 20.0 + 0.5 * np.sin(i + seed), 20.0 + 0.5 * np.cos(i)], axis=1)


def _core_config(tmp_path, topology, **extra):
    cfg = {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
            "feature_selection": "name CA",
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density", "walker": 2, "step": 40, "stride": 2},
        "space_mode": "pca",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
        "outdir": str(tmp_path / "run"),
        "checkpoint_freq": 1,
    }
    cfg.update(extra)
    return cfg


def _contact_runner(contact_frames):
    """Fake MD: 20 frames per walker; (walker, frame) in ``contact_frames`` extended."""

    def runner(*, walkers, outdir, iteration, **_):
        outdir.mkdir(parents=True, exist_ok=True)
        for idx in range(len(walkers)):
            top = outdir / f"_top_{idx}.pdb"
            _write_pdb(top, _compact(0), BOX)
            u = mda.Universe(str(top))
            with mda.Writer(str(outdir / f"iteration_{iteration}_{idx}.xtc"), n_atoms=12) as w:
                for k in range(20):
                    x = _extended(k) if (idx, k) in contact_frames else _compact(100 * iteration + 10 * idx + k)
                    u.atoms.positions = x
                    u.dimensions = BOX
                    w.write(u.atoms)
            top.unlink()
        return [True] * len(walkers)

    return runner


def _log_rows(path):
    lines = path.read_text().splitlines()
    header = next(line.split("\t") for line in lines if line.startswith("iteration\t"))
    return header, [dict(zip(header, line.split("\t"), strict=True)) for line in lines if line[:1].isdigit()]


def test_core_logs_monitor_columns_and_contact_warning(tmp_path, monkeypatch, caplog):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("sklearn")
    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _contact_runner({(1, 7)}))
    core = TrailsMDCore(_core_config(tmp_path, top, image_contact_cutoff_nm=1.0))
    with caplog.at_level(logging.INFO):
        core.run_iteration([None, None])
    header, rows = _log_rows(core.outdir / "output.log")
    # Monitor columns follow n_failed (the 1.2.0 phase-timing columns come after).
    i = header.index("n_failed")
    assert header[i + 1 : i + 3] == ["min_image_A_min", "frac_image_contact"]
    frames = [_compact(10 * w + k) for w in range(2) for k in range(20)]
    frames[20 + 7] = _extended(7)
    truth = [brute_min_image(f, np.diag(BOX[:3]))[0] for f in frames]
    assert float(rows[0]["min_image_A_min"]) == pytest.approx(min(truth), abs=0.02)
    assert float(rows[0]["frac_image_contact"]) == pytest.approx(1 / 40)
    assert any("closer than the cut-off" in r.message and r.levelno == logging.WARNING for r in caplog.records)
    z = np.load(core.outdir / "iter_0" / "structure_monitor.npz")
    assert int(np.flatnonzero(z["contact"])[0]) == 27
    assert (int(z["walker"][27]), int(z["frame"][27])) == (1, 7)
    assert core.history[0]["structure_monitor"]["min_image_A"].shape == (40,)


def test_core_monitor_without_cutoff_logs_na(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("sklearn")
    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _contact_runner({(1, 7)}))
    core = TrailsMDCore(_core_config(tmp_path, top))
    core.run_iteration([None, None])
    _, rows = _log_rows(core.outdir / "output.log")
    assert rows[0]["frac_image_contact"] == "NA"
    assert float(rows[0]["min_image_A_min"]) < 10.0


def test_resumed_1_1_log_keeps_its_columns(tmp_path, monkeypatch):
    """A log without the 1.2.0 columns gets rows without them (no misaligned cells)."""
    from trails_md.core import TrailsMDCore

    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    core = TrailsMDCore(_core_config(tmp_path, top))
    # Cut the header after n_failed: the 1.1 layout (no monitor or phase columns).
    old = re.sub(r"\tmin_image_A_min\t[^\n]*", "", core.output_log.read_text())
    core.output_log.write_text(old)
    core._append_iteration_log(
        iteration=0, runner_time=0.0, other_time=0.0, success=[True], points=np.zeros((3, 2)),
        occupied_bins=1, total_bins=4, cumulative_frames=3, spawn_indices=[0], trajectories=[],
        monitor_summary={"min_image_A_min": 3.0, "frac_image_contact": 0.5},
    )
    header, rows = _log_rows(core.output_log)
    assert header[-1] == "n_failed" and len(rows[0]) == len(header)


# ------------------------------------------------------------ start-up checks
def _strand_topology(tmp_path):
    top = tmp_path / "strand.pdb"
    direction = np.array([1.0, 0.35, 0.2])
    direction /= np.linalg.norm(direction)
    _write_pdb(top, np.outer(np.arange(8) * 13.0, direction) + 5.0, [40.0, 45.0, 50.0, 90.0, 90.0, 90.0])
    return top


def test_whole_checked_only_after_success(tmp_path, caplog):
    from trails_md.core import TrailsMDCore

    top = _strand_topology(tmp_path)  # 13 A links > 0.25 x 40 A
    core = TrailsMDCore(_core_config(tmp_path, top))
    for _ in range(2):  # a failed check must fail again, not pass silently
        with pytest.raises(F.WholeMoleculeError):
            core._check_feature_selection_whole()
        assert not getattr(core, "_whole_checked", False)
    ok = TrailsMDCore(
        _core_config(tmp_path, top, adaptive_feature_pbc_link_fraction=0.4, outdir=str(tmp_path / "ok"))
    )
    ok._check_feature_selection_whole()
    assert ok._whole_checked


def test_start_structure_without_coordinates_warns(tmp_path, monkeypatch, caplog):
    from MDAnalysis.exceptions import NoDataError

    class _NoCoords:
        class atoms:  # noqa: N801
            @property
            def positions(self):
                raise NoDataError("no coordinates")

        def __init__(self, *args, **kwargs):
            self.atoms = _NoCoords.atoms()

    monkeypatch.setattr(F.mda, "Universe", _NoCoords)
    fe = F.FeatureExtractor(topology=str(tmp_path / "top.psf"), selection="name CA")
    with caplog.at_level(logging.WARNING):
        fe.check_start_structure(["name CA"], fallback_structure=str(tmp_path / "x.crd"))
    msg = " ".join(r.message for r in caplog.records if r.levelno == logging.WARNING)
    assert "start-up check NOT run" in msg and "no coordinates" in msg


def test_startup_box_warning(tmp_path, caplog):
    from trails_md.core import TrailsMDCore

    small = tmp_path / "small.pdb"  # 44 A long chain in a 50 A box: 50 < 44 + 10
    _write_pdb(small, _extended(0), BOX)
    core = TrailsMDCore(_core_config(tmp_path, small, image_contact_cutoff_nm=1.0))
    with caplog.at_level(logging.INFO):
        core._start_structure_monitor()
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Box adequacy" in m for m in warnings), warnings
    assert core._monitor is not None
    caplog.clear()

    roomy = tmp_path / "roomy.pdb"
    _write_pdb(roomy, _extended(0), [120.0, 120.0, 120.0, 90.0, 90.0, 90.0])
    other = TrailsMDCore(
        _core_config(tmp_path, roomy, image_contact_cutoff_nm=1.0, outdir=str(tmp_path / "r"))
    )
    with caplog.at_level(logging.INFO):
        other._start_structure_monitor()
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("box minimum image distance 120.00 A" in r.message for r in caplog.records)


def test_gromacs_cutoff_from_builtin_mdp_and_template(tmp_path):
    from trails_md.core import TrailsMDCore

    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    cfg = _core_config(tmp_path, top, engine={"md_engine": "gromacs"})
    assert TrailsMDCore(cfg)._image_cutoff_A == pytest.approx(10.0)
    mdp = tmp_path / "t.mdp"
    mdp.write_text("nsteps = {steps}\nrcoulomb = 1.1\nrvdw = 1.0\n")
    cfg = _core_config(tmp_path, top, engine={"md_engine": "gromacs"}, outdir=str(tmp_path / "b"))
    cfg["system"]["system_file"] = str(mdp)
    assert TrailsMDCore(cfg)._image_cutoff_A == pytest.approx(11.0)
    # An mdp setting neither key runs at the GROMACS default (1.0 nm): Task 8b (m5).
    mdp.write_text("nsteps = {steps}\n")
    cfg["outdir"] = str(tmp_path / "c")
    assert TrailsMDCore(cfg)._image_cutoff_A == pytest.approx(10.0)
    # An unreadable mdp is unknown: exclusion refuses, naming the read error.
    cfg["system"]["system_file"] = str(tmp_path)  # a directory: read fails
    cfg["outdir"] = str(tmp_path / "e")
    assert TrailsMDCore(cfg)._image_cutoff_A is None
    with pytest.raises(ValueError, match="image_contact_cutoff_nm"):
        TrailsMDCore(dict(cfg, exclude_image_contact_from_spawning=True, outdir=str(tmp_path / "d")))


# ----------------------------------------------------------------- spawn exclusion
def test_spawn_exclusion_option_off_by_default(tmp_path):
    from trails_md.config import TrailsMDConfig
    from trails_md.spawners.density import DensitySpawner

    base = _core_config(tmp_path, tmp_path / "a.pdb")
    cfg = TrailsMDConfig(**base)
    assert cfg.exclude_image_contact_from_spawning is False
    assert cfg.structure_monitor is True
    assert cfg.image_contact_cutoff_nm is None
    assert DensitySpawner().exclude_mask is None
    with pytest.raises(ValueError, match="image_contact_cutoff_nm"):
        TrailsMDConfig(**dict(base, exclude_image_contact_from_spawning=True))  # openmm, no cut-off
    with pytest.raises(ValueError, match="density"):
        TrailsMDConfig(
            **dict(base, exclude_image_contact_from_spawning=True, image_contact_cutoff_nm=1.0,
                   spawning={"spawn_scheme": "fps", "walker": 2, "step": 40, "stride": 2})
        )
    with pytest.raises(ValueError, match="structure_monitor"):
        TrailsMDConfig(
            **dict(base, exclude_image_contact_from_spawning=True, image_contact_cutoff_nm=1.0,
                   structure_monitor=False)
        )
    with pytest.raises(ValueError):
        TrailsMDConfig(**dict(base, image_contact_cutoff_nm=0.0))


@pytest.mark.parametrize("probabilistic", [True, False])
def test_density_spawner_never_returns_excluded_frames(probabilistic):
    from trails_md.spawners.density import DensitySpawner

    rng = np.random.default_rng(0)
    points = rng.normal(size=(400, 2))
    mask = np.zeros(400, dtype=bool)
    mask[np.argsort(np.linalg.norm(points, axis=1))[-60:]] = True  # the sparse tail
    plain = DensitySpawner(n_bins=[6, 6], probabilistic=probabilistic, seed=1)
    same = DensitySpawner(n_bins=[6, 6], probabilistic=probabilistic, seed=1)
    same.exclude_mask = np.zeros(400, dtype=bool)  # nothing excluded: identical draws
    assert plain.sample(points, 16) == same.sample(points, 16)
    spawner = DensitySpawner(n_bins=[6, 6], probabilistic=probabilistic, seed=1)
    spawner.exclude_mask = mask
    picked = [i for _ in range(20) for i in spawner.sample(points, 16)]
    assert not mask[picked].any()
    unmasked = DensitySpawner(n_bins=[6, 6], probabilistic=probabilistic, seed=1)
    assert mask[[i for _ in range(20) for i in unmasked.sample(points, 16)]].any()  # the tail is wanted


def _sparse_contact_runner():
    """Fake MD: odd frames one compact shape (dense in CV space); even frames extended,
    in image contact and all different (sparse): a density spawner wants them."""

    def runner(*, walkers, outdir, iteration, **_):
        outdir.mkdir(parents=True, exist_ok=True)
        for idx in range(len(walkers)):
            top = outdir / f"_top_{idx}.pdb"
            _write_pdb(top, _compact(0), BOX)
            u = mda.Universe(str(top))
            rng = np.random.default_rng(1000 * iteration + idx)
            with mda.Writer(str(outdir / f"iteration_{iteration}_{idx}.xtc"), n_atoms=12) as w:
                for k in range(20):
                    if k % 2:
                        x = _compact(0) + rng.normal(scale=0.05, size=(12, 3))
                    else:
                        i = np.arange(12, dtype=float)
                        amp = 0.3 + 0.15 * k + 0.05 * idx + 0.4 * iteration
                        x = np.stack([2.0 + 4.0 * i, 20.0 + amp * np.sin(i), 20.0 + amp * np.cos(1.3 * i)], axis=1)
                    u.atoms.positions = x
                    u.dimensions = BOX
                    w.write(u.atoms)
            top.unlink()
        return [True] * len(walkers)

    return runner


@pytest.mark.parametrize("exclude", [False, True])
def test_core_exclusion_never_spawns_a_contact_frame(tmp_path, monkeypatch, exclude):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("sklearn")
    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _sparse_contact_runner())
    cfg = _core_config(
        tmp_path, top, image_contact_cutoff_nm=1.0, exclude_image_contact_from_spawning=exclude
    )
    core = TrailsMDCore(cfg)
    walkers = [None, None]
    for _ in range(3):
        walkers = core.run_iteration(walkers)["walkers"]
    # frame keys are "iteration:walker:frame"; even frames are in image contact
    frames = [int(str(key).split(":")[2]) for it in range(3) for key in core.history[it]["next_walker_parents"]]
    assert all(core.history[it]["structure_monitor"]["min_image_A"][0::2].max() < 10.0 for it in range(3))
    if exclude:
        assert all(f % 2 == 1 for f in frames), frames
    else:
        assert any(f % 2 == 0 for f in frames), frames  # the control: they are wanted


def test_core_monitor_reads_frames_itself_when_cvs_bypass_the_extractor(tmp_path, monkeypatch, caplog):
    """Fixed space with a project_file: the monitor still sees every frame (own read)."""
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    project = tmp_path / "project.py"
    project.write_text(
        "import numpy as np\n"
        "import MDAnalysis as mda\n"
        "def extract_cvs(trajectories, top_file, conf_file):\n"
        "    n = mda.Universe(top_file, trajectories).trajectory.n_frames\n"
        "    return np.linspace(0.1, 0.9, 2 * n).reshape(n, 2)\n"
    )
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _contact_runner({(0, 3)}))
    cfg = _core_config(tmp_path, top, image_contact_cutoff_nm=1.0, space_mode="fixed",
                       n_bins=[4, 4], min_values=[0.0, 0.0], max_values=[1.0, 1.0])
    cfg["system"]["project_file"] = str(project)
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.INFO):
        core.run_iteration([None, None])
    _, rows = _log_rows(core.outdir / "output.log")
    assert float(rows[0]["frac_image_contact"]) == pytest.approx(1 / 40)
    assert any("reads the iteration's trajectories" in r.message for r in caplog.records)



# =========================================================================== #
# Task 8b: monitor robustness (Task 3 review, minors 1-5)
# =========================================================================== #


def test_monitor_exception_inside_extractor_loop_never_propagates(tmp_path, monkeypatch):
    """m1: an exception in the monitor's per-chunk work, raised inside the feature
    extractor's own frame loop, marks the monitor failed; extraction goes on."""
    cell = "dodecahedron"
    u = _peptide_universe(20)
    frames = _frames(CELLS[cell])[0]
    u.atoms.positions = frames[0].astype(np.float32)
    u.dimensions = dims(cell)
    top = tmp_path / "top.pdb"
    u.atoms.write(str(top))
    xtc = _write_xtc(tmp_path, u, frames, dims(cell))
    plain = F.FeatureExtractor(str(top), "name CA").extract_pairwise_distances([str(xtc)])

    mon = SM.StructureMonitor.from_universe(mda.Universe(str(top)), cutoff_A=10.0)
    mon.CHUNK = 1  # process inside observe(), i.e. inside the extractor loop

    def boom(*args, **kwargs):
        raise MemoryError("cdist")

    monkeypatch.setattr(mon, "_process", boom)
    mon.begin(len(frames))
    fe = F.FeatureExtractor(str(top), "name CA", frame_observer=mon.observe)
    got = fe.extract_pairwise_distances([str(xtc)])  # must not raise
    np.testing.assert_array_equal(got, plain)
    assert isinstance(mon.failed, MemoryError)
    mon.begin(len(frames))  # the next iteration starts clean
    assert mon.failed is None


def test_core_monitor_failure_marks_iteration_na(tmp_path, monkeypatch, caplog):
    """m1 in the core: columns NA and one WARNING with the exception type; CVs as
    without the monitor; the next iteration is monitored again."""
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("sklearn")
    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _contact_runner({(1, 7)}))
    monkeypatch.setattr(SM.StructureMonitor, "CHUNK", 4)
    real = SM.StructureMonitor._process
    state = {"fail": True, "calls": 0}

    def flaky(self, *args, **kwargs):
        if state["fail"]:
            state["calls"] += 1
            raise ValueError("injected")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SM.StructureMonitor, "_process", flaky)
    core = TrailsMDCore(_core_config(tmp_path, top, image_contact_cutoff_nm=1.0))
    with caplog.at_level(logging.WARNING):
        core.run_iteration([None, None])
    _, rows = _log_rows(core.outdir / "output.log")
    assert rows[0]["min_image_A_min"] == "NA" and rows[0]["frac_image_contact"] == "NA"
    warns = [r.message for r in caplog.records if "structure monitor failed" in r.message]
    assert len(warns) == 1 and "ValueError" in warns[0], warns
    # No second attempt: the failed recording is not re-read from the trajectories.
    assert state["calls"] == 1
    off = TrailsMDCore(_core_config(tmp_path, top, structure_monitor=False, outdir=str(tmp_path / "off")))
    off.run_iteration([None, None])
    np.testing.assert_array_equal(
        np.load(core.outdir / "iter_0" / "cvs.npz")["cvs"], np.load(off.outdir / "iter_0" / "cvs.npz")["cvs"]
    )
    state["fail"] = False
    core.run_iteration([None, None])
    _, rows = _log_rows(core.outdir / "output.log")
    assert rows[1]["frac_image_contact"] != "NA"


@pytest.mark.parametrize("stale", ["topology", "conf"])
def test_box_adequacy_uses_conf_file_box(tmp_path, caplog, stale):
    """m2: the start-up check judges conf_file's box, not the trajectory topology's
    (a stale tleap box, 2.11), and says so when the two differ."""
    from trails_md.core import TrailsMDCore

    small, roomy = BOX, [120.0, 120.0, 120.0, 90.0, 90.0, 90.0]
    top, conf = tmp_path / "top.pdb", tmp_path / "conf.pdb"
    _write_pdb(top, _extended(0), small if stale == "topology" else roomy)
    _write_pdb(conf, _extended(0), roomy if stale == "topology" else small)
    cfg = _core_config(tmp_path, top, image_contact_cutoff_nm=1.0)
    cfg["system"]["conf_file"] = str(conf)
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.INFO):
        core._start_structure_monitor()
    msgs = [r.message for r in caplog.records]
    adequacy = [m for m in msgs if "Box adequacy" in m]
    if stale == "topology":
        assert not adequacy, adequacy
        assert any("box minimum image distance 120.00 A" in m for m in msgs), msgs
    else:
        assert adequacy and str(conf) in adequacy[0], adequacy
    assert any("differs from" in m and "50.00" in m and "120.00" in m for m in msgs), msgs


def _not_whole(seed):
    x = _compact(seed)
    x[6:] += np.array([20.0, 0.0, 0.0])  # a 20 A link > 0.25 x 50 A: cannot be chained
    return x


def test_frac_image_contact_denominator():
    """m3: not-whole frames and duplicated restart frames are neither contacts nor
    judged frames of frac_image_contact."""
    mon = SM.StructureMonitor(np.arange(12), np.arange(12), cutoff_A=10.0)
    mon.begin(5)
    for x in (_extended(0), _compact(1), _not_whole(2), _compact(3), _extended(4)):
        mon.add_frame(x, BOX)
    plain = mon.summary()
    assert plain["n_not_whole"] == 1 and math.isnan(plain["min_image_A"][2])
    assert plain["frac_image_contact"] == pytest.approx(2 / 4)  # NaN frame not judged
    duplicate = np.array([True, False, False, False, False])  # frame 0 repeats a parent
    s = mon.summary(duplicate=duplicate)
    assert s["frac_image_contact"] == pytest.approx(1 / 3)
    assert s["n_judged"] == 3
    np.testing.assert_array_equal(s["contact"], [True, False, False, False, True])
    none = mon.summary(duplicate=np.array([True, True, False, True, True]))
    assert none["frac_image_contact"] is None and none["n_judged"] == 0


@pytest.mark.parametrize("engine", ["gromacs", "openmm"])
def test_core_frac_excludes_restart_frame_zero(tmp_path, monkeypatch, engine):
    """m3 in the core: GROMACS writes the start frame (t=0), which from iteration 1
    on repeats the parent frame: not judged. Iteration 0's start frames are genuine;
    OpenMM writes no start frame."""
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("sklearn")
    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _contact_runner({(1, 0), (0, 7)}))
    core = TrailsMDCore(_core_config(tmp_path, top, image_contact_cutoff_nm=1.0, engine={"md_engine": engine}))
    walkers = core.run_iteration([None, None])["walkers"]
    core.run_iteration(walkers)
    _, rows = _log_rows(core.outdir / "output.log")
    assert float(rows[0]["frac_image_contact"]) == pytest.approx(2 / 40)
    expected = 1 / 38 if engine == "gromacs" else 2 / 40
    assert float(rows[1]["frac_image_contact"]) == pytest.approx(expected, abs=1e-6)  # 6 decimals


def test_spawn_exclusion_counts_not_whole_as_unknown(tmp_path, caplog):
    """m4: a not-whole (NaN) frame has no image-distance record: counted in the
    'no record' WARNING, and (as every frame without a record) not excluded."""
    from trails_md.core import TrailsMDCore

    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    core = TrailsMDCore(
        _core_config(tmp_path, top, image_contact_cutoff_nm=1.0, exclude_image_contact_from_spawning=True)
    )
    nan = math.nan
    core.history = {
        0: {
            "projection": np.zeros((4, 2)),
            "structure_monitor": {"min_image_A": np.array([5.0, nan, 15.0, nan]), "cap_A": 20.0},
        }
    }
    current = {"min_image_A": np.array([nan, 3.0]), "cap_A": 20.0}
    with caplog.at_level(logging.WARNING):
        mask = core._spawn_exclusion_mask(current, 2, 2)
    np.testing.assert_array_equal(mask, [True, False, False, False, False, True])
    warns = [r.message for r in caplog.records if "no image-distance record" in r.message]
    assert len(warns) == 1 and warns[0].split(": ", 1)[1].startswith("3 candidate"), warns


def test_cutoff_unreadable_mdp_is_reported_as_unreadable(tmp_path, caplog):
    """m5: an mdp that cannot be read is named as unreadable, not as lacking keys."""
    from trails_md.core import TrailsMDCore

    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)
    cfg = _core_config(tmp_path, top, engine={"md_engine": "gromacs"},
                       exclude_image_contact_from_spawning=True)
    cfg["system"]["system_file"] = str(tmp_path)  # a directory: cannot be read
    with pytest.raises(ValueError) as err:
        TrailsMDCore(cfg)
    msg = str(err.value)
    assert "could not be read" in msg and "neither rcoulomb nor rvdw" not in msg, msg
    mdp = tmp_path / "plain.mdp"
    mdp.write_text("nsteps = {steps}\n")
    cfg["system"]["system_file"] = str(mdp)
    cfg["outdir"] = str(tmp_path / "b")
    with caplog.at_level(logging.INFO):
        core = TrailsMDCore(cfg)
    assert core._image_cutoff_A == pytest.approx(10.0)
    assert any("GROMACS default" in r.message for r in caplog.records)


@pytest.mark.parametrize("where", ["box_adequacy", "frame_stats", "start_structure"])
def test_monitor_startup_error_disables_monitor_not_run(tmp_path, monkeypatch, caplog, where):
    """1.2.0 final review m1: any error in the monitor's start-up (here a
    ValueError, e.g. a degenerate box) disables the monitor with a WARNING; the
    run (and so a resume) goes on, logging NA in the monitor columns."""
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("sklearn")
    top = tmp_path / "top.pdb"
    _write_pdb(top, _compact(0), BOX)

    def boom(*args, **kwargs):
        raise ValueError("degenerate box")

    if where == "box_adequacy":
        monkeypatch.setattr(SM, "box_adequacy", boom)
    elif where == "frame_stats":
        monkeypatch.setattr(SM.StructureMonitor, "frame_stats", boom)
    else:
        monkeypatch.setattr(TrailsMDCore, "_monitor_start_structure", boom)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _contact_runner({(1, 7)}))
    core = TrailsMDCore(_core_config(tmp_path, top, image_contact_cutoff_nm=1.0))
    with caplog.at_level(logging.WARNING):
        core.run_iteration([None, None])
    assert core._monitor is None
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Structure monitor disabled" in m and "degenerate box" in m for m in warns), warns
    _, rows = _log_rows(core.outdir / "output.log")
    assert rows[0]["min_image_A_min"] == "NA" and rows[0]["frac_image_contact"] == "NA"
