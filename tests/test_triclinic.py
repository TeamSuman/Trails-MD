"""Triclinic audit of the TRAILS-MD code paths that apply PBC (ported from the AdK
Phase 2 Task 7e audit, ``Phase2_AdK/tests/trails_audit/test_trails_triclinic.py``).

Self-contained: no campaign module is imported; ``tools/compact_run.py`` and
``tests/test_compact_run.py`` are loaded by file path from this source tree. Fixture
boxes are the two isotropic cells GROMACS builds,
``gmx editconf -bt dodecahedron|octahedron -box d``:

  dodecahedron (xy-square): a=(d,0,0) b=(0,d,0) c=(d/2,d/2,d/sqrt2)  -> [d,d,d, 60,60,90]
  truncated octahedron:     a=(d,0,0) b=(d/3,2sqrt2 d/3,0) c=(-d/3,sqrt2 d/3,sqrt6 d/3)
                                                                     -> [d,d,d, 70.53,109.47,70.53]

Coordinates are wrapped the way GROMACS writes them (every atom put in the brick-shaped
unit cell, fractional coordinates in [0, 1)), plus random extra lattice shifts, so a chain
is split across every kind of face, including the slanted ones.

The audit found no TRAILS-MD change necessary (Task 7e report, "Triclinic audit");
1.2.0 adds the structure monitor's image distance to it
(``test_structure_monitor_image_distance_isotropic_cells``).
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

TRAILS = Path(__file__).resolve().parents[1]   # this source tree

mda = pytest.importorskip("MDAnalysis")
from MDAnalysis.lib.distances import minimize_vectors  # noqa: E402
from MDAnalysis.lib.mdamath import triclinic_box, triclinic_vectors  # noqa: E402

from trails_md.spaces import features as F  # noqa: E402

D = 104.0  # A, close to the Task 7e image distance
S2, S3, S6 = math.sqrt(2.0), math.sqrt(3.0), math.sqrt(6.0)
CELLS = {
    "dodecahedron": np.array([[D, 0, 0], [0, D, 0], [D / 2, D / 2, D / S2]]),
    "octahedron": np.array([[D, 0, 0], [D / 3, 2 * S2 * D / 3, 0], [-D / 3, S2 * D / 3, S6 * D / 3]]),
}


def dims(name):
    return np.asarray(triclinic_box(*CELLS[name]), dtype=np.float64)


def brute_min_image_length(v, M, n=8):
    """Shortest |v + L| over lattice shifts in {-n..n}^3 (n = 8 covers |v| <= 3 sqrt3 D here;
    a first version with n = 4 was too small for the octahedron/dodecahedron z-extent and
    reported false failures)."""
    g = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    best = np.full(len(v), np.inf)
    for L in g @ M:
        best = np.minimum(best, np.linalg.norm(v + L, axis=1))
    return best


def chain(n=107, link=7.0, seed=0, span=85.0):
    """Self-avoiding-ish random chain of ``n`` atoms, consecutive links ``link`` A, end-to-end
    extent about ``span`` A (an open AdK Calpha(1,3,...,213) chain is ~60-87 A long)."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    X = [np.zeros(3)]
    drift = span / (n - 1)
    for _ in range(n - 1):
        r = rng.normal(size=3)
        r -= r @ axis * axis
        r *= math.sqrt(max(link**2 - drift**2, 0.0)) / np.linalg.norm(r)
        X.append(X[-1] + drift * axis + r)
    return np.array(X) + rng.uniform(0, 50, 3)


def gromacs_wrap(X, M, seed=1, extra=True):
    """Put every atom in the brick unit cell (as GROMACS writes frames), then optionally
    move random atoms by random lattice vectors (a stored frame may hold any image)."""
    f = X @ np.linalg.inv(M)
    W = (f - np.floor(f)) @ M
    if extra:
        rng = np.random.default_rng(seed)
        k = rng.integers(-1, 2, size=(len(X), 3))
        k[rng.random(len(X)) < 0.5] = 0
        W = W + k @ M
    return W


# ----------------------------------------------------------------------------- primitives
@pytest.mark.parametrize("cell", list(CELLS))
def test_mdanalysis_minimize_vectors_is_exact(cell):
    """make_whole_chain and adk_eval's make_whole rest on MDAnalysis minimize_vectors."""
    M = CELLS[cell]
    rng = np.random.default_rng(5)
    # arbitrary vectors, and differences of two atoms stored in the brick unit cell
    for v in (rng.uniform(-3 * D, 3 * D, size=(20000, 3)), rng.uniform(-1, 1, size=(20000, 3)) @ M):
        got = minimize_vectors(v.astype(np.float32), dims(cell).astype(np.float32)).astype(np.float64)
        # same vector up to a lattice shift, and the shortest such
        frac = (got - v) @ np.linalg.inv(M)
        np.testing.assert_allclose(frac, np.rint(frac), atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(got, axis=1), brute_min_image_length(v, M), atol=2e-3)


@pytest.mark.parametrize("cell", list(CELLS))
def test_box_geometry_heights(cell):
    _, _, hmin = F._box_geometry(dims(cell))
    want = {"dodecahedron": D / S2, "octahedron": D * math.sqrt(2.0 / 3.0)}[cell]
    assert hmin == pytest.approx(want, rel=1e-6)
    # every non-zero lattice vector is at least hmin long (the bound make_whole_chain relies on)
    g = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[np.any(g != 0, axis=1)]
    assert np.linalg.norm(g @ CELLS[cell], axis=1).min() >= hmin - 1e-9


# ------------------------------------------------------------------- feature PBC "whole"
@pytest.mark.parametrize("cell", list(CELLS))
@pytest.mark.parametrize("seed", range(5))
def test_make_whole_chain_triclinic(cell, seed):
    M = CELLS[cell]
    X = chain(seed=seed)
    W = gromacs_wrap(X, M, seed=seed + 10)
    assert np.linalg.norm(np.diff(W, axis=0), axis=1).max() > 30  # really split
    out = F.make_whole_chain(W.astype(np.float32), dims(cell)).astype(np.float64)
    # whole = original up to one global lattice shift (atom 0 keeps its stored position)
    shift = out[0] - X[0]
    np.testing.assert_allclose(out - shift, X, atol=5e-3)
    n = np.rint(shift @ np.linalg.inv(M))
    np.testing.assert_allclose(shift, n @ M, atol=5e-3)


@pytest.mark.parametrize("cell", list(CELLS))
def test_make_whole_chain_refuses_long_link(cell):
    X = chain(seed=3)
    X[50:] += 0.3 * D * np.array([1.0, 0.0, 0.0])  # a 0.3 D gap > 0.25 * hmin
    with pytest.raises(F.WholeMoleculeError):
        F.make_whole_chain(gromacs_wrap(X, CELLS[cell], extra=False).astype(np.float32), dims(cell))


@pytest.mark.parametrize("cell", list(CELLS))
@pytest.mark.parametrize("seed", range(3))
def test_structure_monitor_image_distance_isotropic_cells(cell, seed):
    """min_image_distance of a whole AdK-sized chain = brute force over {-4..4}^3."""
    from trails_md.spaces import structure_monitor as SM

    M = CELLS[cell]
    X = chain(seed=seed, span=[60.0, 85.0, 95.0][seed])
    W = gromacs_wrap(X, M, seed=seed + 30)
    whole = F.make_whole_chain(W.astype(np.float32), dims(cell)).astype(np.float64)
    g = np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[np.any(g != 0, axis=1)]
    want = min(np.linalg.norm(X[:, None, :] - (X[None, :, :] + L), axis=-1).min() for L in g @ M)
    assert SM.min_image_distance(whole, dims(cell)) == pytest.approx(want, abs=5e-3)


def _universe(X, cell, names=None):
    n = len(X)
    u = mda.Universe.empty(n, n_residues=n, atom_resindex=np.arange(n), trajectory=True)
    u.add_TopologyAttr("name", names or ["CA"] * n)
    u.add_TopologyAttr("type", ["C"] * n)
    u.add_TopologyAttr("resname", ["ALA"] * n)
    u.add_TopologyAttr("resid", np.arange(1, n + 1))
    u.add_TopologyAttr("segid", ["A"])
    u.atoms.positions = X.astype(np.float32)
    u.dimensions = dims(cell)
    return u


@pytest.mark.parametrize("cell", list(CELLS))
def test_gro_reader_writer_keeps_triclinic_box(tmp_path, cell):
    """start.gro is triclinic now: MDAnalysis must read and write its 9-number box."""
    X = gromacs_wrap(chain(seed=1), CELLS[cell], extra=False)
    _universe(X, cell).atoms.write(str(tmp_path / "s.gro"))
    line = (tmp_path / "s.gro").read_text().splitlines()[-1].split()
    assert len(line) == 9
    u = mda.Universe(str(tmp_path / "s.gro"))
    np.testing.assert_allclose(triclinic_vectors(u.dimensions), CELLS[cell], atol=1e-3)


@pytest.mark.parametrize("cell", list(CELLS))
def test_start_up_whole_check_triclinic(tmp_path, cell):
    X = gromacs_wrap(chain(seed=2), CELLS[cell], seed=4)
    p = tmp_path / "start.gro"
    _universe(X, cell).atoms.write(str(p))
    fe = F.FeatureExtractor(topology=str(p), selection="name CA", pbc="whole")
    fe.check_start_structure(["name CA"])  # passes
    neg = F.FeatureExtractor(topology=str(p), selection="name CA", pbc="whole", link_fraction=0.01)
    with pytest.raises(F.WholeMoleculeError):
        neg.check_start_structure(["name CA"])


@pytest.mark.parametrize("cell", list(CELLS))
def test_pairwise_distances_triclinic_trajectory(tmp_path, cell):
    """The production feature path: XTC frames in a triclinic box -> true distances."""
    from MDAnalysis.coordinates.XTC import XTCWriter
    from scipy.spatial.distance import pdist

    top = tmp_path / "top.pdb"
    frames = [chain(seed=s) for s in range(4)]
    u = _universe(gromacs_wrap(frames[0], CELLS[cell], extra=False), cell)
    u.atoms.write(str(top))
    xtc = tmp_path / "t.xtc"
    with XTCWriter(str(xtc), n_atoms=len(frames[0])) as w:
        for s, X in enumerate(frames):
            u.atoms.positions = gromacs_wrap(X, CELLS[cell], seed=20 + s).astype(np.float32)
            u.dimensions = dims(cell)
            w.write(u)
    fe = F.FeatureExtractor(topology=str(top), selection="name CA", pbc="whole")
    got = fe.extract_pairwise_distances([str(xtc)])
    for j, X in enumerate(frames):
        np.testing.assert_allclose(got[j], pdist(X), atol=0.05)  # xtc precision 0.001 nm
    legacy = F.FeatureExtractor(topology=str(top), selection="name CA", pbc="legacy")
    assert np.abs(legacy.extract_pairwise_distances([str(xtc)]) - got).max() > 1.0  # 85 A chain > D/2


# --------------------------------------------------------------- spawn frame -> .gro
@pytest.mark.parametrize("cell", list(CELLS))
def test_spawn_frame_roundtrip_to_gro(tmp_path, cell):
    """FeatureExtractor.extract_positions_by_indices -> OpenMM box vectors ->
    GromacsEngine._openmm_box_to_angstrom -> _write_gro: same box matrix, same positions."""
    pytest.importorskip("openmm")
    from MDAnalysis.coordinates.XTC import XTCWriter

    from trails_md.engines.gromacs import GromacsEngine

    X = gromacs_wrap(chain(seed=7), CELLS[cell], seed=8)
    u = _universe(X, cell)
    gro = tmp_path / "conf.gro"
    u.atoms.write(str(gro))
    xtc = tmp_path / "t.xtc"
    with XTCWriter(str(xtc), n_atoms=len(X)) as w:
        w.write(u)
    fe = F.FeatureExtractor(topology=str(gro), selection="name CA", pbc="whole")
    state = fe.extract_positions_by_indices([str(xtc)], [0])[0]
    eng = GromacsEngine()
    eng.start_coords_file = gro
    box = eng._openmm_box_to_angstrom(state["box_vectors"])
    pos = eng._openmm_positions_to_angstrom(state["positions"])
    out = tmp_path / "_start_0.gro"
    eng._write_gro(str(out), pos, box)
    v = mda.Universe(str(out))
    np.testing.assert_allclose(triclinic_vectors(v.dimensions), CELLS[cell], atol=2e-3)
    np.testing.assert_allclose(v.atoms.positions, X, atol=0.02)
    # GROMACS lower-triangular convention: a_y = a_z = b_z = 0 in the written box line
    vals = [float(x) for x in out.read_text().splitlines()[-1].split()]
    assert len(vals) == 9
    v1y, v1z, v2z = vals[3], vals[4], vals[6]   # gro order: v1x v2y v3z v1y v1z v2x v2z v3x v3y
    assert v1y == 0.0 and v1z == 0.0 and v2z == 0.0


# --------------------------------------------------------------- tools/compact_run.py
def _load(name, path):
    if not path.exists():
        pytest.skip(f"{path} not found (trails_md not installed from a source tree)")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Frame:
    def __init__(self, box, step=5000, time=10.0, prec=1000.0):
        self.box, self.step, self.time, self.prec = box, step, time, prec


@pytest.mark.parametrize("cell", list(CELLS))
def test_compact_run_frame_copy_keeps_triclinic_box(tmp_path, cell):
    """compact_run._write_frame copies the source frame's 3 x 3 box matrix verbatim, and
    _frame_digest (the verification checksum) sees the full matrix, off-diagonal included."""
    import hashlib

    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    cr = _load("trails_compact_run", TRAILS / "tools" / "compact_run.py")
    box = (CELLS[cell] / 10.0).astype(np.float32)            # nm
    xyz = np.random.default_rng(0).uniform(0, 3, (20, 3)).astype(np.float32)
    with XTCFile(str(tmp_path / "a.xtc"), "w") as fh:
        cr._write_frame(fh, _Frame(box), xyz, 0)
    with XTCFile(str(tmp_path / "a.xtc")) as fh:
        fr = fh.read()
    np.testing.assert_allclose(fr.box, box, atol=1e-6)
    assert np.abs(fr.box[2, :2]).min() > 1.0                  # off-diagonal really stored
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    cr._frame_digest(h1, xyz, _Frame(box))
    skew = box.copy()
    skew[2, 0] += 0.01
    cr._frame_digest(h2, xyz, _Frame(skew))
    assert h1.hexdigest() != h2.hexdigest()


@pytest.mark.parametrize("cell", list(CELLS))
def test_compact_run_protein_pdb_keeps_triclinic_cell(tmp_path, cell):
    """compact_run._write_protein_pdb writes the merged file's first-frame cell (triclinic_box)."""
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    cr = _load("trails_compact_run", TRAILS / "tools" / "compact_run.py")
    top = tmp_path / "top.pdb"
    X = chain(n=12, seed=4)
    _universe(X, cell).atoms.write(str(top))
    sel = np.arange(6)
    box = (CELLS[cell] / 10.0).astype(np.float32)
    with XTCFile(str(tmp_path / "m.xtc"), "w") as fh:
        fh.write((X[sel] / 10.0).astype(np.float32), box, 0, 0.0, 1000.0)
    cr._write_protein_pdb(str(top), sel, tmp_path / "m.xtc", tmp_path / "protein.pdb")
    p = mda.Universe(str(tmp_path / "protein.pdb"))
    assert p.atoms.n_atoms == 6
    np.testing.assert_allclose(triclinic_vectors(p.dimensions), CELLS[cell], atol=0.02)


@pytest.mark.parametrize("cell", list(CELLS))
def test_compact_run_end_to_end_triclinic(tmp_path, monkeypatch, cell):
    """Optional end to end: rerun two of TRAILS-MD's own compact_run tests (synthetic run with
    checkpoints and lineage) with a triclinic box on every frame.  Skipped if that test file is
    not present next to the installed trails_md."""
    monkeypatch.syspath_prepend(str(TRAILS))               # its `from tools import compact_run`
    T = _load("trails_test_compact_run", TRAILS / "tests" / "test_compact_run.py")
    M_nm = (CELLS[cell] / 10.0 / D * 3.0).astype(np.float32)  # small synthetic cell, ~3 nm

    def frame_box(k, f):
        return (M_nm * (1.0 + 0.001 * k + 0.0001 * f)).astype(np.float32)

    monkeypatch.setattr(T, "frame_box", frame_box)
    T.test_merged_frame_counts_and_coords(tmp_path / "a")
    T.test_bank_frames_written_full_system(tmp_path / "b")
    p = mda.Universe(str(tmp_path / "a" / "run" / "compact" / "protein.pdb"))
    np.testing.assert_allclose(triclinic_vectors(p.dimensions) / 10.0, frame_box(0, 0), atol=2e-3)
