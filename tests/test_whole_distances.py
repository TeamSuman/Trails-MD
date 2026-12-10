"""Pairwise-distance (and other coordinate) features must be TRUE intramolecular
quantities, not minimum-image ones folded through the periodic box.

A molecule longer than half a box edge has pairs whose minimum-image distance is
the distance to a periodic copy; GROMACS also writes frames with the molecule
split across the box boundary. ``adaptive_feature_pbc: whole`` (the default)
makes the selection whole per frame and takes plain distances; ``legacy``
reproduces the pre-fix minimum-image values bit-for-bit.
"""

from __future__ import annotations

import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis")

from MDAnalysis.lib.distances import distance_array  # noqa: E402
from MDAnalysis.lib.mdamath import triclinic_vectors  # noqa: E402

from trails_md.spaces.features import (  # noqa: E402
    FeatureExtractor,
    WholeMoleculeError,
    make_whole_chain,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*has no __module__:DeprecationWarning"),
]

ORTHO = np.array([40.0, 45.0, 50.0, 90.0, 90.0, 90.0])
TRICLINIC = np.array([42.0, 46.0, 50.0, 75.0, 80.0, 65.0])


def _rod(n=12, spacing=6.0, bend=0.0):
    """A rod of ``n`` atoms (spacing A) along a diagonal; length ~ (n-1)*spacing.

    ``bend`` adds a gentle helix so that an RMSD fit is well defined.
    """
    direction = np.array([1.0, 0.35, 0.2])
    direction /= np.linalg.norm(direction)
    t = np.arange(n, dtype=float)
    pos = 5.0 + np.outer(t * spacing, direction)
    if bend:
        pos[:, 1] += bend * np.sin(t)
        pos[:, 2] += bend * np.cos(t)
    return pos


def _true_triu(pos):
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    return d[np.triu_indices(len(pos), k=1)]


def _write_pdb(path, pos, box, resname="ALA"):
    lines = [
        "CRYST1{:9.3f}{:9.3f}{:9.3f}{:7.2f}{:7.2f}{:7.2f} P 1           1".format(*box)
    ]
    for i, (x, y, z) in enumerate(pos):
        lines.append(
            f"ATOM  {i + 1:5d}  CA  {resname} A{i + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _write_traj(tmp_path, frames, box, name="traj.xtc"):
    """Write ``frames`` (list of (n,3) arrays) with ``box`` to an XTC."""
    top = tmp_path / "top.pdb"
    _write_pdb(top, frames[0], box)
    u = mda.Universe(str(top))
    path = tmp_path / name
    with mda.Writer(str(path), n_atoms=len(frames[0])) as w:
        for pos in frames:
            u.atoms.positions = pos
            u.dimensions = box
            w.write(u.atoms)
    return top, path


def _wrap_into_box(pos, box):
    """Put every atom in the primary cell (what GROMACS writes: a split molecule)."""
    m = triclinic_vectors(box).astype(np.float64)
    frac = pos @ np.linalg.inv(m)
    return (frac - np.floor(frac)) @ m


def _random_lattice(pos, box, seed=0):
    """Translate each atom by an arbitrary lattice vector of its own."""
    m = triclinic_vectors(box).astype(np.float64)
    n = np.random.default_rng(seed).integers(-3, 4, size=pos.shape)
    return pos + n @ m


def _read_back(top, path):
    """Coordinates as stored in the XTC (0.001 nm precision)."""
    u = mda.Universe(str(top), str(path))
    return [ts.positions.astype(np.float64).copy() for ts in u.trajectory]


def _legacy_reference(top, path, selection="name CA"):
    """Verbatim pre-fix loop (TRAILS-MD e92af4e features.py:47-51)."""
    u = mda.Universe(str(top), [str(path)])
    ag = u.select_atoms(selection)
    out = np.zeros((u.trajectory.n_frames, ag.n_atoms * (ag.n_atoms - 1) // 2), np.float32)
    for j, _ts in enumerate(u.trajectory):
        r = distance_array(ag, ag, box=u.dimensions, backend="OpenMP")
        out[j] = r[np.triu_indices(r.shape[0], k=1)]
    return out


@pytest.mark.parametrize("box", [ORTHO, TRICLINIC], ids=["orthorhombic", "triclinic"])
def test_rod_longer_than_half_box_whole_split_and_lattice_shifted(tmp_path, box):
    whole = _rod()  # 66 A long: longer than every half box edge
    assert np.ptp(whole[:, 0]) > box[:3].min() / 2
    frames = [whole, _wrap_into_box(whole, box), _random_lattice(whole, box, seed=1)]
    top, path = _write_traj(tmp_path, frames, box)

    feats = FeatureExtractor(str(top), "name CA").extract_pairwise_distances([str(path)])
    stored = _read_back(top, path)
    # True distances of the molecule as written (frame 0 is whole).
    truth = _true_triu(stored[0])
    assert feats.shape == (3, len(truth))
    for k in range(3):
        np.testing.assert_allclose(feats[k], truth, atol=0.02)  # XTC precision

    # The defect being fixed: minimum image folds the long pairs.
    legacy = FeatureExtractor(str(top), "name CA", pbc="legacy").extract_pairwise_distances(
        [str(path)]
    )
    assert np.abs(legacy[0] - truth).max() > 5.0
    # ...and the legacy option reproduces the old values bit-for-bit.
    np.testing.assert_array_equal(legacy, _legacy_reference(top, path))


def test_default_mode_is_whole():
    fe = FeatureExtractor("unused.pdb")
    assert fe.pbc == "whole"
    with pytest.raises(ValueError, match="pbc"):
        FeatureExtractor("unused.pdb", pbc="mic")


def test_whole_atoms_keep_their_coordinates_exactly():
    whole = _rod(n=6, spacing=5.0)  # 25 A < half box: no shifting needed
    out = make_whole_chain(whole.astype(np.float32), ORTHO)
    np.testing.assert_array_equal(out, whole.astype(np.float32))


def test_no_box_means_no_unwrapping():
    pos = _rod().astype(np.float32)
    np.testing.assert_array_equal(make_whole_chain(pos, None), pos)
    np.testing.assert_array_equal(make_whole_chain(pos, np.zeros(6)), pos)


def test_consecutive_link_longer_than_quarter_height_raises(tmp_path):
    # Consecutive atoms 12 A apart in a 40 A box: 12 > 40/4, assumption violated.
    rod = _rod(n=6, spacing=12.0)
    top, path = _write_traj(tmp_path, [rod], ORTHO)
    with pytest.raises(WholeMoleculeError, match="consecutive selected atoms"):
        FeatureExtractor(str(top), "name CA").extract_pairwise_distances([str(path)])


def test_link_longer_than_half_box_raises_even_though_its_image_is_short():
    # True link of 28 A along x in a 40 A box: minimum image is 12 A, i.e. the
    # link silently aliases to a periodic copy. 12 A is still > 40/4 -> refused.
    pos = np.array([[0.0, 0.0, 0.0], [28.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(WholeMoleculeError):
        make_whole_chain(pos, ORTHO)


def test_selection_order_is_documented_assumption():
    import trails_md.spaces.features as features

    doc = features.make_whole_chain.__doc__
    assert "consecutive" in doc and "quarter" in doc


# ---------------------------------------------------------------- fitted coords


def test_fitted_coords_of_split_frame_equal_those_of_whole_frame(tmp_path):
    whole = _rod(n=12, spacing=5.0, bend=2.0)
    split = _wrap_into_box(whole, ORTHO)
    top, path = _write_traj(tmp_path, [whole, split], ORTHO)

    fe = FeatureExtractor(str(top), "name CA")
    coords = fe.extract_fitted_coords([str(path)])
    np.testing.assert_allclose(coords[1], coords[0], atol=0.05)

    legacy = FeatureExtractor(str(top), "name CA", pbc="legacy").extract_fitted_coords(
        [str(path)]
    )
    # Whole frame: identical to the legacy fit (same code path, no shift).
    np.testing.assert_allclose(coords[0], legacy[0], atol=1e-4)
    # Split frame: the legacy fit is fed a broken molecule.
    assert np.abs(legacy[1] - legacy[0]).max() > 5.0


# ---------------------------------------------------------------- Rg / RMSD


def test_rg_rmsd_of_split_frame_equal_those_of_whole_frame(tmp_path):
    whole = _rod(n=12, spacing=3.8, bend=2.0)  # resname ALA -> "protein"
    split = _wrap_into_box(whole, ORTHO)
    assert not np.allclose(split, whole)
    top, path = _write_traj(tmp_path, [whole, split], ORTHO)

    fe = FeatureExtractor(str(top), "name CA")
    out = fe.extract_rg_rmsd([str(path)], reference_pdb=str(top))
    np.testing.assert_allclose(out[1], out[0], atol=0.02)
    assert out[0, 1] < 0.05  # frame 0 is the reference itself

    legacy = FeatureExtractor(str(top), "name CA", pbc="legacy").extract_rg_rmsd(
        [str(path)], reference_pdb=str(top)
    )
    np.testing.assert_allclose(legacy[0], out[0], atol=1e-4)
    # Split frame: the legacy RMSD fit and Rg see a broken molecule.
    assert legacy[1, 1] > 5.0
    assert abs(legacy[1, 0] - out[1, 0]) > 0.3


# ---------------------------------------------------------------- config / logging


def test_config_key_default_and_validation():
    from trails_md.config import TrailsMDConfig

    base = {
        "system": {"conf_file": "a.pdb", "top_file": "a.pdb"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density", "walker": 2, "step": 10, "stride": 1},
        "outdir": "unused",
    }
    assert TrailsMDConfig(**base).adaptive_feature_pbc == "whole"
    assert TrailsMDConfig(**base, adaptive_feature_pbc="legacy").adaptive_feature_pbc == "legacy"
    with pytest.raises(ValueError, match="adaptive_feature_pbc"):
        TrailsMDConfig(**base, adaptive_feature_pbc="minimum_image")


def test_template_documents_the_key():
    from trails_md.templates import DEFAULT_TEMPLATE

    assert "adaptive_feature_pbc" in DEFAULT_TEMPLATE


# ---------------------------------------------------------------- run integration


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
        "space_mode": "tica",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
        "outdir": str(tmp_path / "run"),
        "checkpoint_freq": 1,
    }
    cfg.update(extra)
    return cfg


def _split_rod_runner(box):
    """Fake MD: walkers write a long rod, every 2nd frame split across the box."""

    def runner(*, walkers, outdir, iteration, **_):
        outdir.mkdir(parents=True, exist_ok=True)
        for idx in range(len(walkers)):
            rng = np.random.default_rng(100 * iteration + idx)
            frames = []
            for k in range(20):
                pos = _rod() + rng.normal(scale=0.3, size=(12, 3))
                frames.append(_wrap_into_box(pos, box) if k % 2 else pos)
            top = outdir / f"_top_{idx}.pdb"
            _write_pdb(top, frames[0], box)
            u = mda.Universe(str(top))
            with mda.Writer(str(outdir / f"iteration_{iteration}_{idx}.xtc"), n_atoms=12) as w:
                for pos in frames:
                    u.atoms.positions = pos
                    u.dimensions = box
                    w.write(u.atoms)
            top.unlink()
        return [True] * len(walkers)

    return runner


@pytest.fixture
def rod_topology(tmp_path):
    path = tmp_path / "rod.pdb"
    _write_pdb(path, _rod(), ORTHO)
    return path


def _run(cfg, monkeypatch, n_iter):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    pytest.importorskip("deeptime")
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _split_rod_runner(ORTHO))
    core = TrailsMDCore(cfg)
    walkers = [None] * cfg["spawning"]["walker"]
    for _ in range(n_iter):
        walkers = core.run_iteration(walkers)["walkers"]
    return core


@pytest.mark.parametrize("mode", ["whole", "legacy"])
def test_run_records_setting_and_saves_matching_features(
    tmp_path, rod_topology, monkeypatch, mode
):
    """The run uses the configured mode end to end and logs it in output.log."""
    cfg = _core_config(tmp_path, rod_topology, adaptive_feature_pbc=mode)
    core = _run(cfg, monkeypatch, 1)
    header = (core.outdir / "output.log").read_text().splitlines()
    assert f"# adaptive_feature_pbc={mode}" in header
    assert "# adaptive_feature_type=distances" in header

    feats = np.asarray(core.history[0]["features"])
    xtc = core.outdir / "iter_0" / "iteration_0_0.xtc"
    stored = _read_back(rod_topology, xtc)
    if mode == "whole":
        # Every frame -- whole or split -- gives the TRUE distances of the rod the
        # fake MD generated (regenerated here from the same seed; ~66 A long).
        rng = np.random.default_rng(100 * 0 + 0)
        for k in range(len(stored)):
            truth = _true_triu(_rod() + rng.normal(scale=0.3, size=(12, 3)))
            np.testing.assert_allclose(feats[k], truth, atol=0.02)
        assert feats.max() > 60.0  # long pairs are not folded
    else:
        np.testing.assert_array_equal(feats[:20], _legacy_reference(rod_topology, xtc))
        assert feats.max() < 0.5 * np.linalg.norm(ORTHO[:3]) + 1e-3  # folded


def test_resume_with_a_different_setting_is_refused(tmp_path, rod_topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _core_config(tmp_path, rod_topology, adaptive_feature_pbc="whole")
    _run(cfg, monkeypatch, 1)
    other = dict(cfg, adaptive_feature_pbc="legacy")
    resumed = TrailsMDCore(other, resume=True)
    with pytest.raises(ValueError, match="adaptive_feature_pbc"):
        resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    # Same setting resumes fine.
    same = TrailsMDCore(cfg, resume=True)
    same.restore_checkpoint(same.latest_checkpoint_iteration())


def test_checkpoint_without_the_key_counts_as_legacy(tmp_path, rod_topology):
    from trails_md.core import TrailsMDCore

    core = TrailsMDCore(_core_config(tmp_path, rod_topology))
    with pytest.raises(ValueError, match="'legacy'"):
        core._check_feature_pbc_on_resume({"n_bins": [40, 40]})
    with pytest.raises(ValueError, match="legacy"):
        core._check_feature_pbc_on_resume({})  # missing sampler_state.pkl: old checkpoint
    legacy = TrailsMDCore(
        _core_config(tmp_path, rod_topology, adaptive_feature_pbc="legacy", outdir=str(tmp_path / "l"))
    )
    legacy._check_feature_pbc_on_resume({"n_bins": [40, 40]})


def test_candidate_type_ranking_does_not_swallow_whole_errors(tmp_path, rod_topology):
    """A WholeMoleculeError is a data error: it must not demote 'distances' silently."""
    from trails_md.core import TrailsMDCore

    cfg = _core_config(
        tmp_path,
        rod_topology,
        feature_selection={
            "enabled": True,
            "candidate_feature_types": ["distances", "fitted_coords"],
        },
    )
    core = TrailsMDCore(cfg)

    class _Extractor:
        def extract_pairwise_distances(self, trajectories):
            raise WholeMoleculeError("broken frame")

        def extract_fitted_coords(self, trajectories):
            return np.zeros((40, 36), dtype=np.float32)

    with pytest.raises(WholeMoleculeError):
        core._extract_adaptive_features(_Extractor(), ["a.xtc", "b.xtc"], [20, 20])


# ---------------------------------------------------------------- fix round 1
# Configurable link bound, start-up check, split REFERENCE structures, missing
# sampler state.


def _strand(n=8, spacing=13.0):
    """Every-4th-residue strand: straight, 13 A links (3.3 A/residue x 4)."""
    return _rod(n=n, spacing=spacing)


def test_sparse_strand_raises_at_default_and_is_true_at_larger_fraction(tmp_path):
    whole = _strand()
    frames = [whole, _wrap_into_box(whole, ORTHO)]
    top, path = _write_traj(tmp_path, frames, ORTHO)
    # 13 A links in a 40 A box: 13 > 0.25 * 40 = 10 -> refused, naming the key.
    with pytest.raises(WholeMoleculeError, match="adaptive_feature_pbc_link_fraction"):
        FeatureExtractor(str(top), "name CA").extract_pairwise_distances([str(path)])
    feats = FeatureExtractor(
        str(top), "name CA", link_fraction=0.4
    ).extract_pairwise_distances([str(path)])
    truth = _true_triu(_read_back(top, path)[0])
    for k in range(2):
        np.testing.assert_allclose(feats[k], truth, atol=0.02)


def test_mid_run_error_names_key_bound_atoms_frame_and_file(tmp_path):
    top, path = _write_traj(tmp_path, [_strand()], ORTHO, name="mid_run_traj.xtc")
    with pytest.raises(WholeMoleculeError) as info:
        FeatureExtractor(str(top), "name CA").extract_pairwise_distances([str(path)])
    msg = str(info.value)
    assert "adaptive_feature_pbc_link_fraction" in msg
    assert "frame 0" in msg and "mid_run_traj.xtc" in msg
    assert "10.00" in msg and "13.0" in msg  # bound and largest link
    assert "ALA" in msg  # the two atoms are named


def test_fitted_coords_link_fraction_is_passed_through(tmp_path):
    top, path = _write_traj(tmp_path, [_strand(), _wrap_into_box(_strand(), ORTHO)], ORTHO)
    with pytest.raises(WholeMoleculeError):
        FeatureExtractor(str(top), "name CA").extract_fitted_coords([str(path)])
    out = FeatureExtractor(str(top), "name CA", link_fraction=0.4).extract_fitted_coords(
        [str(path)]
    )
    np.testing.assert_allclose(out[1], out[0], atol=0.05)


@pytest.mark.parametrize("bad", [0, 0.0, -0.1, 0.51, 0.6, 1.0, "abc", None, float("nan")])
def test_invalid_link_fractions_are_rejected(bad):
    from trails_md.config import TrailsMDConfig

    base = {
        "system": {"conf_file": "a.pdb", "top_file": "a.pdb"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density", "walker": 2, "step": 10, "stride": 1},
        "outdir": "unused",
    }
    assert TrailsMDConfig(**base).adaptive_feature_pbc_link_fraction == 0.25
    assert TrailsMDConfig(
        **base, adaptive_feature_pbc_link_fraction=0.5
    ).adaptive_feature_pbc_link_fraction == 0.5
    with pytest.raises(ValueError, match="adaptive_feature_pbc_link_fraction"):
        TrailsMDConfig(**base, adaptive_feature_pbc_link_fraction=bad)


def test_template_documents_link_fraction():
    from trails_md.templates import DEFAULT_TEMPLATE

    assert "adaptive_feature_pbc_link_fraction" in DEFAULT_TEMPLATE
    assert "adaptive_feature_pbc_link_fraction" in open("docs/configuration.md").read()


def _spy_engine(monkeypatch):
    import trails_md.core as core_mod

    calls = []

    def spy(**kwargs):
        calls.append(kwargs)
        raise AssertionError("engine must not be reached")

    monkeypatch.setattr(core_mod, "run_iteration_parallel", spy)
    return calls


def test_startup_check_raises_before_any_engine_call(tmp_path, monkeypatch):
    from trails_md.core import TrailsMDCore

    top = tmp_path / "strand.pdb"
    _write_pdb(top, _strand(), ORTHO)
    calls = _spy_engine(monkeypatch)
    core = TrailsMDCore(_core_config(tmp_path, top))
    with pytest.raises(WholeMoleculeError) as info:
        core.run_iteration([None, None])
    assert calls == []
    msg = str(info.value)
    assert "adaptive_feature_pbc_link_fraction" in msg
    assert "10.00" in msg and "13.0" in msg and "ALA" in msg


def test_startup_check_passes_with_larger_fraction_and_reaches_engine(tmp_path, monkeypatch):
    from trails_md.core import TrailsMDCore

    top = tmp_path / "strand.pdb"
    _write_pdb(top, _strand(), ORTHO)
    calls = _spy_engine(monkeypatch)
    core = TrailsMDCore(_core_config(tmp_path, top, adaptive_feature_pbc_link_fraction=0.4))
    with pytest.raises(AssertionError, match="engine must not be reached"):
        core.run_iteration([None, None])
    assert len(calls) == 1  # the check passed and MD would have started


def test_startup_check_skipped_for_legacy(tmp_path, monkeypatch):
    from trails_md.core import TrailsMDCore

    top = tmp_path / "strand.pdb"
    _write_pdb(top, _strand(), ORTHO)
    calls = _spy_engine(monkeypatch)
    core = TrailsMDCore(_core_config(tmp_path, top, adaptive_feature_pbc="legacy"))
    with pytest.raises(AssertionError):
        core.run_iteration([None, None])
    assert len(calls) == 1


def test_startup_check_covers_fixed_space_rg_rmsd_selection(tmp_path, monkeypatch):
    """fixed space without project_file uses the internal Rg/RMSD on 'protein'."""
    from trails_md.core import TrailsMDCore

    top = tmp_path / "strand.pdb"
    _write_pdb(top, _strand(), ORTHO)
    calls = _spy_engine(monkeypatch)
    cfg = _core_config(tmp_path, top)
    cfg["space_mode"] = "fixed"
    cfg.update(n_bins=[10, 10], min_values=[0.0, 0.0], max_values=[10.0, 10.0])
    core = TrailsMDCore(cfg)
    with pytest.raises(WholeMoleculeError, match="adaptive_feature_pbc_link_fraction"):
        core.run_iteration([None, None])
    assert calls == []


def test_link_fraction_recorded_and_enforced_on_resume(tmp_path, rod_topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _core_config(tmp_path, rod_topology, adaptive_feature_pbc_link_fraction=0.25)
    core = _run(cfg, monkeypatch, 1)
    header = (core.outdir / "output.log").read_text().splitlines()
    assert "# adaptive_feature_pbc_link_fraction=0.25" in header
    assert core._checkpoint_state()["adaptive_feature_pbc_link_fraction"] == 0.25

    other = dict(cfg, adaptive_feature_pbc_link_fraction=0.4)
    resumed = TrailsMDCore(other, resume=True)
    with pytest.raises(ValueError, match="adaptive_feature_pbc_link_fraction"):
        resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    same = TrailsMDCore(cfg, resume=True)
    same.restore_checkpoint(same.latest_checkpoint_iteration())


def test_link_fraction_irrelevant_for_legacy_checkpoint_and_old_whole(tmp_path, rod_topology):
    from trails_md.core import TrailsMDCore

    core = TrailsMDCore(_core_config(tmp_path, rod_topology, adaptive_feature_pbc_link_fraction=0.4))
    # A whole checkpoint that predates the fraction key was written at 0.25.
    with pytest.raises(ValueError, match="adaptive_feature_pbc_link_fraction"):
        core._check_feature_pbc_on_resume({"n_bins": [4], "adaptive_feature_pbc": "whole"})
    core._check_feature_pbc_on_resume(
        {"n_bins": [4], "adaptive_feature_pbc": "whole", "adaptive_feature_pbc_link_fraction": 0.4}
    )


# ------------------------------------------- split REFERENCE / topology structures


def _split_topology(tmp_path, whole_pos, box, name="split_top.pdb"):
    split = _wrap_into_box(whole_pos, box)
    assert not np.allclose(split, whole_pos)
    path = tmp_path / name
    _write_pdb(path, split, box)
    return path


def test_fitted_coords_reference_stored_split_equals_whole_reference(tmp_path):
    ref_whole = _rod(n=12, spacing=5.0, bend=2.0)
    rng = np.random.default_rng(3)
    frames = [ref_whole + rng.normal(scale=0.4, size=ref_whole.shape) for _ in range(3)]
    frames = [frames[0], _wrap_into_box(frames[1], ORTHO), frames[2]]
    whole_top, path = _write_traj(tmp_path, frames, ORTHO)
    _write_pdb(whole_top, ref_whole, ORTHO)  # topology/reference stores the whole rod
    split_top = _split_topology(tmp_path, ref_whole, ORTHO)

    want = FeatureExtractor(str(whole_top), "name CA").extract_fitted_coords([str(path)])
    got = FeatureExtractor(str(split_top), "name CA").extract_fitted_coords([str(path)])
    np.testing.assert_allclose(got, want, atol=0.05)
    # The legacy fit against a split reference is wrong: the test is sensitive.
    bad = FeatureExtractor(str(split_top), "name CA", pbc="legacy").extract_fitted_coords(
        [str(path)]
    )
    assert np.abs(bad - want).max() > 5.0


def test_rg_rmsd_reference_stored_split_equals_whole_reference(tmp_path):
    ref_whole = _rod(n=12, spacing=3.8, bend=2.0)
    rng = np.random.default_rng(4)
    frames = [ref_whole + rng.normal(scale=0.3, size=ref_whole.shape) for _ in range(3)]
    frames = [frames[0], _wrap_into_box(frames[1], ORTHO), frames[2]]
    whole_top, path = _write_traj(tmp_path, frames, ORTHO)
    ref_w = tmp_path / "ref_whole.pdb"
    _write_pdb(ref_w, ref_whole, ORTHO)
    ref_s = _split_topology(tmp_path, ref_whole, ORTHO, name="ref_split.pdb")

    fe = FeatureExtractor(str(whole_top), "name CA")
    want = fe.extract_rg_rmsd([str(path)], reference_pdb=str(ref_w))
    got = fe.extract_rg_rmsd([str(path)], reference_pdb=str(ref_s))
    np.testing.assert_allclose(got, want, atol=0.02)
    assert want[:, 1].max() < 2.0  # sane RMSDs for the whole reference
    bad = FeatureExtractor(str(whole_top), "name CA", pbc="legacy").extract_rg_rmsd(
        [str(path)], reference_pdb=str(ref_s)
    )
    assert bad[:, 1].min() > 5.0


# ------------------------------------------- missing sampler_state.pkl


def test_missing_sampler_state_counts_as_legacy(tmp_path, rod_topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _core_config(tmp_path, rod_topology)
    core = _run(cfg, monkeypatch, 1)
    state_files = list((core.outdir / "checkpoints").rglob("sampler_state.pkl"))
    assert state_files
    for f in state_files:
        f.unlink()
    resumed = TrailsMDCore(cfg, resume=True)
    with pytest.raises(ValueError, match="'legacy'"):
        resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    # An explicit legacy config accepts the old-style checkpoint.
    legacy = TrailsMDCore(dict(cfg, adaptive_feature_pbc="legacy"), resume=True)
    legacy.restore_checkpoint(legacy.latest_checkpoint_iteration())
