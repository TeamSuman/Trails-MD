"""Time-lagged pairs must be built within one walker's segment, never across two.

The pooled feature history is a concatenation of per-walker segments whose
lengths are NOT constant: GROMACS writes the t=0 frame (``step//stride + 1``
frames), failed walkers are dropped, and memory pruning removes whole
iterations. Slicing by a constant ``step//stride`` silently stitches the tail of
one trajectory to the head of the next. These tests pin the segment-aware path.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from trails_md.spaces.model import (  # noqa: E402
    AdaptiveSpaceModel,
    _split,
    lagged_pairs,
)


def make_tagged_segments(lengths, n_features=3):
    """Feature = segment_id*1000 + frame, so the source segment is recoverable."""
    blocks = []
    for seg_id, length in enumerate(lengths):
        tag = seg_id * 1000 + np.arange(length, dtype=float)
        blocks.append(np.repeat(tag[:, None], n_features, axis=1))
    return np.vstack(blocks), list(lengths)


def test_pairs_never_cross_segments():
    # three segments of lengths 11, 7, 11; feature = segment_id*1000 + frame
    X, lens = make_tagged_segments([11, 7, 11])
    pairs = lagged_pairs(X, lens, lag=5)
    assert pairs.shape == (len(pairs), 2, X.shape[1])
    assert all(a // 1000 == b // 1000 for a, b in pairs[:, :, 0])
    assert len(pairs) == (11 - 5) + (7 - 5) + (11 - 5)
    # Each pair is (x_t, x_{t+lag}) within the same segment.
    assert np.all(pairs[:, 1, 0] - pairs[:, 0, 0] == 5)


def test_pairs_skip_segments_shorter_than_lag_plus_one():
    X, lens = make_tagged_segments([11, 5, 6])
    pairs = lagged_pairs(X, lens, lag=5)
    # Segment 1 (5 frames) contributes nothing; segment 2 (6 frames) exactly one.
    assert len(pairs) == (11 - 5) + 0 + 1
    assert set((pairs[:, 0, 0] // 1000).astype(int)) == {0, 2}


def test_split_follows_recorded_lengths():
    X, lens = make_tagged_segments([21, 20, 21])
    segs = _split(X, lens)
    assert [len(s) for s in segs] == [21, 20, 21]
    for seg_id, seg in enumerate(segs):
        assert np.all(seg[:, 0] // 1000 == seg_id)


def test_fit_rejects_length_mismatch():
    with pytest.raises(ValueError):
        AdaptiveSpaceModel("tica", lagtime=5).fit(np.zeros((30, 4)), [10, 10])


def _random_walk_segments(lengths, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    blocks = [
        np.cumsum(rng.normal(scale=0.1, size=(n, n_features)), axis=0)
        for n in lengths
    ]
    return np.vstack(blocks).astype(np.float32)


# Third-party chatter from mlcolvar/lightning on the deep-tica path.
@pytest.mark.filterwarnings("ignore:Monitoring the progress:UserWarning")
@pytest.mark.filterwarnings("ignore:The `srun` command is available")
@pytest.mark.parametrize("kind", ["tica", "deep-tica", "tvae", "vampnet", "spib"])
def test_unequal_segments_fit(kind):
    if kind == "deep-tica":
        pytest.importorskip("mlcolvar")
    lengths = [21, 20, 21]
    X = _random_walk_segments(lengths)
    model = AdaptiveSpaceModel(
        kind,
        lagtime=5,
        latent_dim=1,
        epochs=2,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
        deep_tica_hidden_dims=[8],
        spib_n_states=2,
        spib_refine_rounds=1,
    )
    model.fit(X, lengths)
    proj = np.asarray(model.project(X))
    assert proj.shape[0] == len(X)
    assert np.all(np.isfinite(proj))


def test_tica_fit_uses_the_segments():
    """The fitted TICA equals one fitted on the explicit per-walker list."""
    from deeptime.decomposition import TICA

    lengths = [21, 20, 21]
    X = _random_walk_segments(lengths, seed=3)
    model = AdaptiveSpaceModel("tica", lagtime=5, latent_dim=2)
    model.fit(X, lengths)
    scaled = model.scaler.transform(X)

    def projection(trajs):
        return TICA(dim=2, lagtime=5).fit(trajs).fetch_model().transform(scaled)

    got = np.asarray(model.project(X))
    np.testing.assert_allclose(got, projection(_split(scaled, lengths)), atol=1e-8)
    # Sensitivity: treating the pool as one trajectory gives a different model.
    assert not np.allclose(got, projection([scaled]), atol=1e-6)


def test_short_segments_dropped_with_one_warning(caplog):
    lengths = [21, 3, 4, 21]
    X = _random_walk_segments(lengths)
    model = AdaptiveSpaceModel("tica", lagtime=5, latent_dim=1)
    with caplog.at_level(logging.WARNING):
        model.fit(X, lengths)
    warnings = [r for r in caplog.records if "shorter than lagtime" in r.getMessage()]
    assert len(warnings) == 1
    assert "2 of 4" in warnings[0].getMessage()
    assert np.asarray(model.project(X)).shape[0] == len(X)


def test_all_segments_too_short_raises():
    lengths = [3, 4]
    X = _random_walk_segments(lengths)
    with pytest.raises(ValueError, match="lagtime"):
        AdaptiveSpaceModel("tica", lagtime=5, latent_dim=1).fit(X, lengths)


# --------------------------------------------------------------------------- #
# Core: record real per-walker frame counts and use them everywhere.
# --------------------------------------------------------------------------- #

N_ATOMS = 5
STEP, STRIDE = 200, 10  # step // stride = 20; GROMACS writes 21 frames.
GMX_FRAMES = STEP // STRIDE + 1


def _write_topology(path):
    lines = []
    for i in range(N_ATOMS):
        lines.append(
            f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
            f"{3.8 * i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _fake_gromacs_runner(topology, n_frames, results):
    """Stand-in for run_iteration_parallel: writes real XTCs of ``n_frames``.

    ``n_frames``: one count for every walker, or a list with one count per walker
    index (ragged, as real failed/short walkers are)."""
    import MDAnalysis as mda

    counts = list(n_frames) if isinstance(n_frames, (list, tuple)) else [n_frames] * len(results)

    def runner(*, walkers, outdir, iteration, **_):
        outdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(1000 + iteration)
        for idx, ok in enumerate(results):
            if not ok:
                continue
            u = mda.Universe(str(topology))
            base = u.atoms.positions.copy()
            path = outdir / f"iteration_{iteration}_{idx}.xtc"
            with mda.Writer(str(path), n_atoms=N_ATOMS) as w:
                for _ in range(counts[idx]):
                    u.atoms.positions = base + rng.normal(scale=0.5, size=base.shape)
                    w.write(u.atoms)
        return list(results)

    return runner


# The synthetic XTCs carry no time step; SWIG/numpy lines come from importing openmm.
@pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning")
@pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning")
def test_core_records_real_frame_counts(tmp_path, monkeypatch):
    """GROMACS-like walkers (step//stride + 1 frames) plus one failed walker."""
    import trails_md.core as core_mod
    import trails_md.spaces.feature_selection as fs_mod
    from trails_md.core import TrailsMDCore

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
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
        "min_success_fraction": 0.5,
        "feature_selection": {
            "enabled": True,
            "lagtime": 2,
            "cadence": 1,
            "candidate_feature_types": ["distances", "fitted_coords"],
        },
        "outdir": str(tmp_path / "run"),
    }
    core = TrailsMDCore(cfg)

    # Record every per-walker trajectory list the learned-space paths build.
    seen_lengths: list[list[int]] = []
    real_vamp2 = fs_mod.vamp2_score

    def spy_vamp2(trajs, lagtime, **kw):
        seen_lengths.append([len(t) for t in trajs])
        return real_vamp2(trajs, lagtime, **kw)

    monkeypatch.setattr(fs_mod, "vamp2_score", spy_vamp2)

    # The ranking runs (and scores whole walkers) but its winner is pinned, so the
    # feature type never switches and memory is never cleared: this test is about
    # segment bookkeeping, not about which type the ragged data favour.
    real_rank = fs_mod.rank_candidates

    def pinned_rank(candidates, lagtime, *a, **k):
        ranked = real_rank(candidates, lagtime, *a, **k)
        return sorted(ranked, key=lambda r: r[0] != "distances")

    monkeypatch.setattr(fs_mod, "rank_candidates", pinned_rank)

    fit_lengths: list[list[int]] = []
    real_fit = AdaptiveSpaceModel.fit

    def spy_fit(self, features, segment_lengths, **kw):
        fit_lengths.append(list(segment_lengths))
        return real_fit(self, features, segment_lengths, **kw)

    monkeypatch.setattr(AdaptiveSpaceModel, "fit", spy_fit)

    # Ragged counts (1.2.0 item 4.2): uniform 21-frame walkers could not tell real
    # per-walker counts from a hard-coded step//stride + 1. The config says
    # md_engine: openmm, whose expected count is step//stride = 20, while these
    # GROMACS-like walkers write 21 (and fewer): the frame-count check warns (it is
    # a warning without strict_failures) and the core keeps the real counts.
    it0 = [GMX_FRAMES, 99, 13]  # walker 1 fails
    it1 = [17, GMX_FRAMES, 9]
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, it0, [True, False, True]),
    )
    out = core.run_iteration([None, None, None])
    assert core.feature_segment_lengths == [[GMX_FRAMES, 13]]
    assert [len(f) for f in core.feature_memory] == [GMX_FRAMES + 13]

    # Iteration 1: all three survive.
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, it1, [True, True, True]),
    )
    core.run_iteration(out["walkers"])
    assert core.feature_segment_lengths == [[GMX_FRAMES, 13], it1]

    # The model was fitted on the real per-walker segments, never on step//stride.
    assert fit_lengths == [[GMX_FRAMES, 13], [GMX_FRAMES, 13, *it1]]
    # Every VAMP-2 call (feature-type ranking, column selection, CV scoring)
    # saw whole walkers only.
    assert seen_lengths, "VAMP-2 scoring paths were not exercised"
    walkers = {GMX_FRAMES, 13, *it1}  # the real per-walker counts
    assert all(lengths and set(lengths) <= walkers for lengths in seen_lengths), sorted(
        {tuple(x) for x in seen_lengths}
    )
    assert [GMX_FRAMES, 13, *it1] in seen_lengths  # the pooled memory, walker by walker

    # A resume rebuilds the same segment bookkeeping from the stored frame records.
    memory = [np.array(f) for f in core.feature_memory]
    core._restore_feature_memory_from_history()
    assert core.feature_segment_lengths == [[GMX_FRAMES, 13], it1]
    for restored, original in zip(core.feature_memory, memory, strict=True):
        np.testing.assert_allclose(restored, original)

