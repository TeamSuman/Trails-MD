"""``space_mode: random``: a fixed Gaussian projection, the null arm of the benchmark.

The matrix is drawn once from the seed at the first fit and the min-max scaler is
frozen at that fit; later "refits" are no-ops. So the map from features to the
2-D latent never changes during a run, and the overlap of consecutive latent
spaces in ``refit_log.tsv`` must be 1.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_phase2_resume import _config, _runner, _use_runner  # noqa: E402
from tests.test_refit_log import _refit_rows  # noqa: E402
from tests.test_segment_lengths import _write_topology  # noqa: E402
from trails_md.spaces.model import AdaptiveSpaceModel  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


def _data(seed, n=120, d=12, scale=1.0):
    return np.random.default_rng(seed).normal(scale=scale, size=(n, d))


def test_random_projection_is_fixed():
    frames = _data(99, n=40)
    a, b = _data(1), _data(2, scale=3.0)  # different data, different ranges

    m = AdaptiveSpaceModel(space_mode="random", seed=7, latent_dim=2)
    m.fit(a, [60, 60])
    first = m.project(frames)
    assert first.shape == (40, 2)
    matrix = m.random_matrix.copy()
    m.fit(b, [120])  # a later "refit": must change nothing
    np.testing.assert_array_equal(m.project(frames), first)
    np.testing.assert_array_equal(m.random_matrix, matrix)
    assert m.random_matrix.shape == (12, 2)

    # The matrix depends on the seed only; the scaler on the first fit's data.
    same_seed = AdaptiveSpaceModel(space_mode="random", seed=7, latent_dim=2)
    same_seed.fit(a, [120])
    np.testing.assert_array_equal(same_seed.project(frames), first)

    other_seed = AdaptiveSpaceModel(space_mode="random", seed=8, latent_dim=2)
    other_seed.fit(a, [120])
    assert not np.allclose(other_seed.project(frames), first)


def test_random_projection_refuses_feature_count_change():
    m = AdaptiveSpaceModel(space_mode="random", seed=7)
    m.fit(_data(1), [120])
    with pytest.raises(ValueError, match="random"):
        m.fit(_data(1, d=11), [120])


def test_random_projection_refit_log_overlap_is_one(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, space_mode="random", retrain_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    walkers = [None] * 3
    for _ in range(4):
        walkers = core.run_iteration(walkers)["walkers"]

    rows = _refit_rows(core.outdir)
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2, 3]
    # Later refits are no-ops: no new space version, the history keeps its map.
    assert core.adaptive_space_version == 1
    assert {e["space_version"] for e in core.history.values()} == {1}
    assert rows[0]["overlap_prev"] == "nan"
    for row in rows[1:]:
        assert abs(float(row["overlap_prev"]) - 1.0) < 1e-6, row
    assert all(r["score_name"] == "vamp2_latent" for r in rows)
    for k in range(4):
        sal = np.load(core.outdir / f"refit_{k}_saliency.npz")
        assert str(sal["kind"]) == "loading"
        assert sal["indices"].shape == (2, 10)  # 5 atoms -> 10 distances < 50


def test_random_projection_resume_is_identical(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, space_mode="random", checkpoint_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    walkers = [None] * 3
    for _ in range(3):
        walkers = core.run_iteration(walkers)["walkers"]
    frames = np.asarray(core.history[0]["features"], dtype=float)
    before = core.space_model.project(frames)

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    np.testing.assert_array_equal(resumed.space_model.project(frames), before)
    np.testing.assert_array_equal(
        resumed.space_model.random_matrix, core.space_model.random_matrix
    )
    # The resumed run's next "refit" is still a no-op on the frozen map.
    resumed.run_iteration([None] * 3)
    np.testing.assert_array_equal(resumed.space_model.project(frames), before)
    rows = _refit_rows(resumed.outdir)
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2, 3]
    assert abs(float(rows[-1]["overlap_prev"]) - 1.0) < 1e-6
