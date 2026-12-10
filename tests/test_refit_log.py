"""Per-refit diagnostics: ``<outdir>/refit_log.tsv`` and ``refit_<k>_saliency.npz``.

One row per refit of a learned space: ``iteration, n_frames, fit_seconds,
score_name, score, loss_final, overlap_prev, grid_min, grid_max`` (then the 1.2.0
health columns, tested in test_refit_health.py). ``overlap_prev``
is the mean canonical correlation between the previous and the new latent
projection of the frames that existed at the previous refit; NaN at the first
refit. On resume, rows newer than the restored checkpoint are dropped (they are
re-run), mirroring output.log.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_phase2_resume import _config, _runner, _use_runner  # noqa: E402
from tests.test_segment_lengths import _write_topology  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]

COLUMNS = [
    "iteration",
    "n_frames",
    "fit_seconds",
    "score_name",
    "score",
    "loss_final",
    "overlap_prev",
    "grid_min",
    "grid_max",
]


def _refit_rows(outdir):
    from trails_md.spaces.diagnostics import REFIT_LOG_COLUMNS

    lines = (outdir / "refit_log.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    # The 1.1 columns first, in order; 1.2.0 appends its health columns.
    assert header[: len(COLUMNS)] == COLUMNS
    assert header == list(REFIT_LOG_COLUMNS)
    return [dict(zip(header, ln.split("\t"), strict=True)) for ln in lines[1:]]


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


def _run(core, n):
    walkers = [None] * core.config.spawning.walker
    for _ in range(n):
        walkers = core.run_iteration(walkers)["walkers"]


def test_refit_log_row_per_refit(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, retrain_freq=2)  # tica
    _use_runner(monkeypatch, _runner(topology, [21, 13, 17]))
    core = TrailsMDCore(cfg)
    _run(core, 6)

    rows = _refit_rows(core.outdir)
    assert [int(r["iteration"]) for r in rows] == [0, 2, 4]
    # Fit on the aggregated memory: 51 frames per iteration.
    assert [int(r["n_frames"]) for r in rows] == [51, 153, 255]
    for row in rows:
        assert float(row["fit_seconds"]) >= 0
        assert row["score_name"] == "vamp2_latent"
        assert np.isfinite(float(row["score"]))
        assert row["loss_final"] == "NA"  # tica has no iterative loss
        lo = [float(x) for x in row["grid_min"].split(",")]
        hi = [float(x) for x in row["grid_max"].split(",")]
        assert len(lo) == len(hi) == 2 and all(a < b for a, b in zip(lo, hi))
    for row in rows[1:]:
        assert 0.0 <= float(row["overlap_prev"]) <= 1.0 + 1e-9

    # Grid bounds are those of the cumulative projection the spawner binned at the
    # refit: iterations 0..4 in the map fitted at 4 (no refit after 4, so the
    # stored projections of 0..4 are still in that map).
    pool = np.vstack([np.asarray(core.history[k]["projection"]) for k in range(5)])
    np.testing.assert_allclose(
        [float(x) for x in rows[-1]["grid_min"].split(",")], pool.min(axis=0), rtol=1e-6
    )
    np.testing.assert_allclose(
        [float(x) for x in rows[-1]["grid_max"].split(",")], pool.max(axis=0), rtol=1e-6
    )

    for k in (0, 2, 4):
        sal = np.load(core.outdir / f"refit_{k}_saliency.npz")
        assert str(sal["kind"]) == "loading"
        assert sal["indices"].shape == sal["values"].shape == (2, 10)
        assert int(sal["iteration"]) == k
        # Sorted by decreasing magnitude per latent coordinate, distinct features.
        for c in range(2):
            v = sal["values"][c]
            assert np.all(np.diff(np.abs(v)) <= 1e-12)
            assert len(set(sal["indices"][c].tolist())) == 10
    assert not (core.outdir / "refit_1_saliency.npz").exists()


def test_overlap_prev_first_refit_is_nan(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, space_mode="pca", retrain_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    _run(core, 2)
    rows = _refit_rows(core.outdir)
    assert len(rows) == 2
    assert np.isnan(float(rows[0]["overlap_prev"]))
    assert np.isfinite(float(rows[1]["overlap_prev"]))
    assert rows[0]["score_name"] == "explained_variance_ratio_sum"
    assert 0 < float(rows[0]["score"]) <= 1


def test_refit_log_truncated_on_restore(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=2, checkpoint_keep=2)
    _use_runner(monkeypatch, _runner(topology, [21, 13, 17]))
    core = TrailsMDCore(cfg)
    _run(core, 6)
    assert [int(r["iteration"]) for r in _refit_rows(core.outdir)] == list(range(6))

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())  # iter_4
    assert [int(r["iteration"]) for r in _refit_rows(core.outdir)] == list(range(5))
    _run(resumed, 2)
    rows = _refit_rows(core.outdir)
    assert [int(r["iteration"]) for r in rows] == list(range(7))  # no duplicate 5
    # The reference set of the first refit after resume is the restored one.
    assert np.isfinite(float(rows[5]["overlap_prev"]))


def test_mean_canonical_correlation():
    from trails_md.spaces.diagnostics import mean_canonical_correlation

    rng = np.random.default_rng(0)
    a = rng.normal(size=(2000, 2))
    # Invariant to any invertible linear map and a shift of either space.
    b = a @ np.array([[2.0, 1.0], [-0.5, 3.0]]) + 7.0
    assert abs(mean_canonical_correlation(a, b) - 1.0) < 1e-9
    assert abs(mean_canonical_correlation(a, a) - 1.0) < 1e-12
    assert mean_canonical_correlation(a, rng.normal(size=(2000, 2))) < 0.1
    # One shared direction out of two: mean of (1, ~0).
    c = np.column_stack([a[:, 0], rng.normal(size=2000)])
    assert abs(mean_canonical_correlation(a, c) - 0.5) < 0.05
    # A collapsed (rank-1) space counts its missing direction as 0.
    d = np.column_stack([a[:, 0], 2 * a[:, 0]])
    assert abs(mean_canonical_correlation(a, d) - 0.5) < 1e-9


def test_reference_rows_are_even_and_capped():
    from trails_md.spaces.diagnostics import even_subsample

    idx = even_subsample(100_000, 20_000)
    assert len(idx) == 20_000 and idx[0] == 0 and idx[-1] == 99_999
    assert np.all(np.diff(idx) > 0)
    np.testing.assert_array_equal(even_subsample(7, 20_000), np.arange(7))


def test_deep_method_saliency_is_gradient(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(
        tmp_path,
        topology,
        space_mode="vampnet",
        adaptive_model={"lagtime": 2, "latent_dim": 2, "epochs": 2, "encoder_hidden_dims": [8]},
    )
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    _run(core, 2)
    rows = _refit_rows(core.outdir)
    assert [r["score_name"] for r in rows] == ["vamp2_latent", "vamp2_latent"]
    assert all(np.isfinite(float(r["loss_final"])) for r in rows)
    sal = np.load(core.outdir / "refit_1_saliency.npz")
    assert str(sal["kind"]) == "mean_abs_grad"
    assert np.all(sal["values"] >= 0)


def test_refit_log_torn_row_dropped_on_restore(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    _run(core, 3)
    log = core.outdir / "refit_log.tsv"
    # A kill mid-write leaves a partial last line (no newline, too few fields).
    with log.open("a") as handle:
        handle.write("2\t153\t0.1")
    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(2)
    assert [int(r["iteration"]) for r in _refit_rows(core.outdir)] == [0, 1, 2]
    _run(resumed, 1)
    assert [int(r["iteration"]) for r in _refit_rows(core.outdir)] == [0, 1, 2, 3]


def test_grid_bounds_follow_history_window(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, retrain_freq=1)
    cfg["spawning"] = dict(cfg["spawning"], history_window=0)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    _run(core, 3)
    row = _refit_rows(core.outdir)[-1]
    current = np.asarray(core.history[2]["projection"])  # window 0: current only
    np.testing.assert_allclose(
        [float(x) for x in row["grid_min"].split(",")], current.min(axis=0), rtol=1e-6
    )
    np.testing.assert_allclose(
        [float(x) for x in row["grid_max"].split(",")], current.max(axis=0), rtol=1e-6
    )


def test_deep_tica_loss_final_is_finite():
    pytest.importorskip("mlcolvar")
    pytest.importorskip("lightning")
    from trails_md.spaces.model import AdaptiveSpaceModel

    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(150, 6)), axis=0)
    m = AdaptiveSpaceModel(
        space_mode="deep-tica", lagtime=2, latent_dim=2, epochs=2,
        deep_tica_hidden_dims=[8], seed=0,
    )
    m.fit(x, [50, 50, 50])
    assert "loss_final" in m.last_fit_info, "Lightning loss key not found"
    info = m.fit_diagnostics(x, [50, 50, 50])
    assert np.isfinite(info["loss_final"])
    assert info["score_name"] == "vamp2_latent"
    sal = m.saliency(x)
    assert sal["kind"] == "mean_abs_grad" and sal["indices"].shape == (2, 6)
