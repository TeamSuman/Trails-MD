"""Model-health columns and warnings in ``refit_log.tsv`` (1.2.0 items 3.2, 2.3, 2.4, 3.5).

Each refit appends ``n_features, frames_per_feature, score_heldout, n_states,
warm_started, threads_torch, threads_omp, threads_mkl`` after the 1.1 columns and
logs one WARNING line per health problem: an underdetermined linear fit (frames <=
features), a train/held-out score ratio above 5, SPIB collapsed to <= 1 state, a
Deep-TICA top training eigenvalue above 1.5, and thread counts changed by the fit.
The two linear-fit options (``tica_min_frames_per_feature``, ``tica_var_cutoff``)
default to None, which must leave every sampled quantity as in 1.1.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[1]

OLD_COLUMNS = [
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
NEW_COLUMNS = [
    "n_features",
    "frames_per_feature",
    "score_heldout",
    "n_states",
    "warm_started",
    "threads_torch",
    "threads_omp",
    "threads_mkl",
]


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


def _run(core, n):
    walkers = [None] * core.config.spawning.walker
    for _ in range(n):
        walkers = core.run_iteration(walkers)["walkers"]


def _table(outdir):
    lines = (outdir / "refit_log.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    return header, [dict(zip(header, ln.split("\t"), strict=True)) for ln in lines[1:]]


def _health(caplog, text):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and text in r.getMessage()
    ]


def _expected_threads():
    import torch
    from threadpoolctl import threadpool_info

    info = threadpool_info()
    omp = [d["num_threads"] for d in info if d.get("user_api") == "openmp"]
    mkl = [d["num_threads"] for d in info if d.get("internal_api") == "mkl"]
    return {
        "threads_torch": str(torch.get_num_threads()),
        "threads_omp": str(min(omp)) if omp else "NA",
        "threads_mkl": str(min(mkl)) if mkl else "NA",
    }


def _random_walk(n_frames, n_features, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((n_frames, n_features)), axis=0)


def _write_one_refit(tmp_path, topology, x, lengths, space_mode="tica", **model):
    """Fit ``x`` and write its refit_log row through the core's own writer."""
    from trails_md.core import TrailsMDCore
    from trails_md.spaces import AdaptiveSpaceModel

    cfg = _config(
        tmp_path,
        topology,
        space_mode=space_mode,
        adaptive_model={"lagtime": 2, "latent_dim": 2, **model},
    )
    core = TrailsMDCore(cfg)
    core.space_model = AdaptiveSpaceModel(**core._adaptive_model_kwargs())
    core.space_model.fit(x, lengths)
    points = core.space_model.project(x)
    refit = {
        "fit_features": x,
        "fit_lengths": list(lengths),
        "fit_seconds": 0.0,
        "overlap_ref": [],
        "old_ref_projection": None,
    }
    core._write_refit_diagnostics(refit, points)
    return core


# --------------------------------------------------------------------- columns


@pytest.mark.parametrize("space_mode", ["tica", "pca"])
def test_refit_log_new_columns_appended(tmp_path, topology, monkeypatch, space_mode):
    from trails_md.core import TrailsMDCore
    from trails_md.spaces.diagnostics import REFIT_LOG_COLUMNS

    assert list(REFIT_LOG_COLUMNS) == OLD_COLUMNS + NEW_COLUMNS
    cfg = _config(tmp_path, topology, space_mode=space_mode, retrain_freq=2)
    _use_runner(monkeypatch, _runner(topology, [21, 13, 17]))
    core = TrailsMDCore(cfg)
    _run(core, 4)

    header, rows = _table(core.outdir)
    assert header == OLD_COLUMNS + NEW_COLUMNS
    assert [int(r["iteration"]) for r in rows] == [0, 2]
    threads = _expected_threads()
    for row in rows:
        n_frames = int(row["n_frames"])
        assert int(row["n_features"]) == 10  # 5 atoms -> 10 pair distances
        assert float(row["frames_per_feature"]) == pytest.approx(n_frames / 10)
        heldout = float(row["score_heldout"])
        assert np.isfinite(heldout)
        if space_mode == "pca":
            assert 0.0 < heldout <= 1.0 + 1e-9
        assert row["n_states"] == "NA"
        assert row["warm_started"] == "NA"  # linear methods have no warm start
        for key, value in threads.items():
            assert row[key] == value, (key, row[key], value)


def test_single_segment_heldout_is_na(tmp_path, topology):
    core = _write_one_refit(tmp_path, topology, _random_walk(200, 6), [200])
    _, rows = _table(core.outdir)
    assert rows[0]["score_heldout"] == "NA"
    assert rows[0]["n_features"] == "6"


@pytest.mark.parametrize("space_mode", ["tica", "pca"])
def test_heldout_score_fits_oldest_80_percent_scores_newest(space_mode):
    """score_heldout: a separate model on the oldest segments (~80 % of frames,
    split at a segment boundary, never shuffled) scored on the newest ones."""
    from deeptime.decomposition import TICA
    from sklearn.decomposition import PCA

    from trails_md.spaces import AdaptiveSpaceModel
    from trails_md.spaces.feature_selection import vamp2_score
    from trails_md.spaces.scalers import TrajectoryScaler

    rng = np.random.default_rng(3)
    # Old segments are slow walks, the newest two are white noise: the score of a
    # model trained on the old part differs strongly between the two halves.
    old = [np.cumsum(rng.standard_normal((60, 5)), axis=0) for _ in range(8)]
    new = [rng.standard_normal((60, 5)) for _ in range(2)]
    x = np.vstack(old + new)
    lengths = [60] * 10
    model = AdaptiveSpaceModel(space_mode=space_mode, lagtime=2, latent_dim=2)
    model.fit(x, lengths)
    got = model.fit_diagnostics(x, lengths)["score_heldout"]

    train, held = np.vstack(old), new
    scaler = TrajectoryScaler("minmax")
    scaler.fit(train)
    if space_mode == "tica":
        tica = TICA(dim=2, lagtime=2).fit([scaler.transform(s) for s in old])
        tica = tica.fetch_model()
        latent = [tica.transform(scaler.transform(s)) for s in held]
        want = vamp2_score(latent, 2)
    else:
        pca = PCA(n_components=2).fit(scaler.transform(train))
        h = scaler.transform(np.vstack(held))
        h = h - h.mean(axis=0)
        want = float(np.sum((h @ pca.components_.T) ** 2) / np.sum(h**2))
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)
    # And it is not the same number with the halves swapped.
    swapped = AdaptiveSpaceModel(space_mode=space_mode, lagtime=2, latent_dim=2)
    xs = np.vstack(new + old)
    swapped.fit(xs, lengths)
    assert swapped.fit_diagnostics(xs, lengths)["score_heldout"] != pytest.approx(got)


def test_heldout_diagnostic_consumes_no_rng(monkeypatch):
    """The held-out fit runs in a saved-and-restored RNG context."""
    import random

    import torch

    from trails_md.spaces import AdaptiveSpaceModel

    x = _random_walk(600, 40)
    lengths = [60] * 10
    model = AdaptiveSpaceModel(space_mode="pca", lagtime=2, latent_dim=2)
    model.fit(x, lengths)

    # A diagnostic fit that draws from every global stream must leave them as found.
    import sklearn.decomposition

    real_pca = sklearn.decomposition.PCA

    class DrawingPCA(real_pca):
        def fit(self, *a, **k):
            random.random()
            np.random.random()
            torch.rand(1)
            return super().fit(*a, **k)

    monkeypatch.setattr(sklearn.decomposition, "PCA", DrawingPCA)
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    expect = (random.random(), np.random.random(), float(torch.rand(1)))
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    info = model.fit_diagnostics(x, lengths)
    assert info["score_heldout"] is not None
    assert (random.random(), np.random.random(), float(torch.rand(1))) == expect


# -------------------------------------------------------------------- warnings


def test_warning_underdetermined_tica(tmp_path, topology, caplog):
    # White noise: every TICA direction an underdetermined fit finds is spurious.
    x = np.random.default_rng(0).standard_normal((1000, 2000))
    with caplog.at_level(logging.INFO):
        core = _write_one_refit(tmp_path, topology, x, [100] * 10)
    lines = _health(caplog, "underdetermined")
    assert len(lines) == 1, lines
    assert "1000 frames" in lines[0] and "2000 features" in lines[0], lines[0]
    assert "tica" in lines[0] and core.outdir.name in lines[0]
    _, rows = _table(core.outdir)
    assert rows[0]["n_features"] == "2000"
    assert float(rows[0]["frames_per_feature"]) == pytest.approx(0.5)
    # Train VAMP-2 of an underdetermined TICA is near its maximum (2) and the
    # newest frames see almost none of it: the ratio warning fires too.
    score, heldout = float(rows[0]["score"]), float(rows[0]["score_heldout"])
    assert score > 5 * heldout, (score, heldout)
    ratio = _health(caplog, "held-out")
    assert len(ratio) == 1 and "vamp2_latent" in ratio[0], ratio


def test_warning_underdetermined_tica_counts_lagged_pairs(tmp_path, topology, caplog):
    """Item 2.3's own case: refit 0 of the AdK tica_seg500 pilot had 16 segments of
    101 frames (1,616 frames > 1,598 features) but at lag 20 only 1,296 pairs."""
    x = np.random.default_rng(1).standard_normal((16 * 101, 1598))
    with caplog.at_level(logging.INFO):
        core = _write_one_refit(tmp_path, topology, x, [101] * 16, lagtime=20)
    assert core.space_model.last_fit_info["n_pairs"] == 1296
    lines = _health(caplog, "underdetermined")
    assert len(lines) == 1, lines
    assert "1296 lagged pairs" in lines[0] and "lag 20" in lines[0], lines[0]
    assert "1616 frames" in lines[0] and "1598 features" in lines[0], lines[0]
    _, rows = _table(core.outdir)
    # frames_per_feature keeps its meaning (frames, not pairs); no n_pairs column.
    assert float(rows[0]["frames_per_feature"]) == pytest.approx(1616 / 1598)
    assert "n_pairs" not in rows[0]


def test_no_health_warning_for_a_determined_fit(tmp_path, topology, caplog):
    rng = np.random.default_rng(5)
    # Ten copies of one slow two-state-like process plus noise: well determined
    # and the same dynamics in the old and new segments.
    t = np.arange(1000)
    slow = np.sign(np.sin(2 * np.pi * t / 97.0))[:, None]
    x = slow @ rng.standard_normal((1, 10)) + 0.3 * rng.standard_normal((1000, 10))
    with caplog.at_level(logging.INFO):
        core = _write_one_refit(tmp_path, topology, x, [100] * 10)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert not any("refit 0" in w for w in warnings), warnings
    _, rows = _table(core.outdir)
    assert float(rows[0]["frames_per_feature"]) == pytest.approx(100.0)


def test_spib_single_state_warning(tmp_path, topology, monkeypatch, caplog):
    import trails_md.spaces.spib as spib_mod
    from trails_md.core import TrailsMDCore

    real = spib_mod.train_spib
    final = {"n": 3}

    def train(*args, **kwargs):  # the real fit; only the reported state count is set
        encoder, info = real(*args, **kwargs)
        return encoder, dict(info, n_states_final=final["n"])

    monkeypatch.setattr(spib_mod, "train_spib", train)
    cfg = _config(
        tmp_path,
        topology,
        space_mode="spib",
        retrain_freq=1,
        adaptive_model={
            "lagtime": 2,
            "latent_dim": 2,
            "epochs": 2,
            "encoder_hidden_dims": [8],
            "spib_n_states": 3,
            "spib_refine_rounds": 1,
        },
    )
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.INFO):
        _run(core, 1)
        assert not _health(caplog, "n_states")
        final["n"] = 1
        _run(core, 1)
    lines = _health(caplog, "n_states")
    assert len(lines) == 1 and "refit 1" in lines[0] and "spib" in lines[0], lines
    _, rows = _table(core.outdir)
    assert [r["n_states"] for r in rows] == ["3", "1"]
    assert rows[0]["warm_started"] == rows[1]["warm_started"] == "0"  # warm_start off
    assert rows[1]["score_heldout"] == "NA"  # no validation split in SPIB


def test_warm_started_flag(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore

    cfg = _config(
        tmp_path,
        topology,
        space_mode="vampnet",
        retrain_freq=1,
        adaptive_model={
            "lagtime": 2,
            "latent_dim": 2,
            "epochs": 2,
            "encoder_hidden_dims": [8],
            "warm_start": True,
        },
    )
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    _run(core, 2)
    _, rows = _table(core.outdir)
    assert [r["warm_started"] for r in rows] == ["0", "1"]


def test_deep_tica_eigenvalues_logged_and_warned(tmp_path, topology, monkeypatch, caplog):
    pytest.importorskip("mlcolvar")
    pytest.importorskip("lightning")
    from trails_md.core import TrailsMDCore
    from trails_md.spaces import AdaptiveSpaceModel

    cfg = _config(
        tmp_path,
        topology,
        space_mode="deep-tica",
        retrain_freq=1,
        adaptive_model={
            "lagtime": 2,
            "latent_dim": 2,
            "epochs": 3,
            "deep_tica_hidden_dims": [8],
        },
    )
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.INFO):
        _run(core, 1)
    info = core.space_model.last_fit_info
    train, valid = info["train_eigvals"], info["valid_eigvals"]
    assert len(train) == len(valid) == 2
    _, rows = _table(core.outdir)
    # score_heldout of deep-tica: the trainer's own validation split, sum of the
    # squared validation eigenvalues (= -valid_loss).
    assert float(rows[0]["score_heldout"]) == pytest.approx(
        sum(v * v for v in valid), rel=1e-6
    )
    assert rows[0]["warm_started"] == "0"
    logged = [r.getMessage() for r in caplog.records if "eigenvalues" in r.getMessage()]
    assert any("train" in m and "validation" in m for m in logged), logged
    if max(train) <= 1.5:
        assert not _health(caplog, "top eigenvalue")

    # An overfitted fit (top training eigenvalue above 1.5) is flagged once.
    real_fit = AdaptiveSpaceModel.fit

    def fit(self, *a, **k):
        out = real_fit(self, *a, **k)
        self.last_fit_info["train_eigvals"] = [10.5, 0.9]
        return out

    monkeypatch.setattr(AdaptiveSpaceModel, "fit", fit)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _run(core, 1)
    lines = _health(caplog, "top eigenvalue")
    assert len(lines) == 1 and "10.5" in lines[0] and "deep-tica" in lines[0], lines


def test_health_warning_rules():
    from trails_md.spaces.diagnostics import health_warnings

    base = {
        "n_frames": 100,
        "n_features": 10,
        "score_name": "vamp2_latent",
        "score": 1.0,
        "score_heldout": 0.5,
        "n_states": None,
    }
    assert health_warnings(base, "tica") == []
    assert len(health_warnings(dict(base, n_frames=10), "tica")) == 1  # frames == features
    assert len(health_warnings(dict(base, n_frames=10), "pca")) == 1
    assert health_warnings(dict(base, n_frames=11), "tica") == []
    assert health_warnings(dict(base, n_frames=10), "vampnet") == []  # not linear
    # tica counts the lagged pairs of its fit when known; pca keeps frames.
    pilot = dict(base, n_frames=1616, n_features=1598, n_pairs=1296, lagtime=20)
    assert len(health_warnings(pilot, "tica")) == 1
    assert health_warnings(dict(pilot, n_pairs=1599), "tica") == []
    assert len(health_warnings(dict(pilot, n_pairs=1598), "tica")) == 1
    assert health_warnings(pilot, "pca") == []  # 1616 frames > 1598 features
    assert len(health_warnings(dict(base, score_heldout=0.19), "tica")) == 1  # 5.26 > 5
    assert health_warnings(dict(base, score_heldout=0.2), "tica") == []  # exactly 5
    assert len(health_warnings(dict(base, score_heldout=0.0), "tica")) == 1
    assert health_warnings(dict(base, score_heldout=None), "tica") == []
    assert len(health_warnings(dict(base, n_states=1), "spib")) == 1
    assert health_warnings(dict(base, n_states=2), "spib") == []
    assert len(health_warnings(base, "deep-tica", train_eigvals=[1.51, 0.2])) == 1
    assert health_warnings(base, "deep-tica", train_eigvals=[1.5, 0.2]) == []


# --------------------------------------------------------------------- threads


def test_refit_log_records_threads(tmp_path, topology, monkeypatch, caplog):
    from trails_md.core import TrailsMDCore

    before = _expected_threads()
    cfg = _config(tmp_path, topology, retrain_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.INFO):
        _run(core, 2)
    after = _expected_threads()
    _, rows = _table(core.outdir)
    for row in rows:
        for key in before:
            assert row[key] == after[key] == before[key], (key, row[key], after, before)
    assert not _health(caplog, "thread counts changed")


def test_thread_change_by_a_fit_is_recorded_after_it_and_warned(
    tmp_path, topology, monkeypatch, caplog
):
    import torch

    from trails_md.core import TrailsMDCore
    from trails_md.spaces import AdaptiveSpaceModel

    real_fit = AdaptiveSpaceModel.fit
    original = torch.get_num_threads()
    target = 1 if original != 1 else 2

    def faulty_fit(self, *a, **k):  # the 7c fault class: a fit leaves torch at 1
        out = real_fit(self, *a, **k)
        torch.set_num_threads(target)
        return out

    monkeypatch.setattr(AdaptiveSpaceModel, "fit", faulty_fit)
    cfg = _config(tmp_path, topology, retrain_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    try:
        with caplog.at_level(logging.INFO):
            _run(core, 1)
    finally:
        torch.set_num_threads(original)
    _, rows = _table(core.outdir)
    assert rows[0]["threads_torch"] == str(target)
    lines = _health(caplog, "thread counts changed")
    assert len(lines) == 1 and f"torch {original} -> {target}" in lines[0], lines


# --------------------------------------------------------------------- options


def test_options_default_none_and_in_template():
    from trails_md.config import AdaptiveModelConfig
    from trails_md.templates import DEFAULT_TEMPLATE

    cfg = AdaptiveModelConfig()
    assert cfg.tica_min_frames_per_feature is None
    assert cfg.tica_var_cutoff is None
    for key in ("tica_min_frames_per_feature", "tica_var_cutoff"):
        assert key in DEFAULT_TEMPLATE
        assert key in (ROOT / "examples" / "template.yaml").read_text()
    with pytest.raises(ValueError):
        AdaptiveModelConfig(tica_var_cutoff=0.0)
    with pytest.raises(ValueError):
        AdaptiveModelConfig(tica_var_cutoff=1.5)
    with pytest.raises(ValueError):
        AdaptiveModelConfig(tica_min_frames_per_feature=0)
    with pytest.raises(ValueError):
        AdaptiveModelConfig(tica_not_an_option=1)  # strict config kept


def test_options_off_call_deeptime_exactly_as_before(monkeypatch):
    import deeptime.decomposition

    from trails_md.spaces import AdaptiveSpaceModel

    seen = []
    real = deeptime.decomposition.TICA

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(deeptime.decomposition, "TICA", spy)
    x = _random_walk(300, 8)
    m = AdaptiveSpaceModel(
        space_mode="tica", lagtime=2, latent_dim=2,
        tica_min_frames_per_feature=None, tica_var_cutoff=None,
    )
    m.fit(x, [100, 100, 100])
    # The model's own fit: the 1.1 call (the held-out diagnostic runs only from
    # fit_diagnostics, after the model is fitted).
    assert seen == [((), {"dim": 2, "lagtime": 2})]


def test_options_off_keep_golden(tmp_path):
    """The golden density+tica record, with both options written out as None."""
    from tests.test_equivalence_golden import (
        RECORDER,
        _golden,
        compare,
        domain_mismatch,
        missing_columns,
    )

    golden = _golden()
    mismatch = domain_mismatch(golden["header"])
    if mismatch:
        pytest.skip("outside the golden's validity domain: " + "; ".join(mismatch))
    wrapper = tmp_path / "record_with_options.py"
    wrapper.write_text(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('record_golden', {str(RECORDER)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['record_golden'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "mod.CONFIGS['density_tica']['adaptive_model'].update(\n"
        "    tica_min_frames_per_feature=None, tica_var_cutoff=None)\n"
        "sys.exit(mod.main(sys.argv[1:]))\n"
    )
    out = tmp_path / "record.json"
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="0",
    )
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH")) if p)
    proc = subprocess.run(
        [sys.executable, str(wrapper), "--out", str(out), "--configs", "density_tica",
         "--workdir", str(tmp_path / "work")],
        env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=3600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    new = json.loads(out.read_text())
    assert new["configs"]["density_tica"]["config"]["adaptive_model"]["tica_var_cutoff"] is None
    expected = golden["configs"]["density_tica"]
    got = new["configs"]["density_tica"]
    diffs = compare(expected, got, "density_tica") + missing_columns(expected, got)
    assert not diffs, "\n".join(diffs[:40])


def test_tica_var_cutoff_regularises_whitening():
    """tica_var_cutoff keeps the C0 directions holding that fraction of the variance
    (deeptime's C0 eigenvalue cutoff ``epsilon``); the latent dimension is kept."""
    from deeptime.decomposition import TICA

    from trails_md.spaces import AdaptiveSpaceModel

    x = _random_walk(400, 300, seed=2)
    lengths = [100] * 4
    m = AdaptiveSpaceModel(space_mode="tica", lagtime=2, latent_dim=2, tica_var_cutoff=0.9)
    m.fit(x, lengths)
    assert m.project(x).shape == (400, 2)
    # The rank kept equals the number of C0 eigen-directions needed for 90 %.
    scaled = m.scaler.transform(x)
    segs = [scaled[i * 100 : (i + 1) * 100] for i in range(4)]
    from deeptime.util.types import to_dataset

    pairs = to_dataset(segs, lagtime=2)[:]  # deeptime's own timeseries path
    cov = TICA.covariance_estimator(lagtime=2).partial_fit(pairs).fetch_model()
    ev = np.sort(np.linalg.eigvalsh(cov.cov_00))[::-1]
    k = max(2, int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1))  # >= latent_dim
    assert m.model.fetch_model().whitening_rank_0 == k
    unreg = AdaptiveSpaceModel(space_mode="tica", lagtime=2, latent_dim=2)
    unreg.fit(x, lengths)
    assert unreg.model.fetch_model().whitening_rank_0 > k


def test_tica_min_frames_per_feature_delays_first_fit(tmp_path, topology, monkeypatch, caplog):
    from trails_md.core import TrailsMDCore

    # For TICA the option counts lagged pairs per feature: 10 features x 9.5 = 95
    # pairs. Per iteration (aggregated): 51 frames, 45 pairs at lag 2 (19+11+15).
    # Iteration 1 has 102 frames >= 95 but only 90 pairs < 95: still delayed.
    cfg = _config(
        tmp_path,
        topology,
        retrain_freq=5,
        adaptive_model={"lagtime": 2, "latent_dim": 2, "tica_min_frames_per_feature": 9.5},
    )
    _use_runner(monkeypatch, _runner(topology, [21, 13, 17]))
    core = TrailsMDCore(cfg)
    with caplog.at_level(logging.INFO):
        _run(core, 4)
    _, rows = _table(core.outdir)
    # Iterations 0, 1: interim PCA map; iteration 2 (135 pairs): the first TICA fit
    # although retrain_freq is 5; iteration 3: no refit (schedule).
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2]
    assert [r["score_name"] for r in rows] == [
        "explained_variance_ratio_sum",
        "explained_variance_ratio_sum",
        "vamp2_latent",
    ]
    delayed = [r.getMessage() for r in caplog.records if "delayed" in r.getMessage()]
    assert len(delayed) == 2 and "90 lagged pairs" in delayed[1], delayed
    assert core.space_model.model.__class__.__name__ == "TICA"
    assert np.asarray(core.history[3]["projection"]).shape[1] == 2


# ---------------------------------------------------------- old-format files


def test_resume_keeps_a_1_1_refit_log(tmp_path, topology, monkeypatch):
    """A refit_log.tsv written by 1.1 (9 columns) is kept on restore, and rows
    appended to it keep the 1.1 layout (as output.log does)."""
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, checkpoint_freq=2, retrain_freq=1)
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    _run(core, 4)
    log = core.outdir / "refit_log.tsv"
    old = [ln.split("\t")[:9] for ln in log.read_text().splitlines()]
    log.write_text("\n".join("\t".join(f) for f in old) + "\n")

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(2)
    header, rows = _table(core.outdir)
    assert header == OLD_COLUMNS
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2]
    _run(resumed, 1)
    header, rows = _table(core.outdir)
    assert header == OLD_COLUMNS
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2, 3]
