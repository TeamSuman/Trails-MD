"""Refit-side cost (1.2.0 items 1.6, 1.7, 1.8).

* History re-projection after a refit: with the default ``projection_dtype:
  float64`` it is deliberately unbatched (one float64 call per entry, never stacked
  across entries), so every entry's projection is bit for bit the 1.1 projection,
  for linear and deep models; ``float32`` projects in bounded chunks within each
  entry.
* ``spib_kmeans_threads`` (default 1: the 1.1 single-threaded k-means, unchanged);
  above 1 the thread counts of the process are restored afterwards.
* The fit-pool cap (``max_adaptive_memory_frames``) bounds the frames a TVAE or
  MaxEnt (vampnet + state network) refit is fitted on.
* ``refit_heldout_every`` thins the held-out diagnostic fit of pca / tica.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_phase2_resume import _config, _runner, _use_runner  # noqa: E402
from tests.test_segment_lengths import GMX_FRAMES, _write_topology  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]

N_FEATURES = 24
SELECTED = np.arange(0, N_FEATURES, 2)  # 12 columns after feature selection
LENGTHS = [50, 7, 130, 64, 1, 99, 3]  # float32 chunks: split, exact fit, partial


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


def _core_with_history(tmp_path, topology, mode, **extra):
    """A core whose fitted model and history are set directly (no MD)."""
    from trails_md.core import TrailsMDCore
    from trails_md.spaces import AdaptiveSpaceModel

    core = TrailsMDCore(_config(tmp_path, topology, space_mode=mode, **extra))
    core.feature_selection_indices = SELECTED
    rng = np.random.default_rng(3)
    fit_x = rng.normal(size=(400, N_FEATURES)).astype(np.float32)
    kwargs = core._adaptive_model_kwargs()
    kwargs.update(epochs=1, encoder_hidden_dims=[16, 8], decoder_hidden_dims=[8, 16],
                  deep_tica_hidden_dims=[16, 8])
    model = AdaptiveSpaceModel(**kwargs)
    model.fit(core._fs_apply(fit_x), [100] * 4, input_key=core._adaptive_input_key())
    core.space_model = model
    core.adaptive_space_version = 4
    ftype = core._current_feature_type()
    core.history = {}
    for it, n in enumerate(LENGTHS):
        core.history[it] = {
            "features": rng.normal(size=(n, N_FEATURES)).astype(np.float32),
            "projection": np.zeros((n, 2)),
            "space_version": 1,
            "feature_type": ftype,
        }
    # Kept out of the re-projection exactly as before: no features, another type.
    core.history[90] = {"features": None, "projection": np.zeros((5, 2)), "space_version": 1}
    core.history[91] = {
        "features": rng.normal(size=(9, N_FEATURES)).astype(np.float32),
        "projection": np.zeros((9, 2)),
        "space_version": 1,
        "feature_type": "not-" + str(ftype),
    }
    return core


def _per_entry_reference(core):
    """The 1.1 path: one float64 project() call per history entry."""
    key = core._adaptive_input_key()
    return {
        it: core.space_model.project(
            core._fs_apply(np.asarray(core.history[it]["features"], dtype=float)),
            input_key=key,
        )
        for it in range(len(LENGTHS))
    }


def _spy_project(monkeypatch, model):
    calls = []
    original = model.project

    def spy(features, input_key=None):
        calls.append((len(features), np.asarray(features).dtype))
        return original(features, input_key=input_key)

    monkeypatch.setattr(model, "project", spy)
    return calls


CHUNK_ROWS = 64


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("mode", ["pca", "tica", "vampnet", "tvae"])
def test_batched_projection_equals_unbatched(tmp_path, topology, monkeypatch, mode, dtype):
    """float64 (default): one float64 call per entry, bit-identical to 1.1 (MKL and
    torch give row bits that depend on the call's row count, so entries are never
    stacked or split). float32: chunks of at most CHUNK_ROWS rows starting at each
    entry's first row, float32 input, close to the float64 result."""
    import trails_md.core as core_mod

    extra = {} if dtype == "float64" else {"projection_dtype": "float32"}
    core = _core_with_history(tmp_path, topology, mode, **extra)
    reference = _per_entry_reference(core)
    width = len(SELECTED)
    monkeypatch.setattr(
        core_mod, "PROJECTION_CHUNK_BYTES", CHUNK_ROWS * width * 4, raising=False
    )
    calls = _spy_project(monkeypatch, core.space_model)

    core._refresh_adaptive_history_projections()

    if dtype == "float64":
        assert calls == [(n, np.float64) for n in LENGTHS]
    else:
        expected = [
            min(CHUNK_ROWS, n - a) for n in LENGTHS for a in range(0, n, CHUNK_ROWS)
        ]
        assert [n for n, _ in calls] == expected  # [50, 7, 64, 64, 2, 64, 1, 64, 35, 3]
        assert all(dt == np.float32 for _, dt in calls)
    for it in range(len(LENGTHS)):
        got, ref = core.history[it]["projection"], reference[it]
        assert got.shape == ref.shape, it
        if dtype == "float64":
            assert got.dtype == ref.dtype, it
            assert np.array_equal(got, ref), (mode, it)
        else:
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4, err_msg=str(it))
        assert core.history[it]["space_version"] == 4
    assert core.history[90]["projection"] is None  # features gone: dropped
    assert core.history[91]["projection"] is None  # other feature type: out of pool
    assert core.history[91]["space_version"] == 1


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_projection_of_a_subset_equals_full(tmp_path, topology, monkeypatch, dtype):
    """Restore re-projects only stale entries: their bits must be those of the live
    run's full re-projection, also for the chunked float32 path."""
    import trails_md.core as core_mod

    extra = {} if dtype == "float64" else {"projection_dtype": "float32"}
    core = _core_with_history(tmp_path, topology, "tica", **extra)
    monkeypatch.setattr(
        core_mod, "PROJECTION_CHUNK_BYTES", CHUNK_ROWS * len(SELECTED) * 4, raising=False
    )
    core._refresh_adaptive_history_projections()
    full = {it: np.array(core.history[it]["projection"]) for it in range(len(LENGTHS))}
    for it in range(len(LENGTHS)):
        core.history[it]["projection"] = np.zeros_like(full[it])
        core.history[it]["space_version"] = 1
    core._refresh_adaptive_history_projections(only={2, 5})
    for it in range(len(LENGTHS)):
        if it in (2, 5):
            assert np.array_equal(core.history[it]["projection"], full[it]), it
            assert core.history[it]["space_version"] == 4
        else:
            assert not core.history[it]["projection"].any()
            assert core.history[it]["space_version"] == 1


def test_projection_dtype_validated(tmp_path, topology):
    from pydantic import ValidationError

    from trails_md.config import TrailsMDConfig

    assert TrailsMDConfig.model_fields["projection_dtype"].default == "float64"
    for ok in ("float64", "float32"):
        cfg = TrailsMDConfig.model_validate(_config(tmp_path, topology, projection_dtype=ok))
        assert cfg.projection_dtype == ok
    with pytest.raises(ValidationError):
        TrailsMDConfig.model_validate(_config(tmp_path, topology, projection_dtype="float16"))


# ---------------------------------------------------------------------------
# Batched time-lagged loader of the deep fits (TVAE, VAMPNet, MaxEnt state net)
# ---------------------------------------------------------------------------


def _fit_deep(monkeypatch, mode, batched, batch_size):
    import torch

    from trails_md.spaces import AdaptiveSpaceModel
    from trails_md.spaces import model as model_mod

    monkeypatch.setattr(model_mod, "BATCHED_PAIR_LOADER", batched)
    # The 3-frame segment is shorter than lag + 1 = 4: the drop path runs.
    real_lagged = model_mod._lagged_segments
    seen: list[tuple[list[int], list[int]]] = []

    def spy_lagged(segments, lagtime, *a, **k):
        kept = real_lagged(segments, lagtime, *a, **k)
        seen.append(([len(s) for s in segments], [len(s) for s in kept]))
        return kept

    monkeypatch.setattr(model_mod, "_lagged_segments", spy_lagged)
    rng = np.random.default_rng(5)
    x = rng.normal(size=(330, 10)).astype(np.float32)
    lengths = [100, 3, 124, 103]
    model = AdaptiveSpaceModel(
        space_mode=mode, lagtime=3, latent_dim=2, epochs=3, batch_size=batch_size,
        encoder_hidden_dims=[16, 8], decoder_hidden_dims=[8, 16], seed=9,
        vampnet_state_head=(mode == "vampnet"), vampnet_n_states=3,
    )
    torch.manual_seed(1234)
    model.fit(x, lengths)
    assert ([100, 3, 124, 103], [100, 124, 103]) in seen, seen  # 3-frame segment dropped
    return model, x, torch.get_rng_state()


def _tensors(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


@pytest.mark.parametrize(
    "mode, batch_size", [("tvae", "auto"), ("tvae", 64), ("vampnet", "auto"), ("vampnet", 64)]
)
def test_batched_pair_loader_fit_is_bit_identical(monkeypatch, mode, batch_size):
    import torch

    new, x, rng_new = _fit_deep(monkeypatch, mode, True, batch_size)
    old, _, rng_old = _fit_deep(monkeypatch, mode, False, batch_size)
    assert torch.equal(rng_new, rng_old)  # the sampler drew the same numbers
    nets = [("fitted", new.fitted, old.fitted)]
    if mode == "vampnet":
        nets.append(("state_net", new.state_net, old.state_net))
    for name, a, b in nets:
        ta, tb = _tensors(a), _tensors(b)
        assert ta.keys() == tb.keys()
        for k in ta:
            assert torch.equal(ta[k], tb[k]), (name, k)
    assert np.array_equal(new.project(x), old.project(x))
    if mode == "vampnet":
        assert np.array_equal(new.state_probabilities(x), old.state_probabilities(x))
    assert new.last_fit_info.get("loss_final") == old.last_fit_info.get("loss_final")


# ---------------------------------------------------------------------------
# SPIB k-means threads
# ---------------------------------------------------------------------------


def test_spib_kmeans_threads_default_is_one(monkeypatch):
    from deeptime.clustering import KMeans

    from trails_md.config import AdaptiveModelConfig
    from trails_md.spaces import AdaptiveSpaceModel
    from trails_md.spaces import spib as spib_mod

    assert AdaptiveModelConfig().spib_kmeans_threads == 1
    assert AdaptiveSpaceModel(space_mode="spib").spib_kmeans_threads == 1
    # A model pickled before the option existed restores to the 1.1 path.
    old = AdaptiveSpaceModel(space_mode="spib")
    del old.spib_kmeans_threads
    old.ensure_config_defaults()
    assert old.spib_kmeans_threads == 1

    # The default path is the 1.1 call, byte for byte: deeptime KMeans with
    # n_jobs left at its default (1), fixed_seed=seed, max_iter=100.
    made = []
    real_init = KMeans.__init__

    def record(self, *args, **kwargs):
        made.append(kwargs)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(KMeans, "__init__", record)
    x = np.random.default_rng(0).normal(size=(300, 6)).astype(np.float32)
    labels = spib_mod._state_labels(x, 4, 11)
    assert made == [dict(n_clusters=4, max_iter=100, fixed_seed=11, progress=None)]
    ref = KMeans(n_clusters=4, max_iter=100, fixed_seed=11, progress=None).fit_fetch(x)
    assert np.array_equal(labels, np.asarray(ref.transform(x), dtype=np.int64))


def test_spib_kmeans_threads_restore_thread_counts():
    import torch
    from threadpoolctl import threadpool_limits

    from trails_md.spaces import spib as spib_mod
    from trails_md.spaces.diagnostics import thread_counts

    x = np.random.default_rng(1).normal(size=(500, 6)).astype(np.float32)
    torch_before = torch.get_num_threads()
    try:
        with threadpool_limits(3):
            torch.set_num_threads(3)
            before = thread_counts()
            labels = spib_mod._state_labels(x, 5, 7, threads=2)
            assert thread_counts() == before
            assert torch.get_num_threads() == 3
            assert labels.shape == (500,) and labels.min() >= 0 and labels.max() < 5
            # Also the single-thread default path.
            spib_mod._state_labels(x, 5, 7)
            assert thread_counts() == before
    finally:
        torch.set_num_threads(torch_before)


# ---------------------------------------------------------------------------
# Fit-pool cap, TVAE and MaxEnt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["tvae", "maxent"])
def test_fit_pool_cap_applied(tmp_path, topology, monkeypatch, arm):
    from trails_md.core import TrailsMDCore
    from trails_md.spaces import AdaptiveSpaceModel

    per_iteration = 3 * GMX_FRAMES  # 3 walkers
    cap = 6 * per_iteration  # the pool keeps 6 entries
    fitted = []
    original_fit = AdaptiveSpaceModel.fit

    def spy_fit(self, features, segment_lengths, input_key=None):
        fitted.append((len(features), sum(segment_lengths)))
        return original_fit(self, features, segment_lengths, input_key=input_key)

    monkeypatch.setattr(AdaptiveSpaceModel, "fit", spy_fit)
    extra = dict(
        retrain_freq=1,
        max_adaptive_memory_frames=cap,
        adaptive_model={"lagtime": 2, "latent_dim": 2, "epochs": 1,
                        "encoder_hidden_dims": [16, 8], "decoder_hidden_dims": [8, 16]},
    )
    if arm == "tvae":
        cfg = _config(tmp_path, topology, space_mode="tvae", **extra)
    else:
        cfg = _config(tmp_path, topology, space_mode="vampnet", **extra)
        cfg["spawning"] = dict(cfg["spawning"], spawn_scheme="entropy")
    _use_runner(monkeypatch, _runner(topology, [GMX_FRAMES] * 3))
    core = TrailsMDCore(cfg)
    walkers = [None] * 3
    n_iter = 10
    for _ in range(n_iter):
        walkers = core.run_iteration(walkers)["walkers"]
    if arm == "maxent":
        assert core.space_model.state_net is not None  # the state network was fitted
    assert len(fitted) == n_iter
    history_frames = sum(len(e["features"]) for e in core.history.values())
    assert history_frames == n_iter * per_iteration > cap
    sizes = [n for n, _ in fitted]
    assert all(n == m for n, m in fitted)  # lengths describe the features
    # Grows with the run until the cap, then stays at it: never above.
    assert sizes == [min(k + 1, 6) * per_iteration for k in range(n_iter)]
    assert max(sizes) <= cap
    # refit_log records the frames each fit saw.
    rows = [ln.split("\t") for ln in core.refit_log.read_text().splitlines() if ln[:1].isdigit()]
    assert [int(r[1]) for r in rows] == sizes


# ---------------------------------------------------------------------------
# refit_heldout_every
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("every, expected", [(1, [1, 1, 1, 1, 1]), (2, [1, 0, 1, 0, 1]),
                                             (3, [1, 0, 0, 1, 0]), (0, [0, 0, 0, 0, 0])])
def test_refit_heldout_every(tmp_path, topology, monkeypatch, every, expected):
    from trails_md.core import TrailsMDCore
    from trails_md.spaces import AdaptiveSpaceModel

    ran = []
    original = AdaptiveSpaceModel.heldout_score

    def spy(self, features, segment_lengths):
        ran.append(1)
        return original(self, features, segment_lengths)

    monkeypatch.setattr(AdaptiveSpaceModel, "heldout_score", spy)
    _use_runner(monkeypatch, _runner(topology, [GMX_FRAMES] * 3))
    core = TrailsMDCore(
        _config(tmp_path, topology, retrain_freq=1, refit_heldout_every=every)
    )
    assert core.config.refit_heldout_every == every
    walkers = [None] * 3
    for _ in range(len(expected)):
        walkers = core.run_iteration(walkers)["walkers"]
    lines = core.refit_log.read_text().splitlines()
    header = lines[0].split("\t")
    col = header.index("score_heldout")
    values = [ln.split("\t")[col] for ln in lines[1:] if ln[:1].isdigit()]
    assert len(values) == len(expected)
    # The first refit has 3 segments (held-out defined); NA where it did not run.
    assert [int(v != "NA") for v in values] == expected
    assert len(ran) == sum(expected)  # skipped refits do not pay for the fit


def test_refit_heldout_every_validated(tmp_path, topology):
    from pydantic import ValidationError

    from trails_md.config import TrailsMDConfig

    assert TrailsMDConfig.model_fields["refit_heldout_every"].default == 1
    with pytest.raises(ValidationError):
        TrailsMDConfig.model_validate(_config(tmp_path, topology, refit_heldout_every=-1))
