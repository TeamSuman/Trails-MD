"""Clustering must not change the process's thread counts.

deeptime's k-means / regular-space kernels call ``omp_set_num_threads(n_jobs)``
with ``n_jobs=None -> 1``. That resets the calling thread's OpenMP default, which
torch reads for its intra-op pool, so after the first SPIB fit in a run every
later SPIB training and every projection ran on one thread (Task 7, measured
48 -> 1). These tests pin that every TRAILS-MD clustering call leaves torch's
and OpenMP's thread counts exactly as it found them, and that the clustering
result itself is unchanged.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

torch = pytest.importorskip("torch")
threadpoolctl = pytest.importorskip("threadpoolctl")
pytest.importorskip("deeptime")

N_THREADS = 3  # anything > 1 that the machine can honour


def _openmp_counts():
    return sorted(
        lib["num_threads"]
        for lib in threadpoolctl.threadpool_info()
        if lib["user_api"] == "openmp"
    )


@pytest.fixture
def threads():
    """Run the test with torch (and OpenMP) at N_THREADS; restore afterwards."""
    if (os.cpu_count() or 1) < 2:
        pytest.skip("needs at least 2 CPUs to observe a thread-count reset")
    import deeptime.clustering  # noqa: F401  (load its OpenMP runtime first)

    before = torch.get_num_threads()
    torch.set_num_threads(N_THREADS)
    assert torch.get_num_threads() == N_THREADS
    omp = _openmp_counts()
    yield omp
    torch.set_num_threads(before)


def _assert_unchanged(omp_before):
    assert torch.get_num_threads() == N_THREADS
    assert _openmp_counts() == omp_before


def _data(n=300, d=6, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((4, d)) * 5
    return (centres[rng.integers(0, 4, n)] + rng.standard_normal((n, d))).astype(
        np.float32
    )


def _no_deeptime(monkeypatch):
    """Make ``from deeptime.clustering import ...`` fail -> the sklearn fallback."""
    monkeypatch.setitem(sys.modules, "deeptime.clustering", None)


# --------------------------------------------------------------------------- SPIB
def test_spib_state_labels_keeps_thread_count(threads):
    from trails_md.spaces.spib import _state_labels

    _state_labels(_data(), 4, seed=1)
    _assert_unchanged(threads)


def test_spib_state_labels_sklearn_fallback_keeps_thread_count(threads, monkeypatch):
    from trails_md.spaces.spib import _state_labels

    _no_deeptime(monkeypatch)
    _state_labels(_data(), 4, seed=1)
    _assert_unchanged(threads)


def test_train_spib_keeps_thread_count(threads):
    from trails_md.spaces.spib import train_spib

    x = _data(240, 5)
    train_spib(
        [x[:120], x[120:]], lagtime=2, latent_dim=2, hidden_dims=[8], epochs=2,
        learning_rate=1e-3, batch_size=64, n_states=4, refine_rounds=1, seed=0,
        device="cpu",
    )
    _assert_unchanged(threads)


def test_spib_state_labels_result_unchanged():
    """Same labels as deeptime k-means called directly with the same seed."""
    from deeptime.clustering import KMeans

    from trails_md.spaces.spib import _state_labels

    x = _data()
    ref = KMeans(n_clusters=4, max_iter=100, fixed_seed=7, progress=None).fit_fetch(x)
    np.testing.assert_array_equal(_state_labels(x, 4, seed=7), ref.transform(x))


# ------------------------------------------------------------------ MSM spawner
def test_msm_spawner_cluster_keeps_thread_count(threads):
    from trails_md.spawners.msm import MSMSpawner

    MSMSpawner(n_clusters=5, seed=3)._cluster(_data(d=2).astype(float))
    _assert_unchanged(threads)


def test_msm_spawner_sklearn_fallback_keeps_thread_count(threads, monkeypatch):
    from trails_md.spawners.msm import MSMSpawner

    _no_deeptime(monkeypatch)
    MSMSpawner(n_clusters=5, seed=3)._cluster(_data(d=2).astype(float))
    _assert_unchanged(threads)


# ---------------------------------------------------------------- MSM estimator
@pytest.mark.parametrize("method", ["kmeans", "regspace"])
def test_msm_estimator_cluster_keeps_thread_count(threads, method):
    from trails_md.msm.estimator import MSMEstimator

    x = _data(d=2).astype(float)
    MSMEstimator(lagtime=2, n_microstates=8, cluster_method=method, seed=3).cluster(
        [x[:150], x[150:]]
    )
    _assert_unchanged(threads)


def test_msm_estimator_fit_keeps_thread_count(threads):
    from trails_md.msm.estimator import MSMEstimator

    x = _data(600, 2).astype(float)
    MSMEstimator(lagtime=2, n_microstates=8, n_metastable=2, seed=3).fit(
        [x[:300], x[300:]]
    )
    _assert_unchanged(threads)


# -------------------------------------------------------------- Voronoi binning
def test_voronoi_binner_keeps_thread_count(threads):
    from trails_md.binning.spatial import VoronoiBinner

    VoronoiBinner(n_clusters=6, seed=2).fit(_data(d=2).astype(float))
    _assert_unchanged(threads)


# ------------------------------------------------------------------ the helper
def test_preserve_thread_counts_restores_after_reset(threads):
    from deeptime.clustering import KMeans

    from trails_md.utils.threads import preserve_thread_counts

    with preserve_thread_counts():
        KMeans(n_clusters=3, max_iter=5, fixed_seed=1, progress=None).fit_fetch(_data())
    _assert_unchanged(threads)


def test_preserve_thread_counts_restores_on_error(threads):
    from deeptime.clustering import KMeans

    from trails_md.utils.threads import preserve_thread_counts

    with pytest.raises(RuntimeError):
        with preserve_thread_counts():
            KMeans(n_clusters=3, max_iter=5, fixed_seed=1, progress=None).fit_fetch(
                _data()
            )
            raise RuntimeError("boom")
    _assert_unchanged(threads)


def test_msm_guided_weights_transform_keeps_thread_count(threads):
    """The MSM-guided spawner assigns frames with the estimator's deeptime model."""
    from trails_md.msm.estimator import MSMEstimator
    from trails_md.spawners.msm import MSMSpawner

    x = _data(600, 2).astype(float)
    est = MSMEstimator(lagtime=2, n_microstates=8, n_metastable=2, seed=3)
    result = est.fit([x[:300], x[300:]])
    torch.set_num_threads(N_THREADS)  # the fit above is covered by its own test
    spawner = MSMSpawner(n_clusters=8, seed=3)
    spawner.msm_result, spawner.cluster_model = result, est._cluster_model
    assert spawner._msm_guided_weights(x) is not None
    _assert_unchanged(threads)


_FRESH = r"""
import sys, numpy as np, torch
if sys.argv[1] == "query-first":
    assert torch.get_num_threads() == 3, torch.get_num_threads()
from trails_md.spaces.spib import _state_labels
x = np.random.default_rng(0).standard_normal((300, 6)).astype(np.float32)
_state_labels(x, 4, seed=1)
print(torch.get_num_threads())
"""


@pytest.mark.parametrize("order", ["query-first", "no-query-first"])
def test_fresh_process_keeps_thread_count(order):
    """In a fresh process, whether or not torch has set up its thread pool before
    the first k-means call, torch must still see the configured count after it."""
    import subprocess

    if (os.cpu_count() or 1) < 2:
        pytest.skip("needs at least 2 CPUs to observe a thread-count reset")
    # As in a run: OMP_NUM_THREADS exported, MKL_NUM_THREADS not (MKL then follows
    # the OpenMP default, and so does torch's lazily initialised pool).
    env = dict(os.environ, OMP_NUM_THREADS="3")
    env.pop("MKL_NUM_THREADS", None)
    out = subprocess.run(
        [sys.executable, "-c", _FRESH, order], env=env, capture_output=True,
        text=True, check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "3", out.stdout + out.stderr
