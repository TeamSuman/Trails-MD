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


def _mkl_counts():
    return sorted(
        lib["num_threads"]
        for lib in threadpoolctl.threadpool_info()
        if lib["internal_api"] == "mkl"
    )


def _counts():
    return {"omp": _openmp_counts(), "mkl": _mkl_counts()}


@pytest.fixture
def threads():
    """Run the test with torch, OpenMP and MKL at N_THREADS; restore all three
    afterwards (a failing test must not leave the rest of the suite on N_THREADS)."""
    if (os.cpu_count() or 1) < 2:
        pytest.skip("needs at least 2 CPUs to observe a thread-count reset")
    import deeptime.clustering  # noqa: F401  (load its OpenMP runtime first)

    torch_before = torch.get_num_threads()
    pools_before = threadpoolctl.threadpool_limits(limits=None)  # records, sets nothing
    torch.set_num_threads(N_THREADS)
    threadpoolctl.threadpool_limits(limits=N_THREADS)
    assert torch.get_num_threads() == N_THREADS
    counts = _counts()
    assert set(counts["omp"]) == {N_THREADS}, counts
    if counts["mkl"]:
        assert set(counts["mkl"]) == {N_THREADS}, counts
    yield counts
    pools_before.restore_original_limits()
    torch.set_num_threads(torch_before)


def _assert_unchanged(before):
    assert torch.get_num_threads() == N_THREADS
    assert _counts() == before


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


# One restore path at a time: the helper restores (a) the OpenMP/BLAS pools through
# threadpoolctl and (b) torch's intra-op count. Each test below disables the other
# path, so dropping either restore fails one of them.
def _hide_threadpoolctl(monkeypatch):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)  # import fails


_POOLS_ALONE = r"""
import json, sys
import numpy  # MKL-backed BLAS
import deeptime.clustering  # its OpenMP runtime
import threadpoolctl
from trails_md.utils.threads import preserve_thread_counts
sys.modules["torch"] = None  # the helper sees no torch: its torch path is inactive
def counts():
    info = threadpoolctl.threadpool_info()
    return {"omp": sorted(l["num_threads"] for l in info if l["user_api"] == "openmp"),
            "mkl": sorted(l["num_threads"] for l in info if l["internal_api"] == "mkl")}
threadpoolctl.threadpool_limits(limits=3)
before = counts()
fail = sys.argv[1] == "fail"
try:
    with preserve_thread_counts():
        threadpoolctl.threadpool_limits(limits=1)
        inside = counts()
        if fail:
            raise RuntimeError("boom")
except RuntimeError:
    assert fail
print(json.dumps({"before": before, "inside": inside, "after": counts()}))
"""


@pytest.mark.parametrize("fail", [False, True], ids=["clean_exit", "on_error"])
def test_preserve_restores_omp_and_mkl_pools_alone(fail):
    """The threadpoolctl restore path alone, MKL count asserted. In a fresh process
    without torch: once torch has set its thread count, MKL's count is thread-local
    to torch's setting and threadpoolctl no longer moves it (probe 2026-11-30:
    limits=1 then reads openmp 1, mkl 3), so the MKL restore is observable only
    before torch is involved."""
    import json
    import subprocess

    if (os.cpu_count() or 1) < 4:
        pytest.skip("needs at least 4 CPUs")
    out = subprocess.run(
        [sys.executable, "-c", _POOLS_ALONE, "fail" if fail else "ok"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    if not rec["before"]["mkl"]:
        pytest.skip("no MKL in this environment")
    assert rec["before"] == {"omp": [3], "mkl": [3]}, rec
    assert rec["inside"] == {"omp": [1], "mkl": [1]}, rec  # the reset really happened
    assert rec["after"] == rec["before"], rec


@pytest.mark.parametrize("fail", [False, True], ids=["clean_exit", "on_error"])
def test_preserve_restores_torch_alone(threads, monkeypatch, fail):
    from trails_md.utils.threads import preserve_thread_counts

    _hide_threadpoolctl(monkeypatch)
    try:
        with preserve_thread_counts():
            torch.set_num_threads(1)
            assert torch.get_num_threads() == 1
            if fail:
                raise RuntimeError("boom")
    except RuntimeError:
        assert fail
    monkeypatch.undo()
    assert torch.get_num_threads() == N_THREADS


def test_env_has_mkl():
    """The MKL assertions above are live in this environment (numpy/torch on MKL)."""
    import numpy  # noqa: F401

    if not _mkl_counts():
        pytest.skip("no MKL in this environment: MKL count not observable")
    assert _mkl_counts()


# The child exports OMP_NUM_THREADS=3 and no MKL_NUM_THREADS. "query-first" asks torch
# for its count before the first k-means call (pool set up from the environment);
# "no-query-first" makes the k-means call first, so torch's lazily created pool is
# set up after deeptime's omp_set_num_threads(1). Either way torch must report 3.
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
    """Fresh process, OMP_NUM_THREADS=3: after a TRAILS-MD k-means call torch
    reports 3 threads, whether its pool was created before the call (query-first)
    or only after it (no-query-first; see ``_FRESH``)."""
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


# ---------------------------------------------------------- item 2.16 (Task 11)
_KMEANS = r"""
import hashlib, sys, numpy as np
from deeptime.clustering import KMeans
n_jobs = int(sys.argv[1])
rng = np.random.default_rng(0)
centres = rng.standard_normal((40, 4)) * 4
x = (centres[rng.integers(0, 40, 200_000)] + rng.standard_normal((200_000, 4)))
m = KMeans(n_clusters=60, max_iter=200, fixed_seed=3, n_jobs=n_jobs,
           progress=None).fit_fetch(x)
labels = np.asarray(m.transform(x), dtype=np.int64)
print(hashlib.sha256(np.ascontiguousarray(m.cluster_centers).tobytes()).hexdigest(),
      hashlib.sha256(labels.tobytes()).hexdigest())
"""


def _kmeans_digest(n_jobs: int) -> str:
    import subprocess

    out = subprocess.run(
        [sys.executable, "-c", _KMEANS, str(n_jobs)], capture_output=True, text=True,
        check=True, timeout=600,
    )
    return out.stdout.strip().splitlines()[-1]


def test_deeptime_kmeans_one_thread_is_bit_reproducible():
    """What TRAILS-MD uses (n_jobs left at deeptime's default, 1): two processes,
    same centres and labels to the bit."""
    assert _kmeans_digest(1) == _kmeans_digest(1)


@pytest.mark.xfail(
    strict=False,
    reason="Item 2.16 (recorded 2026-11-30, rbcn002, deeptime 0.4.5): deeptime k-means "
    "with n_jobs=48 is NOT bit-reproducible across processes. 6 runs of the same call "
    "gave 6 different cluster-centre sha256 (labels identical on that data); n_jobs=1 "
    "is reproducible. TRAILS-MD therefore leaves n_jobs at deeptime's default (1) in "
    "spawners/msm.py and msm/estimator.py. Not strict: the non-reproducibility is "
    "probabilistic, so two runs can agree by chance (more likely below 48 cores, where "
    "min(48, cores) threads are used) and an XPASS must not fail the suite. Repeated "
    "XPASSes on a 48-core node would mean deeptime became deterministic: revisit "
    "that choice.",
)
def test_deeptime_kmeans_48_threads_is_bit_reproducible():
    if (os.cpu_count() or 1) < 8:
        pytest.skip("needs a many-core node to run k-means multi-threaded")
    n_jobs = min(48, os.cpu_count() or 1)
    assert _kmeans_digest(n_jobs) == _kmeans_digest(n_jobs)
