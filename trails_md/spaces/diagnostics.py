"""Per-refit diagnostics of a learned latent space (light numpy only).

Used by the core loop to write ``<outdir>/refit_log.tsv``. Nothing here trains or
changes a model.
"""

from __future__ import annotations

import sys

import numpy as np

# Columns of refit_log.tsv, in order.
REFIT_LOG_COLUMNS = (
    "iteration",
    "n_frames",
    "fit_seconds",
    "score_name",
    "score",
    "loss_final",
    "overlap_prev",
    "grid_min",
    "grid_max",
    # 1.2.0 model-health columns (appended; a resumed 1.1 log keeps its layout).
    "n_features",
    "frames_per_feature",
    "score_heldout",
    "n_states",
    "warm_started",
    "threads_torch",
    "threads_omp",
    "threads_mkl",
)

# Health-warning thresholds (one WARNING line per refit and problem).
HELDOUT_RATIO_MAX = 5.0  # train score / held-out score above this: overfitted
DEEP_TICA_EIGVAL_MAX = 1.5  # top training eigenvalue above this: outside the valid range
LINEAR_METHODS = ("pca", "tica")

# Cap on the frames used for the overlap of consecutive latent spaces.
OVERLAP_MAX_FRAMES = 20_000


def even_subsample(n: int, max_n: int) -> np.ndarray:
    """At most ``max_n`` evenly spaced, strictly increasing indices into ``range(n)``.

    Deterministic (no RNG) and includes the first and last index, so the same
    reference set is chosen whenever the same frames exist.
    """
    n, max_n = int(n), int(max_n)
    if n <= max_n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_n).round().astype(np.int64))


def _orthonormal_basis(x: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the column space of the centred ``x`` (rank-revealing)."""
    x = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return u[:, :0]
    return u[:, s > rtol * s[0]]


def mean_canonical_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Mean canonical correlation between two projections of the same frames.

    1 means the two latent spaces are the same up to an invertible linear map
    (and a shift); this is the quantity that says whether bins of the old map
    still mean something in the new one. The mean is over ``min(dim_a, dim_b)``
    canonical pairs; a direction one space has lost (rank deficiency) counts as
    a correlation of 0 rather than being dropped from the mean.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    if len(a) != len(b):
        raise ValueError(f"projections of different frame counts: {len(a)} vs {len(b)}")
    k = min(a.shape[1], b.shape[1])
    if len(a) < 2 or k == 0:
        return float("nan")
    qa, qb = _orthonormal_basis(a), _orthonormal_basis(b)
    if qa.shape[1] == 0 or qb.shape[1] == 0:
        return 0.0
    rho = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)
    rho = np.concatenate([rho, np.zeros(max(0, k - rho.size))])[:k]
    return float(rho.mean())


def top_k_by_magnitude(weights: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row of ``weights`` (latent x features): the ``k`` largest-|w| features.

    Returns ``(indices, values)``, each ``(n_latent, min(k, n_features))``, sorted
    by decreasing magnitude; ``values`` keep their sign.
    """
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    k = min(int(k), weights.shape[1])
    order = np.argsort(-np.abs(weights), axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(weights, order, axis=1)


def format_value(value) -> str:
    """TSV cell: ``NA`` for a missing value, ``nan`` for NaN, else compact."""
    if value is None:
        return "NA"
    if isinstance(value, str):
        return value
    value = float(value)
    if np.isnan(value):
        return "nan"
    return f"{value:.9g}"


def format_vector(values) -> str:
    if values is None:
        return "NA"
    return ",".join(format_value(v) for v in np.ravel(values))


def thread_counts() -> dict[str, int | None]:
    """Threads the head process' numerical pools would use now (read-only).

    ``threads_torch``: ``torch.get_num_threads()`` if torch is already imported
    (None otherwise: nothing in this process has used it). ``threads_omp`` and
    ``threads_mkl``: from threadpoolctl over the loaded libraries -- the smallest
    ``num_threads`` of the OpenMP runtimes and of the MKL libraries (so a drop in
    any one shows), None if none is loaded or threadpoolctl is unavailable.
    """
    out: dict[str, int | None] = {
        "threads_torch": None,
        "threads_omp": None,
        "threads_mkl": None,
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            out["threads_torch"] = int(torch.get_num_threads())
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
    try:
        from threadpoolctl import threadpool_info

        info = threadpool_info()
    except Exception:  # noqa: BLE001 - threadpoolctl absent or failing
        return out
    omp = [int(d["num_threads"]) for d in info if d.get("user_api") == "openmp"]
    mkl = [int(d["num_threads"]) for d in info if d.get("internal_api") == "mkl"]
    out["threads_omp"] = min(omp) if omp else None
    out["threads_mkl"] = min(mkl) if mkl else None
    return out


def _number(value) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(value) else value


def health_warnings(
    row: dict, method: str, train_eigvals=None, threads_before: dict | None = None
) -> list[str]:
    """Model-health problems of one refit, one message each (empty when healthy).

    ``row`` holds the refit_log values (``n_frames``, ``n_features``, for tica
    also ``n_pairs`` and ``lagtime`` -- the lagged pairs of the fit, which TICA's
    underdetermined test counts instead of frames;
    ``score_name``, ``score``, ``score_heldout``, ``n_states`` and the
    ``threads_*`` counts after the fit); ``threads_before`` the counts before it.
    """
    out: list[str] = []
    n_frames, n_features = row.get("n_frames"), row.get("n_features")
    n_pairs = row.get("n_pairs")
    if method == "tica" and n_pairs is not None and n_features:
        # TICA is fitted on time-lagged pairs (item 2.3: 1,616 frames but 1,296
        # pairs at lag 20 against 1,598 features): count the pairs it was fitted on.
        if n_pairs <= n_features:
            out.append(
                f"{method} fit is underdetermined: {n_pairs} lagged pairs (lag "
                f"{row.get('lagtime')}, from {n_frames} frames) <= {n_features} features "
                f"({n_pairs / n_features:.3g} pairs per feature); its directions are "
                "fitted to noise"
            )
    elif method in LINEAR_METHODS and n_frames is not None and n_features:
        if n_frames <= n_features:
            out.append(
                f"{method} fit is underdetermined: {n_frames} frames <= {n_features} "
                f"features ({n_frames / n_features:.3g} frames per feature); its "
                "directions are fitted to noise"
            )
    score, heldout = _number(row.get("score")), _number(row.get("score_heldout"))
    if score is not None and heldout is not None and score > HELDOUT_RATIO_MAX * heldout:
        ratio = f"{score / heldout:.3g}" if heldout > 0 else "inf"
        out.append(
            f"{method} {row.get('score_name')} train {score:.4g} vs held-out "
            f"{heldout:.4g} (ratio {ratio} > {HELDOUT_RATIO_MAX:g}): the model does not "
            "generalise to the newest frames"
        )
    n_states = row.get("n_states")
    if method == "spib" and n_states is not None and int(n_states) <= 1:
        out.append(
            f"spib collapsed to {int(n_states)} state(s) (n_states <= 1): no "
            "metastable states are resolved"
        )
    if method == "deep-tica" and train_eigvals is not None and len(train_eigvals):
        top = float(np.max(train_eigvals))
        if top > DEEP_TICA_EIGVAL_MAX:
            out.append(
                f"deep-tica top eigenvalue on training data {top:.4g} > "
                f"{DEEP_TICA_EIGVAL_MAX:g} (outside the valid range [-1, 1] of a "
                "time-lagged autocorrelation): the network overfits"
            )
    if threads_before is not None:
        changed = [
            f"{key.removeprefix('threads_')} {threads_before.get(key)} -> {row.get(key)}"
            for key in ("threads_torch", "threads_omp", "threads_mkl")
            # A pool first loaded by the fit (None before) is not a change.
            if threads_before.get(key) is not None
            and row.get(key) is not None
            and threads_before.get(key) != row.get(key)
        ]
        if changed:
            out.append(
                "thread counts changed during the fit: " + ", ".join(changed)
                + " (later fits and analysis run with the new counts)"
            )
    return out
