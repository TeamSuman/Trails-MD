"""Per-refit diagnostics of a learned latent space (light numpy only).

Used by the core loop to write ``<outdir>/refit_log.tsv``. Nothing here trains or
changes a model.
"""

from __future__ import annotations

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
)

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
