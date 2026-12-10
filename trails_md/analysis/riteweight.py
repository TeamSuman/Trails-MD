"""RiteWeight: randomized iterative trajectory reweighting.

Estimates the stationary (equilibrium or steady-state) distribution from
mis-distributed trajectory data by iteratively reweighting short trajectory
segments until their weighted distribution is self-consistent with the
stationary distribution of a transition matrix built from those same weights.

Reference
---------
S. Kania, R. J. Webber, G. Simpson, D. Aristoff and D. M. Zuckerman,
"Randomized iterative trajectory reweighting for steady-state distributions
without discretization error", PNAS 123, e2529246123 (2026).

This is an independent implementation written from the published algorithm.
The authors' reference implementation (github.com/ZuckermanLab/rite_weight)
carries no licence statement and was deliberately not copied or vendored.

Why this matters for adaptive sampling
--------------------------------------
Adaptive selection deliberately over-samples sparse regions, so the
configurations produced by an exploration campaign are *not* Boltzmann
distributed. RiteWeight corrects exactly that: it fixes mis-*weighting*.
Two consequences follow, and both are limitations worth stating plainly:

* It cannot fix mis-*coverage*. A basin never visited cannot be reweighted
  into existence, and no diagnostic here will tell you one is missing.
* It requires segment pairs drawn from unbiased dynamics. TRAILS-MD applies
  no biasing forces, but velocities are redrawn at each respawn, so pairs
  must never straddle a respawn boundary -- the same constraint that governs
  the time-lagged CV estimators.

Frontier-heavy data (end-only and transient clusters)
-----------------------------------------------------
Adaptive sampling restarts from the frontier, so many clusters are reached only as
segment *ends* and have no outgoing segments. The transition matrix is therefore
built on, and its stationary distribution taken over, the largest strongly connected
set of clusters that have outgoing starts (``scipy.sparse.csgraph``). Giving end-only
clusters a self-loop would make them absorbing (degenerate unit eigenvalue, pi = 0
for every cluster that can actually be updated). Weight inside the set is rescaled
to pi times the weight the set already holds, so total weight is conserved.

Caveats of restricting to the largest strongly connected set (which is *not* closed:
edges may leave it):

* Transitions that leave the set are dropped and each row is renormalised over the
  set. This is standard (deeptime / PyEMMA do the same) but it biases the stationary
  weight *down* for clusters that leak more probability out of the set than others.
  The estimate is the stationary law of the chain conditioned on staying in the
  set; it says nothing about regions only ever reached as ends.
* Segments whose start cluster is outside the set keep their previous weight for
  that iteration (``outside="keep"``, the default). ``RiteWeightResult.
  in_core_fraction`` reports, per segment, how often its start was in the set, so
  callers can see which weights the chain actually informed. ``outside="zero"``
  instead gives such segments zero weight in that iteration's weight vector (which is
  renormalised); the running weights used for the next update are not zeroed, so a
  segment that is only occasionally outside is not permanently lost.

The key algorithmic device is that the clustering is *re-randomised every
iteration*. Segments that shared a cluster (and so kept fixed relative
weights) in one iteration are separated in the next, so the fixed point is
governed by the microstate transition matrix rather than by any particular
discretisation. In practice this means the answer should not depend on the
number of clusters -- a property worth asserting in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

__all__ = ["riteweight", "RiteWeightResult"]


@dataclass
class RiteWeightResult:
    """Outcome of a RiteWeight run.

    Attributes
    ----------
    weights:
        Final per-segment weights, normalised to sum to one. These are the
        weights averaged over the last ``average_last`` iterations, which
        suppresses the residual noise from the random clustering.
    n_iterations:
        Number of iterations actually performed.
    weight_drift:
        Per-iteration L1 change in the weight vector. A run that has settled
        shows this decreasing and then fluctuating about a small value; a run
        that has not settled does not. Reported so callers can judge
        convergence rather than assume it.
    n_clusters:
        Cluster count used for each random discretisation.
    in_core_fraction:
        Per segment, the fraction of iterations in which its start cluster was in
        the largest strongly connected set (1 for fully connected data). Segments
        with a low value were not (or rarely) informed by the stationary update.
    """

    weights: np.ndarray
    n_iterations: int
    weight_drift: np.ndarray = field(repr=False)
    n_clusters: int = 0
    in_core_fraction: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)

    @property
    def converged(self) -> bool:
        """Heuristic: late drift is well below early drift and small in absolute terms."""
        if len(self.weight_drift) < 20:
            return False
        early = float(np.mean(self.weight_drift[: max(1, len(self.weight_drift) // 10)]))
        late = float(np.mean(self.weight_drift[-max(1, len(self.weight_drift) // 10) :]))
        return late < 0.5 * early and late < 1e-2


def _random_clustering(
    points: np.ndarray, n_clusters: int, rng: np.random.Generator
) -> np.ndarray:
    """Assign points to clusters seeded at randomly chosen data points.

    A fresh random seeding each iteration is the mechanism that averages away
    discretisation error, so this deliberately does NOT run k-means to
    convergence -- the clustering is meant to differ between iterations.
    """
    n = len(points)
    k = min(n_clusters, n)
    centre_idx = rng.choice(n, size=k, replace=False)
    centres = points[centre_idx]

    # Exact nearest-centre assignment. A KD-tree over the (few) centres turns the
    # cost from O(n*k) into roughly O(n log k), which is the difference between
    # feasible and not: a production campaign supplies ~10^6 pooled points and
    # thousands of iterations, where the brute-force form needs ~10^11 distance
    # evaluations. The query is exact (k=1 nearest neighbour), so the assignment
    # is identical to brute force -- a test pins that equivalence.
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(centres)
        _, labels = tree.query(points, k=1, workers=-1)
        return labels.astype(np.int64)
    except ImportError:  # pragma: no cover - scipy is a hard dependency in practice
        labels = np.empty(n, dtype=np.int64)
        chunk = max(1, int(2e7 // max(1, k)))
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            d = np.linalg.norm(points[lo:hi, None, :] - centres[None, :, :], axis=2)
            labels[lo:hi] = np.argmin(d, axis=1)
        return labels


def _stationary_distribution(T: np.ndarray) -> np.ndarray:
    """Left eigenvector of T for eigenvalue 1, normalised to a probability vector.

    Falls back to a uniform distribution if the spectrum is degenerate or the
    dominant eigenvector is unusable (which happens when a random clustering
    yields a disconnected transition graph).
    """
    n = T.shape[0]
    try:
        vals, vecs = np.linalg.eig(T.T)
    except np.linalg.LinAlgError:
        return np.full(n, 1.0 / n)
    v = np.real(vecs[:, int(np.argmin(np.abs(vals - 1.0)))])
    v = np.abs(v)  # sign is arbitrary; a probability vector is non-negative
    s = v.sum()
    if not np.isfinite(s) or s <= 0:
        return np.full(n, 1.0 / n)
    return v / s


def _largest_connected_set(
    start_labels: np.ndarray,
    end_labels: np.ndarray,
    k: int,
    w_cluster: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Boolean mask over clusters: the largest strongly connected set of clusters
    that have outgoing starts (``w_cluster > 0``). The set need not be closed: edges
    may leave it, and are dropped by the caller.

    Only transitions between such clusters count as edges. A cluster that is reached
    only as a segment end has no outgoing row in T; giving it a self-loop (as the
    naive construction does) makes it absorbing, adds a degenerate unit eigenvalue and
    drives the stationary distribution onto it. Clusters that can leave but not be
    re-entered likewise fall outside the set. "Largest" is by number of segment starts
    inside the set, which is what matters for the update.
    """
    has_out = w_cluster > 0
    keep = has_out[start_labels] & has_out[end_labels] & (weights > 0)
    graph = coo_matrix(
        (np.ones(int(keep.sum())), (start_labels[keep], end_labels[keep])), shape=(k, k)
    )
    _, comp = connected_components(graph, directed=True, connection="strong")
    comp = np.where(has_out, comp, -1)
    # A singleton component is kept only if it has a self-transition; otherwise
    # it is a transient pass-through with an empty row in the restricted T.
    size = np.bincount(comp[comp >= 0], minlength=k)
    selfloop = np.zeros(k, dtype=bool)
    selfloop[start_labels[keep & (start_labels == end_labels)]] = True
    singleton_bad = (comp >= 0) & (size[np.maximum(comp, 0)] == 1) & ~selfloop
    comp = np.where(singleton_bad, -1, comp)
    valid = comp >= 0
    if not valid.any():
        return np.zeros(k, dtype=bool)
    # Rank components by starts held, not by cluster count.
    mass = np.bincount(comp[valid], weights=np.bincount(start_labels, minlength=k)[valid])
    return comp == int(np.argmax(mass))


def riteweight(
    start_features: np.ndarray,
    end_features: np.ndarray,
    *,
    n_clusters: int = 100,
    n_iterations: int = 5000,
    initial_weights: np.ndarray | None = None,
    learning_rate: float = 1.0,
    average_last: int = 1000,
    seed: int | None = None,
    outside: str = "keep",
) -> RiteWeightResult:
    """Reweight trajectory segments toward the stationary distribution.

    Parameters
    ----------
    start_features, end_features:
        ``(n_segments, n_features)`` arrays holding the featurised first and
        second configuration of each segment. Features must be invariant to
        rotation and translation (pairwise distances, torsions, a learned
        projection, ...). Both configurations of a pair must come from the
        same continuous stretch of unbiased dynamics.
    n_clusters:
        Number of clusters per random discretisation. The fixed point should
        be insensitive to this; it trades resolution against the statistics
        available per cluster.
    n_iterations:
        Reweighting iterations. Each uses a fresh random clustering.
    initial_weights:
        Optional prior over segments; defaults to uniform, the uninformative
        choice. Note the fixed point depends on this prior, so a strongly
        informative and wrong prior can bias the result.
    learning_rate:
        Exponent damping the multiplicative update, ``(pi_I / w_I) ** alpha``.
        1.0 applies the full update; smaller values damp oscillation when the
        per-cluster statistics are sparse.
    average_last:
        Number of trailing iterations to average the weights over, which
        suppresses noise from the random clustering.
    seed:
        Seed for the clustering RNG, for reproducibility.
    outside:
        What to do with segments whose start cluster is outside the largest
        strongly connected set in a given iteration. ``"keep"`` (default): they
        keep their previous weight. ``"zero"``: they get zero weight in that
        iteration's weight vector, which is renormalised to the same total.

    Returns
    -------
    RiteWeightResult
    """
    start_features = np.asarray(start_features, dtype=float)
    end_features = np.asarray(end_features, dtype=float)
    if start_features.ndim == 1:
        start_features = start_features.reshape(-1, 1)
    if end_features.ndim == 1:
        end_features = end_features.reshape(-1, 1)
    if start_features.shape != end_features.shape:
        raise ValueError(
            "start_features and end_features must have the same shape; got "
            f"{start_features.shape} and {end_features.shape}"
        )
    if outside not in ("keep", "zero"):
        raise ValueError(f"outside must be 'keep' or 'zero'; got {outside!r}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1; got {n_clusters}")
    if n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1; got {n_iterations}")

    n_segments = len(start_features)
    if initial_weights is None:
        weights = np.full(n_segments, 1.0 / n_segments)
    else:
        weights = np.asarray(initial_weights, dtype=float).copy()
        if len(weights) != n_segments:
            raise ValueError("initial_weights must have one entry per segment")
        if np.any(weights <= 0):
            raise ValueError("initial_weights must be strictly positive")
        weights /= weights.sum()

    rng = np.random.default_rng(seed)
    # Cluster over the pooled configurations so that a segment's start and end
    # are discretised on the same footing.
    pooled = np.vstack([start_features, end_features])

    drift = np.empty(n_iterations)
    accum = np.zeros(n_segments)
    n_accum = 0
    in_core_count = np.zeros(n_segments)
    keep_from = max(0, n_iterations - average_last)

    for it in range(n_iterations):
        labels = _random_clustering(pooled, n_clusters, rng)
        start_labels = labels[:n_segments]
        end_labels = labels[n_segments:]
        k = int(labels.max()) + 1

        w_cluster = np.zeros(k)
        np.add.at(w_cluster, start_labels, weights)
        core = _largest_connected_set(start_labels, end_labels, k, w_cluster, weights)

        in_set = core[start_labels]
        in_core_count += in_set
        ratio = np.ones(k)
        if core.sum() >= 1:
            # Transition matrix restricted to the largest strongly connected set of
            # clusters with outgoing starts; rows renormalised over that set
            # (transitions leaving it are conditioned away). Its stationary
            # distribution is unique.
            idx = -np.ones(k, dtype=np.int64)
            idx[core] = np.arange(int(core.sum()))
            inside = core[start_labels] & core[end_labels]
            m = int(core.sum())
            counts = np.zeros((m, m))
            np.add.at(
                counts, (idx[start_labels[inside]], idx[end_labels[inside]]),
                weights[inside],
            )
            T = counts / counts.sum(axis=1, keepdims=True)
            pi = _stationary_distribution(T)

            # Rescale each core cluster's total weight to pi_I times the weight the
            # core already holds, leaving relative weights inside a cluster (Eq. 2
            # of the paper) and everything OUTSIDE the core untouched, so total
            # weight is conserved and clusters the chain cannot speak for keep
            # their prior weight instead of being zeroed.
            w_core = w_cluster[core]
            good = (w_core > 1e-250) & (pi > 0)  # guard denormal underflow
            r = np.ones(m)
            r[good] = pi[good] * w_core.sum() / w_core[good]
            ratio[core] = r
        if learning_rate != 1.0:
            ratio = ratio**learning_rate

        new_weights = weights * ratio[start_labels]
        total = new_weights.sum()
        if not np.isfinite(total) or total <= 0:
            # Degenerate update (all mass annihilated): keep the previous
            # weights rather than propagate NaNs.
            new_weights = weights.copy()
            total = new_weights.sum()
        new_weights /= total

        drift[it] = float(np.abs(new_weights - weights).sum())
        weights = new_weights

        if it >= keep_from:
            if outside == "zero":
                # Per-iteration view only: the running weights keep their values so a
                # segment outside the set now is not lost for later iterations.
                eff = np.where(in_set, weights, 0.0)
                eff_total = eff.sum()
                eff = eff / eff_total if eff_total > 0 else weights
                accum += eff
            else:
                accum += weights
            n_accum += 1

    final = accum / n_accum if n_accum else weights
    final = final / final.sum()
    return RiteWeightResult(
        weights=final,
        n_iterations=n_iterations,
        weight_drift=drift,
        n_clusters=n_clusters,
        in_core_fraction=in_core_count / n_iterations,
    )
