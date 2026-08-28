"""Tabular committor estimation from short-burst trajectory data (SBAM Phase 0).

Implements the tabular variant of the short-burst committor estimator (SBAM
section 40): committor values are stored on a discretization of the CV space
rather than in a parameterized model. Each stored trajectory contributes
transition counts from the cell containing a frame to the cell containing the
frame one lag later, **absorbed at the source/target boxes if either is entered
in between** (SBAM section 6: inspecting only the endpoint under-counts basin
entries). The committor then solves the discrete boundary-value problem

    q_i = sum_j P_ij q_j        (interior cells)
    q   = 0 on the source box, 1 on the target box

by a direct linear solve -- no temporal-difference iteration, no learning rate,
no target network. Because each transition-matrix row is estimated
conditionally on its start cell, adaptive placement of new trajectories changes
only the per-row sample counts, never a row's expectation, so adaptive
launching is exactly unbiased here (SBAM section 40.3).

Per-cell uncertainty comes from re-solving under Dirichlet posterior samples of
each count row, mirroring the Bayesian MSM estimator in this package.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


def in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Which rows of ``points`` lie inside the axis-aligned CV box ``box``.

    ``box`` has one ``[lo, hi]`` pair per CV dimension (the ``recycle_target``
    format). Strict on dimensionality, for the same reason as
    ``WESpawner._in_region``: an unspecified dimension would be unbounded, and
    frames in an unrelated basin sharing the specified coordinates would be
    silently treated as boundary states.
    """
    points = np.asarray(points, dtype=float)
    box = np.asarray(box, dtype=float)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if box.ndim != 2 or box.shape[1] != 2:
        raise ValueError(
            f"Expected a box of [lo, hi] pairs (one per CV dimension); got shape {box.shape}."
        )
    if box.shape[0] != points.shape[1]:
        raise ValueError(
            f"Box has {box.shape[0]} dimension(s) but the CV space has "
            f"{points.shape[1]}; the box must bound every dimension."
        )
    inside = np.ones(len(points), dtype=bool)
    for d in range(box.shape[0]):
        inside &= (points[:, d] >= box[d, 0]) & (points[:, d] <= box[d, 1])
    return inside


@dataclass
class LocalMoments:
    """Per-cell local dynamics moments over one lag (SBAM section 14).

    Estimated from the same stored trajectories as the transition counts --
    no perturbation primitive. ``drift[i]`` is the mean displacement of the
    representation over ``lag`` frames for bursts passing through cell ``i``;
    ``covariance[i]`` its covariance; ``mobility[i] = sqrt(tr covariance)``
    (the local diffusion length per lag); ``anisotropy[i]`` the square root of
    the covariance eigenvalue ratio (large = corridor-like local dynamics).
    Cells with fewer than two displacement samples are NaN throughout.
    """

    drift: np.ndarray  # (n_cells, d)
    covariance: np.ndarray  # (n_cells, d, d)
    mobility: np.ndarray  # (n_cells,)
    anisotropy: np.ndarray  # (n_cells,)
    n_samples: np.ndarray  # (n_cells,)


@dataclass
class CommittorResult:
    """Tabular committor estimate over a cell discretization."""

    centers: np.ndarray  # (n_cells, d) cell centers
    q: np.ndarray  # (n_cells,) committor; NaN where undetermined
    q_var: np.ndarray  # (n_cells,) posterior variance; NaN where undetermined
    visits: np.ndarray  # (n_cells,) total frames assigned to each cell
    n_transitions: int  # total transition counts booked
    solved: np.ndarray = field(default=None)  # (n_cells,) bool: q solved directly
    #: Per-cell probability that a counted transition LEAVES the cell
    #: (1 - C_ii / sum_j C_ij; NaN where the row has no counts). The direct
    #: confinement statistic: a dead-end well's core reads ~0 while free
    #: regions read ~0.5+ (displacement mobility conflates drift variance
    #: across a cell and separates far more weakly).
    escape_fraction: np.ndarray = field(default=None)

    @property
    def transition_region(self) -> np.ndarray:
        """Per-cell reactivity score 4 q (1 - q); NaN where q is undetermined."""
        return 4.0 * self.q * (1.0 - self.q)


class TabularCommittor:
    """Estimate a committor on a cell discretization from CV trajectories.

    Parameters
    ----------
    n_cells:
        Number of k-means cells when ``cluster_centers`` is not given.
    lag:
        Lag in frames for the stopped transition counts (``counting="lag"``)
        and for the local-moments displacements.
    counting:
        ``"lag"`` (default): stopped fixed-lag transitions with mid-burst
        absorption. ``"first_exit"``: each non-boundary frame contributes one
        transition to the first different cell (or boundary box) its
        trajectory subsequently enters -- the embedded-jump-chain estimator.
        Lag-free, so nothing to tune, at the price of the jump chain's own
        coarse-cell bias; a censored trajectory tail contributes no count.
    posterior_samples:
        Dirichlet posterior re-solves used for the per-cell variance
        (0 disables the variance estimate).
    prior_counts:
        Pseudocount added to BOTH boundary outcomes (source and target) of every
        row during posterior sampling only. Without it a row observed going one
        way exactly once has zero posterior variance -- one observation reads as
        certainty. The point estimate is never touched.
    periodic:
        One entry per CV dimension: the period (e.g. ``2*pi`` for a dihedral in
        radians) or ``None`` for a non-periodic dimension. Clustering and cell
        assignment then use a sin/cos embedding and displacement moments use
        minimum-image differences, so two frames either side of the branch cut
        are treated as adjacent rather than maximally distant. Source/target
        boxes stay in raw coordinates and must not straddle the cut.
    cluster_centers:
        Optional fixed cell centers ``(n_cells, d)``; frames are assigned to
        the nearest center. When omitted, centers come from k-means over the
        pooled trajectory frames.
    """

    def __init__(
        self,
        n_cells: int = 100,
        lag: int = 1,
        counting: str = "lag",
        posterior_samples: int = 20,
        prior_counts: float = 0.0,
        periodic: list[float | None] | None = None,
        cluster_centers: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        if lag < 1:
            raise ValueError(f"lag must be >= 1; got {lag}")
        if prior_counts < 0:
            raise ValueError(f"prior_counts must be >= 0; got {prior_counts}")
        if counting not in ("lag", "first_exit"):
            raise ValueError(
                f"counting must be 'lag' or 'first_exit'; got {counting!r}"
            )
        self.n_cells = int(n_cells)
        self.lag = int(lag)
        self.counting = counting
        self.posterior_samples = int(posterior_samples)
        self.prior_counts = float(prior_counts)
        self.periodic = list(periodic) if periodic is not None else None
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.centers = (
            np.asarray(cluster_centers, dtype=float)
            if cluster_centers is not None
            else None
        )
        self._tree = None

    # ------------------------------------------------------------------ cells
    def _embed(self, points: np.ndarray) -> np.ndarray:
        """Sin/cos-embed periodic dimensions so Euclidean distance wraps.

        A periodic coordinate with period ``p`` maps to
        ``(p/(2 pi)) * (cos(2 pi x / p), sin(2 pi x / p))``; the radius scale
        keeps chord distances comparable to raw distances for small
        separations. Non-periodic dimensions pass through unchanged.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        if self.periodic is None:
            return points
        columns = []
        for d in range(points.shape[1]):
            p = self.periodic[d] if d < len(self.periodic) else None
            if p:
                angle = 2.0 * np.pi * points[:, d] / p
                scale = p / (2.0 * np.pi)
                columns.append(scale * np.cos(angle))
                columns.append(scale * np.sin(angle))
            else:
                columns.append(points[:, d])
        return np.column_stack(columns)

    def _unembed_centers(self, embedded: np.ndarray, dim: int) -> np.ndarray:
        """Map k-means centroids in embedded space back to raw coordinates
        (circular mean via atan2 for periodic dimensions)."""
        centers = np.empty((len(embedded), dim))
        col = 0
        for d in range(dim):
            p = self.periodic[d] if d < len(self.periodic) else None
            if p:
                centers[:, d] = (
                    np.arctan2(embedded[:, col + 1], embedded[:, col]) * p / (2.0 * np.pi)
                )
                col += 2
            else:
                centers[:, d] = embedded[:, col]
                col += 1
        return centers

    def wrap_displacement(self, d: np.ndarray) -> np.ndarray:
        """Minimum-image displacement for periodic dimensions."""
        if self.periodic is None:
            return d
        d = np.array(d, dtype=float, copy=True)
        for dim, p in enumerate(self.periodic):
            if p and dim < d.shape[-1]:
                d[..., dim] = (d[..., dim] + 0.5 * p) % p - 0.5 * p
        return d

    def _fit_centers(self, points: np.ndarray) -> np.ndarray:
        from sklearn.cluster import KMeans

        embedded = self._embed(points)
        n = min(self.n_cells, len(np.unique(embedded, axis=0)))
        kmeans = KMeans(
            n_clusters=n,
            n_init=10,
            random_state=self.seed if self.seed is not None else 0,
        )
        kmeans.fit(embedded)
        centroids = np.asarray(kmeans.cluster_centers_, dtype=float)
        if self.periodic is None:
            return centroids
        return self._unembed_centers(centroids, points.shape[1])

    def assign(self, points: np.ndarray) -> np.ndarray:
        """Nearest-center cell index for each row of ``points`` (wrapped for
        periodic dimensions)."""
        if self.centers is None:
            raise RuntimeError("assign() requires fitted or provided cluster centers.")
        if self._tree is None:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(self._embed(self.centers))
        return self._tree.query(self._embed(points))[1]

    # ------------------------------------------------------------------- fit
    def fit(
        self,
        trajs: list[np.ndarray],
        source: np.ndarray,
        target: np.ndarray,
    ) -> CommittorResult:
        # A 1-D trajectory array is a single-CV time series, one row per frame.
        trajs = [
            t.reshape(-1, 1) if t.ndim == 1 else t
            for t in (np.asarray(t, dtype=float) for t in trajs)
        ]
        if not trajs:
            raise ValueError("Cannot estimate a committor from an empty trajectory list.")
        pooled = np.vstack(trajs)
        if self.centers is None:
            self.centers = self._fit_centers(pooled)
            self._tree = None

        counts, visits = self.count_transitions(trajs, source, target)

        q, q_var, solved = self._solve_with_uncertainty(counts)
        n = len(self.centers)
        rowsum = counts.sum(axis=1)
        diagonal = counts[np.arange(n), np.arange(n)]
        escape = np.where(rowsum > 0, 1.0 - diagonal / np.maximum(rowsum, 1.0), np.nan)
        return CommittorResult(
            centers=self.centers,
            q=q,
            q_var=q_var,
            visits=visits,
            n_transitions=int(counts.sum()),
            solved=solved,
            escape_fraction=escape,
        )

    def count_transitions(
        self,
        trajs: list[np.ndarray],
        source: np.ndarray,
        target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stopped transition counts and per-cell visit counts.

        ``counts`` has shape ``(n_cells, n_cells + 2)``; column ``n_cells`` is
        absorption at the source box, ``n_cells + 1`` at the target box. Also
        usable on held-out trajectories for the Bellman-residual diagnostic.
        """
        trajs = [
            t.reshape(-1, 1) if t.ndim == 1 else t
            for t in (np.asarray(t, dtype=float) for t in trajs)
        ]
        n = len(self.centers)
        counts = np.zeros((n, n + 2), dtype=float)  # columns n: source, n+1: target
        visits = np.zeros(n, dtype=float)
        col_source, col_target = n, n + 1

        for traj in trajs:
            cells = self.assign(traj)
            src = in_box(traj, source)
            tgt = in_box(traj, target)
            np.add.at(visits, cells, 1.0)
            if self.counting == "first_exit":
                self._count_first_exit(
                    counts, cells, src, tgt, col_source, col_target
                )
                continue
            for t in range(len(traj) - 1):
                if src[t] or tgt[t]:
                    continue  # boundary start: q known, no equation needed
                stop = None
                horizon = min(t + self.lag, len(traj) - 1)
                for s in range(t + 1, horizon + 1):
                    if src[s]:
                        stop = col_source
                        break
                    if tgt[s]:
                        stop = col_target
                        break
                if stop is None:
                    if t + self.lag > len(traj) - 1:
                        continue  # truncated window with no boundary hit: no sample
                    stop = cells[t + self.lag]
                counts[cells[t], stop] += 1.0
        return counts, visits

    @staticmethod
    def _count_first_exit(counts, cells, src, tgt, col_source, col_target) -> None:
        """First-exit counting for one trajectory.

        Backward pass: ``exit_of[t]`` is the column reached by the first frame
        after ``t`` that changes cell or lands in a boundary box; the final
        (censored) run has no exit and contributes nothing.
        """
        n = len(cells)
        exit_col = None  # exit column for the run currently being scanned
        for t in range(n - 2, -1, -1):
            if src[t + 1]:
                exit_col = col_source
            elif tgt[t + 1]:
                exit_col = col_target
            elif cells[t + 1] != cells[t]:
                exit_col = cells[t + 1]
            # else: same cell, same run -- inherit exit_col from the suffix
            if src[t] or tgt[t]:
                exit_col = None  # boundary frames start nothing and break runs
                continue
            if exit_col is not None:
                counts[cells[t], exit_col] += 1.0
        return

    def local_moments(self, trajs: list[np.ndarray]) -> LocalMoments:
        """Per-cell drift and displacement covariance at this estimator's lag.

        Uses every frame pair ``(t, t + lag)`` inside a trajectory, keyed by the
        cell of the start frame -- boundary-box frames included, since these are
        dynamics statistics, not committor equations.
        """
        trajs = [
            t.reshape(-1, 1) if t.ndim == 1 else t
            for t in (np.asarray(t, dtype=float) for t in trajs)
        ]
        n = len(self.centers)
        dim = self.centers.shape[1]
        samples: list[list[np.ndarray]] = [[] for _ in range(n)]
        for traj in trajs:
            if len(traj) <= self.lag:
                continue
            cells = self.assign(traj[: -self.lag])
            displacements = self.wrap_displacement(traj[self.lag :] - traj[: -self.lag])
            for cell, disp in zip(cells, displacements, strict=True):
                samples[cell].append(disp)

        drift = np.full((n, dim), np.nan)
        covariance = np.full((n, dim, dim), np.nan)
        mobility = np.full(n, np.nan)
        anisotropy = np.full(n, np.nan)
        counts = np.zeros(n)
        for i, rows in enumerate(samples):
            counts[i] = len(rows)
            if len(rows) < 2:
                continue
            data = np.asarray(rows)
            drift[i] = data.mean(axis=0)
            cov = np.cov(data.T, ddof=1).reshape(dim, dim)
            covariance[i] = cov
            mobility[i] = float(np.sqrt(np.trace(cov)))
            eigs = np.linalg.eigvalsh(cov)
            anisotropy[i] = float(np.sqrt(eigs[-1] / max(eigs[0], 1e-12)))
        return LocalMoments(
            drift=drift,
            covariance=covariance,
            mobility=mobility,
            anisotropy=anisotropy,
            n_samples=counts,
        )

    # ------------------------------------------------------------------ solve
    @staticmethod
    def _solvable_cells(counts: np.ndarray) -> np.ndarray:
        """Cells whose committor is determined: boundary reachable via counts.

        A visited cell inside a closed communicating class that never reaches
        either boundary has an undefined committor (the stopped time is
        infinite); such cells are excluded and reported as NaN.
        """
        n = counts.shape[0]
        reaches = counts[:, n:].sum(axis=1) > 0  # direct boundary transitions
        # Reverse BFS: a cell is solvable if some counted path leads to the boundary.
        queue = deque(np.flatnonzero(reaches))
        solvable = reaches.copy()
        incoming = counts[:, :n] > 0  # incoming[i, j]: i -> j counted
        while queue:
            j = queue.popleft()
            for i in np.flatnonzero(incoming[:, j]):
                if not solvable[i]:
                    solvable[i] = True
                    queue.append(i)
        return solvable

    def _solve(self, counts: np.ndarray, solvable: np.ndarray) -> np.ndarray:
        n = counts.shape[0]
        q = np.full(n, np.nan)
        idx = np.flatnonzero(solvable)
        if len(idx) == 0:
            return q
        rows = counts[idx]
        totals = rows.sum(axis=1, keepdims=True)
        P = rows / totals
        P_interior = P[:, idx]  # restrict to solvable interior cells
        b = P[:, n + 1]  # probability of stopping in the target box
        q[idx] = np.linalg.solve(np.eye(len(idx)) - P_interior, b)
        return np.clip(q, 0.0, 1.0, out=q)

    def _solve_with_uncertainty(
        self, counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        solvable = self._solvable_cells(counts)
        q = self._solve(counts, solvable)
        n = counts.shape[0]
        q_var = np.full(n, np.nan)
        if self.posterior_samples > 0 and solvable.any():
            samples = []
            boundary_cols = np.array([n, n + 1])
            for _ in range(self.posterior_samples):
                perturbed = np.zeros_like(counts)
                for i in np.flatnonzero(solvable):
                    support = np.flatnonzero(counts[i])
                    alpha = counts[i, support].astype(float)
                    if self.prior_counts > 0:
                        # Spread prior mass over both boundary outcomes so a
                        # single-outcome row cannot sample as certainty.
                        support = np.union1d(support, boundary_cols)
                        alpha = counts[i, support] + np.where(
                            np.isin(support, boundary_cols), self.prior_counts, 0.0
                        )
                    perturbed[i, support] = self.rng.dirichlet(alpha)
                samples.append(self._solve(perturbed, solvable))
            q_var[solvable] = np.var(np.asarray(samples), axis=0)[solvable]
        return q, q_var, solvable
