"""Tabular committor estimation from short-trajectory data.

The forward committor q(x) = P_x(tau_B < tau_A) -- the probability that
unbiased dynamics started at x reaches the target basin B before the source
basin A (E & Vanden-Eijnden, J. Stat. Phys. 123, 503, 2006) -- is estimated on
a discretization of the CV space rather than in a parameterized model. Each
stored trajectory contributes transition counts from the cell containing a
frame to the cell containing the frame one lag later, **absorbed at the
source/target boxes if either is entered in between** (inspecting only the
window endpoint would under-count basin entries: a trajectory can enter and
leave a basin within one lag). The committor then solves the discrete
boundary-value problem

    q_i = sum_j P_ij q_j        (interior cells)
    q   = 0 on the source box, 1 on the target box

by a direct dense linear solve -- no temporal-difference iteration, no
learning rate. Because each transition-matrix row is estimated conditionally
on its start cell, adaptive placement of new trajectories changes only the
per-row sample counts, never a row's expectation, so adaptively collected
data yields an unbiased estimate.

Per-cell uncertainty comes from re-solving under resampled data (see
:class:`TabularCommittor`).

Assumptions and limits (read before trusting a number)
------------------------------------------------------
* **Markovian in the CV space.** The estimator treats the CV (plus the cell
  discretization) as a sufficient description of the dynamics. A hidden slow
  coordinate orthogonal to the CVs makes q a poor reaction coordinate and the
  stopped counts non-Markovian; no amount of sampling cures that. Check the
  held-out Bellman residual (``trails_md.analysis.committor_diag``) and, when
  possible, calibrate q against direct rollouts.
* **Cell discretization error.** With hard (nearest-centre) cells, the
  default, the committor is treated as constant inside a cell, which biases
  coarse discretizations (q is squashed towards 0.5 and the bias worsens at
  lag 1 where only edge frames cross). ``membership_k > 1`` opts in to *soft*
  memberships: Shepard inverse-distance weights on the ``membership_k``
  nearest centres, a partition-of-unity Galerkin projection of the Bellman
  equation. (It reduces to linear interpolation only in 1-D with a centre on
  each side of the frame; in higher dimensions Shepard weights are not
  linear-exact.) Soft cells give lower bias for coarse cells with plenty of
  data but are unreliable on sparse data: cells that are solvable only through
  shared memberships can return q near 0 or 1 with a deceptively small
  bootstrap spread. Soft mode therefore requires ``min_effective_count``
  membership mass per cell before a cell counts as solvable.
* **Segments, not trajectories.** Windows that would cross the end of a
  segment are dropped unless fully contained, so segments must be
  fixed-length continuations, not segments stopped at a basin hit (a stopped
  segment would lose exactly its absorbing windows).
* **Cost.** The solve is dense (``numpy.linalg.solve``), O(n_cells^3); keep ``n_cells`` in the low
  hundreds (a few thousand at most). The posterior costs ``posterior_samples``
  further solves.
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
    #: regions read ~0.5+ -- unlike displacement statistics, it is not
    #: inflated by drift variation across a cell.
    escape_fraction: np.ndarray = field(default=None)
    #: Per-cell fraction of counted transition mass that landed in a cell whose
    #: committor is undetermined (``solved`` False). That mass is excluded from
    #: the solve (rows are renormalised over resolved outcomes), NOT treated as
    #: reaching either basin. A large value flags a frontier cell whose q is
    #: conditional on the resolved part of its neighbourhood.
    leak_fraction: np.ndarray = field(default=None)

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
        Lag in frames for the stopped transition counts (``counting="lag"``).
    membership_k:
        Number of nearest centres sharing each frame (Shepard inverse-distance
        weights). ``1`` (default; ``None`` is the same) is the classic hard
        nearest-centre estimator. ``> 1`` opts in to soft memberships (a
        partition-of-unity Galerkin projection): lower bias for coarse cells
        with plenty of data, unreliable on sparse data. Only
        ``counting="lag"`` supports soft memberships; ``"first_exit"`` is
        always hard.
    min_effective_count:
        Soft mode only: minimum membership mass (sum of start weights) a cell
        needs before it is marked solvable; cells below it are reported as NaN
        like unresolved hard cells. Ignored for hard cells.
    counting:
        ``"lag"`` (default): stopped fixed-lag transitions with mid-burst
        absorption; windows crossing a segment end are dropped. ``"first_exit"``: each non-boundary frame contributes one
        transition to the first different cell (or boundary box) its
        trajectory subsequently enters -- the embedded-jump-chain estimator.
        Lag-free, so nothing to tune, at the price of the jump chain's own
        coarse-cell bias; a censored trajectory tail contributes no count.
    posterior_samples:
        Re-solves used for the per-cell variance (0 disables it). Hard cells:
        Dirichlet posterior with counts divided by ``lag`` (overlapping
        windows are correlated; this is an effective-sample-size inflation,
        approximate). Soft cells: block bootstrap (blocks of ``lag``
        consecutive windows), a partial correction for within-segment
        correlation.
    prior_counts:
        Pseudocount on BOTH boundary outcomes (source and target) of every
        row during posterior sampling only. Without it a row observed going one
        way exactly once has zero posterior variance -- one observation reads as
        certainty. Hard cells add it to the Dirichlet counts; soft cells draw a
        Poisson(prior_counts) pseudo-count per cell and outcome in every
        bootstrap sample, so one-sided data still shows spread. The point
        estimate is never touched.
    refine_rounds:
        Isocommittor refinement passes (0 = off). Each pass splits every cell
        whose committor lies inside ``refine_band`` and whose transition
        counts are at least ``refine_min_counts`` (so the children stay
        estimable) into two cells -- 2-means on the cell's member frames,
        periodic-aware -- then recounts and re-solves. This attacks the one
        error mode more sampling cannot fix: a cell straddling the steep
        committor front carries an O(cell * |grad q|) constant-in-cell bias.
        The total cell count is capped at 4x the initial discretization.
    refine_band:
        Committor interval whose cells are eligible for splitting.
    refine_min_counts:
        Minimum transition counts a cell needs before it may be split.
    periodic:
        One entry per CV dimension: the period (e.g. ``2*pi`` for a dihedral in
        radians) or ``None`` for a non-periodic dimension. Clustering and cell
        assignment then use a sin/cos embedding, so two frames either side of
        the branch cut are treated as adjacent rather than maximally distant. Source/target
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
        membership_k: int | None = 1,
        min_effective_count: float = 5.0,
        posterior_samples: int = 20,
        prior_counts: float = 0.0,
        refine_rounds: int = 0,
        refine_band: tuple[float, float] = (0.2, 0.8),
        refine_min_counts: int = 60,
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
        if membership_k is not None and membership_k < 1:
            raise ValueError(f"membership_k must be >= 1; got {membership_k}")
        self.membership_k = 1 if membership_k is None else int(membership_k)
        self.min_effective_count = float(min_effective_count)
        self.posterior_samples = int(posterior_samples)
        self.prior_counts = float(prior_counts)
        if refine_rounds < 0:
            raise ValueError(f"refine_rounds must be >= 0; got {refine_rounds}")
        self.refine_rounds = int(refine_rounds)
        self.refine_band = (float(refine_band[0]), float(refine_band[1]))
        self.refine_min_counts = int(refine_min_counts)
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
        if len(self.periodic) != points.shape[1]:
            raise ValueError(
                f"periodic has {len(self.periodic)} entries but the CV space "
                f"has {points.shape[1]} dimension(s); give one period (or "
                f"None) per dimension."
            )
        columns = []
        for d in range(points.shape[1]):
            p = self.periodic[d]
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
            p = self.periodic[d]
            if p:
                centers[:, d] = (
                    np.arctan2(embedded[:, col + 1], embedded[:, col]) * p / (2.0 * np.pi)
                )
                col += 2
            else:
                centers[:, d] = embedded[:, col]
                col += 1
        return centers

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
        # Cap anchored to the configured n_cells (not the incoming centers), so
        # a caller re-feeding already-refined centers cannot compound 4x growth
        # fit after fit.
        max_cells = 4 * max(self.n_cells, 1)
        for _ in range(self.refine_rounds):
            q_now = self._point_estimate(trajs, source, target, counts)
            if not self._refine_once(pooled, counts, q_now, max_cells):
                break
            counts, visits = self.count_transitions(trajs, source, target)

        n = len(self.centers)
        if self._is_soft(pooled.shape[1]):
            trans = self._soft_transitions(trajs, source, target)
            q, q_var, solved, leak = self._solve_soft(trans)
        else:
            q, q_var, solved = self._solve_with_uncertainty(counts)
            leak = self._hard_leak(counts, solved)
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
            leak_fraction=leak,
        )

    # ------------------------------------------------------- soft memberships
    def _k(self, dim: int) -> int:
        k = self.membership_k
        return int(max(1, min(k, len(self.centers))))

    def _is_soft(self, dim: int) -> bool:
        return self.counting == "lag" and self._k(dim) > 1

    def _memberships(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shepard weights on the ``k`` nearest centres, shape ``(T, k)`` each.

        In 1-D with k=2 this is linear interpolation only when the two nearest
        centres lie on opposite sides of the frame; otherwise (and in d > 1) it
        is a first-order partition of unity, not an interpolant. Weights below 1e-3 are zeroed (and the rest
        renormalised) so a frame sitting on a centre is a hard member of it.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        k = self._k(points.shape[1])
        self.assign(points[:1])  # builds the tree
        dist, idx = self._tree.query(self._embed(points), k=k)
        dist = dist.reshape(len(points), k)
        idx = idx.reshape(len(points), k)
        w = 1.0 / np.maximum(dist, 1e-12)
        w /= w.sum(axis=1, keepdims=True)
        w = np.where(w < 1e-3, 0.0, w)
        w /= w.sum(axis=1, keepdims=True)
        return idx, w

    @staticmethod
    def _lag_windows(boundary, lag):
        """Start frames, absorption flag and outcome for stopped-lag windows.

        Only windows lying wholly inside the segment (``t + lag <= T - 1``) are
        kept, whether or not they absorb. Keeping truncated windows only when
        they absorbed would select on the outcome (survivorship bias towards
        absorption); dropping all of them selects on ``t`` alone, which is
        independent of what the window does.
        """
        n_frames = len(boundary)
        if n_frames < 2:
            return (np.empty(0, dtype=int),) * 3 + (np.empty(0, dtype=bool),)
        idx = np.where(boundary, np.arange(n_frames), n_frames)
        nxt = np.minimum.accumulate(idx[::-1])[::-1]  # first boundary frame >= t
        t = np.flatnonzero(~boundary[: n_frames - 1])
        t = t[t + lag <= n_frames - 1]
        first_hit = nxt[t + 1]
        absorbed = first_hit <= t + lag
        hit_safe = np.minimum(first_hit, n_frames - 1)
        return t, first_hit, hit_safe, absorbed

    def _soft_transitions(self, trajs, source, target) -> dict[str, np.ndarray]:
        """Per-window soft memberships (start / landing) and outcomes."""
        trajs = [
            t.reshape(-1, 1) if t.ndim == 1 else t
            for t in (np.asarray(t, dtype=float) for t in trajs)
        ]
        pooled = np.vstack(trajs)
        idx_all, w_all = self._memberships(pooled)
        si, sw, li, lw, out, seg = [], [], [], [], [], []
        offset = 0
        n_blocks = 0
        for s_id, traj in enumerate(trajs):
            n_frames = len(traj)
            sl = slice(offset, offset + n_frames)
            offset += n_frames
            src = in_box(traj, source)
            tgt = in_box(traj, target)
            t, _, hit_safe, absorbed = self._lag_windows(src | tgt, self.lag)
            if t.size == 0:
                continue
            outcome = np.where(
                absorbed, np.where(tgt[hit_safe], 1, 0), -1
            )  # 0: source, 1: target, -1: lands in a cell
            land = np.minimum(t + self.lag, n_frames - 1)
            si.append(idx_all[sl][t]); sw.append(w_all[sl][t])
            li.append(idx_all[sl][land]); lw.append(w_all[sl][land])
            out.append(outcome)
            # Bootstrap unit: blocks of ``lag`` consecutive start frames, so
            # the heavily overlapping windows of one block resample together.
            seg.append(n_blocks + t // self.lag)
            n_blocks += -(-n_frames // self.lag)
        k = idx_all.shape[1]
        cat = lambda a, shape, dt: np.concatenate(a) if a else np.empty(shape, dtype=dt)
        return {
            "si": cat(si, (0, k), int), "sw": cat(sw, (0, k), float),
            "li": cat(li, (0, k), int), "lw": cat(lw, (0, k), float),
            "out": cat(out, (0,), int), "seg": cat(seg, (0,), int),
            "n_seg": n_blocks,
        }

    def _assemble(self, trans, keep, weight, prior=None):
        """Galerkin matrices: mass M0, landing M1, boundary masses bA, bB.

        ``prior`` is an optional ``(pA, pB)`` pair of per-cell boundary
        pseudo-counts (posterior sampling only)."""
        n = len(self.centers)
        k = trans["si"].shape[1]
        w = weight * keep
        M0 = np.zeros(n * n)
        M1 = np.zeros(n * n)
        landing = trans["out"] < 0
        for a in range(k):
            for b in range(k):
                M0 += np.bincount(
                    trans["si"][:, a] * n + trans["si"][:, b],
                    weights=w * trans["sw"][:, a] * trans["sw"][:, b],
                    minlength=n * n,
                )
                M1 += np.bincount(
                    trans["si"][:, a] * n + trans["li"][:, b],
                    weights=w * landing * trans["sw"][:, a] * trans["lw"][:, b],
                    minlength=n * n,
                )
        bA = np.zeros(n)
        bB = np.zeros(n)
        for a in range(k):
            bA += np.bincount(trans["si"][:, a], weights=w * (trans["out"] == 0) * trans["sw"][:, a], minlength=n)
            bB += np.bincount(trans["si"][:, a], weights=w * (trans["out"] == 1) * trans["sw"][:, a], minlength=n)
        M0 = M0.reshape(n, n)
        M1 = M1.reshape(n, n)
        if prior is not None:
            pA, pB = prior
            M0 = M0 + np.diag(pA + pB)
            bA = bA + pA
            bB = bB + pB
        return M0, M1, bA, bB

    def _soft_resolved(self, trans):
        """Window mask and solvable-cell set after iteratively dropping windows
        whose start or landing memberships touch an unsolvable cell.

        A cell is solvable if a counted path reaches a boundary and it carries
        at least ``min_effective_count`` membership mass. Dropping windows only
        shrinks the mass and the paths, so the loop is monotone and runs to its
        fixed point: on return ``solvable`` is exactly the solvable set of the
        returned ``keep``."""
        keep = np.ones(len(trans["out"]), dtype=bool)
        while True:
            M0, M1, bA, bB = self._assemble(trans, keep, 1.0)
            solvable = self._solvable_cells(np.hstack([M1, bA[:, None], bB[:, None]]))
            solvable &= M0.diagonal() > 0
            solvable &= M0.sum(axis=1) >= self.min_effective_count
            bad_start = ((~solvable[trans["si"]]) & (trans["sw"] > 0)).any(axis=1)
            bad_land = (trans["out"] < 0) & (
                ((~solvable[trans["li"]]) & (trans["lw"] > 0)).any(axis=1)
            )
            new_keep = keep & ~bad_start & ~bad_land
            if new_keep.sum() == keep.sum():
                return keep, solvable
            keep = new_keep

    @staticmethod
    def _galerkin_solve(M0, M1, bB, solvable):
        n = len(bB)
        q = np.full(n, np.nan)
        idx = np.flatnonzero(solvable)
        if idx.size == 0:
            return q
        A = (M0 - M1)[np.ix_(idx, idx)]
        b = bB[idx]
        try:
            q[idx] = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            q[idx] = np.linalg.lstsq(A, b, rcond=None)[0]
        return np.clip(q, 0.0, 1.0, out=q)

    def _solve_soft(self, trans):
        n = len(self.centers)
        keep, solvable = self._soft_resolved(trans)
        M0, M1, bA, bB = self._assemble(trans, keep, 1.0)
        q = self._galerkin_solve(M0, M1, bB, solvable)
        q_var = np.full(n, np.nan)
        if self.posterior_samples > 0 and solvable.any():
            samples = []
            for _ in range(self.posterior_samples):
                # Poisson(1) multiplicity per block of ``lag`` consecutive
                # windows: a block bootstrap, so the correlation between
                # overlapping windows is respected (at lag 1 it reduces to a
                # window bootstrap, the analogue of the Dirichlet posterior).
                mult = self.rng.poisson(1.0, size=trans["n_seg"])[trans["seg"]]
                prior = None
                if self.prior_counts > 0:
                    # Resampled pseudo-counts (not a deterministic shrink), so
                    # one-sided cells keep a non-zero spread.
                    prior = (
                        self.rng.poisson(self.prior_counts, size=n).astype(float),
                        self.rng.poisson(self.prior_counts, size=n).astype(float),
                    )
                m0, m1, _, b = self._assemble(
                    trans, keep, mult.astype(float), prior
                )
                samples.append(self._galerkin_solve(m0, m1, b, solvable))
            q_var[solvable] = np.var(np.asarray(samples), axis=0)[solvable]
        # Leakage: window mass dropped because it touched an undetermined cell.
        full = self._assemble(trans, np.ones_like(keep), 1.0)[0].sum(axis=1)
        kept = M0.sum(axis=1)
        leak = np.where(full > 0, 1.0 - kept / np.maximum(full, 1e-300), np.nan)
        return q, q_var, solvable, np.clip(leak, 0.0, 1.0)

    def _hard_leak(self, counts, solvable):
        n = counts.shape[0]
        total = counts.sum(axis=1)
        lost = counts[:, :n][:, ~solvable].sum(axis=1)
        return np.where(total > 0, lost / np.maximum(total, 1.0), np.nan)

    def _point_estimate(self, trajs, source, target, counts):
        if self._is_soft(self.centers.shape[1]):
            trans = self._soft_transitions(trajs, source, target)
            keep, solvable = self._soft_resolved(trans)
            M0, M1, _, bB = self._assemble(trans, keep, 1.0)
            return self._galerkin_solve(M0, M1, bB, solvable)
        return self._solve(counts, self._solvable_cells(counts))

    def galerkin_residual(self, trajs, source, target, result) -> float:
        """Mass-weighted RMS Bellman residual of ``result.q`` on held-out
        ``trajs``, in the same (soft) Galerkin form the estimate solves."""
        trans = self._soft_transitions(trajs, source, target)
        ok = np.isfinite(result.q)
        n = len(result.q)
        keep = np.ones(len(trans["out"]), dtype=bool)
        keep &= ~((~ok[trans["si"]]) & (trans["sw"] > 0)).any(axis=1)
        keep &= ~((trans["out"] < 0) & ((~ok[trans["li"]]) & (trans["lw"] > 0)).any(axis=1))
        M0, M1, _, bB = self._assemble(trans, keep, 1.0)
        qz = np.where(ok, result.q, 0.0)
        resid = (M0 - M1) @ qz - bB
        mass = M0.sum(axis=1)
        use = ok & (mass > 0)
        if not use.any():
            return float("nan")
        r = resid[use] / mass[use]
        return float(np.sqrt(np.sum(mass[use] * r**2) / mass[use].sum()))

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
            # Vectorized stopped-lag counting (one O(T) pass, not O(T * lag)):
            # nxt[t] = index of the first boundary frame at or after t (T if
            # none), computed by a reversed running minimum. A start frame t
            # is absorbed at nxt[t+1] when that falls inside its lag window,
            # continues to cells[t + lag] when the full window fits, and is
            # dropped when the window is truncated with no boundary hit.
            n_frames = len(traj)
            t, _, hit_safe, absorbed = self._lag_windows(src | tgt, self.lag)
            if t.size == 0:
                continue
            stop = np.where(
                absorbed,
                np.where(src[hit_safe], col_source, col_target),
                cells[np.minimum(t + self.lag, n_frames - 1)],
            )
            np.add.at(counts, (cells[t], stop), 1.0)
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

    def _refine_once(
        self, pooled: np.ndarray, counts: np.ndarray, q: np.ndarray, max_cells: int
    ) -> bool:
        """One isocommittor refinement pass; returns True if any cell split.

        Candidates are cells whose point-estimate committor lies inside
        ``refine_band`` with at least ``refine_min_counts`` transitions,
        best-funded first, as many as the ``max_cells`` cap admits. Each is
        replaced by the 2-means centroids of its member frames (in the
        periodic embedding, so a split near a branch cut stays wrapped).
        """
        rowsum = counts.sum(axis=1)
        lo, hi = self.refine_band
        candidates = np.flatnonzero(
            np.isfinite(q) & (q >= lo) & (q <= hi) & (rowsum >= self.refine_min_counts)
        )
        room = max_cells - len(self.centers)
        if candidates.size == 0 or room <= 0:
            return False
        candidates = candidates[np.argsort(rowsum[candidates])[::-1]][:room]

        from sklearn.cluster import KMeans

        cells = self.assign(pooled)
        keep = np.ones(len(self.centers), dtype=bool)
        children: list[np.ndarray] = []
        for cell in candidates:
            members = self._embed(pooled[cells == cell])
            if len(np.unique(members, axis=0)) < 2:
                continue  # degenerate cell: nothing to split along
            km = KMeans(n_clusters=2, n_init=3,
                        random_state=self.seed if self.seed is not None else 0)
            km.fit(members)
            pair = np.asarray(km.cluster_centers_, dtype=float)
            if self.periodic is not None:
                pair = self._unembed_centers(pair, pooled.shape[1])
            keep[cell] = False
            children.append(pair)
        if not children:
            return False
        self.centers = np.vstack([self.centers[keep]] + children)
        self._tree = None
        return True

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
        # Mass that landed in a cell with undetermined q is UNRESOLVED, not
        # "reached A": restrict each row to resolved outcomes (solvable cells
        # and the two boundaries) and renormalise. Dropping it from the
        # numerator only (the old behaviour) silently counted every leak as an
        # arrival in A, biasing q low and breaking q + q_swapped = 1.
        resolved = np.concatenate([solvable, [True, True]])
        rows = counts[idx] * resolved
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
                    # Overlapping lag windows are correlated: deflate the
                    # counts by the lag as a crude effective-sample-size.
                    alpha = counts[i, support].astype(float) / self.lag
                    if self.prior_counts > 0:
                        # Spread prior mass over both boundary outcomes so a
                        # single-outcome row cannot sample as certainty.
                        support = np.union1d(support, boundary_cols)
                        alpha = counts[i, support] / self.lag + np.where(
                            np.isin(support, boundary_cols), self.prior_counts, 0.0
                        )
                    perturbed[i, support] = self.rng.dirichlet(alpha)
                samples.append(self._solve(perturbed, solvable))
            q_var[solvable] = np.var(np.asarray(samples), axis=0)[solvable]
        return q, q_var, solvable
