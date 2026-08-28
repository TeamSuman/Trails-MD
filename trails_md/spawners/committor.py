"""Committor-guided spawner (SBAM Phase 0, tabular variant).

Selects restart frames by scoring discretized cells of the CV space with the
search policy of SBAM section 40.2:

    S_i = w_t * 4 q_i (1 - q_i)  +  w_u * std(q_i)  +  w_n / visits_i

where ``q_i`` is the tabular committor of cell ``i`` between the configured
source and target boxes, ``std(q_i)`` its Dirichlet-posterior standard
deviation, and ``visits_i`` the number of candidate frames in the cell. Cells
whose committor is undetermined (unvisited, or unable to reach either boundary
in the counted transitions) receive no transition term and the maximum
uncertainty term, so unexplored territory competes on uncertainty + novelty.

The committor is re-estimated each iteration from the per-walker CV
trajectories, which the core loop supplies via the ``cv_trajectories``
attribute (the same wiring pattern as ``MSMSpawner.msm_result``): transition
counting needs walker boundaries, which the pooled point cloud alone cannot
provide. Frames inside the source or target box are never selected -- a walker
respawned inside a basin spends its whole burst rediscovering it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from trails_md.msm.committor import CommittorResult, TabularCommittor, in_box

from .base import Spawner, SpawnerFactory
from .density import _cumulative_points, _weighted_choice

#: Standard deviation assigned to cells with an undetermined committor: the
#: largest possible standard deviation of a [0, 1]-valued quantity.
_MAX_STD = 0.5


class CommittorSpawner(Spawner):
    """Spawn from cells scored by tabular committor + uncertainty + novelty."""

    def __init__(
        self,
        committor_source: list[list[float]] | None = None,
        committor_target: list[list[float]] | None = None,
        committor_cells: int = 100,
        committor_lag: int = 1,
        committor_w_transition: float = 1.0,
        committor_w_uncertainty: float = 1.0,
        committor_w_novelty: float = 1.0,
        committor_posterior_samples: int = 20,
        committor_prior_counts: float = 0.5,
        committor_trap_penalty: float = 0.0,
        committor_w_geometry: float = 0.0,
        committor_w_frontier: float = 0.0,
        committor_periodic: list[float | None] | None = None,
        committor_counting: str = "lag",
        probabilistic: bool = True,
        history_window: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if committor_source is None:
            raise ValueError(
                "spawn_scheme: committor requires 'committor_source' -- the CV-space "
                "box ([lo, hi] per dimension) of the source basin A."
            )
        if committor_target is None:
            raise ValueError(
                "spawn_scheme: committor requires 'committor_target' -- the CV-space "
                "box ([lo, hi] per dimension) of the target basin B."
            )
        self.source = np.asarray(committor_source, dtype=float)
        self.target = np.asarray(committor_target, dtype=float)
        self.n_cells = int(committor_cells)
        self.lag = int(committor_lag)
        self.w_transition = float(committor_w_transition)
        self.w_uncertainty = float(committor_w_uncertainty)
        self.w_novelty = float(committor_w_novelty)
        self.posterior_samples = int(committor_posterior_samples)
        # Posterior-only pseudocount on the two boundary outcomes: without it a
        # cell observed once reads as certain and never attracts uncertainty
        # budget again (SBAM Phase 1 variance floor).
        self.prior_counts = float(committor_prior_counts)
        # ALL THREE auxiliary terms default OFF, by measurement, not taste
        # (benchmarks/sbam_toy/geometry_benchmark.py, 15 seeds, paired):
        # - trap_penalty (escape-fraction based; escape separates a dead-end
        #   core from the path by 25x where mobility manages barely 1.5x):
        #   on the dead-end toy the untreated policy already starves the trap
        #   (~4% of respawns) because the uncertainty term is bounded at 0.5
        #   and stuck walkers collapse their cells' novelty -- the penalty
        #   removed the residual 4% but trended SLOWER to the target.
        # - w_geometry (anisotropy corridor bonus): channel and pocket cells'
        #   anisotropy distributions fully overlap at k-means resolution.
        # - w_frontier: 0.5 measurably slowed Wolfe-Quapp (23.1k vs 16.7k
        #   median steps); 0.1 was indistinguishable from 0 (6/15 paired
        #   wins). All remain available as opt-in knobs.
        self.trap_penalty = float(committor_trap_penalty)
        self.w_geometry = float(committor_w_geometry)
        # Frontier bonus: a cell whose solved-status differs from a nearest
        # neighbour's sits on the resolved/unresolved boundary.
        self.w_frontier = float(committor_w_frontier)
        self.periodic = committor_periodic
        self.counting = committor_counting
        # Optional fixed discretization (mainly for tests); None = k-means.
        self.cluster_centers = None
        self.probabilistic = bool(probabilistic)
        self.history_window = history_window
        # Per-walker CV trajectories for transition counting; set by the core
        # loop before each sample() call (or by the caller in standalone use).
        self.cv_trajectories: list[np.ndarray] | None = None
        # Latest estimate, exposed for diagnostics / logging.
        self.last_result: CommittorResult | None = None
        self.last_scores: np.ndarray | None = None
        self.last_moments = None

    def sample(
        self, points: np.ndarray, top_n: int, history: dict[int, Any] | None = None
    ) -> list[int]:
        if self.cv_trajectories is None:
            raise ValueError(
                "CommittorSpawner needs per-walker CV trajectories to count "
                "transitions; set spawner.cv_trajectories before sample()."
            )
        points = np.asarray(points, dtype=float)
        cumulative = _cumulative_points(points, history, self.history_window)

        estimator = TabularCommittor(
            n_cells=self.n_cells,
            lag=self.lag,
            counting=self.counting,
            posterior_samples=self.posterior_samples,
            prior_counts=self.prior_counts,
            periodic=self.periodic,
            cluster_centers=self.cluster_centers,
            seed=self.seed,
        )
        result = estimator.fit(self.cv_trajectories, self.source, self.target)
        self.last_result = result
        # Always computed: one pass over the stored segments, and the moments
        # (drift, mobility, anisotropy) are campaign diagnostics regardless of
        # whether any score term consumes them.
        self.last_moments = estimator.local_moments(self.cv_trajectories)

        cells = estimator.assign(cumulative)
        n = len(result.centers)
        visits = np.bincount(cells, minlength=n).astype(float)

        # Frames inside a boundary basin are not restart candidates.
        selectable = ~(in_box(cumulative, self.source) | in_box(cumulative, self.target))
        if not selectable.any():
            selectable = np.ones(len(cumulative), dtype=bool)

        frontier = self._frontier_cells(estimator, result)
        scores = self._cell_scores(result, visits, self.last_moments, frontier)
        self.last_scores = scores

        candidate_cells = np.unique(cells[selectable])
        cell_scores = scores[candidate_cells]
        if self.probabilistic:
            chosen_cells = _weighted_choice(
                candidate_cells, cell_scores, top_n, rng=self.rng
            )
        else:
            order = candidate_cells[np.argsort(cell_scores)[::-1]]
            repeats = int(np.ceil(top_n / len(order)))
            chosen_cells = np.tile(order, repeats)[:top_n]

        frame_indices = np.flatnonzero(selectable)
        frame_cells = cells[frame_indices]
        return [
            int(self.rng.choice(frame_indices[frame_cells == cell]))
            for cell in chosen_cells
        ]

    def _frontier_cells(self, estimator: TabularCommittor, result: CommittorResult):
        """Boolean mask: cells with a nearest neighbour of opposite
        solved-status (periodic-aware via the estimator's embedding)."""
        if self.w_frontier <= 0 or len(result.centers) < 2:
            return None
        from scipy.spatial import cKDTree

        embedded = estimator._embed(result.centers)
        m = min(4, len(embedded) - 1)
        _, neighbours = cKDTree(embedded).query(embedded, k=m + 1)
        solved = np.isfinite(result.q)
        frontier = np.zeros(len(embedded), dtype=bool)
        for i in range(len(embedded)):
            for j in neighbours[i, 1:]:
                if solved[i] != solved[j]:
                    frontier[i] = True
                    break
        return frontier

    def _cell_scores(
        self,
        result: CommittorResult,
        visits: np.ndarray,
        moments=None,
        frontier=None,
    ) -> np.ndarray:
        transition = result.transition_region
        std = np.sqrt(result.q_var)
        undetermined = ~np.isfinite(result.q)
        transition = np.where(undetermined, 0.0, transition)
        std = np.where(np.isfinite(std), std, _MAX_STD)
        novelty = 1.0 / np.maximum(visits, 1.0)
        score = (
            self.w_transition * transition
            + self.w_uncertainty * std
            + self.w_novelty * novelty
        )
        if frontier is not None and self.w_frontier > 0:
            score = score + self.w_frontier * frontier.astype(float)
        if moments is not None and self.w_geometry > 0:
            # Corridor bonus, only where the committor carries no signal:
            # anisotropy a mapped to a/(1+a) in [0, 1).
            aniso = moments.anisotropy
            bonus = np.where(
                undetermined & np.isfinite(aniso), aniso / (1.0 + aniso), 0.0
            )
            score = score + self.w_geometry * bonus
        if self.trap_penalty > 0 and result.escape_fraction is not None:
            # Information-per-burst scaling: escape fraction relative to the
            # campaign median, clipped to [0, 1]. A cell whose counted
            # transitions almost never leave it yields redundant restarts
            # however uncertain it looks.
            escape = result.escape_fraction
            finite = escape[np.isfinite(escape)]
            median = float(np.median(finite)) if finite.size else np.nan
            if np.isfinite(median) and median > 0:
                rho = np.clip(escape / median, 0.0, 1.0)
                scale = np.where(
                    np.isfinite(escape),
                    1.0 - self.trap_penalty * (1.0 - rho),
                    1.0,
                )
                score = score * scale
        return score


SpawnerFactory.register("committor", CommittorSpawner)
