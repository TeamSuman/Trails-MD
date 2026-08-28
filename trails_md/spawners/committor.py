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
        committor_trap_penalty: float = 0.5,
        committor_w_geometry: float = 0.5,
        committor_w_frontier: float = 0.1,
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
        # Local-moments geometry (SBAM section 14, moment form -- drift and
        # displacement covariance from the stored bursts, no perturbations):
        # trap_penalty scales the WHOLE score of low-mobility cells down (a
        # burst launched where the dynamics barely move learns almost nothing,
        # whatever the uncertainty there); w_geometry adds an anisotropy bonus
        # to undetermined-q cells, steering frontier exploration along
        # corridor-like local dynamics where the committor itself is silent.
        self.trap_penalty = float(committor_trap_penalty)
        self.w_geometry = float(committor_w_geometry)
        # Frontier bonus: a cell whose solved-status differs from a nearest
        # neighbour's sits on the boundary between resolved and unresolved
        # territory; pushing spawns there grows the solved domain directly
        # (sharper than the novelty term, which only counts visits).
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
        self.last_moments = (
            estimator.local_moments(self.cv_trajectories)
            if (self.trap_penalty > 0 or self.w_geometry > 0)
            else None
        )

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
        if moments is not None and self.trap_penalty > 0:
            # Information-per-burst scaling: mobility relative to the campaign
            # median, clipped to [0, 1]. A cell whose dynamics barely move
            # yields redundant restarts however uncertain it looks.
            mobility = moments.mobility
            finite = mobility[np.isfinite(mobility)]
            median = float(np.median(finite)) if finite.size else np.nan
            if np.isfinite(median) and median > 0:
                rho = np.clip(mobility / median, 0.0, 1.0)
                scale = np.where(
                    np.isfinite(mobility),
                    1.0 - self.trap_penalty * (1.0 - rho),
                    1.0,
                )
                score = score * scale
        return score


SpawnerFactory.register("committor", CommittorSpawner)
