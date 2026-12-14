"""Committor-guided spawner.

Selects restart frames by scoring discretized cells of the CV space with

    S_i = w_t * 4 q_i (1 - q_i)  +  w_u * std(q_i)  +  w_n / visits_i

where ``q_i`` is the tabular committor of cell ``i`` between the configured
source and target boxes, ``std(q_i)`` its Dirichlet-posterior standard
deviation, and ``visits_i`` the number of candidate frames in the cell. Cells
whose committor is undetermined (unvisited, or unable to reach either boundary
in the counted transitions) receive no transition term and the maximum
uncertainty term, so unexplored territory competes on uncertainty + novelty.

This is a transition-REFINEMENT spawner, not a discovery method: it
concentrates sampling where the committor between two already-known basins is
uncertain or steep. Until the target has been reached the transition term is
zero and spawning is exploration (uncertainty + novelty) only; it will not
find a basin it has no box for. Hidden slow coordinates orthogonal to the CVs
make q non-Markovian in the CV space and poorly estimated -- check the held-out
Bellman residual (``trails_md.analysis.committor_diag``). The transition term
can be made to decay (``committor_transition_halflife``) so late-campaign
spawning leans on uncertainty rather than on a front that is already sampled.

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
        committor_refine_rounds: int = 0,
        committor_periodic: list[float | None] | None = None,
        committor_counting: str = "lag",
        committor_membership_k: int | None = 1,
        committor_min_effective_count: float = 5.0,
        committor_transition_halflife: float | None = None,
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
        # budget again.
        self.prior_counts = float(committor_prior_counts)
        # Isocommittor refinement (opt-in): split transition-band cells the
        # counts can fund and re-solve. Off by default: this spawner already
        # oversamples the front, so k-means concentrates cells there on its
        # own -- measured on the toy campaigns, refinement moved the
        # well-funded max |dq| by only -0.015 (WQ) / +0.011 (MB). It earns
        # its keep when the discretization is coarse or fixed (halves the
        # front-straddle error in the exact-solve double-well test).
        self.refine_rounds = int(committor_refine_rounds)
        self.periodic = committor_periodic
        self.counting = committor_counting
        self.membership_k = committor_membership_k
        self.min_effective_count = float(committor_min_effective_count)
        # Optional decay of the transition term (spawn calls; None = off).
        self.transition_halflife = committor_transition_halflife
        self._n_calls = 0
        self._calls_at_fit = 0
        # Optional fixed discretization (mainly for tests); None = k-means.
        self.cluster_centers = None
        # K-means center cache: refitting the discretization every iteration
        # made the spawner O(n^2) over a campaign, and k-means dominated the
        # cost. Centers are reused until the pooled data has doubled since the
        # last fit, so a campaign performs O(log N) k-means runs while cell
        # ASSIGNMENT (cheap) still sees every new frame. The centres are not
        # persisted in checkpoints (a resumed campaign simply refits once); the
        # call counters are (see state_dict).
        self._cached_centers = None
        self._frames_at_fit = 0
        self.probabilistic = bool(probabilistic)
        self.history_window = history_window
        # Per-walker CV trajectories for transition counting; set by the core
        # loop before each sample() call (or by the caller in standalone use).
        self.cv_trajectories: list[np.ndarray] | None = None
        # Latest estimate, exposed for diagnostics / logging.
        self.last_result: CommittorResult | None = None
        self.last_scores: np.ndarray | None = None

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
        self._n_calls += 1
        if len(self.cv_trajectories) == 0:
            # No unbiased dynamics yet (e.g. the first spawn from a possibly
            # steered initial trajectory): nothing to estimate, so explore.
            return self._uniform_choice(cumulative, top_n)

        centers = self.cluster_centers  # an explicit user discretization wins
        n_frames_total = sum(len(t) for t in self.cv_trajectories)
        # With a history window the pool stops growing once the window is full,
        # so "data has doubled" never fires again and the centres would freeze
        # on stale data: refit once the window has turned over instead.
        stale = (
            self.history_window is not None
            and self._n_calls - self._calls_at_fit >= max(int(self.history_window), 1)
        )
        if (
            centers is None
            and self._cached_centers is not None
            and n_frames_total < 2 * self._frames_at_fit
            and not stale
        ):
            centers = self._cached_centers
        refit = centers is None
        estimator = TabularCommittor(
            n_cells=self.n_cells,
            lag=self.lag,
            counting=self.counting,
            membership_k=self.membership_k,
            min_effective_count=self.min_effective_count,
            posterior_samples=self.posterior_samples,
            prior_counts=self.prior_counts,
            refine_rounds=self.refine_rounds,
            periodic=self.periodic,
            cluster_centers=centers,
            seed=self.seed,
        )
        result = estimator.fit(self.cv_trajectories, self.source, self.target)
        if refit:
            self._cached_centers = estimator.centers
            self._frames_at_fit = n_frames_total
            self._calls_at_fit = self._n_calls
        self.last_result = result

        cells = estimator.assign(cumulative)
        n = len(result.centers)
        visits = np.bincount(cells, minlength=n).astype(float)

        # Frames inside a boundary basin are not restart candidates.
        selectable = ~(in_box(cumulative, self.source) | in_box(cumulative, self.target))
        if not selectable.any():
            selectable = np.ones(len(cumulative), dtype=bool)

        scores = self._cell_scores(result, visits)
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

    def state_dict(self) -> dict[str, Any]:
        # _n_calls drives the transition-term half-life decay and the
        # history-window refit schedule; without it a resumed run would restart
        # the decay at full weight. The k-means cache is deliberately not
        # saved: a resumed campaign refits once.
        state = super().state_dict()
        state["n_calls"] = int(self._n_calls)
        state["calls_at_fit"] = int(self._calls_at_fit)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        if state:
            self._n_calls = int(state.get("n_calls", self._n_calls))
            self._calls_at_fit = int(state.get("calls_at_fit", self._calls_at_fit))

    def _uniform_choice(self, cumulative: np.ndarray, top_n: int) -> list[int]:
        selectable = np.flatnonzero(
            ~(in_box(cumulative, self.source) | in_box(cumulative, self.target))
        )
        if selectable.size == 0:
            selectable = np.arange(len(cumulative))
        self.last_result = None
        self.last_scores = None
        return [int(i) for i in self.rng.choice(selectable, size=top_n)]

    def _transition_weight(self) -> float:
        """w_transition, optionally halved every ``transition_halflife`` calls."""
        if not self.transition_halflife:
            return self.w_transition
        return self.w_transition * 0.5 ** (
            (self._n_calls - 1) / self.transition_halflife
        )

    def _cell_scores(
        self, result: CommittorResult, visits: np.ndarray
    ) -> np.ndarray:
        transition = result.transition_region
        std = np.sqrt(result.q_var)
        undetermined = ~np.isfinite(result.q)
        transition = np.where(undetermined, 0.0, transition)
        std = np.where(np.isfinite(std), std, _MAX_STD)
        novelty = 1.0 / np.maximum(visits, 1.0)
        score = (
            self._transition_weight() * transition
            + self.w_uncertainty * std
            + self.w_novelty * novelty
        )
        return score


SpawnerFactory.register("committor", CommittorSpawner)
