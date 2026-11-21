"""MaxEnt VAMPNet seeding (Kleiman & Shukla, J. Chem. Theory Comput. 2023, 19, 4377).

Seeds are the frames whose soft assignment to the metastable states of a softmax
VAMPNet has the highest Shannon entropy ``H = -sum_i p_i ln p_i``: frames the
model places between states. There is no grid and no clustering.

The spawner does not compute probabilities itself. The core loop sets
``state_probabilities`` before each ``sample`` call to the probabilities of every
candidate frame, in the canonical pooled order (history iterations from
:func:`pooled_history_iterations`, then the current iteration) -- the same order
in which a spawn index is mapped back to a trajectory frame. ``sample`` refuses
an array that does not match that pool frame for frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Spawner, SpawnerFactory
from .density import _cumulative_points

PROB_FLOOR = 1e-12


def shannon_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Per-frame entropy (natural log) of ``(n_frames, n_states)`` probabilities,
    clipped at ``1e-12`` so that ``0 ln 0`` is 0 to within 3e-11. A row that is
    not finite (a frame without features) gets ``-inf`` and is never chosen
    before a finite one."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"state probabilities must be 2-D; got shape {p.shape}")
    finite = np.all(np.isfinite(p), axis=1)
    q = np.clip(np.where(np.isfinite(p), p, 1.0), PROB_FLOOR, 1.0)
    h = -np.sum(q * np.log(q), axis=1)
    h[~finite] = -np.inf
    return h


def select_max_entropy(probabilities: np.ndarray, top_n: int) -> np.ndarray:
    """Indices of the ``top_n`` highest-entropy frames, without replacement.

    Exact ties are broken by frame order (stable sort). With fewer candidate
    frames than walkers every frame is used once and the ranked list is then
    reused cyclically from the top (``np.resize``), so the walker count is kept.
    This fallback is deterministic cyclic reuse in entropy order, NOT a random
    draw with replacement; no RNG is consumed.
    """
    h = shannon_entropy(probabilities)
    if len(h) == 0:
        raise ValueError("Cannot spawn by entropy: no candidate frames.")
    order = np.argsort(-h, kind="stable")
    if len(order) >= top_n:
        return order[:top_n]
    return np.resize(order, top_n)


class EntropySpawner(Spawner):
    """Spawn from the frames of maximum state-assignment entropy (full history)."""

    def __init__(self, history_window: int | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.history_window = history_window
        # Set by the core loop before every sample() call; see module docstring.
        self.state_probabilities: np.ndarray | None = None

    def sample(
        self, points: np.ndarray, top_n: int, history: dict[int, Any] | None = None
    ) -> list[int]:
        if self.state_probabilities is None:
            raise ValueError(
                "EntropySpawner.sample needs state_probabilities for every "
                "candidate frame (set by the core loop from the VAMPNet state network)."
            )
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        n_pool = len(_cumulative_points(points, history, self.history_window))
        probs = np.asarray(self.state_probabilities, dtype=float)
        if len(probs) != n_pool:
            raise ValueError(
                f"state_probabilities has {len(probs)} rows but the candidate pool "
                f"has {n_pool} frames; they must be aligned frame for frame."
            )
        return [int(i) for i in select_max_entropy(probs, top_n)]


SpawnerFactory.register("entropy", EntropySpawner)
