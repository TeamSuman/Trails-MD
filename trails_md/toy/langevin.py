"""Overdamped Langevin (Brownian) dynamics on a 2-D potential.

Euler-Maruyama with the same convention as PathGennie's toy engine
(``pathgennie/core/toy.py``, MIT License, Copyright (c) 2025 Dibyendu Maity):

    x_{t+1} = x_t - (grad V / gamma) dt + sqrt(2 kT dt / gamma) xi,

so both the Trails-MD committor campaigns and the PathGennie baseline in the
SBAM benchmarks integrate *identical* dynamics and differ only in policy.
"""

from __future__ import annotations

import numpy as np


class OverdampedLangevin:
    def __init__(self, potential, dt: float = 0.002, kT: float = 1.0, gamma: float = 1.0):
        self.potential = potential
        self.dt = float(dt)
        self.kT = float(kT)
        self.gamma = float(gamma)
        self._noise = np.sqrt(2.0 * self.kT * self.dt / self.gamma)

    def run_batch(self, starts: np.ndarray, n_steps: int, seed: int) -> np.ndarray:
        """Integrate ``n_walkers`` independent walkers simultaneously.

        Returns positions of shape ``(n_steps + 1, n_walkers, 2)``. Identical
        physics to :meth:`run` (one vectorized force evaluation per step); the
        noise stream differs from per-walker :meth:`run` calls, so a batch run
        is reproducible against itself, not against a serial replay.
        """
        rng = np.random.default_rng(seed)
        starts = np.atleast_2d(np.asarray(starts, dtype=float))
        n_walkers = len(starts)
        traj = np.empty((int(n_steps) + 1, n_walkers, 2), dtype=float)
        pos = starts.copy()
        traj[0] = pos
        drift = self.dt / self.gamma
        noise = self._noise * rng.standard_normal((int(n_steps), n_walkers, 2))
        for t in range(int(n_steps)):
            force = -self.potential.gradient(pos)
            pos = pos + force * drift + noise[t]
            traj[t + 1] = pos
        return traj

    def run(self, start: np.ndarray, n_steps: int, seed: int) -> np.ndarray:
        """Integrate ``n_steps`` steps; returns positions of shape (n_steps+1, 2)."""
        rng = np.random.default_rng(seed)
        traj = np.empty((int(n_steps) + 1, 2), dtype=float)
        pos = np.asarray(start, dtype=float).copy()
        traj[0] = pos
        drift = self.dt / self.gamma
        for t in range(1, int(n_steps) + 1):
            force = -self.potential.gradient(pos.reshape(1, 2))[0]
            pos = pos + force * drift + self._noise * rng.standard_normal(2)
            traj[t] = pos
        return traj
