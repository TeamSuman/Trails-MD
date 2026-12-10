"""Batched analogue of PathGennie's Engine protocol for the toy landscapes."""

from __future__ import annotations

import numpy as np

from .integrators import Segment, maxwell_boltzmann, run


class ToyEngine:
    """Runs swarms of walkers on a Landscape and counts every integrated step.

    ``steps_used`` is the budget currency: each walker-step counts one, so
    ``run_swarm`` on n walkers for k steps adds n*k. ``gamma=None`` uses the Einstein
    value kT / (mass D0) (BAOAB only)."""

    def __init__(self, land, scheme: str = "overdamped", dt: float = 1e-3, gamma: float | None = None,
                 mass: float = 1.0, extra_force=None):
        if scheme not in ("overdamped", "baoab"):
            raise ValueError(f"unknown scheme {scheme!r}")
        self.land, self.scheme, self.dt, self.mass = land, scheme, float(dt), float(mass)
        self.gamma = float(gamma) if gamma is not None else land.kT / (mass * land.D0)
        self.extra_force = extra_force
        self.steps_used = 0

    def run_swarm(self, x0s, v0s=None, n_steps: int = 1, rng: np.random.Generator | None = None,
                  stride: int = 1, randomize_velocities: bool = True, extra_force=None) -> Segment:
        if rng is None:
            raise ValueError("an explicit numpy Generator is required")
        x0s = np.atleast_2d(np.asarray(x0s, dtype=float))
        v0 = None
        if self.scheme == "baoab":
            if randomize_velocities or v0s is None:
                v0 = maxwell_boltzmann(self.land, x0s.shape[0], self.mass, rng)
            else:
                v0 = np.atleast_2d(np.asarray(v0s, dtype=float))
        seg = run(self.land, x0s, n_steps, self.dt, rng, scheme=self.scheme, v0=v0, stride=stride,
                  gamma=self.gamma, mass=self.mass, extra_force=extra_force or self.extra_force)
        self.steps_used += x0s.shape[0] * int(n_steps)
        return seg
