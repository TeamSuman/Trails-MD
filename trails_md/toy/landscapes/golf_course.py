"""GolfCourse(d): flat unit box with a few small deep Gaussian wells."""

from __future__ import annotations

import numpy as np

from ._util import box_wall
from .base import Landscape, Minimum, Truth


class GolfCourse(Landscape):
    """V = quartic wall outside [0,1]^d (10 kT at 0.2 outside) - sum_k depth exp(-|x-c_k|^2 / 2 w^2),
    kT = 1, depth = 10 kT, w = 0.04, 4 wells at seeded random positions (pairwise
    distance > 0.3, distance to the box centre > 0.2). Start at the box centre. Basins
    = wells (label by distance < 2 w), -1 elsewhere. No saddles/edges (flat plateau)."""

    kT = 1.0
    wall_k = 10.0 / 0.2**4

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1.2e-5

    def __init__(self, d: int = 6, n_wells: int = 4, seed: int = 0, depth: float = 10.0, width: float = 0.04):
        self.dim = int(d)
        self.name = f"golf_course_{d}"
        self.depth, self.width = float(depth), float(width)
        self.bounds = np.array([np.zeros(d), np.ones(d)])
        rng = np.random.default_rng(1000 * d + seed)
        centre = np.full(d, 0.5)
        cs: list[np.ndarray] = []
        while len(cs) < n_wells:
            c = rng.uniform(0.15, 0.85, size=d)
            if np.linalg.norm(c - centre) < 0.2 or any(np.linalg.norm(c - o) < 0.3 for o in cs):
                continue
            cs.append(c)
        self.centers = np.array(cs)
        self._truth = None

    def _gauss(self, x):
        diff = x[:, None, :] - self.centers[None]  # (n, k, d)
        g = np.exp(-(diff**2).sum(-1) / (2 * self.width**2))  # (n, k)
        return diff, g

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        _, g = self._gauss(x)
        return box_wall(x, self.bounds[0], self.bounds[1], self.wall_k, power=4)[0] - self.depth * g.sum(1)

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        diff, g = self._gauss(x)
        gw = (self.depth / self.width**2) * (g[:, :, None] * diff).sum(1)
        return box_wall(x, self.bounds[0], self.bounds[1], self.wall_k, power=4)[1] + gw

    def basin_of(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        dist = np.linalg.norm(x[:, None, :] - self.centers[None], axis=2)
        k = np.argmin(dist, axis=1)
        return np.where(dist[np.arange(len(x)), k] < 2 * self.width, k, -1)

    def truth(self) -> Truth:
        if self._truth is None:
            mins = [Minimum(i, c.copy(), float(self.energy(c[None])[0])) for i, c in enumerate(self.centers)]
            self._truth = Truth(minima=mins, saddles=None, edges=None, slow_coordinates=None,
                                notes={"flat_plateau": True})
        return self._truth

    def start_state(self):
        return np.full(self.dim, 0.5)
