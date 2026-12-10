"""EntropicMaze (2-D): flat corridors with dead ends and a narrow bottleneck before the goal."""

from __future__ import annotations

import numpy as np

from ._util import box_wall
from .base import Landscape, Minimum, Truth

# Corridors as capsules (p, q, radius).
_CAPS = [
    ((0.5, 2.0), (3.5, 2.0), 0.35),   # main corridor
    ((1.5, 2.0), (1.5, 3.5), 0.30),   # dead end 1 (up)
    ((2.5, 2.0), (2.5, 0.5), 0.30),   # dead end 2 (down)
    ((3.5, 2.0), (4.5, 2.0), 0.12),   # narrow bottleneck
    ((5.0, 1.6), (5.0, 2.4), 0.70),   # goal chamber
]
_GOAL = np.array([5.0, 2.0])
_P = np.array([c[0] for c in _CAPS], dtype=float)
_Q = np.array([c[1] for c in _CAPS], dtype=float)
_R = np.array([c[2] for c in _CAPS], dtype=float)


class EntropicMaze(Landscape):
    """V = H * (1 + tanh(sd/w))/2 - 1 kT exp(-|x - goal|^2 / (2*0.5^2)) + soft box wall, kT = 1,
    where sd is the smooth-min signed distance (tau = 0.05) to the union of corridor capsules
    (negative inside), H = 14 kT, w = 0.08. Inside the corridors V is flat (apart from the
    1 kT goal well), so the start -> goal 'barrier' is the 0.12-wide bottleneck, an entropic
    barrier, and the two dead ends are entropic traps.

    There are no energy minima to speak of: ``truth.minima`` lists region representatives
    (0 start chamber, 1 dead end 1 tip, 2 dead end 2 tip, 3 goal). Edges are the corridor
    topology 0-1, 0-2, 0-3."""

    name = "entropic_maze"
    dim = 2
    kT = 1.0
    bounds = np.array([[0.0, 0.0], [6.0, 4.0]])
    H = 14.0
    w = 0.08
    tau = 0.05
    eps = 1e-3
    goal_depth = 1.0
    goal_sigma = 0.5
    wall_k = 20.0

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1.2e-4

    def __init__(self):
        self._truth = None

    def _sd(self, x):
        """Smooth signed distance (n,) and its gradient (n, 2)."""
        pq = _Q - _P  # (m,2)
        L2 = np.maximum((pq**2).sum(1), 1e-12)
        rel = x[:, None, :] - _P[None]  # (n,m,2)
        t = np.clip((rel * pq[None]).sum(-1) / L2, 0.0, 1.0)
        diff = rel - t[..., None] * pq[None]
        dist = np.sqrt((diff**2).sum(-1) + self.eps**2)
        sdi = dist - _R[None]
        a = -sdi / self.tau
        amax = a.max(axis=1, keepdims=True)
        ex = np.exp(a - amax)
        Z = ex.sum(1, keepdims=True)
        sd = -self.tau * (np.log(Z[:, 0]) + amax[:, 0])
        wts = ex / Z
        grad = (wts[..., None] * diff / dist[..., None]).sum(1)
        return sd, grad

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        sd, _ = self._sd(x)
        wall = self.H * 0.5 * (1.0 + np.tanh(sd / self.w))
        goal = -self.goal_depth * np.exp(-((x - _GOAL) ** 2).sum(1) / (2 * self.goal_sigma**2))
        return wall + goal + box_wall(x, self.bounds[0], self.bounds[1], self.wall_k)[0]

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        sd, gsd = self._sd(x)
        sech2 = 1.0 / np.cosh(sd / self.w) ** 2
        gwall = (self.H * 0.5 * sech2 / self.w)[:, None] * gsd
        gg = np.exp(-((x - _GOAL) ** 2).sum(1) / (2 * self.goal_sigma**2))
        ggoal = (self.goal_depth * gg / self.goal_sigma**2)[:, None] * (x - _GOAL)
        return gwall + ggoal + box_wall(x, self.bounds[0], self.bounds[1], self.wall_k)[1]

    def basin_of(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        sd, _ = self._sd(x)
        inside = sd < -0.05
        out = np.full(len(x), -1, dtype=int)
        px, py = x[:, 0], x[:, 1]
        out[inside & (px < 1.0)] = 0
        out[inside & (py > 2.9) & (px > 1.0) & (px < 2.0)] = 1
        out[inside & (py < 1.1) & (px > 2.0) & (px < 3.0)] = 2
        out[inside & (px > 4.4)] = 3
        return out

    def truth(self) -> Truth:
        if self._truth is None:
            pts = [(0, [0.5, 2.0]), (1, [1.5, 3.5]), (2, [2.5, 0.5]), (3, [5.0, 2.0])]
            mins = [Minimum(l, np.array(p), float(self.energy(np.array([p]))[0])) for l, p in pts]
            self._truth = Truth(minima=mins, saddles=None, edges={(0, 1), (0, 2), (0, 3)},
                                notes={"entropic": True, "bottleneck_halfwidth": 0.12})
        return self._truth

    def start_state(self):
        return np.array([0.5, 2.0])
