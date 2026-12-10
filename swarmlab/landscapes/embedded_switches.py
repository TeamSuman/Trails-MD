"""EmbeddedSwitches: 5 independent switches + 10 free coordinates, observed through 300 features."""

from __future__ import annotations

import numpy as np

from ._util import box_wall
from .base import Landscape, Minimum, Saddle, Truth


class EmbeddedSwitches(Landscape):
    """Latent x in R^15 = (s_0..s_4, z_0..z_9), kT = 1.

    s_i: double wells h_i (s^2-1)^2 with h = (4, 6, 8, 10 | 8): four local switches and one
    "global" switch (barrier 8). z_j: free diffusion in a box (|z| <= 3.5, quartic wall
    10 (|z|-3.5)^4 outside), irrelevant but long-timescale. 2^5 = 32 basins, label =
    sum_i [s_i > 0] 2^i (pure sign rule, no transition label). Edges: single flips (80);
    one saddle per edge at s_i = 0, other switches at +-1, energy h_i.

    ``observe``: 300 fixed seeded nonlinear features: 280 sigmoids of linear mixtures of
    the 5 switch coordinates (40 'noisy copies' for each local switch, 120 for the global
    one, each with a dominant weight on its own switch plus small random cross terms and
    biases), and 20 from the free coordinates (2 per coordinate: tanh and sin).
    ``true_cvs``: the 5 switch coordinates. slow_coordinates = [0..4]; the free
    coordinates are 'slow but irrelevant'."""

    name = "embedded_switches"
    dim = 15
    kT = 1.0
    heights = np.array([4.0, 6.0, 8.0, 10.0, 8.0])
    zbox = 3.5
    n_features = 300

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 2e-4

    def __init__(self, seed: int = 0):
        self.bounds = np.array([[-2.0] * 5 + [-self.zbox] * 10, [2.0] * 5 + [self.zbox] * 10])
        rng = np.random.default_rng(seed)
        owner = np.concatenate([np.repeat(np.arange(4), 40), np.full(120, 4)])  # 280
        W = rng.normal(0.0, 0.3, size=(280, 5))
        W[np.arange(280), owner] = rng.choice([-1.0, 1.0], 280) * rng.uniform(1.5, 3.0, 280)
        self._W, self._b = W, rng.normal(0.0, 0.5, 280)
        self._zb = rng.normal(0.0, 0.5, 10)
        self._zph = rng.uniform(0, 2 * np.pi, 10)
        self._truth = None

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        s, z = x[:, :5], x[:, 5:]
        zb = self.zbox
        return (self.heights * (s**2 - 1.0) ** 2).sum(1) + box_wall(z, -zb, zb, 10.0, power=4)[0]

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        g = np.zeros_like(x)
        s, z = x[:, :5], x[:, 5:]
        g[:, :5] = 4.0 * self.heights * s * (s**2 - 1.0)
        g[:, 5:] = box_wall(z, -self.zbox, self.zbox, 10.0, power=4)[1]
        return g

    def observe(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        sw = 1.0 / (1.0 + np.exp(-(x[:, :5] @ self._W.T + self._b)))
        z = x[:, 5:]
        return np.hstack([sw, np.tanh(0.7 * z + self._zb), np.sin(0.9 * z + self._zph)])

    def true_cvs(self, x):
        return np.atleast_2d(x)[:, :5].copy()

    def basin_of(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return ((x[:, :5] > 0).astype(int) * (1 << np.arange(5))).sum(1)

    def truth(self) -> Truth:
        if self._truth is None:
            mins, sads, edges = [], [], set()
            for lab in range(32):
                sg = np.array([1.0 if (lab >> i) & 1 else -1.0 for i in range(5)])
                x = np.zeros(15)
                x[:5] = sg
                mins.append(Minimum(lab, x, 0.0))
                for i in range(5):
                    if not (lab >> i) & 1:
                        other = lab | (1 << i)
                        xs = x.copy()
                        xs[i] = 0.0
                        sads.append(Saddle(xs, float(self.heights[i]), (lab, other)))
                        edges.add((lab, other))
            self._truth = Truth(minima=mins, saddles=sads, edges=edges, slow_coordinates=[0, 1, 2, 3, 4],
                                notes={"barriers_kT": self.heights.tolist(), "separable": True})
        return self._truth

    def start_state(self):
        return self.truth().minima[0].x.copy()
