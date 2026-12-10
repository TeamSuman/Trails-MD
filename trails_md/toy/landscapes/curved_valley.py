"""CurvedValley (2-D): two basins joined by a narrow banana-shaped valley."""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin, edges_from_saddles, minima_from_crit, saddles_from_crit
from .base import Landscape, Truth

_SEEDS = {
    "minima": [(0, [-1.0, 0.0]), (1, [1.0, 0.0])],
    "saddles": [((0, 1), [0.0, -0.8])],
}
_CRIT = {'minima': [(0, [-1.0, 0.0]), (1, [1.0, 0.0])], 'saddles': [((0, 1), [0.0, -0.8])]}  # AUTOGEN


class CurvedValley(DescentBasinMixin, Landscape):
    """V = h (x^2-1)^2 + (k/2) q^2 with q = y - kappa (x^2 - 1); kT = 1.

    The valley floor is the parabola y = kappa (x^2 - 1) (a banana opening upward),
    minima at (+-1, 0), saddle at (0, -kappa) with barrier h = 10 kT. The valley is
    narrow (std sqrt(kT/k) = 0.1) so straight-line interpolation between the basins
    leaves it."""

    name = "curved_valley"
    dim = 2
    kT = 1.0
    bounds = np.array([[-1.8, -1.2], [1.8, 2.0]])
    h = 10.0
    k = 100.0
    kappa = 0.8
    descent_lr = 1e-3
    descent_max_step = 0.05

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 6e-5

    def __init__(self):
        self._truth = None
        if _CRIT is not None:
            self._set_minima(minima_from_crit(_CRIT, self))

    def _q(self, x):
        return x[:, 1] - self.kappa * (x[:, 0] ** 2 - 1.0)

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return self.h * (x[:, 0] ** 2 - 1.0) ** 2 + 0.5 * self.k * self._q(x) ** 2

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        q = self._q(x)
        gx = 4 * self.h * x[:, 0] * (x[:, 0] ** 2 - 1.0) - self.k * q * 2 * self.kappa * x[:, 0]
        return np.column_stack([gx, self.k * q])

    def truth(self) -> Truth:
        if self._truth is None:
            mins = minima_from_crit(_CRIT, self)
            sads = saddles_from_crit(_CRIT, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads))
        return self._truth

    def start_state(self):
        return self.truth().minima[0].x.copy()
