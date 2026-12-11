"""Muller-Brown (2-D): A (global min) - C (shallow intermediate) - B."""

from __future__ import annotations

import numpy as np

from ._util import (DescentBasinMixin, box_wall, edges_from_saddles, minima_from_crit,
                    saddles_from_crit)
from .base import Landscape, Truth

# Same parameters/form as trails_md.toy.potentials.MullerBrown (energy_scale 0.1).
_A = np.array([-200.0, -100.0, -170.0, 15.0])
_a = np.array([-1.0, -1.0, -6.5, 0.7])
_b = np.array([0.0, 0.0, 11.0, 0.6])
_c = np.array([-10.0, -10.0, -6.5, 0.7])
_x0 = np.array([1.0, 0.0, -0.5, -1.0])
_y0 = np.array([0.0, 0.5, 1.5, 1.0])

# Label 0 = A, 1 = C (intermediate), 2 = B. Newton-refined; verified in tests.
_SEEDS = {
    "minima": [(0, [-0.558, 1.44]), (1, [-0.05, 0.47]), (2, [0.62, 0.03])],
    "saddles": [((0, 1), [-0.82, 0.62]), ((1, 2), [0.21, 0.29])],
}
_CRIT = {'minima': [(0, [-0.5582236346330243, 1.4417258418046686]), (1, [-0.05001082299820608, 0.4666941048719721]), (2, [0.6234994049308766, 0.02803775852868566])], 'saddles': [((0, 1), [-0.8220015587327323, 0.6243128028148712]), ((1, 2), [0.212486582000662, 0.2929883251073678])]}  # AUTOGEN


def mb_terms(xy: np.ndarray, scale: float):
    dx = xy[:, 0:1] - _x0
    dy = xy[:, 1:2] - _y0
    t = _A * np.exp(_a * dx**2 + _b * dx * dy + _c * dy**2)
    e = scale * t.sum(axis=1)
    g = scale * np.column_stack([(t * (2 * _a * dx + _b * dy)).sum(1), (t * (_b * dx + 2 * _c * dy)).sum(1)])
    return e, g


class MullerBrown(DescentBasinMixin, Landscape):
    """V = 0.1 * sum_k A_k exp(...) at kT = 1 (A->C barrier 10.6 kT, C->B only 0.9 kT:
    C is a shallow intermediate). A weak harmonic wall (k=50) acts outside ``bounds``
    only, so walkers cannot drift off into the flat V = 0 plateau."""

    name = "muller_brown"
    dim = 2
    kT = 1.0
    bounds = np.array([[-1.5, -0.5], [1.2, 2.0]])
    energy_scale = 0.1
    wall_k = 50.0
    descent_lr = 1.5e-3
    core_kT = 3.0

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1.5e-4

    def __init__(self):
        self._truth = None
        if _CRIT is not None:
            self._set_minima(minima_from_crit(_CRIT, self))

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        e = mb_terms(x, self.energy_scale)[0]
        return e + box_wall(x, self.bounds[0], self.bounds[1], self.wall_k)[0]

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        g = mb_terms(x, self.energy_scale)[1]
        return g + box_wall(x, self.bounds[0], self.bounds[1], self.wall_k)[1]

    def truth(self) -> Truth:
        if self._truth is None:
            mins = minima_from_crit(_CRIT, self)
            sads = saddles_from_crit(_CRIT, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads),
                                slow_coordinates=None, notes={"labels": {0: "A", 1: "C", 2: "B"}})
        return self._truth

    def start_state(self):
        return self.truth().minima[0].x.copy()


class MullerBrownHot(MullerBrown):
    """Muller-Brown at kT = 1.5: barriers drop to ~7 kT-equivalents, so the A <-> B exit is reachable by
    plain MD within a few 1e6 steps (mean residence of A ~ 5.6e5 steps). C merges into B."""

    name = "muller_brown_hot"
    kT = 1.5
