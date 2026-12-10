"""Devergne2D: the 2-D curved double well of Devergne et al., PNAS 2026 (SI eq. for the 2D model; the
PLUMED input of github.com/DevergneTimothee/SeedsExploration example/): V = 20 (x^2-1)^2 + 40 (x^2+y-1)^2,
kT = 1. Minima (+-1, 0), saddle (0, 1) at 20 kT. Their Langevin friction 10 (mass 1) gives D0 = 0.1.
Used only as the reproduction check of the Devergne arm, not as a benchmark landscape."""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin, edges_from_saddles, minima_from_crit, saddles_from_crit
from .base import Landscape, Truth

_CRIT = {"minima": [(0, [-1.0, 0.0]), (1, [1.0, 0.0])], "saddles": [((0, 1), [0.0, 1.0])]}


class Devergne2D(DescentBasinMixin, Landscape):
    name = "devergne_2d"
    dim = 2
    kT = 1.0
    D0 = 0.1
    bounds = np.array([[-1.6, -0.6], [1.6, 1.6]])
    dt = 2e-3
    descent_lr = 1e-3
    descent_max_step = 0.02

    def __init__(self):
        self._truth = None
        self._set_minima(minima_from_crit(_CRIT, self))

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return 20 * (x[:, 0] ** 2 - 1) ** 2 + 40 * (x[:, 0] ** 2 + x[:, 1] - 1) ** 2

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        q = x[:, 0] ** 2 + x[:, 1] - 1
        gx = 80 * x[:, 0] * (x[:, 0] ** 2 - 1) + 160 * x[:, 0] * q
        return np.column_stack([gx, 80 * q])

    def truth(self) -> Truth:
        if self._truth is None:
            mins, sads = minima_from_crit(_CRIT, self), saddles_from_crit(_CRIT, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads))
        return self._truth

    def start_state(self):
        return np.array([-1.0, 0.0])
