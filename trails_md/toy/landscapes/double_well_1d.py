"""Tiny 1-D double well for dynamics/truth tests."""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin
from .base import Landscape, Minimum, Saddle, Truth


class DoubleWell1D(DescentBasinMixin, Landscape):
    """V = h (x^2 - 1)^2, kT = 1; minima at -1 (label 0), +1 (label 1), saddle at 0."""

    name = "double_well_1d"
    dim = 1
    kT = 1.0
    descent_lr = 1e-2

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 5e-4

    def __init__(self, h: float = 3.0, D0: float = 1.0, kT: float = 1.0):
        self.h = float(h)
        self.D0 = float(D0)
        self.kT = float(kT)
        self.bounds = np.array([[-2.0], [2.0]])
        self.descent_lr = 0.5 / (8 * self.h)
        self._set_minima(self.truth().minima)

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return self.h * (x[:, 0] ** 2 - 1.0) ** 2

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return 4.0 * self.h * x * (x**2 - 1.0)

    def truth(self) -> Truth:
        mins = [Minimum(0, np.array([-1.0]), 0.0), Minimum(1, np.array([1.0]), 0.0)]
        return Truth(minima=mins, saddles=[Saddle(np.array([0.0]), self.h, (0, 1))], edges={(0, 1)})

    def start_state(self):
        return np.array([-1.0])
