"""Standard 2-D benchmark potentials with analytic gradients.

The Muller-Brown parameters and the Wolfe-Quapp form follow the versions
shipped in PathGennie (``pathrefinement/potentials.py`` and
``pathgennie/core/toy.py``, MIT License, Copyright (c) 2025 Dibyendu Maity);
this file re-implements them with analytic gradients and no OpenMM dependency.

Muller-Brown: one curved channel from the top-left basin (A) to the
bottom-right basin (B) through an intermediate minimum -- the standard
single-channel rare-event benchmark. Wolfe-Quapp: two deep wells connected by
TWO saddle channels (left, V = -1.25; right, V = -0.64), the canonical test of
whether a sampler finds competing pathways.
"""

from __future__ import annotations

import numpy as np


class MullerBrown:
    """Muller-Brown potential, scaled so barriers are O(10) at kT = 1."""

    A = np.array([-200.0, -100.0, -170.0, 15.0])
    a = np.array([-1.0, -1.0, -6.5, 0.7])
    b = np.array([0.0, 0.0, 11.0, 0.6])
    c = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])

    #: Named critical points of the raw surface (energy_scale-independent).
    minima = {
        "A": np.array([-0.558224, 1.441726]),  # global minimum, V_raw = -146.70
        "B": np.array([0.623499, 0.028038]),  # V_raw = -108.17
        "C": np.array([-0.050, 0.467]),  # intermediate, V_raw = -80.77
        "SADDLE_1": np.array([-0.822, 0.624]),
        "SADDLE_2": np.array([0.212, 0.293]),
    }

    def __init__(self, energy_scale: float = 0.1):
        self.energy_scale = float(energy_scale)

    def _terms(self, xy: np.ndarray):
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        dx = xy[:, 0:1] - self.x0  # (n, 4)
        dy = xy[:, 1:2] - self.y0
        expo = self.a * dx**2 + self.b * dx * dy + self.c * dy**2
        return dx, dy, self.A * np.exp(expo)

    def energy(self, xy: np.ndarray) -> np.ndarray:
        _, _, terms = self._terms(xy)
        return self.energy_scale * terms.sum(axis=1)

    def gradient(self, xy: np.ndarray) -> np.ndarray:
        dx, dy, terms = self._terms(xy)
        gx = (terms * (2.0 * self.a * dx + self.b * dy)).sum(axis=1)
        gy = (terms * (self.b * dx + 2.0 * self.c * dy)).sum(axis=1)
        return self.energy_scale * np.column_stack([gx, gy])


class WolfeQuapp:
    """Standard Wolfe-Quapp potential:
    V = x^4 + y^4 - 2 x^2 - 4 y^2 + x y + 0.3 x + 0.1 y.
    """

    #: Named critical points (computed from the analytic gradient).
    minima = {
        "A": np.array([-1.174056, 1.477087]),  # V = -6.7625
        "B": np.array([1.124102, -1.485275]),  # V = -6.3690
        "C": np.array([-0.821908, -1.366730]),  # shallow, V = -4.1372
        "SADDLE_LEFT": np.array([-1.0222, -0.1161]),  # V = -1.2513
        "SADDLE_RIGHT": np.array([0.9410, 0.1313]),  # V = -0.6366
    }

    def __init__(self, energy_scale: float = 1.0):
        self.energy_scale = float(energy_scale)

    def energy(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        x, y = xy[:, 0], xy[:, 1]
        v = x**4 + y**4 - 2.0 * x**2 - 4.0 * y**2 + x * y + 0.3 * x + 0.1 * y
        return self.energy_scale * v

    def gradient(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        x, y = xy[:, 0], xy[:, 1]
        gx = 4.0 * x**3 - 4.0 * x + y + 0.3
        gy = 4.0 * y**3 - 8.0 * y + x + 0.1
        return self.energy_scale * np.column_stack([gx, gy])
