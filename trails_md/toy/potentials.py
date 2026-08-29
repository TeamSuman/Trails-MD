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


class EntropicCorridor:
    """Flat-bottomed corridor with isotropic side pockets: an entropic barrier.

    The accessible region is the union of a straight channel (half-width 0.4
    along the x-axis from 0 to 6) and two round pockets hanging off it at
    x = 3 (above) and x = 4.5 (below). The potential is zero inside and rises
    as ``k_wall * d^2`` with distance ``d`` outside, so inside the region the
    dynamics are pure diffusion: the A -> B "barrier" is length, not energy.
    The committor is flat/undetermined over most of the channel early in a
    campaign, so the landscape stress-tests how a spawn policy explores when
    its committor terms carry no signal.
    """

    LENGTH = 6.0
    HALF_WIDTH = 0.4
    POCKETS = ((3.0, 1.15, 0.9), (4.5, -1.15, 0.9))  # (x, y, radius)

    def __init__(self, k_wall: float = 25.0):
        self.k_wall = float(k_wall)

    def _outside_distance(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        x, y = xy[:, 0], xy[:, 1]
        # distance to the channel: to the segment (0,0)-(L,0), minus half-width
        seg = np.hypot(np.clip(x, 0.0, self.LENGTH) - x, y)
        d = seg - self.HALF_WIDTH
        for px, py, r in self.POCKETS:
            d = np.minimum(d, np.hypot(x - px, y - py) - r)
        return np.maximum(d, 0.0)

    def energy(self, xy: np.ndarray) -> np.ndarray:
        return self.k_wall * self._outside_distance(xy) ** 2

    def gradient(self, xy: np.ndarray, h: float = 1e-5) -> np.ndarray:
        """Central-difference gradient (the union distance is piecewise smooth)."""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        grad = np.empty_like(xy)
        for dim in range(2):
            plus, minus = xy.copy(), xy.copy()
            plus[:, dim] += h
            minus[:, dim] -= h
            grad[:, dim] = (self.energy(plus) - self.energy(minus)) / (2 * h)
        return grad


class DeadEndWells:
    """Two reactive wells (A, B) with a deep, narrow dead-end well (D) off
    the path.

    A and B sit at (-2, 0) and (+2, 0), depth ~5 kT, connected over a ~5 kT
    saddle near the origin. D hangs under the saddle approach: depth ~10 kT
    and high curvature, so at kT = 1 a walker spawned inside neither escapes
    within a segment nor learns anything -- restarts placed there are wasted
    budget, and its cells stay committor-undetermined for a long time. The
    landscape stress-tests how a spawn policy budgets around such a trap, and
    is where the per-cell escape fraction (a trap core reads ~0.02 against a
    reactive-path median of ~0.5) is validated as the confinement diagnostic.
    """

    #: (depth, curvature, x0, y0) of each Gaussian well. D sits directly
    #: under the saddle approach: walkers crossing near (0, 0) that dip below
    #: y ~ -0.3 slide into it, so exploration genuinely risks the trap.
    WELLS = (
        (5.0, 1.0, -2.0, 0.0),  # A
        (5.0, 1.0, 2.0, 0.0),  # B
        (10.0, 10.0, 0.0, -0.9),  # D (deep, narrow)
    )
    #: True minima (confinement shifts them slightly off the well centres):
    #: V(A) = V(B) = -4.84, V(D) = -10.08; the direct A -> B route passes
    #: V ~ -0.18 near the origin, so the barrier is ~4.7 kT and escape from
    #: D ~9.9 kT at kT = 1.
    minima = {
        "A": np.array([-1.969417, 0.0]),
        "B": np.array([1.969417, 0.0]),
        "D": np.array([0.0, -0.899121]),
    }

    def __init__(self, confinement: float = 0.01):
        self.confinement = float(confinement)

    def energy(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        x, y = xy[:, 0], xy[:, 1]
        v = self.confinement * (x**2 + y**2) ** 2
        for depth, curv, x0, y0 in self.WELLS:
            v = v - depth * np.exp(-curv * ((x - x0) ** 2 + (y - y0) ** 2))
        return v

    def gradient(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        x, y = xy[:, 0], xy[:, 1]
        r2 = x**2 + y**2
        gx = self.confinement * 4.0 * r2 * x
        gy = self.confinement * 4.0 * r2 * y
        for depth, curv, x0, y0 in self.WELLS:
            g = depth * curv * 2.0 * np.exp(-curv * ((x - x0) ** 2 + (y - y0) ** 2))
            gx = gx + g * (x - x0)
            gy = gy + g * (y - y0)
        return np.column_stack([gx, gy])
