"""DecoyTrap (2-D): an easy, shallow decoy state next to the start and a deep target behind a high
barrier in an orthogonal direction.

Built for the blind-exploration stress test (H4, H6): a method that rewards whatever it can reach
cheaply keeps finding the decoy; a method that rewards low free energy has to cross ~12 kT once
before it knows the target exists. Separable, so the truth is exact:

V(x, y) = g(x) + h(y) + walls, each a C^1 double well of the BarrierLadder form
  g: wells at x = 0 (0 kT) and x = 1 (+2 kT); saddle 6.1 kT above A
  h: wells at y = 0 (0 kT) and y = 1 (-6 kT); saddle 12.2 kT above A
Basins: 0 = start A (0, 0), 1 = decoy D (1, 0, +2 kT), 2 = target T (0, 1, -6 kT, deepest),
3 = D+T (1, 1, -4 kT). kT = 1.
"""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin, box_wall, edges_from_saddles, minima_from_crit, saddles_from_crit
from .base import Landscape, Truth


def _dw(z, b, e1):
    """C^1 double well on [0, 1]: wells at 0 (energy 0) and 1 (energy e1), barrier ~ b; and its derivative."""
    v = 16 * b * z**2 * (1 - z) ** 2 + e1 * (3 * z**2 - 2 * z**3)
    dv = 16 * b * (2 * z * (1 - z) ** 2 - 2 * z**2 * (1 - z)) + e1 * (6 * z - 6 * z**2)
    return v, dv


class DecoyTrap(DescentBasinMixin, Landscape):
    name = "decoy_trap"
    dim = 2
    kT = 1.0
    bounds = np.array([[-0.5, -0.5], [1.5, 1.5]])
    bx, ex = 5.0, 2.0  # decoy direction
    by, ey = 15.0, -6.0  # target direction
    wall_k = 400.0
    dt = 1e-4
    descent_lr = 1e-3
    descent_max_step = 0.02

    def __init__(self):
        self._truth = None
        self._set_minima(minima_from_crit(self._crit(), self))

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        gx, _ = _dw(x[:, 0], self.bx, self.ex)
        hy, _ = _dw(x[:, 1], self.by, self.ey)
        w, _ = box_wall(x, np.zeros(2), np.ones(2), self.wall_k)
        return gx + hy + w

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        _, dg = _dw(x[:, 0], self.bx, self.ex)
        _, dh = _dw(x[:, 1], self.by, self.ey)
        _, gw = box_wall(x, np.zeros(2), np.ones(2), self.wall_k)
        return np.column_stack([dg, dh]) + gw

    @staticmethod
    def _saddle_1d(b, e1):
        z = np.linspace(0.05, 0.95, 4001)
        z0 = z[np.argmax(_dw(z, b, e1)[0])]
        for _ in range(60):
            g = _dw(np.array([z0]), b, e1)[1][0]
            h = (_dw(np.array([z0 + 1e-6]), b, e1)[1][0] - _dw(np.array([z0 - 1e-6]), b, e1)[1][0]) / 2e-6
            z0 -= g / h
        return float(z0)

    def _crit(self):
        sx, sy = self._saddle_1d(self.bx, self.ex), self._saddle_1d(self.by, self.ey)
        mins = [(0, [0.0, 0.0]), (1, [1.0, 0.0]), (2, [0.0, 1.0]), (3, [1.0, 1.0])]
        sads = [((0, 1), [sx, 0.0]), ((2, 3), [sx, 1.0]), ((0, 2), [0.0, sy]), ((1, 3), [1.0, sy])]
        return {"minima": mins, "saddles": sads}

    def truth(self) -> Truth:
        if self._truth is None:
            crit = self._crit()
            mins = minima_from_crit(crit, self)
            sads = saddles_from_crit(crit, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads),
                                notes={"decoy": 1, "target": 2, "deepest": 2})
        return self._truth

    def start_state(self):
        return np.array([0.0, 0.0])
