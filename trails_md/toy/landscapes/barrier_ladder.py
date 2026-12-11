"""BarrierLadder (2-D): a chain of 5 basins along x behind barriers of about 4.5, 9.5, 19.5 and 29.5 kT (saddle above the left well).

Built for the blind-exploration stress test (H4, H7 in the stress-test plan): a biased method
whose barrier parameter (e.g. OPES BARRIER) is set too low stops on the ladder, one set too high
leaves the physical region; an unbiased method cannot pass the 20 and 30 kT steps at all. The
deepest basin (label 4) sits behind the highest barrier, so the most important state is also the
hardest to reach from the default start (basin 0).

V(x, y) = 16 b_i u^2 (1-u)^2 + E_i + (E_{i+1} - E_i) (3u^2 - 2u^3) + (k_y/2) y^2 + walls,
with i = floor(x) clipped to [0, 3] and u = x - i. Both pieces have zero slope at u = 0, 1, so V
is C^1. Well energies E = 0, -1, -2, -3, -4 kT; barrier tops sit near x = i + 1/2 at about
b_i + (E_i + E_{i+1})/2. kT = 1.
"""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin, box_wall, edges_from_saddles, minima_from_crit, saddles_from_crit
from .base import Landscape, Truth

_CRIT = None  # AUTOGEN (filled in below by _crit())


class BarrierLadder(DescentBasinMixin, Landscape):
    name = "barrier_ladder"
    dim = 2
    kT = 1.0
    bounds = np.array([[-0.6, -0.8], [4.6, 0.8]])
    barriers = np.array([5.0, 10.0, 20.0, 30.0])
    wells = np.array([0.0, -1.0, -2.0, -3.0, -4.0])
    ky = 50.0
    wall_k = 400.0
    dt = 1e-4
    descent_lr = 1e-3
    descent_max_step = 0.02

    def __init__(self):
        self._truth = None
        self._set_minima(self._minima())

    def _parts(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        i = np.clip(np.floor(x[:, 0]), 0, 3).astype(int)
        u = x[:, 0] - i
        b, e0, e1 = self.barriers[i], self.wells[i], self.wells[i + 1]
        return x, u, b, e0, e1

    def energy(self, x):
        x, u, b, e0, e1 = self._parts(x)
        v = 16 * b * u**2 * (1 - u) ** 2 + e0 + (e1 - e0) * (3 * u**2 - 2 * u**3) + 0.5 * self.ky * x[:, 1] ** 2
        w, _ = box_wall(x[:, :1], np.array([0.0]), np.array([4.0]), self.wall_k)
        return v + w

    def gradient(self, x):
        x, u, b, e0, e1 = self._parts(x)
        gx = 16 * b * (2 * u * (1 - u) ** 2 - 2 * u**2 * (1 - u)) + (e1 - e0) * (6 * u - 6 * u**2)
        _, gw = box_wall(x[:, :1], np.array([0.0]), np.array([4.0]), self.wall_k)
        return np.column_stack([gx + gw[:, 0], self.ky * x[:, 1]])

    # minima at the integers (zero slope there by construction); saddles found by 1-D search
    def _minima(self):
        crit = self._crit()
        return minima_from_crit(crit, self)

    def _crit(self):
        mins = [(k, [float(k), 0.0]) for k in range(5)]
        sads = []
        for i in range(4):
            xs = np.linspace(i + 0.05, i + 0.95, 2001)
            pts = np.column_stack([xs, np.zeros_like(xs)])
            x0 = xs[np.argmax(self.energy(pts))]
            for _ in range(60):  # Newton on dV/dx along the line
                p = np.array([[x0, 0.0]])
                g = self.gradient(p)[0, 0]
                h = (self.gradient(p + [1e-6, 0])[0, 0] - self.gradient(p - [1e-6, 0])[0, 0]) / 2e-6
                x0 -= g / h
            sads.append(((i, i + 1), [float(x0), 0.0]))
        return {"minima": mins, "saddles": sads}

    def truth(self) -> Truth:
        if self._truth is None:
            crit = self._crit()
            mins = minima_from_crit(crit, self)
            sads = saddles_from_crit(crit, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads),
                                notes={"barrier_kT_from_left": self.barriers.tolist(), "deepest": 4})
        return self._truth

    def start_state(self):
        return np.array([0.0, 0.0])
