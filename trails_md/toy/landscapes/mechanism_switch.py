"""MechanismSwitch (4-D): A -> I needs (x1, x2); I -> B needs (x3, x4), gated by (x1, x2)."""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin, edges_from_saddles, minima_from_crit, saddles_from_crit
from .base import Landscape, Truth

_R = 1.0 / np.sqrt(2.0)
# Basins 0 = A (u=-1, p=-1), 1 = I (u=+1, p=-1), 2 = B (u=+1, p=+1);
# (x1, x2) = ((u+v)/sqrt2, (u-v)/sqrt2), (x3, x4) = ((p+q)/sqrt2, (p-q)/sqrt2).
_SEEDS = {
    "minima": [
        (0, [-_R, -_R, -_R, -_R]),
        (1, [_R, _R, -_R, -_R]),
        (2, [_R, _R, _R, _R]),
    ],
    "saddles": [((0, 1), [0.0, 0.0, -_R, -_R]), ((1, 2), [_R, _R, 0.0, 0.0])],
}
_CRIT = {'minima': [(0, [-0.7102885513302863, -0.7102885513302863, -0.8347284270675595, -0.8347284270675595]), (1, [0.7069164101192765, 0.7069164101192765, -0.7128978422607131, -0.7128978422607131]), (2, [0.7427651194711302, 0.7427651194711302, 0.7022390036459384, 0.7022390036459384])], 'saddles': [((0, 1), [0.0644043999399136, 0.0644043999399136, -0.7887785619408637, -0.7887785619408637]), ((1, 2), [0.7319667836567214, 0.7319667836567214, 0.010225587733223011, 0.010225587733223011])]}  # AUTOGEN


class MechanismSwitch(DescentBasinMixin, Landscape):
    """V = h1 (u^2-1)^2 + kv v^2/2 + h2(s) (p^2-1)^2 + c (1-s)(p+1) + kq q^2/2, kT = 1,
    with u=(x1+x2)/sqrt2, v=(x1-x2)/sqrt2, p=(x3+x4)/sqrt2, q=(x3-x4)/sqrt2 and
    s = sigmoid(4u) (~1 in the I side of the first switch).

    h1 = 8 kT (A-I barrier). h2(s) = 16 - 8 s is multiplicative in the gate: the (p) barrier is
    8 kT when (x1,x2) is in I and 16 kT in A. The tilt c(1-s)(p+1) (zero at p=-1, so A, I, B are isoenergetic) with c = 30 (> 1.54 h2, the
    critical tilt) removes the p = +1 well entirely while in A, so the only minima are
    A, I, B (no fourth basin 'A with x3x4 switched'); I -> B therefore needs both the
    (x1,x2) transition and then a (x3,x4) transition."""

    name = "mechanism_switch"
    dim = 4
    kT = 1.0
    bounds = np.array([[-2.5] * 4, [2.5] * 4])
    h1 = 8.0
    h2_hi = 16.0
    h2_lo = 8.0
    kv = 16.0
    kq = 16.0
    c = 30.0
    kappa = 4.0
    descent_lr = 1e-3
    descent_max_step = 0.05
    core_kT = 3.0

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 8e-5

    def __init__(self):
        self._truth = None
        if _CRIT is not None:
            self._set_minima(minima_from_crit(_CRIT, self))

    def _uvpq(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return ((x[:, 0] + x[:, 1]) * _R, (x[:, 0] - x[:, 1]) * _R,
                (x[:, 2] + x[:, 3]) * _R, (x[:, 2] - x[:, 3]) * _R)

    def energy(self, x):
        u, v, p, q = self._uvpq(x)
        s = 1.0 / (1.0 + np.exp(-np.clip(self.kappa * u, -50, 50)))
        h2 = self.h2_hi - (self.h2_hi - self.h2_lo) * s
        return (self.h1 * (u**2 - 1) ** 2 + 0.5 * self.kv * v**2
                + h2 * (p**2 - 1) ** 2 + self.c * (1 - s) * (p + 1) + 0.5 * self.kq * q**2)

    def gradient(self, x):
        u, v, p, q = self._uvpq(x)
        s = 1.0 / (1.0 + np.exp(-np.clip(self.kappa * u, -50, 50)))
        sp = self.kappa * s * (1 - s)
        h2 = self.h2_hi - (self.h2_hi - self.h2_lo) * s
        Vu = (4 * self.h1 * u * (u**2 - 1) - (self.h2_hi - self.h2_lo) * sp * (p**2 - 1) ** 2
              - self.c * sp * (p + 1))
        Vv = self.kv * v
        Vp = 4 * h2 * p * (p**2 - 1) + self.c * (1 - s)
        Vq = self.kq * q
        return np.column_stack([(Vu + Vv) * _R, (Vu - Vv) * _R, (Vp + Vq) * _R, (Vp - Vq) * _R])

    def truth(self) -> Truth:
        if self._truth is None:
            mins = minima_from_crit(_CRIT, self)
            sads = saddles_from_crit(_CRIT, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads),
                                slow_coordinates=[0, 1, 2, 3],
                                notes={"labels": {0: "A", 1: "I", 2: "B"}})
        return self._truth

    def start_state(self):
        return self.truth().minima[0].x.copy()
