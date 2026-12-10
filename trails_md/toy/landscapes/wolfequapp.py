"""Wolfe-Quapp (2-D): two competing channels between A (upper left) and B (lower right)."""

from __future__ import annotations

import numpy as np

from ._util import DescentBasinMixin, edges_from_saddles, minima_from_crit, saddles_from_crit
from .base import Landscape, Truth

# 0 = A (-1.17, 1.48), 1 = C (shallow, -0.82, -1.37), 2 = B (1.12, -1.49).
# Left channel A-C (then C-B over a 0.16 raw-unit barrier), right channel A-B direct.
_SEEDS = {
    "minima": [(0, [-1.174, 1.477]), (1, [-0.822, -1.367]), (2, [1.124, -1.485])],
    "saddles": [((0, 1), [-1.022, -0.116]), ((1, 2), [-0.303, -1.401]), ((0, 2), [0.941, 0.131])],
}
_CRIT = {'minima': [(0, [-1.1740560572097627, 1.4770870591140515]), (1, [-0.8219078272217266, -1.3667295891454383]), (2, [1.1241017554091366, -1.4852742781258972])], 'saddles': [((0, 1), [-1.022244487395125, -0.11606226638381817]), ((1, 2), [-0.3032105577484423, -1.401337588600029]), ((0, 2), [0.9409694802021209, 0.1312517227043224])]}  # AUTOGEN


class WolfeQuapp(DescentBasinMixin, Landscape):
    """V = x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.3x + 0.1y, kT = 0.55 so the left (via C)
    and right channels are ~10 and ~11 kT. Self-confining (quartic)."""

    name = "wolfe_quapp"
    dim = 2
    kT = 0.55
    bounds = np.array([[-2.0, -2.0], [2.0, 2.0]])
    descent_lr = 2e-3
    descent_max_step = 0.1
    core_kT = 3.0

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1e-3

    def __init__(self):
        self._truth = None
        if _CRIT is not None:
            self._set_minima(minima_from_crit(_CRIT, self))

    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        a, b = x[:, 0], x[:, 1]
        return a**4 + b**4 - 2 * a**2 - 4 * b**2 + a * b + 0.3 * a + 0.1 * b

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        a, b = x[:, 0], x[:, 1]
        return np.column_stack([4 * a**3 - 4 * a + b + 0.3, 4 * b**3 - 8 * b + a + 0.1])

    def truth(self) -> Truth:
        if self._truth is None:
            mins = minima_from_crit(_CRIT, self)
            sads = saddles_from_crit(_CRIT, self)
            self._truth = Truth(minima=mins, saddles=sads, edges=edges_from_saddles(sads),
                                notes={"labels": {0: "A", 1: "C", 2: "B"}})
        return self._truth

    def start_state(self):
        return self.truth().minima[0].x.copy()
