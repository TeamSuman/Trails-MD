"""HiddenBarrierMBControl (3-D): negative control, z is a plain harmonic well, no wall."""

from __future__ import annotations

import numpy as np

from .hidden_barrier_mb import HiddenBarrierMB

_SEEDS = {
    "minima": [(0, [-0.558, 1.44, 0.0]), (1, [-0.05, 0.47, 0.0]), (2, [0.62, 0.03, 0.0])],
    "saddles": [((0, 1), [-0.82, 0.62, 0.0]), ((1, 2), [0.21, 0.29, 0.0])],
}
_CRIT = {'minima': [(0, [-0.5582236346330243, 1.4417258418046686, 0.0]), (1, [-0.05001082299820608, 0.4666941048719721, 0.0]), (2, [0.6234994049308766, 0.02803775852868566, 0.0])], 'saddles': [((0, 1), [-0.8220015587327323, 0.6243128028148712, 0.0]), ((1, 2), [0.212486582000662, 0.2929883251073678, 0.0])]}  # AUTOGEN


class HiddenBarrierMBControl(HiddenBarrierMB):
    """Same as HiddenBarrierMB but V_z = (k/2) z^2 (k = 16) and no wall; z is irrelevant,
    so truth.slow_coordinates = []. Basins are the 3 MB basins."""

    name = "hidden_barrier_mb_control"
    kz = 16.0

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1.5e-4

    def _crit(self):
        return _CRIT

    def _vz(self, z):
        return 0.5 * self.kz * z**2, self.kz * z

    def _wall(self, x):
        n = x.shape[0]
        return np.zeros(n), np.zeros((n, 2)), np.zeros(n)

    def _slow(self):
        return []
