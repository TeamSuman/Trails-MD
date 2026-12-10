"""HiddenBarrierMB (3-D): MB in (x, y) plus a hidden double well in z that gates a wall."""

from __future__ import annotations

import numpy as np

from ._util import (DescentBasinMixin, box_wall, edges_from_saddles, minima_from_crit,
                    saddles_from_crit)
from .base import Landscape, Truth
from .mullerbrown import mb_terms

# 6 true basins: label = xy_label + 3 * zside, xy_label 0=A, 1=C, 2=B; zside 0 = closed
# well (z=-1, wall on), 1 = open well (z=+1, wall off). Seeds are refined by Newton.
_SEEDS = {
    "minima": [
        (0, [-0.558, 1.44, -1.0]), (1, [-0.05, 0.47, -1.0]), (2, [0.62, 0.03, -1.0]),
        (3, [-0.558, 1.44, 1.0]), (4, [-0.05, 0.47, 1.0]), (5, [0.62, 0.03, 1.0]),
    ],
    "saddles": [
        ((0, 1), [0.0208, 1.3859, -0.9986]),  # closed A-C: flank saddle beside the wall (the centre is index 2)
        ((3, 4), [-0.82, 0.62, 1.0]),  # open A-C
        ((1, 2), [0.21, 0.29, -1.0]), ((4, 5), [0.21, 0.29, 1.0]),
        ((0, 3), [-0.558, 1.44, 0.0]), ((1, 4), [-0.05, 0.47, 0.0]), ((2, 5), [0.62, 0.03, 0.0]),
    ],
}
_CRIT = {'minima': [(0, [-0.5652007201760759, 1.4696029376449635, -0.999669013599361]), (1, [-0.049420019819718365, 0.46656627117878013, -0.9999997344220484]), (2, [0.6234994049308766, 0.02803775852868566, -1.0]), (3, [-0.5582729941145967, 1.4419976963348156, 1.0004852347007527]), (4, [-0.0500067792493064, 0.46669323065516144, 1.0000002700037722]), (5, [0.6234994049308766, 0.02803775852868566, 1.0])], 'saddles': [((0, 1), [0.02083134650027065, 1.3858622456568463, -0.9986177533151278]), ((3, 4), [-0.8220015586595474, 0.6243128027876425, 1.0120191508220804]), ((1, 2), [0.2124865819557241, 0.2929883276277098, -0.9999999999979621]), ((4, 5), [0.21248658200035928, 0.2929883251243497, 1.000000000002038]), ((0, 3), [-0.5621002404030149, 1.4591571410450475, -0.028864784865010075]), ((1, 4), [-0.049711091526172285, 0.4666292783909443, -2.0138582171992647e-05]), ((2, 5), [0.6234994049308766, 0.02803775852868566, -3.1906557510934514e-22])]}  # AUTOGEN

_S1 = np.array([-0.82200156, 0.6243128])  # MB saddle between A and C
_U0 = np.array([-0.76142592, 0.64825194])  # unstable eigenvector there (channel direction)
_U1 = np.array([-0.64825194, -0.76142592])  # across the channel


class HiddenBarrierMB(DescentBasinMixin, Landscape):
    """V = V_MB(x, y) + 8 kT (z^2 - 1)^2 + W s(z) exp(-u^2/2su^2 - w^2/2sw^2), kT = 1.

    (u, w) are coordinates along / across the MB channel at the A-C saddle, W = 25 kT,
    su = 0.15, sw = 0.6, s(z) = 1/(1 + exp(kappa z)), kappa = 5: the wall is on in the
    z = -1 well and (almost) off in the z = +1 well. ``observe`` hides z."""

    name = "hidden_barrier_mb"
    dim = 3
    kT = 1.0
    bounds = np.array([[-1.5, -0.5, -1.8], [1.2, 2.0, 1.8]])
    energy_scale = 0.1
    wall_k = 50.0
    hz = 8.0
    W = 25.0
    su = 0.15
    sw = 0.6
    kappa = 5.0
    max_edge_barrier_kT = 16.0
    descent_lr = 1.5e-3
    core_kT = 3.0

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1.2e-4

    def __init__(self):
        self._truth = None
        crit = self._crit()
        if crit is not None:
            self._set_minima(minima_from_crit(crit, self))

    # -- subclass hooks -----------------------------------------------------
    def _crit(self):
        return _CRIT

    def _vz(self, z):
        return self.hz * (z**2 - 1.0) ** 2, 4.0 * self.hz * z * (z**2 - 1.0)

    def _wall(self, x):
        """(energy, d/dx, d/dy, d/dz) of the gated wall."""
        d = x[:, :2] - _S1
        u, w = d @ _U0, d @ _U1
        G = np.exp(-(u**2) / (2 * self.su**2) - w**2 / (2 * self.sw**2))
        z = x[:, 2]
        s = 1.0 / (1.0 + np.exp(np.clip(self.kappa * z, -50, 50)))
        ds = -self.kappa * s * (1.0 - s)
        e = self.W * s * G
        gxy = (-(u / self.su**2))[:, None] * _U0 + (-(w / self.sw**2))[:, None] * _U1
        gxy = (self.W * s * G)[:, None] * gxy
        return e, gxy, self.W * ds * G

    # -- physics ------------------------------------------------------------
    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        e = mb_terms(x[:, :2], self.energy_scale)[0] + box_wall(x[:, :2], self.bounds[0, :2], self.bounds[1, :2], self.wall_k)[0]
        return e + self._vz(x[:, 2])[0] + self._wall(x)[0]

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        g = np.zeros_like(x)
        g[:, :2] = mb_terms(x[:, :2], self.energy_scale)[1] + box_wall(x[:, :2], self.bounds[0, :2], self.bounds[1, :2], self.wall_k)[1]
        _, wxy, wz = self._wall(x)
        g[:, :2] += wxy
        g[:, 2] = self._vz(x[:, 2])[1] + wz
        return g

    def observe(self, x):
        return np.atleast_2d(x)[:, :2].copy()

    def true_cvs(self, x):
        return np.atleast_2d(x).copy()

    def truth(self) -> Truth:
        if self._truth is None:
            crit = self._crit()
            mins = minima_from_crit(crit, self)
            sads = saddles_from_crit(crit, self)
            self._truth = Truth(
                minima=mins, saddles=sads, slow_coordinates=self._slow(),
                notes={"labels": "xy_label + 3*zside; xy 0=A 1=C 2=B; zside 0=closed(z<0) 1=open(z>0)",
                       "max_edge_barrier_kT": self.max_edge_barrier_kT})
            self._truth.edges = edges_from_saddles(sads, self.max_edge_barrier_kT, self)
        return self._truth

    def _slow(self):
        return [2]

    def basin_of(self, x):
        return super().basin_of(x)

    def start_state(self):
        return self.truth().minima[0].x.copy()  # A, closed well
