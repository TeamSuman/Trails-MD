"""AnisotropicMB (2-D): Muller-Brown with position-dependent anisotropic diffusion."""

from __future__ import annotations

import numpy as np

from .mullerbrown import MullerBrown


class AnisotropicMB(MullerBrown):
    """MB potential (same minima/saddles/kT) with D(x) such that the principal values
    vary 5x across the surface.

    Let g(x, y) = (1 + tanh(1.5 (x - y + 0.7))) / 2 (0 near A, 1 near B). With
    ``rotated=False`` (default) D = D0 diag(1 + 4g, 5 - 4g): diagonal in (x, y), so the
    grid reference of trails_md.toy.truth (which ignores off-diagonal D) is exact.
    With ``rotated=True`` the same principal values are rotated by an angle
    theta(x, y) = 0.6 (x - y), giving full D tensors (the grid truth is then approximate).
    Both variants have an analytic ``div_diffusion``."""

    name = "anisotropic_mb"

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 4e-5

    def __init__(self, D0: float = 1.0, rotated: bool = False):
        super().__init__()
        self.D0 = float(D0)
        self.rotated = bool(rotated)

    @property
    def has_constant_diffusion(self) -> bool:
        return False

    # g and its gradient
    def _g(self, x):
        t = np.tanh(1.5 * (x[:, 0] - x[:, 1] + 0.7))
        g = 0.5 * (1.0 + t)
        dg = 0.75 * (1.0 - t**2)  # dg/dx; dg/dy = -dg
        return g, dg

    def diffusion(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        g, _ = self._g(x)
        n = x.shape[0]
        D = np.zeros((n, 2, 2))
        if not self.rotated:
            D[:, 0, 0] = self.D0 * (1.0 + 4.0 * g)
            D[:, 1, 1] = self.D0 * (5.0 - 4.0 * g)
            return D
        b = self.D0 * (4.0 * g - 2.0)  # (l1 - l2)/2 ; mean = 3 D0
        th = 0.6 * (x[:, 0] - x[:, 1])
        c2, s2 = np.cos(2 * th), np.sin(2 * th)
        D[:, 0, 0] = 3.0 * self.D0 + b * c2
        D[:, 1, 1] = 3.0 * self.D0 - b * c2
        D[:, 0, 1] = D[:, 1, 0] = b * s2
        return D

    def div_diffusion(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        g, dg = self._g(x)
        out = np.zeros_like(x)
        if not self.rotated:
            out[:, 0] = 4.0 * self.D0 * dg  # d/dx of D_xx
            out[:, 1] = 4.0 * self.D0 * dg  # d/dy of D_yy = -4 D0 dg/dy = +4 D0 dg
            return out
        b = self.D0 * (4.0 * g - 2.0)
        bx = 4.0 * self.D0 * dg
        by = -bx
        th = 0.6 * (x[:, 0] - x[:, 1])
        c2, s2 = np.cos(2 * th), np.sin(2 * th)
        thx, thy = 0.6, -0.6
        # (bc)_x = bx c2 - 2 b s2 thx ; (bs)_y = by s2 + 2 b c2 thy ; etc.
        out[:, 0] = (bx * c2 - 2 * b * s2 * thx) + (by * s2 + 2 * b * c2 * thy)
        out[:, 1] = (bx * s2 + 2 * b * c2 * thx) - (by * c2 - 2 * b * s2 * thy)
        return out
