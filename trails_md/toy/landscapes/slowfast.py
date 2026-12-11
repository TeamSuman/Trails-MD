"""SlowFast(d_s, D, mode, seed): d_s gated slow double wells hidden among D - d_s fast harmonic coordinates, all D
coordinates rotated by a random orthogonal matrix (fixed by ``seed``). Dimension-scan landscape for the question
"how does a no-knowledge method cope as the number of observed coordinates D grows while only d_s of them matter?".

Internal coordinates y = (s_1..s_ds, f_1..f_m), m = D - d_s; the latent coordinates (and the observed features) are
``x = R y`` with R orthogonal, so nothing in x singles out the slow directions. kT = 1.

Slow part (sequential / gated mechanism): V_s(s) = sum_j h_j (s_j^2 - 1)^2 with h_1 = h_lo (8 kT) and, for j >= 2,
h_j = h_hi - (h_hi - h_lo) g(s_{j-1}), g(s) = sigmoid(kappa s): flipping well j costs 8 kT once well j-1 is flipped
(s_{j-1} > 0) and 14 kT otherwise, so the cheap pathway is the ordered one 00 -> 10 -> 11 (-> ...), and the
product states are reached through paths of different cost. Minima sit exactly at s_j = +-1 (the gating term vanishes
at s_j = +-1), f = 0; label = sum_j [s_j > 0] 2^j (start: label 0 = all s_j = -1).

Fast part V_f = sum_i k(s) f_i^2 / 2 with ``mode``
  "a": sigma_f = 0.08 < sigma_slow (basin std 0.125): PCA of start-basin data is dominated by the slow directions;
  "b": sigma_f = 0.5 > sigma_slow: the leading principal components are fast, non-informative directions (PCA misled);
  "c": sigma_f0 = 0.15 and the fast stiffness depends on the slow state, k(s) = k0 exp(-(lam / m) n(s)),
       n(s) = sum_j g(s_j): the fast coordinates are wider in flipped basins (entropic coupling). The marginal
       free energy of the slow coordinates is then F(s) = V_s(s) - (lam kT / 2) n(s) exactly (the fast Gaussian
       integral is analytic); all truth (minima, saddles, rates) is computed on F.
Truth is exact in the slow space: free energy F (V_s in modes a, b), the 2^d_s product states, the hypercube edges and
rates from the d_s-dimensional grid generator (``rate_truth``); the fast coordinates decouple (a, b) or enter through F (c).
"""

from __future__ import annotations

import numpy as np

from ._util import newton_refine
from .base import Landscape, Minimum, Saddle, Truth

_MODES = {"a": 0.08, "b": 0.5, "c": 0.15}


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def random_rotation(D: int, seed: int) -> np.ndarray:
    """Haar-random orthogonal matrix (deterministic in ``seed``)."""
    rng = np.random.default_rng([int(seed), 7919, int(D)])
    q, r = np.linalg.qr(rng.standard_normal((D, D)))
    return q * np.sign(np.diag(r))


class SlowSpace(Landscape):
    """The d_s-dimensional free-energy landscape F(s) of the slow coordinates (used for exact truth)."""

    def __init__(self, parent: "SlowFast"):
        self.p = parent
        self.dim = parent.ds
        self.kT = parent.kT
        self.D0 = parent.D0
        self.name = parent.name + "_slow"
        self.bounds = np.array([[-1.8] * self.dim, [1.8] * self.dim])

    def energy(self, s):
        return self.p.slow_free_energy(s)

    def gradient(self, s):
        return self.p.slow_gradient(s)


class SlowFast(Landscape):
    kT = 1.0
    D0 = 10.0
    dt = 1e-4
    seg_steps = 1000
    kappa = 4.0
    h_lo = 8.0
    h_hi = 14.0
    lam = 1.5  # total entropic strength in mode c
    core_slow = 0.6  # |s_j| below this: transition region (label -1)

    def __init__(self, d_s: int = 2, D: int = 6, mode: str = "a", seed: int = 0):
        if mode not in _MODES:
            raise ValueError(mode)
        if D < d_s:
            raise ValueError("D must be >= d_s")
        self.ds, self.D, self.mode, self.seed = int(d_s), int(D), mode, int(seed)
        self.m = self.D - self.ds
        self.dim = self.D
        self.name = f"slowfast_d{self.ds}_D{self.D}_{mode}"
        self.R = random_rotation(self.D, self.seed)  # x = R y, y = R^T x
        self.sigma_f = _MODES[mode]
        self.k0 = 1.0 / self.sigma_f**2
        hy = np.concatenate([np.full(self.ds, 2.0), np.full(self.m, 5.0 * self.sigma_f)])
        hw = np.abs(self.R) @ hy
        self.bounds = np.array([-hw, hw])
        self._truth = None
        self._slow = SlowSpace(self)

    # ---- coordinates -----------------------------------------------------------
    def to_y(self, x):
        return np.atleast_2d(np.asarray(x, float)) @ self.R

    def to_slow(self, x):
        return self.to_y(x)[:, : self.ds]

    def to_x(self, y):
        return np.atleast_2d(np.asarray(y, float)) @ self.R.T

    # ---- slow-space functions ----------------------------------------------------
    def _barriers(self, s):
        g = _sig(self.kappa * s)
        h = np.full(s.shape, self.h_lo)
        if self.ds > 1:
            h[:, 1:] = self.h_hi - (self.h_hi - self.h_lo) * g[:, :-1]
        return h, g

    def slow_energy(self, s):
        """V_s(s), no entropic term."""
        s = np.atleast_2d(np.asarray(s, float))
        h, _ = self._barriers(s)
        return (h * (s**2 - 1.0) ** 2).sum(1)

    def _n(self, s):
        return _sig(self.kappa * s).sum(1)

    def slow_free_energy(self, s):
        """F(s) = V_s(s) - (lam kT / 2) n(s) in mode c (m > 0), V_s otherwise."""
        s = np.atleast_2d(np.asarray(s, float))
        F = self.slow_energy(s)
        if self.mode == "c" and self.m > 0:
            F = F - 0.5 * self.lam * self.kT * self._n(s)
        return F

    def _vs_grad(self, s):
        h, g = self._barriers(s)
        q = (s**2 - 1.0) ** 2
        gr = h * 4.0 * s * (s**2 - 1.0)
        if self.ds > 1:  # d h_{j+1}/d s_j = -(h_hi - h_lo) kappa g (1 - g)
            gr[:, :-1] += -(self.h_hi - self.h_lo) * self.kappa * g[:, :-1] * (1 - g[:, :-1]) * q[:, 1:]
        return gr

    def slow_gradient(self, s):
        s = np.atleast_2d(np.asarray(s, float))
        gr = self._vs_grad(s)
        if self.mode == "c" and self.m > 0:
            g = _sig(self.kappa * s)
            gr = gr - 0.5 * self.lam * self.kT * self.kappa * g * (1 - g)
        return gr

    # ---- potential -------------------------------------------------------------
    def _kf(self, s):
        if self.mode != "c" or self.m == 0:
            return np.full(len(s), self.k0)
        return self.k0 * np.exp(-(self.lam / self.m) * self._n(s))

    def energy(self, x):
        y = self.to_y(x)
        s, f = y[:, : self.ds], y[:, self.ds:]
        return self.slow_energy(s) + 0.5 * self._kf(s) * (f**2).sum(1)

    def gradient(self, x):
        y = self.to_y(x)
        s, f = y[:, : self.ds], y[:, self.ds:]
        gs = self._vs_grad(s)
        if self.m > 0:
            kf = self._kf(s)
            if self.mode == "c":
                g = _sig(self.kappa * s)
                dk = -(self.lam / self.m) * self.kappa * g * (1 - g)  # dln k / ds_j
                gs = gs + 0.5 * (kf * (f**2).sum(1))[:, None] * dk
            gf = kf[:, None] * f
        else:
            gf = np.zeros_like(f)
        return np.concatenate([gs, gf], 1) @ self.R.T

    # ---- what a method may see -------------------------------------------------
    def observe(self, x):
        return np.atleast_2d(np.asarray(x, float)).copy()

    def true_cvs(self, x):
        """The slow coordinates (reference only; no sampling method may read this)."""
        return self.to_slow(x)

    def path_energy(self, x):
        """Free energy along the slow coordinates (what stitched-path barriers are compared with)."""
        return self.slow_free_energy(self.to_slow(x))

    # ---- truth -----------------------------------------------------------------
    def basin_of(self, x):
        s = self.to_slow(x)
        core = np.all(np.abs(s) > self.core_slow, axis=1)
        lab = ((s > 0).astype(int) * (1 << np.arange(self.ds))).sum(1)
        return np.where(core, lab, -1)

    def slow_landscape(self):
        return self._slow

    def start_state(self):
        y = np.zeros(self.D)
        y[: self.ds] = -1.0
        return self.to_x(y)[0]

    def truth(self) -> Truth:
        if self._truth is not None:
            return self._truth
        ds, kT = self.ds, self.kT
        mins, ys = [], {}
        for lab in range(1 << ds):
            s = np.array([1.0 if (lab >> j) & 1 else -1.0 for j in range(ds)])
            s = newton_refine(self._slow, s)
            ys[lab] = s
            y = np.zeros(self.D)
            y[:ds] = s
            mins.append(Minimum(lab, self.to_x(y)[0], float(self.slow_free_energy(s[None])[0])))
        sads, edges = [], set()
        for lab in range(1 << ds):
            for j in range(ds):
                nb = lab ^ (1 << j)
                if nb < lab:
                    continue
                s0 = 0.5 * (ys[lab] + ys[nb])
                s0[j] = 0.0
                s = newton_refine(self._slow, s0)
                y = np.zeros(self.D)
                y[:ds] = s
                sads.append(Saddle(self.to_x(y)[0], float(self.slow_free_energy(s[None])[0]), (lab, nb)))
                edges.add((lab, nb))
        self._truth = Truth(minima=mins, saddles=sads, edges=edges, slow_coordinates=None,
                            notes={"labels": "bit j of the label = (s_{j+1} > 0)", "energy": "slow free energy F(s)",
                                   "R": "x = R y, y = (s, f)", "mode": self.mode})
        return self._truth
