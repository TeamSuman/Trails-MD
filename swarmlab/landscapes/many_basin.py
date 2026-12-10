"""ManyBasin(d, n_wells, seed): many Gaussian wells, three tall bumps between some of them."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ._util import descend, hessian_index, newton_refine
from .base import Landscape, Minimum, Truth


class ManyBasin(Landscape):
    """V = k_q sum x_i^4 - sum_j A_j exp(-|x-c_j|^2/2 s_j^2) + sum_b B exp(-|x-m_b|^2/2 s_b^2).

    kT = 1; 24 wells (default) with depths A_j in [6, 14] kT, widths s_j in [0.2, 0.4],
    centres uniform in [-1,1]^d with pairwise distance >= 0.6; k_q = 1.5 (weak confinement);
    3 bumps of height 40 kT, width 0.2 at the midpoints of 3 near well pairs. Minima come
    from multistart L-BFGS (from every well centre plus 50 random starts, deduplicated at
    0.05 and Newton-polished), labelled in order of discovery from the well centres
    (label j <-> well j when the well survives as a minimum). basin_of: fixed-length
    vectorised gradient descent to the nearest minimum; -1 if V > V_min + core_kT kT.
    Saddles / edges: None. Start: minimum 0."""

    kT = 1.0
    kq = 1.5
    core_kT = 3.0
    descent_steps = 400
    descent_lr = 1e-3
    descent_max_step = 0.05
    bump_height = 40.0
    bump_width = 0.2

    #: default overdamped time step for the harness (stable at the steepest curvature walkers reach)
    dt = 1.5e-4

    def __init__(self, d: int = 5, n_wells: int = 24, seed: int = 0):
        self.dim = int(d)
        self.name = f"many_basin_{d}_{n_wells}"
        self.bounds = np.array([-np.ones(d) * 1.5, np.ones(d) * 1.5])
        rng = np.random.default_rng(seed)
        cs: list[np.ndarray] = []
        while len(cs) < n_wells:
            c = rng.uniform(-1, 1, size=d)
            if all(np.linalg.norm(c - o) >= 0.6 for o in cs):
                cs.append(c)
        self.centers = np.array(cs)
        self.depths = rng.uniform(6.0, 14.0, size=n_wells)
        self.widths = rng.uniform(0.2, 0.4, size=n_wells)
        # bumps at midpoints of the 3 closest well pairs among those 0.6 <= dist <= 1.3
        dm = np.linalg.norm(self.centers[:, None] - self.centers[None], axis=2)
        iu = np.triu_indices(n_wells, 1)
        order = np.argsort(dm[iu])
        pairs, used = [], set()
        for o in order:
            i, j = int(iu[0][o]), int(iu[1][o])
            if 0.6 <= dm[i, j] <= 1.1 and i not in used and j not in used:
                pairs.append((i, j))
                used.update((i, j))
            if len(pairs) == 3:
                break
        self.bump_pairs = pairs
        self.bumps = np.array([(self.centers[i] + self.centers[j]) / 2 for i, j in pairs])
        self._truth = None
        self._find_minima(rng)

    # -- potential ----------------------------------------------------------
    def energy(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        dw = ((x[:, None, :] - self.centers[None]) ** 2).sum(-1)
        db = ((x[:, None, :] - self.bumps[None]) ** 2).sum(-1)
        return (self.kq * (x**4).sum(1)
                - (self.depths * np.exp(-dw / (2 * self.widths**2))).sum(1)
                + self.bump_height * np.exp(-db / (2 * self.bump_width**2)).sum(1))

    def gradient(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        dwv = x[:, None, :] - self.centers[None]
        dbv = x[:, None, :] - self.bumps[None]
        ew = self.depths * np.exp(-(dwv**2).sum(-1) / (2 * self.widths**2)) / self.widths**2
        eb = self.bump_height * np.exp(-(dbv**2).sum(-1) / (2 * self.bump_width**2)) / self.bump_width**2
        return 4 * self.kq * x**3 + (ew[..., None] * dwv).sum(1) - (eb[..., None] * dbv).sum(1)

    # -- minima / basins ----------------------------------------------------
    def _find_minima(self, rng):
        starts = np.vstack([self.centers, rng.uniform(-1.2, 1.2, size=(50, self.dim))])
        found: list[np.ndarray] = []
        # short damped descent first: a raw L-BFGS first step can overshoot into a neighbouring well
        starts = descend(self, starts, 300, self.descent_lr, self.descent_max_step)
        for s in starts:
            r = minimize(lambda z: (self.energy(z[None])[0], self.gradient(z[None])[0]), s,
                         jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 2000})
            z = newton_refine(self, r.x, tol=1e-10, max_iter=20)
            if np.linalg.norm(self.gradient(z[None])[0]) > 1e-6 or hessian_index(self, z) > 0:
                continue  # not a converged minimum (e.g. stalled on a bump flank)
            if all(np.linalg.norm(z - f) > 0.05 for f in found):
                found.append(z)
        self._min_x = np.array(found)
        self._min_e = self.energy(self._min_x)

    def basin_of(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = np.full(len(x), -1, dtype=int)
        v = self.energy(x)
        cand = np.flatnonzero(v < self._min_e.max() + self.core_kT * self.kT)
        if cand.size == 0:
            return out
        xc = descend(self, x[cand], self.descent_steps, self.descent_lr, self.descent_max_step)
        k = np.argmin(np.linalg.norm(xc[:, None] - self._min_x[None], axis=2), axis=1)
        ok = v[cand] < self._min_e[k] + self.core_kT * self.kT
        out[cand[ok]] = k[ok]
        return out

    def truth(self) -> Truth:
        if self._truth is None:
            mins = [Minimum(i, self._min_x[i].copy(), float(self._min_e[i])) for i in range(len(self._min_x))]
            self._truth = Truth(minima=mins, saddles=None, edges=None,
                                notes={"bump_pairs": self.bump_pairs, "n_wells": len(self.centers)})
        return self._truth

    def start_state(self):
        return self._min_x[0].copy()
