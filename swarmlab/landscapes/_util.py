"""Helpers shared by landscape modules: critical-point refinement and
gradient-descent basin labelling. Pure NumPy."""

from __future__ import annotations

import numpy as np

from .base import Minimum, Saddle


def hessian_fd(land, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Symmetrised finite-difference Hessian of the analytic gradient at one point."""
    x = np.asarray(x, dtype=float)
    d = x.size
    H = np.zeros((d, d))
    for i in range(d):
        e = np.zeros(d)
        e[i] = h
        H[:, i] = (land.gradient((x + e)[None])[0] - land.gradient((x - e)[None])[0]) / (2 * h)
    return 0.5 * (H + H.T)


def hessian_index(land, x: np.ndarray) -> int:
    """Number of negative Hessian eigenvalues at x."""
    return int(np.sum(np.linalg.eigvalsh(hessian_fd(land, x)) < 0))


def newton_refine(land, x0: np.ndarray, tol: float = 1e-12, max_iter: int = 100) -> np.ndarray:
    """Newton iteration on the analytic gradient (FD Hessian) to a critical point."""
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(max_iter):
        g = land.gradient(x[None])[0]
        if np.linalg.norm(g) < tol:
            break
        x = x - np.linalg.solve(hessian_fd(land, x), g)
    return x


def descend(land, x: np.ndarray, steps: int, lr: float, max_step: float) -> np.ndarray:
    """Vectorised clipped steepest descent, fixed number of steps. x: (n, d)."""
    x = np.array(x, dtype=float, copy=True)
    for _ in range(steps):
        g = land.gradient(x)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        scale = np.minimum(lr, max_step / np.maximum(gn, 1e-300))
        x -= scale * g
    return x


class DescentBasinMixin:
    """``basin_of`` by steepest descent to the nearest hard-coded/found minimum.

    Points whose energy exceeds ``V_min_label + core_kT * kT`` for every minimum
    are labelled -1 without any descent; for the rest, descent decides the label
    and the core criterion of the reached minimum is applied.
    Requires ``self._min_x`` (k, d), ``self._min_e`` (k,), ``self._min_label`` (k,).
    """

    core_kT: float = 3.0
    descent_steps: int = 300
    descent_lr: float = 1e-3
    descent_max_step: float = 0.05

    def _set_minima(self, minima: list[Minimum]) -> None:
        self._min_x = np.array([m.x for m in minima], dtype=float)
        self._min_e = np.array([m.energy for m in minima], dtype=float)
        self._min_label = np.array([m.label for m in minima], dtype=int)

    def basin_of(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = np.full(x.shape[0], -1, dtype=int)
        v = self.energy(x)
        cand = np.flatnonzero(v < self._min_e.max() + self.core_kT * self.kT)
        if cand.size == 0:
            return out
        xc = descend(self, x[cand], self.descent_steps, self.descent_lr, self.descent_max_step)
        dist = np.linalg.norm(xc[:, None, :] - self._min_x[None], axis=2)
        k = np.argmin(dist, axis=1)
        ok = v[cand] < self._min_e[k] + self.core_kT * self.kT
        out[cand[ok]] = self._min_label[k[ok]]
        return out


def minima_from_crit(crit: dict, land) -> list[Minimum]:
    return [Minimum(label=int(l), x=np.array(xx, dtype=float), energy=float(land.energy(np.array(xx)[None])[0]))
            for l, xx in crit["minima"]]


def saddles_from_crit(crit: dict, land) -> list[Saddle]:
    return [Saddle(x=np.array(xx, dtype=float), energy=float(land.energy(np.array(xx)[None])[0]),
                   connects=(int(a), int(b))) for (a, b), xx in crit["saddles"]]


def edges_from_saddles(saddles: list[Saddle], max_barrier_kT: float | None = None, land=None) -> set[tuple[int, int]]:
    """Undirected basin edges from saddle ``connects``. If ``max_barrier_kT`` is
    given (with ``land``), saddles whose height above the lower of the two joined
    minima exceeds it are not counted as edges."""
    edges = set()
    emin = {m.label: m.energy for m in land.truth().minima} if max_barrier_kT is not None else None
    for s in saddles:
        a, b = s.connects
        if a == b:
            continue
        if max_barrier_kT is not None:
            if (s.energy - min(emin[a], emin[b])) / land.kT > max_barrier_kT:
                continue
        edges.add((min(a, b), max(a, b)))
    return edges


def box_wall(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, k: float, power: int = 2):
    """Soft wall k*sum(excess^power) outside the box [lo, hi]; returns (energy, gradient)."""
    below = np.maximum(lo - x, 0.0)
    above = np.maximum(x - hi, 0.0)
    e = k * ((below**power).sum(axis=1) + (above**power).sum(axis=1))
    g = k * power * (above ** (power - 1) - below ** (power - 1))
    return e, g
