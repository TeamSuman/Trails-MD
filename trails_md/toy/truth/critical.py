"""Minima and saddles: grid candidates refined by Newton on the analytic gradient."""

from __future__ import annotations

import numpy as np
from trails_md.toy.landscapes.base import Minimum, Saddle

from .grid import basin_partition


def _hessian(land, x, eps):
    d = x.size
    e = eps * np.eye(d)
    pts = np.concatenate([x + e, x - e])
    g = land.gradient(pts)
    H = (g[:d] - g[d:]).T / (2 * eps)
    return 0.5 * (H + H.T)


def _newton(land, x, kind, h, bounds, eps, maxit=80):
    cap = 2.0 * float(np.max(h))
    for _ in range(maxit):
        g = land.gradient(x[None])[0]
        H = _hessian(land, x, eps)
        w, U = np.linalg.eigh(H)
        if kind == "min":  # modified Newton: |eigenvalue|, floored
            w = np.maximum(np.abs(w), 1e-8 * max(np.abs(w).max(), 1e-12))
        elif np.abs(w).min() < 1e-12 * max(np.abs(w).max(), 1e-12):
            break
        dx = -U @ ((U.T @ g) / w)
        nrm = np.linalg.norm(dx)
        if nrm > cap:
            dx *= cap / nrm
        x = np.clip(x + dx, bounds[0], bounds[1])
        if nrm < 1e-11 * np.max(bounds[1] - bounds[0]):
            break
    return x


def _descend(land, x, bounds, step0, maxit=20000):
    """Backtracking steepest descent with normalised steps (never overshoots a basin)."""
    f = lambda y: float(land.energy(y[None])[0])  # noqa: E731
    e, s = f(x), step0
    for _ in range(maxit):
        g = land.gradient(x[None])[0]
        gn = np.linalg.norm(g)
        if gn == 0 or s < 1e-9 * step0:
            break
        y = np.clip(x - s * g / gn, bounds[0], bounds[1])
        ey = f(y)
        if ey < e:
            x, e, s = y, ey, min(s * 1.5, step0)
        else:
            s *= 0.5
    return x


def minima_and_saddles(land, gen, partition=None):
    """Refined minima and index-1 saddles of ``land`` seen on ``gen``'s grid.

    Candidates: the grid minimum of every basin of ``partition`` (default: the raw,
    lightly merged watershed, ``merge_kt=0.1``, which removes grid-artefact minima along diagonal valleys) and, for each adjacent basin pair, the node
    of the lowest connecting edge. Minima: L-BFGS then modified Newton; saddles:
    Newton with an FD Hessian of the analytic gradient, kept only if the Hessian
    has exactly one negative eigenvalue and the gradient vanishes. A saddle's
    ``connects`` come from descending from x +- delta * (unstable eigenvector)
    and matching the nearest refined minimum. Minima are labelled by ascending
    energy (label k = k-th lowest), duplicates merged within one grid spacing.
    Returns ``(minima, saddles)`` as lists of base.Minimum / base.Saddle.
    """
    part = partition if partition is not None else basin_partition(gen, merge_kt=0.1)
    b, h = gen.bounds, gen.h
    eps = 1e-5 * float(np.min(b[1] - b[0]))
    hmin = float(h.min())
    gtol = 1e-6 * gen.kT / hmin

    mins = []
    for idx in part.min_index:
        x = _descend(land, gen.points[idx].copy(), b, hmin, maxit=300)
        x = _newton(land, x, "min", h, b, eps)
        g = land.gradient(x[None])[0]
        if np.abs(g).max() > gtol or np.linalg.eigvalsh(_hessian(land, x, eps))[0] <= 0:
            continue
        if all(np.linalg.norm(x - m) > hmin for m in mins):
            mins.append(x)
    mins.sort(key=lambda x: float(land.energy(x[None])[0]))
    M = np.array(mins).reshape(-1, gen.dim)
    E = land.energy(M) if len(M) else np.array([])
    fe = None
    if len(M):
        lab = part.labels.reshape(-1)
        # free energy = -kT ln(equilibrium population of the partition basin holding the minimum)
        ownpop = part.pop[lab[gen.locate(M)]]
        fe = -gen.kT * np.log(ownpop)
    minima = [Minimum(label=k, x=M[k], energy=float(E[k]), free_energy=None if fe is None else float(fe[k]))
              for k in range(len(M))]

    saddles = []
    seen = []
    for (i, j) in zip(*np.nonzero(np.triu(np.isfinite(part.saddle), 1))):
        x = _newton(land, gen.points[part.saddle_node[i, j]].copy(), "saddle", h, b, eps)
        g = land.gradient(x[None])[0]
        if np.abs(g).max() > gtol:
            continue
        w, U = np.linalg.eigh(_hessian(land, x, eps))
        if not (w[0] < 0 < w[1:].min(initial=np.inf)):
            continue
        if any(np.linalg.norm(x - s) < hmin for s in seen):
            continue
        ends = []
        for sgn in (-1, 1):
            y = _descend(land, np.clip(x + sgn * 0.5 * hmin * U[:, 0], b[0], b[1]), b, 0.5 * hmin)
            ends.append(int(np.argmin(np.linalg.norm(M - y, axis=1))))
        if ends[0] == ends[1]:
            continue
        seen.append(x)
        saddles.append(Saddle(x=x, energy=float(land.energy(x[None])[0]), connects=(min(ends), max(ends))))
    saddles.sort(key=lambda s: s.energy)
    return minima, saddles


def edges_from_saddles(saddles):
    """Set of undirected basin edges (a, b), a < b, from refined saddles."""
    return {(min(s.connects), max(s.connects)) for s in saddles}
