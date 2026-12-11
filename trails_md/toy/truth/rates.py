"""Exact basin-to-basin rate references for the FV/atlas benchmark.

``rate_truth(land)`` returns a :class:`RateTruth`: the core-to-core rate matrix ``K`` (the
``basin_rates`` convention, ``K[a, b]`` = rate a -> b in 1/time), a ``label_of`` map from
latent coordinates to the kinetic-basin label, the start basin and the equilibrium
populations. For scoring only; no sampling method ever sees it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.linalg import expm

from .compose import ProductTruth
from .grid import GridGenerator, basin_partition, basin_rates


@dataclass
class RateTruth:
    K: np.ndarray  # (Kn, Kn) core-to-core rate matrix (basin_rates convention), 1/time
    label_of: Callable[[np.ndarray], np.ndarray]  # latent (n, d) -> kinetic basin label
    start: int
    pop: np.ndarray
    name: str
    core_of: Callable[[np.ndarray], np.ndarray] | None = None  # latent -> kinetic-basin label of its core, -1 outside all cores


class _GridLabeler:
    """Picklable latent -> basin-label map on a grid partition (optionally after a coordinate map)."""

    def __init__(self, bounds, shape, labels, to_grid=None):
        self.bounds = np.asarray(bounds, float)
        self.shape = tuple(int(s) for s in shape)
        self.labels = np.asarray(labels).reshape(-1)
        self.h = (self.bounds[1] - self.bounds[0]) / np.asarray(self.shape, float)
        self.to_grid = to_grid

    def __call__(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        x = self.to_grid(x) if self.to_grid is not None else x[:, : len(self.shape)]
        i = np.floor((x - self.bounds[0]) / self.h).astype(int)
        i = np.clip(i, 0, np.asarray(self.shape) - 1)
        return self.labels[np.ravel_multi_index(tuple(i.T), self.shape)]


def _up_map(x):
    """4-D MechanismSwitch latent -> reduced (u, p) = ((x1+x2)/sqrt2, (x3+x4)/sqrt2)."""
    r = 1.0 / np.sqrt(2.0)
    return np.column_stack([(x[:, 0] + x[:, 1]) * r, (x[:, 2] + x[:, 3]) * r])


def _reduced_mechanism_switch(land):
    """Exact 2-D reduction of MechanismSwitch to (u, p) with v = q = 0.

    v and q are decoupled harmonic coordinates, the (x1,x2)->(u,v) and (x3,x4)->(p,q) maps are
    orthonormal rotations and D is isotropic, so the (u, p) marginal dynamics is the 2-D
    overdamped process on V(u, p, v=0, q=0)."""
    from trails_md.toy.landscapes.base import Landscape

    r = 1.0 / np.sqrt(2.0)

    class _MSReduced(Landscape):
        name = "mechanism_switch_up"
        dim = 2
        kT = land.kT
        D0 = land.D0
        bounds = np.array([[-2.0, -2.0], [2.0, 2.0]])

        def _lift(self, y):
            y = np.atleast_2d(np.asarray(y, float))
            return np.column_stack([y[:, 0] * r, y[:, 0] * r, y[:, 1] * r, y[:, 1] * r])

        def energy(self, y):
            return land.energy(self._lift(y))

        def gradient(self, y):
            g = land.gradient(self._lift(y))
            return np.column_stack([(g[:, 0] + g[:, 1]) * r, (g[:, 2] + g[:, 3]) * r])

    return _MSReduced()


def _from_grid(land, n, name, to_grid=None, grid_land=None, start_x=None, cache=None):
    if cache is not None and cache.exists():
        z = np.load(cache)
        lab = _GridLabeler(z["bounds"], z["shape"], z["labels"], to_grid)
        core = _GridLabeler(z["bounds"], z["shape"], z["core_labels"], to_grid) if "core_labels" in z.files else None
        return RateTruth(z["K"], lab, int(z["start"]), z["pop"], name, core)
    gl = grid_land if grid_land is not None else land
    gen = GridGenerator(gl, n)
    part = basin_partition(gen)
    K, det = basin_rates(gen, part, return_details=True)
    core_lab = np.full(gen.n, -1, dtype=np.int64)
    for b, c in enumerate(det["cores"]):
        core_lab[np.asarray(c, bool).reshape(-1)] = b
    lab = _GridLabeler(gen.bounds, gen.shape, part.labels, to_grid)
    core = _GridLabeler(gen.bounds, gen.shape, core_lab, to_grid)
    x0 = np.atleast_2d(land.start_state() if start_x is None else start_x)
    start = int(lab(x0)[0])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, K=K, labels=part.labels, core_labels=core_lab.reshape(part.labels.shape),
                            bounds=gen.bounds, shape=np.asarray(gen.shape), pop=part.pop, start=start)
    return RateTruth(K, lab, start, np.asarray(part.pop), name, core)


def rate_truth(land, cache_dir: Path | None = None) -> RateTruth | None:
    """Exact rate truth for ``land`` or None (golf_course_*, many_basin, unknown landscapes)."""
    name = getattr(land, "name", "")
    cache = None if cache_dir is None else Path(cache_dir) / f"{name}.npz"
    if name.startswith("double_well_1d"):  # incl. double_well_1d_h5 / _h6
        return _from_grid(land, 800, name)
    if name.startswith("muller_brown"):  # incl. muller_brown_hot
        return _from_grid(land, 150, name)
    if name in ("hidden_barrier_mb", "hidden_barrier_mb_control"):
        return _from_grid(land, 40, name, cache=cache)
    if name == "mechanism_switch":
        red = _reduced_mechanism_switch(land)
        return _from_grid(land, 200, name, to_grid=_up_map, grid_land=red)
    if name.startswith("slowfast"):  # exact on the d_s-dimensional slow free-energy grid (fast coordinates integrated out)
        return _from_grid(land, 160 if land.ds == 2 else 24, name, to_grid=land.to_slow, grid_land=land.slow_landscape())
    if name == "embedded_switches":
        factors = _embedded_factors(land)
        pt = ProductTruth(factors, n_per_dim=400, coords=[(i,) for i in range(len(factors))])
        lab = pt.label_of
        start = int(lab(np.atleast_2d(land.start_state()))[0])
        return RateTruth(pt.rate_matrix(), lab, start, pt.stationary(), name)
    return None


def _embedded_factors(land):
    from trails_md.toy.landscapes import DoubleWell1D

    return [DoubleWell1D(h=float(h)) for h in land.heights]


def p_escape_true(rt: RateTruth, discovered: set[int], T_h: float, start: int | None = None) -> float:
    """Probability of having left the discovered set ``D`` by time T_h, starting in ``start``:
    ``1 - sum_{j in D} [expm(K[D,D] T_h)]_{start,j}``. ``K[D,D]`` keeps its full diagonal so
    flux to undiscovered basins is loss."""
    s = rt.start if start is None else int(start)
    D = sorted(int(d) for d in discovered)
    if s not in D:
        return 1.0
    E = expm(rt.K[np.ix_(D, D)] * float(T_h))
    return float(min(1.0, max(0.0, 1.0 - E[D.index(s)].sum())))
