"""Shared landscape interface for the swarm lab.

Every landscape is a potential V(x) on R^d (x in "latent" coordinates), with an
analytic gradient, an optional position-dependent diffusion tensor, an
``observe`` map (what a sampling method is allowed to see) and a ``truth``
object with exact or near-exact reference answers.

Units: kT is explicit (``self.kT``); energies are in the same units as kT.
All array functions are vectorised over the leading axis: x has shape (n, d).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Minimum:
    label: int  # basin label, 0..n_basins-1
    x: np.ndarray  # (d,) position in latent coordinates
    energy: float  # V at the minimum
    free_energy: float | None = None  # basin free energy -kT ln P_basin, if known


@dataclass
class Saddle:
    x: np.ndarray  # (d,)
    energy: float
    connects: tuple[int, int]  # basin labels it joins


@dataclass
class Truth:
    """Reference answers. Fields may be None when not computable for a landscape;
    metrics must then skip the corresponding score rather than invent one."""

    minima: list[Minimum]
    saddles: list[Saddle] | None = None
    # True basin-to-basin adjacency (undirected edges), from saddles or from the
    # exact generator; None if unknown.
    edges: set[tuple[int, int]] | None = None
    # Coordinates (indices into latent x) that carry the slow/hidden processes;
    # used to score coordinate discovery. None if not applicable.
    slow_coordinates: list[int] | None = None
    notes: dict = field(default_factory=dict)


class Landscape:
    """Base class. Subclasses must set ``dim``, ``kT``, ``bounds`` and implement
    ``energy`` and ``gradient``; everything else has a default."""

    name: str = "landscape"
    dim: int = 2
    kT: float = 1.0
    #: (2, d) array: lower and upper corner of the region of interest. Dynamics
    #: do not hard-clip; confining walls belong in the potential.
    bounds: np.ndarray = np.array([[-1.0, -1.0], [1.0, 1.0]])
    #: Scalar diffusion constant used when ``diffusion`` is not overridden.
    D0: float = 1.0
    #: Default overdamped time step for the benchmark harness (None = use
    #: ``trails_md.toy.harness.config.default_dt`` fallback). Added in part C; purely advisory.
    dt: float | None = None

    # ---- physics -----------------------------------------------------------
    def energy(self, x: np.ndarray) -> np.ndarray:  # (n, d) -> (n,)
        raise NotImplementedError

    def gradient(self, x: np.ndarray) -> np.ndarray:  # (n, d) -> (n, d)
        raise NotImplementedError

    def diffusion(self, x: np.ndarray) -> np.ndarray:
        """Diffusion tensor D(x), shape (n, d, d), symmetric positive definite.
        Default: D0 * identity."""
        x = np.atleast_2d(x)
        return np.broadcast_to(self.D0 * np.eye(self.dim), (x.shape[0], self.dim, self.dim)).copy()

    def div_diffusion(self, x: np.ndarray) -> np.ndarray:
        """Divergence of D, (n, d): (div D)_i = sum_j dD_ij/dx_j. Default zero.
        Needed for the Ito drift of overdamped dynamics with D(x)."""
        x = np.atleast_2d(x)
        return np.zeros_like(x, dtype=float)

    @property
    def has_constant_diffusion(self) -> bool:
        return type(self).diffusion is Landscape.diffusion

    # ---- what a method may see ---------------------------------------------
    def observe(self, x: np.ndarray) -> np.ndarray:
        """Features visible to the sampling method, (n, m). Default: all of x.
        Landscapes with hidden coordinates return a subset or an embedding."""
        return np.atleast_2d(x)

    def true_cvs(self, x: np.ndarray) -> np.ndarray:
        """The 'right' coordinates (for reference methods such as WTMetaD on
        the true CVs). Default: all of x."""
        return np.atleast_2d(x)

    # ---- reference answers -------------------------------------------------
    def basin_of(self, x: np.ndarray) -> np.ndarray:
        """Integer basin label per row of x, (n,). -1 = not in any basin core
        (transition region). Must agree with ``truth().minima`` labels."""
        raise NotImplementedError

    def truth(self) -> Truth:
        raise NotImplementedError

    def start_state(self) -> np.ndarray:
        """(d,) default starting configuration (inside basin 0 unless stated)."""
        raise NotImplementedError

    def energy_above_min(self, x: np.ndarray) -> np.ndarray:
        """V(x) - V_min_global, in kT units; used for the effort-above-cap metric."""
        vmin = min(m.energy for m in self.truth().minima)
        return (self.energy(x) - vmin) / self.kT


def finite_difference_gradient(land: Landscape, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference gradient, for tests."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    g = np.zeros_like(x)
    for i in range(x.shape[1]):
        e = np.zeros(x.shape[1])
        e[i] = h
        g[:, i] = (land.energy(x + e) - land.energy(x - e)) / (2 * h)
    return g
