"""Parallel-bias metadynamics (PBMetaD; Pfaendtner & Bonomi, JCTC 11, 5726 (2015)) on ALL coordinates: the no-knowledge
high-dimensional bias method of the dimension scan.

PBMetaD biases every coordinate s_i with its own 1-D well-tempered potential V_i(s_i) and applies the combined bias
V_PB = -kT ln sum_i exp(-V_i / kT); the hill of coordinate i is scaled by the weight p_i = exp(-V_i/kT) / sum_j exp(-V_j/kT).

Two implementations with the same protocol (ONE walker, hill every ``pace`` steps, sigma = ``sigma_frac`` of each
coordinate's range, height ``w0`` kT, bias factor ``bias_factor``):

* ``run_pbmetad`` (arm ``pbmetad_bf*_h*``): PLUMED's own PBMETAD action (the authors' code) through ``plumed_bridge``;
  PLUMED is imported lazily inside the run, so this module imports without PLUMED. Not testable in the container that
  built it: it is exercised by the PLUMED-gated tests on a machine with PLUMED (skynet / Baryon).
* ``run_pbmetad_np`` (arm ``pbmetad_np_bf*_h*``): in-house numpy re-implementation with grid bias and linear interpolation.
  **A re-implementation, not the authors' code**; used for local tests and as a cross-check at moderate D.

The coordinates are those of ``GenericView(land)``: all latent coordinates for D <= 6, else the observed features
(for the slowfast family the two coincide: the rotated coordinates).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .common import make_sim
from .generic import GenericView

NB = 129  # grid points per coordinate (sigma / spacing = 4)


def feature_range(land, n=20000, seed=0):
    lo, hi = land.bounds
    pts = lo + (hi - lo) * np.random.default_rng(seed).random((n, land.dim))
    f = np.atleast_2d(land.observe(pts))
    return f.min(0), f.max(0)


class PBBias:
    """Numpy PBMetaD bias on the features ``feat(x)`` (linear map with constant Jacobian J, or finite differences)."""

    def __init__(self, land, sigma_frac=0.05, w0=1.0, bias_factor=10.0):
        from .plumed_bridge import linear_observe

        self.land = land
        lo, hi = feature_range(land)
        r = np.maximum(hi - lo, 1e-9)
        self.k = len(r)
        self.sigma = sigma_frac * r
        self.glo = lo - 0.1 * r - 4 * self.sigma
        self.ghi = hi + 0.1 * r + 4 * self.sigma
        self.h = (self.ghi - self.glo) / (NB - 1)
        self.axis = self.glo[:, None] + self.h[:, None] * np.arange(NB)[None]  # (k, NB)
        self.V = np.zeros((self.k, NB))
        self.w0 = w0 * land.kT
        self.gamma_b = bias_factor
        self.kT = land.kT
        self.J = linear_observe(land)
        self.n_hills = 0

    def _eval(self, s):
        """Per-coordinate bias V_i(s_i) and derivative dV_i/ds_i, (n, k) each."""
        u = (np.clip(s, self.glo, self.ghi - 1e-9 * self.h) - self.glo) / self.h
        i0 = np.minimum(np.floor(u).astype(int), NB - 2)
        f = u - i0
        ar = np.arange(self.k)[None]
        v0, v1 = self.V[ar, i0], self.V[ar, i0 + 1]
        return v0 * (1 - f) + v1 * f, (v1 - v0) / self.h

    def _weights(self, v):
        w = np.exp(-(v - v.min(1, keepdims=True)) / self.kT)
        return w / w.sum(1, keepdims=True)

    def total(self, s):
        v, _ = self._eval(s)
        m = v.min(1)
        return m - self.kT * np.log(np.exp(-(v - m[:, None]) / self.kT).sum(1))

    def force(self, x):
        x = np.atleast_2d(x)
        s = self.land.observe(x)
        v, dv = self._eval(s)
        gs = self._weights(v) * dv  # dV_PB / ds_i
        if self.J is not None:
            return -gs @ self.J
        from .plumed_bridge import observe_jacobian

        return -np.stack([g @ observe_jacobian(self.land, xi) for g, xi in zip(gs, x)])

    def deposit(self, x):
        s = self.land.observe(np.atleast_2d(x))
        v, _ = self._eval(s)
        p = self._weights(v)
        hgt = self.w0 * np.exp(-v / (self.kT * (self.gamma_b - 1.0))) * p  # (n, k)
        for c, hh in zip(s, hgt):
            self.V += hh[:, None] * np.exp(-0.5 * ((self.axis - c[:, None]) / self.sigma[:, None]) ** 2)
        self.n_hills += len(s)


def run_pbmetad_np(land, budget_steps, rng, n_walkers: int = 1, bias_factor: float = 10.0, w0: float = 1.0,
                   sigma_frac: float = 0.05, pace: int = 500, scheme: str = "overdamped", dt=None, gamma=None,
                   seg_steps=None, stride=None, keep_obs=True, seed=None, method="pbmetad_np"):
    sim = make_sim(land, budget_steps, rng, method, seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, bias_factor=bias_factor, w0=w0, sigma_frac=sigma_frac, pace=pace,
                               code="in-house numpy PBMetaD (NOT PLUMED)"))
    bias = PBBias(land, sigma_frac, w0, bias_factor)
    sim.engine.extra_force = bias.force
    sim.stride = max(1, min(sim.stride, pace))
    x = np.tile(land.start_state(), (n_walkers, 1))
    parents, v = None, None
    walkers = np.arange(n_walkers)
    while sim.remaining > 0:
        res = sim.swarm(x, pace, parents=parents, v0s=v, randomize_velocities=v is None, walkers=walkers)
        x, v, parents = res.x[:, -1], res.v_final, res.last_refs()
        walkers = walkers[:res.n]
        bias.deposit(x)
    sim.record.params["n_hills"] = bias.n_hills
    sim.record.bias = bias
    return sim.record


def plumed_pbmetad_lines(land, wd, bias_factor, w0, sigma_frac, pace, n_features=None):
    """PLUMED input for PBMETAD over every feature component (``f<k>.x/.y/.z`` dummy-atom positions)."""
    from .plumed_bridge import PlumedForce

    lo, hi = feature_range(land)
    m = len(lo)
    r = np.maximum(hi - lo, 1e-9)
    sig = sigma_frac * r
    gmin, gmax = lo - 0.1 * r - 4 * sig, hi + 0.1 * r + 4 * sig
    nbin = np.minimum(np.ceil((gmax - gmin) / (sig / 2.5)).astype(int), 2000)
    feat_lines, args = PlumedForce.feature_args(m)
    j = lambda a, f="{:.12g}": ",".join(f.format(float(v)) for v in a)  # noqa: E731
    files = ",".join(os.path.join(wd, f"HILLS.{i}") for i in range(m))
    lines = ["UNITS NATURAL", *feat_lines,
             f"pb: PBMETAD ARG={args} SIGMA={j(sig)} HEIGHT={float(w0 * land.kT):.12g} PACE={int(pace)} "
             f"BIASFACTOR={float(bias_factor):.12g} GRID_MIN={j(gmin)} GRID_MAX={j(gmax)} GRID_BIN={','.join(str(int(b)) for b in nbin)} "
             f"FILE={files}"]
    return lines, m


def run_pbmetad(land, budget_steps, rng, bias_factor: float = 10.0, w0: float = 1.0, sigma_frac: float = 0.05,
                pace: int = 500, scheme: str = "overdamped", dt=None, gamma=None, seg_steps=None, stride=None,
                keep_obs=True, seed=None, method="pbmetad"):
    """PBMetaD through PLUMED PBMETAD (authors' code), one walker. PLUMED is imported only here."""
    from .plumed_bridge import PlumedForce  # noqa: F401  (PLUMED itself is imported in PlumedForce.__init__)

    sim = make_sim(land, budget_steps, rng, method, seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=1, bias_factor=bias_factor, w0=w0, sigma_frac=sigma_frac, pace=pace,
                               code="PLUMED PBMETAD"))
    sim.stride = max(1, min(sim.stride, pace))
    with tempfile.TemporaryDirectory(prefix="pb_") as wd:
        lines, m = plumed_pbmetad_lines(land, wd, bias_factor, w0, sigma_frac, pace)
        force = PlumedForce(land, lines, sim.dt, wd, m)
        x, parents = land.start_state()[None], None
        while sim.remaining > 0:
            r = sim.swarm(x, sim.seg_steps, parents=parents, extra_force=force)
            x, parents = r.x[:, -1], r.last_refs()
        force.finalize()
    return sim.record


def run_generic_pb(fn, land, budget_steps, rng, **kw):
    """Run ``fn`` on all coordinates (``GenericView``), scored against the real landscape."""
    rec = fn(GenericView(land), budget_steps, rng, **kw)
    rec.params["features"] = "latent" if land.dim <= 6 else "observed"
    return rec
