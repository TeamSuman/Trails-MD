"""Euler-Maruyama (overdamped) and BAOAB (underdamped) Langevin integrators, vectorised
over walkers. Every random draw uses the supplied ``numpy.random.Generator``.

Conventions: ``extra_force(x) -> (n, d)`` is a *force* (negative gradient of a bias
potential), in the landscape's energy/length units. Overdamped dynamics follow
dx = [beta D F + div D] dt + sqrt(2 dt) chol(D) xi (Ito), with F = -grad V + extra_force.
BAOAB uses the landscape's kT, the given ``mass`` and ``gamma`` (1/time); it ignores D(x)
(underdamped dynamics are defined by mass and friction, not by a diffusion tensor)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    x: np.ndarray  # (n_walkers, n_frames, d); frame 0 is the starting configuration
    v_final: np.ndarray | None  # (n_walkers, d) velocities after the last step (BAOAB), else None
    n_steps: int  # integrated steps per walker
    #: integration step index of each stored frame (0, stride, 2 stride, ..., n_steps);
    #: the final step is always stored even if n_steps is not a multiple of stride.
    frame_steps: np.ndarray | None = None


def _force(land, x, extra_force):
    f = -land.gradient(x)
    if extra_force is not None:
        f = f + extra_force(x)
    return f


def overdamped_step(land, x: np.ndarray, dt: float, rng: np.random.Generator, extra_force=None) -> np.ndarray:
    """One Euler-Maruyama step. x: (n, d) -> new x (n, d)."""
    x = np.atleast_2d(x)
    beta = 1.0 / land.kT
    f = _force(land, x, extra_force)
    xi = rng.standard_normal(x.shape)
    if land.has_constant_diffusion:
        D0 = land.D0
        return x + dt * beta * D0 * f + np.sqrt(2.0 * dt * D0) * xi
    D = land.diffusion(x)
    drift = beta * np.einsum("nij,nj->ni", D, f) + land.div_diffusion(x)
    noise = np.einsum("nij,nj->ni", np.linalg.cholesky(D), xi)
    return x + dt * drift + np.sqrt(2.0 * dt) * noise


def maxwell_boltzmann(land, n: int, mass: float, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((n, land.dim)) * np.sqrt(land.kT / mass)


def _baoab(land, x, v, f, dt, c1, c2, sig, rng, extra_force):
    """One BAOAB step given the force f at x; returns (x, v, f_new)."""
    v = v + 0.5 * dt * f / sig["mass"]
    x = x + 0.5 * dt * v
    v = c1 * v + c2 * sig["vth"] * rng.standard_normal(v.shape)
    x = x + 0.5 * dt * v
    f = _force(land, x, extra_force)
    v = v + 0.5 * dt * f / sig["mass"]
    return x, v, f


def baoab_step(land, x, v, dt: float, gamma: float, mass: float, rng: np.random.Generator, extra_force=None):
    """One BAOAB (Leimkuhler-Matthews) step. Returns (x_new, v_new)."""
    x, v = np.atleast_2d(x), np.atleast_2d(v)
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt(1.0 - c1**2)
    sig = {"mass": mass, "vth": np.sqrt(land.kT / mass)}
    x, v, _ = _baoab(land, x, v, _force(land, x, extra_force), dt, c1, c2, sig, rng, extra_force)
    return x, v


def run(land, x0, n_steps: int, dt: float, rng: np.random.Generator, scheme: str = "overdamped",
        v0=None, stride: int = 1, gamma: float = 1.0, mass: float = 1.0, extra_force=None) -> Segment:
    """Integrate all walkers ``n_steps`` steps. x0: (n, d) or (d,). Frames at steps
    0, stride, 2 stride, ... (plus the final step if not a multiple of stride)."""
    x = np.array(np.atleast_2d(x0), dtype=float)
    n = x.shape[0]
    keep = sorted(set(range(0, n_steps + 1, stride)) | {n_steps})
    frames = np.empty((n, len(keep), x.shape[1]))
    frames[:, 0] = x
    ki = 1
    v = None
    if scheme == "overdamped":
        for t in range(1, n_steps + 1):
            x = overdamped_step(land, x, dt, rng, extra_force)
            if ki < len(keep) and t == keep[ki]:
                frames[:, ki] = x
                ki += 1
    elif scheme == "baoab":
        v = maxwell_boltzmann(land, n, mass, rng) if v0 is None else np.array(np.atleast_2d(v0), dtype=float)
        c1 = np.exp(-gamma * dt)
        c2 = np.sqrt(1.0 - c1**2)
        sig = {"mass": mass, "vth": np.sqrt(land.kT / mass)}
        f = _force(land, x, extra_force)
        for t in range(1, n_steps + 1):
            x, v, f = _baoab(land, x, v, f, dt, c1, c2, sig, rng, extra_force)
            if ki < len(keep) and t == keep[ki]:
                frames[:, ki] = x
                ki += 1
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return Segment(x=frames, v_final=v, n_steps=int(n_steps), frame_steps=np.array(keep, dtype=int))
