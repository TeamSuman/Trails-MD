"""OpenMM realisations of the toy landscapes (parity checks for the PathGennie OpenMM path).

One particle of mass 1 amu moves in a ``CustomExternalForce``; latent dimension j is the
Cartesian axis j (x, y, z). Unused axes get a stiff harmonic pad ``k_pad * pad^2`` so the
particle stays in the 1-D / 2-D landscape. Units: nm, kJ/mol, ps, with the landscape energy
(in units of its ``kT``) read directly as kJ/mol and ``T = kT / R`` so that kT_omm == land.kT.
Friction is ``gamma = kT / (m D0)``, giving a diffusion constant ``D0`` in nm^2/ps.

``openmm`` is imported lazily (inside the functions) so ``trails_md.toy`` stays import-light.
"""

from __future__ import annotations

import numpy as np

R_KJ = 0.008314462618  # kJ / (mol K)
_AXES = ("x", "y", "z")


def _f(v) -> str:
    """Plain-float literal for an OpenMM expression."""
    return repr(float(v))


def temperature_K(land) -> float:
    return float(land.kT) / R_KJ


def _wall_expr(var: str, lo: float, hi: float, k: float) -> str:
    return f"{_f(k)}*(max({_f(lo)}-{var},0)^2+max({var}-{_f(hi)},0)^2)"


def _mb_expr(scale: float) -> str:
    from trails_md.toy.landscapes import mullerbrown as mb

    terms = []
    for A, a, b, c, x0, y0 in zip(mb._A, mb._a, mb._b, mb._c, mb._x0, mb._y0):
        terms.append(f"({_f(A)})*exp(({_f(a)})*(x-({_f(x0)}))^2+({_f(b)})*(x-({_f(x0)}))*(y-({_f(y0)}))+({_f(c)})*(y-({_f(y0)}))^2)")
    return f"{_f(scale)}*(" + "+".join(terms) + ")"


def energy_expression(land) -> str:
    """OpenMM CustomExternalForce expression (variables x, y, z in nm) reproducing ``land.energy``.

    Supported: DoubleWell1D, MullerBrown (incl. hot), HiddenBarrierMB and its control."""
    from trails_md.toy.landscapes import (DoubleWell1D, HiddenBarrierMB, HiddenBarrierMBControl,
                                          MullerBrown)

    if getattr(land, "omm_expression", None):  # hook for ad-hoc landscapes (tests)
        return land.omm_expression
    if isinstance(land, DoubleWell1D):
        return f"{_f(land.h)}*(x^2-1)^2+k_pad*(y^2+z^2)"
    if isinstance(land, HiddenBarrierMB):
        from trails_md.toy.landscapes import hidden_barrier_mb as hb

        b = land.bounds
        e = _mb_expr(land.energy_scale) + "+" + _wall_expr("x", b[0, 0], b[1, 0], land.wall_k) \
            + "+" + _wall_expr("y", b[0, 1], b[1, 1], land.wall_k)
        if isinstance(land, HiddenBarrierMBControl):
            e += f"+0.5*{_f(land.kz)}*z^2"
        else:
            e += f"+{_f(land.hz)}*(z^2-1)^2"
            u = f"((x-({_f(hb._S1[0])}))*({_f(hb._U0[0])})+(y-({_f(hb._S1[1])}))*({_f(hb._U0[1])}))"
            w = f"((x-({_f(hb._S1[0])}))*({_f(hb._U1[0])})+(y-({_f(hb._S1[1])}))*({_f(hb._U1[1])}))"
            e += (f"+{_f(land.W)}/(1+exp({_f(land.kappa)}*z))"
                  f"*exp(-{u}^2/(2*{_f(land.su)}^2)-{w}^2/(2*{_f(land.sw)}^2))")
        return e
    if isinstance(land, MullerBrown):
        b = land.bounds
        return (_mb_expr(land.energy_scale) + "+" + _wall_expr("x", b[0, 0], b[1, 0], land.wall_k)
                + "+" + _wall_expr("y", b[0, 1], b[1, 1], land.wall_k) + "+k_pad*z^2")
    raise NotImplementedError(f"no OpenMM expression for {type(land).__name__}")


def build_toy_simulation(land, dt=None, platform="Reference", integrator="brownian", k_pad=1000.0):
    """Return ``(Simulation, coords_A_to_latent)`` for a toy landscape.

    ``dt`` defaults to the harness overdamped step (``land.dt``, in ps). ``integrator`` is
    ``"brownian"`` (OpenMM BrownianIntegrator, overdamped) or ``"langevin"`` (LangevinMiddle).
    The integrator seed is 0 (OpenMM then draws a distinct random seed per Context), so pooled
    walkers never share a noise stream. ``coords_A_to_latent`` maps PathGennie coordinates
    (Angstrom, shape (..., 1, 3) or (..., 3)) to latent coordinates (nm, trailing dim = land.dim)."""
    import openmm
    from openmm import unit
    from openmm.app import Simulation, Topology

    from trails_md.toy.harness import config

    if land.dim > 3:
        raise NotImplementedError("OpenMM toy supports at most 3 latent dimensions")
    dt = float(dt) if dt is not None else config.default_dt(land)
    system = openmm.System()
    system.addParticle(1.0 * unit.amu)
    expr = energy_expression(land)
    force = openmm.CustomExternalForce(expr)
    if "k_pad" in expr:
        force.addGlobalParameter("k_pad", float(k_pad))
    force.addParticle(0, [])
    system.addForce(force)
    T = temperature_K(land) * unit.kelvin
    gamma = float(land.kT) / (1.0 * float(land.D0)) / unit.picosecond  # kT/(m D0), m = 1 amu
    if integrator == "brownian":
        integ = openmm.BrownianIntegrator(T, gamma, dt * unit.picoseconds)
    elif integrator == "langevin":
        integ = openmm.LangevinMiddleIntegrator(T, gamma, dt * unit.picoseconds)
    else:
        raise ValueError("integrator must be 'brownian' or 'langevin'")
    integ.setRandomNumberSeed(0)
    top = Topology()
    top.addAtom("X", None, top.addResidue("X", top.addChain()))
    sim = Simulation(top, system, integ, openmm.Platform.getPlatformByName(platform))
    d = int(land.dim)

    def coords_A_to_latent(c):
        c = np.asarray(c, dtype=float)
        return c.reshape(c.shape[:-2] + (3,))[..., :d] / 10.0 if c.shape[-2:] == (1, 3) else c[..., :d] / 10.0

    return sim, coords_A_to_latent
