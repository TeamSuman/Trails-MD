"""Drive a PLUMED instance from the toy engine, so biased arms use PLUMED's own actions
(OPES_METAD_EXPLORE, PYTORCH_MODEL, the authors' PYTORCH_MODEL_BIAS) instead of re-implementations.

The observed features of a single walker are handed to PLUMED as the coordinates of ceil(m/3)
dummy atoms; ``POSITION ATOM=k NOPBC`` exposes them as ``f<k>.x/.y/.z``. PLUMED returns forces on the
dummy atoms (-dV/d feature); the force on the latent coordinates follows by the chain rule with the
Jacobian of ``land.observe`` (constant and computed once when ``observe`` is linear, else by central
differences at every step).

Environment: PLUMED >= 2.10 built with libtorch. ``PLUMED_KERNEL`` must point to libplumedKernel.so
(or ``TRAILS_TOY_PLUMED_KERNEL``), and ``plumed`` (the Python wrapper) must be importable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "_plumed"


def _kernel():
    k = os.environ.get("TRAILS_TOY_PLUMED_KERNEL") or os.environ.get("PLUMED_KERNEL")
    if not k:
        raise RuntimeError("set PLUMED_KERNEL to a libplumedKernel.so built with libtorch")
    os.environ["PLUMED_KERNEL"] = k
    return k


def compiled_action(name: str = "pytorch_model_bias") -> str:
    """Compile the authors' custom action once per machine (``plumed mklib``) and return the .so path."""
    cache = Path(os.environ.get("TRAILS_TOY_PLUMED_CACHE", Path.home() / ".cache" / "trails_toy_plumed"))
    so = cache / f"{name}.so"
    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            shutil.copy(HERE / f"{name}.cpp", td)
            plumed_bin = shutil.which("plumed") or str(Path(_kernel()).parents[1] / "bin" / "plumed")
            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = str(Path(_kernel()).parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            subprocess.run([plumed_bin, "mklib", f"{name}.cpp"], cwd=td, check=True, capture_output=True, env=env)
            tmp = cache / f".{name}.{os.getpid()}.so"
            shutil.copy(Path(td) / f"{name}.so", tmp)
            os.replace(tmp, so)  # atomic: safe with parallel workers
    return str(so)


def observe_jacobian(land, x, h=1e-5):
    """d observe / d x at one point x (d,), shape (m, d), by central differences."""
    d = x.size
    E = np.eye(d) * h
    xp, xm = x[None] + E, x[None] - E
    return ((land.observe(xp) - land.observe(xm)) / (2 * h)).T


def linear_observe(land, rng=None, tol=1e-8):
    """Constant Jacobian if ``observe`` is linear (checked at three points), else None."""
    rng = rng or np.random.default_rng(1)
    lo, hi = land.bounds
    pts = [land.start_state()] + [lo + (hi - lo) * rng.random(land.dim) for _ in range(2)]
    Js = [observe_jacobian(land, p) for p in pts]
    return Js[0] if all(np.allclose(Js[0], J, atol=tol) for J in Js[1:]) else None


class PlumedForce:
    """Callable ``extra_force(x)`` for ONE walker; PLUMED keeps its own step counter."""

    def __init__(self, land, plumed_lines: list[str], dt: float, workdir: str, n_features: int):
        import sys

        import plumed  # noqa: F401  (Python wrapper)

        if "torch" in sys.modules:
            raise RuntimeError("the torch Python module is loaded in this process (e.g. via deeptime/HTMD or "
                               "mlcolvar); libtorch autograd inside PLUMED would then abort. Run PLUMED-driven "
                               "arms in a fresh process (bench does: maxtasksperchild=1).")
        _kernel()
        self.land = land
        self.m = n_features
        self.natoms = int(np.ceil(n_features / 3))
        self.J = linear_observe(land)
        self.p = plumed.Plumed()
        self.p.cmd("setMDEngine", "python")
        self.p.cmd("setNatoms", self.natoms)
        self.p.cmd("setTimestep", float(dt))
        self.p.cmd("setKbT", float(land.kT))
        self.p.cmd("setNoVirial")
        self.p.cmd("setLogFile", os.path.join(workdir, "plumed.log"))
        self.p.cmd("init")
        for line in plumed_lines:
            self.p.cmd("readInputLine", line)
        self.step = 0
        self.masses = np.ones(self.natoms)
        self.charges = np.zeros(self.natoms)
        self.box = np.zeros((3, 3))
        self.bias = np.zeros(1)
        self.last_bias = 0.0

    @staticmethod
    def feature_args(m: int) -> tuple[list[str], str]:
        lines, args = [], []
        for k in range(int(np.ceil(m / 3))):
            lines.append(f"f{k}: POSITION ATOM={k + 1} NOPBC")
            for c in "xyz"[: min(3, m - 3 * k)]:
                args.append(f"f{k}.{c}")
        return lines, ",".join(args)

    def __call__(self, x):
        x = np.atleast_2d(x)
        if x.shape[0] != 1:
            raise ValueError("PlumedForce drives one walker")
        obs = self.land.observe(x)[0]
        pos = np.zeros((self.natoms, 3))
        pos.flat[: self.m] = obs
        forces = np.zeros((self.natoms, 3))
        self.p.cmd("setStep", self.step)
        self.p.cmd("setBox", self.box)
        self.p.cmd("setMasses", self.masses)
        self.p.cmd("setCharges", self.charges)
        self.p.cmd("setPositions", pos)
        self.p.cmd("setForces", forces)
        self.p.cmd("calc")
        self.p.cmd("getBias", self.bias)
        self.last_bias = float(self.bias[0])
        self.step += 1
        f_obs = forces.ravel()[: self.m]
        J = self.J if self.J is not None else observe_jacobian(self.land, x[0])
        return (f_obs @ J)[None]

    def finalize(self):
        self.p.finalize()
