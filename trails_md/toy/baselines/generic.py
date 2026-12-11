"""Low-knowledge arms: Trails-MD spawners / least-counts / FPS / PathGennie escape on GENERIC features, no CV.

The generic feature set is ALL latent coordinates when the landscape is low dimensional (<= 6), otherwise the
observed feature vector (``embedded_switches``: 300 features). ``land.true_cvs`` is never read. Implemented as a
view of the landscape whose ``observe`` returns the generic features; everything else (energy, gradient,
diffusion, truth) is forwarded, so the Record is scored against the real landscape."""

from __future__ import annotations

from functools import partial

import numpy as np

GENERIC_MAX_DIM = 6


class GenericView:
    def __init__(self, land, max_dim: int = GENERIC_MAX_DIM):
        self._land = land
        self._latent = land.dim <= max_dim

    def __getattr__(self, name):
        return getattr(self._land, name)

    def observe(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return x.copy() if self._latent else self._land.observe(x)

    def true_cvs(self, x):  # arms must not use the oracle CVs
        raise RuntimeError("true_cvs is not available to low-knowledge arms")


def run_generic(fn, land, budget_steps, rng, method=None, **kw):
    rec = fn(GenericView(land), budget_steps, rng, **kw)
    if method:
        rec.method = method
    rec.params["features"] = "latent" if land.dim <= GENERIC_MAX_DIM else "observed"
    return rec


def registry():
    from .fps import run_fps
    from .least_counts import run_least_counts
    from .pathgennie_escape import run_pathgennie_escape
    from .trailsmd import run_trailsmd_density, run_trailsmd_fps

    out = {}
    for nm, fn, extra in (("trailsmd_density_gen", run_trailsmd_density, dict(cv="observed")),
                          ("trailsmd_fps_gen", run_trailsmd_fps, dict(cv="observed")),
                          ("least_counts_gen", run_least_counts, {}),
                          ("fps_gen", run_fps, {}),
                          ("pathgennie_gen", run_pathgennie_escape, {})):
        out[nm] = partial(run_generic, partial(fn, **extra), method=nm)
    return out
