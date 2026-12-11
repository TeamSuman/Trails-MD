"""Arms of the dimension-scan / information-matched benchmark (``benchmarks/toy/dimscan_run.py``).

* ``wtmetad_cv_all_bf*_h*``  WTMetaD on every latent coordinate (registered in ``wtmetad_cv``; exact hills for k > 4)
* ``wtmetad_cv_true_bf*_h*`` reference only: WTMetaD on the true slow CVs (uses ``land.true_cvs``-derived map)
* ``pbmetad_bf*_h*``         PBMetaD on all coordinates through PLUMED PBMETAD (authors' code; needs PLUMED)
* ``pbmetad_np_bf*_h*``      in-house numpy PBMetaD (fallback, labelled)
* ``opes_pca`` / ``opes_tica``  OPES-Explore (PLUMED) on a blind PCA / TICA CV of the start basin, all coordinates
* ``trailsmd_density_gen`` / ``trailsmd_fps_gen`` / ``least_counts_gen`` / ``plain_md``  (``generic`` / ``plain_md``)
* ``trailsmd_{density,fps}_{partial,pca_start}``  same-information spawners: the Trails-MD spawners restricted to the
  coordinates / low-dimensional CV that the bad-CV WTMetaD arm uses (partial coordinate subset; 2-D PCA of the first
  segment of the run, which is unbiased anyway). Information-matched comparison for the old bad-CV cells.

PLUMED arms need PLUMED at run time only (lazy import); everything here imports without it.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from .pbmetad import run_generic_pb, run_pbmetad, run_pbmetad_np
from .trailsmd import run_trailsmd
from .wtmetad_cv import SWEEP, fit_pca, partial_cv


class CVView:
    """View of a landscape whose ``observe`` is a (bad) CV: ``partial`` coordinate subset or a PCA fitted on the first
    batch of frames it sees (the first, unbiased, segment of a run). ``true_cvs`` is blocked."""

    def __init__(self, land, kind: str, k: int = 2):
        self._land, self.kind, self.k = land, kind, k
        self._W = self._mu = None
        self._cv = partial_cv(land) if kind == "partial" else None

    def __getattr__(self, name):
        return getattr(self._land, name)

    def observe(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        if self._cv is not None:
            return self._cv(x)
        if self._W is None:
            self._mu, self._W, _ = fit_pca(lambda z: z, x, self.k)
        return (x - self._mu) @ self._W

    def true_cvs(self, x):
        raise RuntimeError("true_cvs is not available to low-knowledge arms")


def run_cvview(kind, spawner, land, budget_steps, rng, method=None, **kw):
    rec = run_trailsmd(CVView(land, kind), budget_steps, rng, kind=spawner, cv="observed", **kw)
    rec.method = method or f"trailsmd_{spawner}_{kind}"
    rec.params["features"] = f"cv:{kind}"
    return rec


def run_opes(kind, land, budget_steps, rng, **kw):
    from .generic import GenericView
    from .opes_explore_pca import run_opes_explore_pca
    from .opes_explore_tica import run_opes_explore_tica

    fn = run_opes_explore_pca if kind == "pca" else run_opes_explore_tica
    rec = fn(GenericView(land), budget_steps, rng, **kw)
    rec.method = f"opes_{kind}"
    return rec


def registry():
    """Arms added by the dimension scan (merged into ``ALL_METHODS``)."""
    out = {}
    for bf, h in SWEEP:
        out[f"pbmetad_np_bf{int(bf)}_h{int(h)}"] = partial(run_generic_pb, run_pbmetad_np, bias_factor=bf, w0=h,
                                                           method=f"pbmetad_np_bf{int(bf)}_h{int(h)}")
        out[f"pbmetad_bf{int(bf)}_h{int(h)}"] = partial(run_generic_pb, run_pbmetad, bias_factor=bf, w0=h,
                                                        method=f"pbmetad_bf{int(bf)}_h{int(h)}")
    out["opes_pca"] = partial(run_opes, "pca")
    out["opes_tica"] = partial(run_opes, "tica")
    for kind in ("partial", "pca_start"):
        for sp in ("density", "fps"):
            out[f"trailsmd_{sp}_{kind}"] = partial(run_cvview, kind, sp)
    return out
