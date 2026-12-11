"""OPES-Explore (Invernizzi & Parrinello, JCTC 18, 3988 (2022)) on a blind CV, through PLUMED's own
OPES_METAD_EXPLORE.

The CV is "what a user without target knowledge would bias": the leading principal components of an
unbiased run in the start basin (``unbiased_frac`` of the budget), given to PLUMED as COMBINE actions
on the observed features. Same single-walker protocol, PACE and BARRIER as the Devergne arm, so the two
differ only in the CV (PCA of basin-A data vs. the Kolmogorov-bias network).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .common import make_sim
from .plumed_bridge import PlumedForce


def pca_lines(obs, n_pc):
    m = obs.shape[1]
    mu = obs.mean(0)
    c = np.cov((obs - mu).T) if m > 1 else np.array([[obs.var()]])
    w, v = np.linalg.eigh(np.atleast_2d(c))
    v = v[:, ::-1][:, :n_pc]
    feat_lines, args = PlumedForce.feature_args(m)
    lines = list(feat_lines)
    names = []
    for k in range(v.shape[1]):
        coeffs = ",".join(f"{float(a):.12g}" for a in v[:, k])
        params = ",".join(f"{float(a):.12g}" for a in mu)
        lines.append(f"pc{k}: COMBINE ARG={args} COEFFICIENTS={coeffs} PARAMETERS={params} PERIODIC=NO")
        names.append(f"pc{k}")
    return lines, ",".join(names), np.sqrt(np.maximum(w[::-1][:n_pc], 1e-12))


def run_opes_explore_pca(land, budget_steps, rng, barrier_kT: float = 10.0, n_pc: int = 2, unbiased_frac: float = 0.1,
                         pace: int = 500, n_train: int = 5000, scheme: str = "overdamped", dt=None, gamma=None,
                         seg_steps=None, stride=None, keep_obs=True, seed=None):
    sim = make_sim(land, budget_steps, rng, "opes_explore_pca", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(barrier_kT=barrier_kT, n_pc=n_pc, unbiased_frac=unbiased_frac, pace=pace,
                               code="PLUMED OPES_METAD_EXPLORE"))
    n_unb = max(sim.seg_steps, int(unbiased_frac * budget_steps))
    res = sim.swarm(land.start_state()[None], n_unb, stride=max(1, n_unb // n_train))
    obs = res.obs[0]
    n_pc = min(n_pc, obs.shape[1])
    lines, args, _ = pca_lines(obs, n_pc)
    with tempfile.TemporaryDirectory(prefix="ox_") as wd:
        lines = ["UNITS NATURAL", *lines,
                 f"opes: OPES_METAD_EXPLORE ARG={args} PACE={int(pace)} BARRIER={float(barrier_kT * land.kT):.12g} "
                 f"FILE={os.path.join(wd, 'Kernels.data')}"]
        force = PlumedForce(land, lines, sim.dt, wd, obs.shape[1])
        parents, x = res.last_refs(), res.x[:, -1]
        while sim.remaining > 0:
            r = sim.swarm(x, sim.seg_steps, parents=parents, extra_force=force)
            x, parents = r.x[:, -1], r.last_refs()
        force.finalize()
    return sim.record
