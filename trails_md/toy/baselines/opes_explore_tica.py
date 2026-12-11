"""OPES-Explore (PLUMED OPES_METAD_EXPLORE) on a blind TICA CV: the leading time-lagged independent components of an
unbiased run in the start basin (``unbiased_frac`` of the budget), the 'learn a slow CV from basin data' competitor of
``opes_explore_pca``. Same single-walker protocol, PACE and BARRIER as the PCA arm; they differ only in the CV.

TICA: whitening by the equal-time covariance C0, symmetrised lag-``lag`` covariance Ct, eigenvectors of
C0^{-1/2} Ct C0^{-1/2} with the largest eigenvalues (numpy, regularised by 1e-8 trace/m). Run through
``GenericView`` (all coordinates). PLUMED is needed only when the arm runs.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .common import make_sim
from .plumed_bridge import PlumedForce


def tica_components(obs, n_ic, lag):
    """(mu, W (m, n_ic), eigenvalues): CV_k = (feature - mu) @ W[:, k]. ``obs``: (T, m) consecutive frames."""
    X = np.asarray(obs, float)
    mu = X.mean(0)
    Xc = X - mu
    T, m = Xc.shape
    lag = max(1, min(int(lag), T // 2))
    C0 = Xc[:-lag].T @ Xc[:-lag] / (T - lag) + Xc[lag:].T @ Xc[lag:] / (T - lag)
    C0 /= 2
    Ct = Xc[:-lag].T @ Xc[lag:] / (T - lag)
    Ct = 0.5 * (Ct + Ct.T)
    C0 = C0 + 1e-8 * np.trace(C0) / m * np.eye(m)
    w0, v0 = np.linalg.eigh(C0)
    Wh = v0 @ np.diag(1.0 / np.sqrt(np.maximum(w0, 1e-300))) @ v0.T
    ev, U = np.linalg.eigh(Wh @ Ct @ Wh)
    order = np.argsort(ev)[::-1][:n_ic]
    return mu, Wh @ U[:, order], ev[order]


def tica_lines(obs, n_ic, lag):
    m = obs.shape[1]
    mu, W, ev = tica_components(obs, n_ic, lag)
    feat_lines, args = PlumedForce.feature_args(m)
    lines, names = list(feat_lines), []
    for k in range(W.shape[1]):
        coeffs = ",".join(f"{float(a):.12g}" for a in W[:, k])
        params = ",".join(f"{float(a):.12g}" for a in mu)
        lines.append(f"ic{k}: COMBINE ARG={args} COEFFICIENTS={coeffs} PARAMETERS={params} PERIODIC=NO")
        names.append(f"ic{k}")
    return lines, ",".join(names), ev


def run_opes_explore_tica(land, budget_steps, rng, barrier_kT: float = 10.0, n_ic: int = 2, lag_frames: int = 10,
                          unbiased_frac: float = 0.1, pace: int = 500, n_train: int = 5000, scheme: str = "overdamped",
                          dt=None, gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    sim = make_sim(land, budget_steps, rng, "opes_explore_tica", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(barrier_kT=barrier_kT, n_ic=n_ic, lag_frames=lag_frames, unbiased_frac=unbiased_frac,
                               pace=pace, code="PLUMED OPES_METAD_EXPLORE"))
    n_unb = max(sim.seg_steps, int(unbiased_frac * budget_steps))
    res = sim.swarm(land.start_state()[None], n_unb, stride=max(1, n_unb // n_train))
    obs = res.obs[0]
    n_ic = min(n_ic, obs.shape[1])
    lines, args, ev = tica_lines(obs, n_ic, lag_frames)
    sim.record.params["tica_eigenvalues"] = [float(e) for e in ev]
    with tempfile.TemporaryDirectory(prefix="ot_") as wd:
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
