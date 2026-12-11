"""WTMetaD finds states, the Fleming-Viot atlas certifies them and estimates the rates.

Phase 1: well-tempered metadynamics on the landscape's true CVs for a fraction ``f`` of the budget.
Phase 2: candidate basins are extracted from the WTMetaD frames (``extract_seeds``: weighted density
         of the frames reweighted by exp(V_bias/kT) in CV space, modes of that density = local minima
         of the reweighted FES); each mode is represented by a real frame (latent coordinates).
Phase 3: ``AtlasDriver`` on an UNBIASED ``ToySwarmRunner`` with the remaining budget, started from the
         landscape's start state, with every seed added up front as an atlas candidate (settle / merge
         dedupe them). Rates and the certificate come from the atlas only; WTMetaD frames only
         contribute to states found.

The seed extraction uses the bias potential and the CVs (known to WTMetaD) but never the landscape
truth. ``wtmetad_fv_obs`` is the same with FV states defined on the observed features.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .fv_atlas import design_horizon
from .wtmetad import run_wtmetad_true_cvs


def extract_seeds(rec, land, bias, bw: float = 0.05, max_dF: float = 15.0, max_frames: int = 20000,
                  max_seeds: int = 16, min_count: int = 10, min_ess: float = 5.0, merge_bw: float = 4.0,
                  rng=None):
    """Candidate basins from a WTMetaD record. Returns dict(x=(n, d) latent seeds, F=(n,) reweighted free
    energy of each seed in kT, s=(n, k) its CVs, n_modes=raw mode count).

    Frames are reweighted with the final bias, w = exp(V(s)/kT) (static WTMetaD reweighting); the density
    in CV space (axes scaled by the CV box widths) is a Gaussian-kernel sum of ``w`` with bandwidth
    ``bw``; F = -kT ln(density). Modes (quick-shift: a frame with no higher-density frame within
    3*bw) are the local minima of F. Modes with fewer than ``min_count`` frames / Kish ESS < ``min_ess``
    within 3*bw, or F above F_min + ``max_dF`` kT, are dropped; modes closer than ``merge_bw``*bw
    are merged (the lower-F one is kept); at most ``max_seeds`` (lowest F) are returned. The seed is the
    mode frame itself, a real frame of the record."""
    rng = rng or np.random.default_rng(0)
    segs = [s for s in rec.segments if s.kind == "wtmetad"] or rec.segments
    x = np.concatenate([s.x for s in segs])
    if len(x) > max_frames:
        x = x[np.sort(rng.choice(len(x), max_frames, replace=False))]
    s = np.asarray(land.true_cvs(x), dtype=float)
    width = np.maximum(np.abs(bias.J) @ (land.bounds[1] - land.bounds[0]), 1e-9)
    z = s / width
    V = bias.potential_x(x)
    w = np.exp((V - V.max()) / land.kT)
    tree = cKDTree(z)
    R = 3.0 * bw
    nbrs = tree.query_ball_point(z, R)
    n = len(z)
    dens = np.empty(n)
    cnt = np.empty(n, int)
    ess = np.empty(n)
    for i, nb in enumerate(nbrs):
        nb = np.asarray(nb)
        d2 = ((z[nb] - z[i]) ** 2).sum(1)
        k = np.exp(-0.5 * d2 / bw**2) * w[nb]
        dens[i] = k.sum()
        cnt[i] = len(nb)
        ww = w[nb]
        ess[i] = ww.sum() ** 2 / (ww**2).sum()
    F = -land.kT * np.log(np.maximum(dens, 1e-300) / dens.max())
    # modes: no higher-density frame within R
    modes = [i for i in range(n) if dens[i] >= dens[np.asarray(nbrs[i])].max()]
    n_modes = len(modes)
    modes = [i for i in modes if cnt[i] >= min_count and ess[i] >= min_ess and F[i] <= max_dF * land.kT]
    modes.sort(key=lambda i: F[i])
    kept: list[int] = []
    for i in modes:
        if all(np.linalg.norm(z[i] - z[j]) > merge_bw * bw for j in kept):
            kept.append(i)
        if len(kept) >= max_seeds:
            break
    kept = np.array(kept, dtype=int)
    return dict(x=x[kept], F=F[kept], s=s[kept], n_modes=n_modes)


def run_wtmetad_fv(land, budget_steps, rng, feature="true", f: float = 0.25, scheme="overdamped", n_walkers=64,
                   keep_obs=False, seed=None, T_h=None, method="wtmetad_fv", wt_kw=None, seed_kw=None, **cfg):
    from trails_md.atlas.driver import AtlasDriver, FVConfig
    from trails_md.runners.toy import ToySwarmRunner
    from trails_md.toy.harness import config

    budget_steps = int(budget_steps)
    dt = config.default_dt(land)
    if T_h is None:
        T_h = design_horizon(land, budget_steps, dt)
    n1 = max(1, int(f * budget_steps))
    rec = run_wtmetad_true_cvs(land, n1, rng, scheme=scheme, keep_obs=keep_obs, seed=seed, **(wt_kw or {}))
    bias = rec.bias
    rec.bias = None  # the bias only covers phase 1; keep it out of reweighting of the mixed record
    steps1 = int(rec.steps_used)
    n_seg1 = len(rec.segments)
    for sg in rec.segments:
        sg.kind = "wtmetad"  # biased frames; weight kind: exp(V_final/kT) (see params['weights'])
    seeds = extract_seeds(rec, land, bias, rng=rng, **(seed_kw or {}))
    rec.method = method
    rec.budget = budget_steps
    rec.params.update(dict(n_walkers_fv=n_walkers, feature=feature, T_h=float(T_h), dt=dt, f=f, steps_phase1=steps1,
                           weights="phase1: biased (WTMetaD, exp(V_final/kT)); phase2: unbiased", **cfg))
    runner = ToySwarmRunner(land, budget_steps - steps1, rng, feature=feature, scheme=scheme, record=rec,
                            keep_obs=keep_obs)
    drv = AtlasDriver(runner, FVConfig(n_walkers=n_walkers, T_h=float(T_h), **cfg), rng)
    atlas = drv.run(land.start_state(), extra_seeds=seeds["x"])
    for sg in rec.segments[n_seg1:]:  # phase-2 segments live after phase 1 on the global budget clock
        sg.start_step += steps1
    rec.steps_used = steps1 + runner.steps_used
    rec.extra = atlas.to_json()
    rec.extra["steps_to_certify_fv"] = drv.steps_to_certify
    rec.extra["steps_to_certify"] = None if drv.steps_to_certify is None else steps1 + drv.steps_to_certify
    rec.extra["n_rounds"] = drv.n_rounds
    rec.extra["n_seeds"] = int(len(seeds["x"]))
    rec.extra["n_modes_raw"] = int(seeds["n_modes"])
    rec.extra["steps_phase1"] = steps1
    rec.extra["seeds"] = dict(x=seeds["x"].tolist(), F_kT=seeds["F"].tolist())
    return rec
