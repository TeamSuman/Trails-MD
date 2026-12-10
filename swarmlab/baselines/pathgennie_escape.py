"""PathGennie escape baseline (mirrors ``pathgennie.core.driver`` with ``EscapeMetric``).

Per cycle each of ``n_chains`` independent chains runs ``n_trials`` tau1 segments from its anchor
with fresh noise/velocities; each trial is scored by the Euclidean distance (in observed features)
from the chain's start observation; one trial per chain is drawn with PathGennie's min-max-scaled
softmax (``sigma`` = 0.1) and extended for tau2; its end becomes the new anchor. A chain that has
not improved its record distance for ``patience`` cycles is "stuck" and restarts from a uniformly
random earlier anchor of any chain, with that point as the new reference start. Chains are run
batched (vectorised) purely for speed; each chain is independent, and all steps are charged."""

from __future__ import annotations

import numpy as np

from .common import make_sim


def selection_probs(metrics: np.ndarray, sigma: float) -> np.ndarray:
    """Same formula as ``pathgennie.core.selection.selection_probs``."""
    m = np.asarray(metrics, float).ravel()
    lo, hi = m.min(), m.max()
    if hi - lo < 1e-9:
        return np.full(m.shape, 1.0 / m.size)
    w = np.exp(((m - lo) / (hi - lo) - 1.0) / sigma)
    return w / w.sum()


def run_pathgennie_escape(land, budget_steps, rng, n_chains: int = 4, n_trials: int = 16, sigma: float = 0.1,
                          tau1=None, tau2=None, patience: int = 8, scheme: str = "overdamped", dt=None,
                          gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    sim = make_sim(land, budget_steps, rng, "pathgennie_escape", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_chains=n_chains, n_trials=n_trials, sigma=sigma, patience=patience))
    tau1 = int(tau1 or sim.seg_steps)
    tau2 = int(tau2 or sim.seg_steps)
    C, N = n_chains, n_trials
    x0 = land.start_state()
    anchor_x = np.tile(x0, (C, 1))
    anchor_ref = [None] * C
    anchor_v = None
    start_obs = np.tile(land.observe(x0[None]), (C, 1))
    record = np.zeros(C)
    stall = np.zeros(C, int)
    history = [(x0, None)]  # earlier anchors (latent x, ref) to restart from
    while sim.remaining > 0:
        xs = np.repeat(anchor_x, N, axis=0)
        par = [anchor_ref[c] for c in range(C) for _ in range(N)]
        res = sim.swarm(xs, tau1, parents=par, randomize_velocities=True)
        if res.n < C * N or sim.remaining <= 0:
            break
        dist = np.linalg.norm(res.obs[:, -1] - np.repeat(start_obs, N, axis=0), axis=1).reshape(C, N)
        chosen = np.array([rng.choice(N, p=selection_probs(dist[c], sigma)) for c in range(C)])
        flat = np.arange(C) * N + chosen
        refs = [(res.seg_ids[i], res.x.shape[1] - 1) for i in flat]
        res2 = sim.swarm(res.x[flat, -1], tau2, parents=refs, randomize_velocities=False,
                         v0s=None if res.v_final is None else res.v_final[flat])
        anchor_x = res2.x[:, -1] if res2.n == C else anchor_x
        if res2.n < C or sim.remaining <= 0:
            break
        anchor_ref = res2.last_refs()
        metric = np.linalg.norm(res2.obs[:, -1] - start_obs, axis=1)
        improved = metric > record
        record = np.where(improved, metric, record)
        stall = np.where(improved, 0, stall + 1)
        history.extend((anchor_x[c].copy(), anchor_ref[c]) for c in range(C))
        for c in np.nonzero(stall >= patience)[0]:
            hx, hr = history[int(rng.integers(len(history)))]
            anchor_x[c], anchor_ref[c] = hx, hr
            start_obs[c] = land.observe(hx[None])[0]
            record[c], stall[c] = 0.0, 0
    return sim.record
