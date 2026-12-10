"""Farthest-point respawn: each round the N walkers restart from stored frames chosen greedily to
maximise the (observed-feature, Euclidean) distance to the previously used start points (the 64 most
recent plus a random subset, ``ref_cap`` in all, to bound the cost)."""

from __future__ import annotations

import numpy as np

from .common import FrameStore, make_sim


def run_fps(land, budget_steps, rng, n_walkers: int = 32, pool_cap: int = 3000, ref_cap: int = 512, scheme: str = "overdamped",
            dt=None, gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    sim = make_sim(land, budget_steps, rng, "fps", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, pool_cap=pool_cap, ref_cap=ref_cap))
    store = FrameStore(rng, per_seg=3, cap=pool_cap)
    x0 = land.start_state()
    used = land.observe(x0[None]).astype(np.float64)  # start points chosen so far (observed space)
    x = np.tile(x0, (n_walkers, 1))
    parents = None
    while sim.remaining > 0:
        res = sim.swarm(x, sim.seg_steps, parents=parents)
        store.add(res)
        if sim.remaining <= 0:
            break
        P = store.obs.astype(np.float32)
        ref = used if len(used) <= ref_cap else np.vstack(
            [used[-64:], used[rng.choice(len(used) - 64, ref_cap - 64, replace=False)]])
        sq = np.einsum("ij,ij->i", P, P)
        mind = _min_sqdist(P, sq, ref.astype(np.float32))
        picks = []
        for _ in range(n_walkers):
            i = int(np.argmax(mind))
            picks.append(i)
            mind = np.minimum(mind, np.maximum(sq - 2.0 * (P @ P[i]) + sq[i], 0.0))
            mind[i] = -1.0
        used = np.vstack([used, P[picks]])
        parents = [store.refs[i] for i in picks]
        x = np.stack([sim.record.segments[s].x[f] for s, f in parents])
    return sim.record


def _min_sqdist(P, sq, ref, chunk=1024):
    """min over ref of squared Euclidean distance, via the BLAS expansion |p|^2 - 2 p.r + |r|^2."""
    rq = np.einsum("ij,ij->i", ref, ref)
    out = np.empty(len(P), dtype=np.float32)
    for i in range(0, len(P), chunk):
        d2 = sq[i:i + chunk, None] - 2.0 * (P[i:i + chunk] @ ref.T) + rq[None]
        out[i:i + chunk] = np.maximum(d2.min(axis=1), 0.0)
    return out
