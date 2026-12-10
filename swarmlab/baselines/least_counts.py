"""Least-counts respawn: grid in (low-dimensional projections of) the observed features; each
round the N walkers are restarted from random stored frames of the N least-visited occupied cells."""

from __future__ import annotations

import numpy as np

from .common import FrameStore, make_sim


class _Embed:
    """Observed features -> <= max_dim coordinates: raw if m <= max_dim, else the leading principal
    components of everything stored so far (refit every ``refit`` calls)."""

    def __init__(self, max_dim=4, refit=5):
        self.max_dim, self.refit, self.calls, self.W, self.mu = max_dim, refit, 0, None, None

    def __call__(self, obs):
        m = obs.shape[1]
        if m <= self.max_dim:
            return obs.astype(float)
        if self.W is None or self.calls % self.refit == 0:
            self.mu = obs.mean(0)
            c = np.cov((obs - self.mu).T.astype(np.float64)) if len(obs) > 2 else np.eye(m)
            w, v = np.linalg.eigh(c)
            self.W = v[:, ::-1][:, :3]
        self.calls += 1
        return (obs - self.mu) @ self.W


def run_least_counts(land, budget_steps, rng, n_walkers: int = 32, n_bins: int = 10, scheme: str = "overdamped",
                     dt=None, gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    sim = make_sim(land, budget_steps, rng, "least_counts", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, n_bins=n_bins))
    store = FrameStore(rng, per_seg=5, cap=20000)
    embed = _Embed()
    x = np.tile(land.start_state(), (n_walkers, 1))
    parents = None
    while sim.remaining > 0:
        res = sim.swarm(x, sim.seg_steps, parents=parents)
        store.add(res)
        if sim.remaining <= 0:
            break
        z = embed(store.obs)
        lo, hi = np.percentile(z, 1, axis=0), np.percentile(z, 99, axis=0)
        h = np.maximum((hi - lo) / n_bins, 1e-9)
        cells = np.floor((z - z.min(0)) / h).astype(np.int64)
        key = np.zeros(len(cells), dtype=np.int64)
        for j in range(cells.shape[1]):  # mixed-radix hash (collisions harmless at this scale)
            key = key * 1_000_003 + cells[:, j]
        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        order = np.argsort(cnt + rng.random(len(cnt)))[:n_walkers]
        picks = []
        for ci in order:
            members = np.nonzero(inv == ci)[0]
            picks.append(int(rng.choice(members)))
        while len(picks) < n_walkers:  # fewer occupied cells than walkers
            picks.append(int(rng.choice(picks)))
        parents = [store.refs[i] for i in picks]
        x = np.stack([sim.record.segments[s].x[f] for s, f in parents])
    return sim.record
