"""Plain MD: N independent walkers from the start state, run in fixed-length chunks."""

from __future__ import annotations

import numpy as np

from .common import make_sim


def run_plain_md(land, budget_steps, rng, n_walkers: int = 32, scheme: str = "overdamped", dt=None, gamma=None,
                 seg_steps=None, stride=None, keep_obs=True, seed=None, x0=None):
    sim = make_sim(land, budget_steps, rng, "plain_md", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers))
    x = np.tile(land.start_state() if x0 is None else np.asarray(x0, float), (n_walkers, 1))
    parents, v = None, None
    walkers = np.arange(n_walkers)
    while sim.remaining > 0:
        res = sim.swarm(x, sim.seg_steps, parents=parents, v0s=v, randomize_velocities=v is None, walkers=walkers)
        x = res.x[:, -1]
        v = res.v_final
        parents = res.last_refs()
        walkers = walkers[:res.n]
    return sim.record
