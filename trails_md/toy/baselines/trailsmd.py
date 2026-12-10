"""Baselines that drive the REAL Trails-MD spawners (``trails_md.spawners.density.DensitySpawner`` and
``trails_md.spawners.fps.FPSSpawner``) inside the lab's walker loop.

Each round: N walkers run one segment; every saved frame (frame 0 included, as in Trails-MD) is projected
to the CV space and becomes a candidate; the spawner is called as ``sample(points, top_n, history)`` where
``points`` is the CURRENT iteration's projection and ``history`` is ``{iteration: {"projection": ...}}`` of
all PREVIOUS iterations (the spawners pool history + current, in ascending iteration order; the index
returned refers to that cumulative pool, mapped back with ``pooled_history_iterations`` exactly as
Trails-MD's core does). Fresh velocities every respawn (``randomize_velocities=True``); no biasing.

``cv``: "observed" -> ``land.observe``; "true" -> ``land.true_cvs`` (the oracle coordinates WTMetaD uses).
The spawner space has at most 5 dimensions with grid resolutions 1:[60], 2:[30,30], 3:[20]^3, 4:[10]^4,
5:[6]^5 (bounded bin count); with more than 5 CV dimensions (e.g. 300 observed features) the CVs are
projected on 3 PCA components, refit every ``refit`` rounds on all frames seen so far (the analogue of
Trails-MD's adaptive projection) and the stored history is re-projected at each refit.

Only the light spawner modules are imported (no torch / MDAnalysis).
"""

from __future__ import annotations

import numpy as np

from .common import make_sim

_NBINS = {1: [60], 2: [30, 30], 3: [20, 20, 20], 4: [10] * 4, 5: [6] * 5}


def _make_spawner(kind, dim, seed, probabilistic, recent_window):
    from trails_md.spawners.density import DensitySpawner
    from trails_md.spawners.fps import FPSSpawner

    if kind == "density":
        return DensitySpawner(n_bins=list(_NBINS[dim]), mode="explore", probabilistic=probabilistic,
                              recent_window=recent_window, seed=seed)
    if kind == "fps":
        return FPSSpawner(mode="explore", seed=seed)
    raise ValueError(kind)


class _Projector:
    """Identity if dim <= 5, else a PCA onto 3 components (refit periodically)."""

    def __init__(self, refit=5):
        self.refit, self.calls, self.W, self.mu, self.active = refit, 0, None, None, False

    def dim(self, m):
        return m if m <= 5 else 3

    def maybe_fit(self, raw_all):
        m = raw_all.shape[1]
        if m <= 5:
            return False
        if self.W is None or self.calls % self.refit == 0:
            sub = raw_all if len(raw_all) <= 20000 else raw_all[:: int(np.ceil(len(raw_all) / 20000))]
            self.mu = sub.mean(0)
            c = np.cov((sub - self.mu).T.astype(np.float64))
            w, v = np.linalg.eigh(c)
            self.W = v[:, ::-1][:, :3]
            self.calls += 1
            return True
        self.calls += 1
        return False

    def __call__(self, raw):
        if raw.shape[1] <= 5:
            return raw.astype(float)
        return (raw - self.mu) @ self.W


def run_trailsmd(land, budget_steps, rng, kind: str = "density", cv: str = "observed", n_walkers: int = 32,
                 probabilistic: bool = False, recent_window: int = 5, scheme: str = "overdamped", dt=None,
                 gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    from trails_md.spawners.history import pooled_history_iterations

    name = f"trailsmd_{kind}_{'obs' if cv == 'observed' else 'true'}"
    feat = land.observe if cv == "observed" else land.true_cvs
    sim = make_sim(land, budget_steps, rng, name, seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, spawner=kind, cv=cv, probabilistic=probabilistic,
                               recent_window=recent_window))
    x0 = land.start_state()
    m = np.atleast_2d(feat(x0[None])).shape[1]
    proj = _Projector()
    dim = proj.dim(m)
    spawner = _make_spawner(kind, dim, int(rng.integers(2**31 - 1)), probabilistic, recent_window)
    x = np.tile(x0, (n_walkers, 1))
    parents = None
    history: dict[int, dict] = {}
    raws: dict[int, np.ndarray] = {}  # raw CV features per iteration (only needed to re-project)
    refs: dict[int, list] = {}
    it = 0
    while sim.remaining > 0:
        res = sim.swarm(x, sim.seg_steps, parents=parents)
        n, F = res.x.shape[0], res.x.shape[1]
        raw = np.atleast_2d(feat(res.x.reshape(n * F, -1))).astype(np.float32)
        raws[it] = raw
        refs[it] = [(res.seg_ids[w], f) for w in range(n) for f in range(F)]
        if sim.remaining <= 0:
            break
        if proj.maybe_fit(np.vstack(list(raws.values()))):
            for j in history:
                history[j]["projection"] = proj(raws[j])
        points = proj(raw)
        idx = spawner.sample(points, n_walkers, history)
        order = pooled_history_iterations(history, points.shape[1]) + [it]
        cum_refs = [r for j in order for r in refs[j]]
        picks = [cum_refs[i] for i in idx]
        history[it] = {"projection": points}
        parents = picks
        x = np.stack([sim.record.segments[s].x[f] for s, f in picks])
        it += 1
    return sim.record


def run_trailsmd_density(land, budget_steps, rng, cv="observed", **kw):
    return run_trailsmd(land, budget_steps, rng, kind="density", cv=cv, **kw)


def run_trailsmd_fps(land, budget_steps, rng, cv="observed", **kw):
    return run_trailsmd(land, budget_steps, rng, kind="fps", cv=cv, **kw)
