"""AdaptiveBandit (Pérez et al., JCTC 16, 4685 (2020)) run blind, through the authors' own code.

The epoch logic is Acellera HTMD's ``htmd.adaptive.adaptivebandit.AdaptiveBandit._algorithm``,
unchanged: TICA on the projected data, MiniBatchKMeans microstates, an HTMD/deeptime MSM, reward
-kT ln(1 - pi) per frame from the MSM stationary distribution, UCB1 over states, and respawn frames
drawn with ``MetricData.sampleClusters``. Only the I/O layer is replaced: instead of reading
simulation folders through ``Metric(sims).project()``, the projected data are the observed features
of our toy segments, and ``_writeInputs`` returns the chosen (segment, frame) pairs instead of
writing MD input folders.

Blind mode: ``goalfunction=None`` (the authors' villin test used a native-contact goal; here no target
information enters). Defaults are the authors' values for their 2D potentials (exploration c = 0.01).

Needs the optional dependency ``acellera-htmd`` (Acellera not-for-profit licence); imported lazily.
"""

from __future__ import annotations

import numpy as np

from .common import make_sim


def _make_bandit(n_walkers, exploration, ticadim, ticalag, lag, macronum, statetype, actionspace):
    import htmd.adaptive.adaptivebandit as abmod
    from htmd.metricdata import MetricData

    class _ToyMetricData(MetricData):
        def rel2sim(self, relFrames, simlist=None):  # (traj index, frame) -> (segment id, frame)
            relFrames = np.atleast_2d(np.asarray(relFrames))
            return [(int(self.trajectories[t].sim), int(f)) for t, f in relFrames]

    class _ToyBandit(abmod.AdaptiveBandit):
        """HTMD AdaptiveBandit with the simulation-folder I/O swapped for in-memory toy segments."""

        def __init__(self):
            super().__init__()
            self._toy_dat, self._toy_seg, self._toy_epoch, self._toy_picks = [], [], 0, None
            self._running = 0

        def _getSimlist(self):
            return None

        def _getEpoch(self):
            return self._toy_epoch

        def _writeInputs(self, frames):
            self._toy_picks = list(frames)

        def toy_epoch(self, rng_seed):
            dat, seg = self._toy_dat, np.asarray(self._toy_seg)

            class _Metric:  # stands in for htmd.projections.metric.Metric
                def __init__(self, sims, skip=1):
                    pass

                def set(self, projection):
                    pass

                def project(self):
                    return _ToyMetricData(dat=[d.astype(np.float32) for d in dat],
                                          ref=[np.column_stack([np.zeros(len(d), int), np.arange(len(d))]) for d in dat],
                                          simlist=seg.copy(), fstep=1)

            import contextlib
            import io

            saved = abmod.Metric
            abmod.Metric = _Metric
            try:
                np.random.seed(rng_seed)  # HTMD/sklearn draw from numpy's global RNG
                with contextlib.redirect_stdout(io.StringIO()):  # HTMD prints per-epoch state counts
                    ok = self._algorithm()
            finally:
                abmod.Metric = saved
            self._toy_epoch += 1
            return ok

    ab = _ToyBandit()
    ab.nmax, ab.nmin = n_walkers, 0
    ab.goalfunction = None
    ab.exploration = exploration
    ab.ticadim, ab.ticalag, ab.lag, ab.macronum = ticadim, ticalag, lag, macronum
    ab.statetype, ab.actionspace = statetype, actionspace
    ab.save = ab.save_qval = False
    ab.nframes = 0
    return ab


def run_adaptive_bandit(land, budget_steps, rng, n_walkers: int = 16, exploration: float = 0.01, ticadim: int = 3,
                        ticalag: int = 20, lag: int = 1, macronum: int = 8, statetype: str = "micro",
                        actionspace: str = "tica", scheme: str = "overdamped", dt=None, gamma=None, seg_steps=None,
                        stride=None, keep_obs=True, seed=None):
    from trails_md.toy.harness import config

    if seg_steps is None:  # longer segments than the harness default: TICA lag 20 frames needs >= 40 frames
        seg_steps = 4 * config.default_seg_steps(land, dt)
    if stride is None:
        stride = max(1, seg_steps // 40)
    sim = make_sim(land, budget_steps, rng, "adaptive_bandit", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, exploration=exploration, ticadim=ticadim, ticalag=ticalag, lag=lag,
                               macronum=macronum, statetype=statetype, actionspace=actionspace, code="htmd"))
    m = land.observe(land.start_state()[None]).shape[1]
    ab = _make_bandit(n_walkers, exploration, min(ticadim, m), ticalag, lag, macronum, statetype, actionspace)
    x = np.tile(land.start_state(), (n_walkers, 1))
    parents = None
    n_fail = 0
    while sim.remaining > 0:
        res = sim.swarm(x, sim.seg_steps, parents=parents)
        for w in range(res.n):
            ab._toy_dat.append(np.asarray(res.obs[w], dtype=float))
            ab._toy_seg.append(res.seg_ids[w])
        if sim.remaining <= 0:
            break
        picks = None
        try:
            if ab.toy_epoch(int(rng.integers(2**31 - 1))):
                picks = ab._toy_picks
        except Exception:  # MSM/TICA can fail with too little data in the first epochs
            n_fail += 1
        if not picks:  # fall back to continuing the walkers (plain MD) for this epoch
            parents = res.last_refs()
        else:
            parents = [picks[i % len(picks)] for i in range(n_walkers)]
        x = np.stack([sim.record.segments[s].x[f] for s, f in parents])
    sim.record.params["htmd_epoch_failures"] = n_fail
    return sim.record
