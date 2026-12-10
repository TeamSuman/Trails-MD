"""ToySwarmRunner: the SwarmRunner protocol on a toy Landscape (vectorised numpy)."""

from __future__ import annotations

import numpy as np

from trails_md.runners.base import BudgetExhausted, RunUntilResult
from trails_md.toy.dynamics import ToyEngine
from trails_md.toy.dynamics.integrators import maxwell_boltzmann
from trails_md.toy.harness import Record, config


class ToySwarmRunner:
    def __init__(self, land, budget: int, rng: np.random.Generator, feature: str = "observed",
                 scheme: str = "overdamped", dt: float | None = None, gamma: float | None = None,
                 record: Record | None = None, keep_obs: bool = False):
        if feature not in ("observed", "true"):
            raise ValueError("feature must be 'observed' or 'true'")
        self.land, self.rng, self.budget = land, rng, int(budget)
        self.scheme, self.keep_obs = scheme, keep_obs
        self.dt = float(dt) if dt is not None else config.default_dt(land)
        self.kT = float(land.kT)
        self.engine = ToyEngine(land, scheme=scheme, dt=self.dt, gamma=gamma)
        self._feat = land.observe if feature == "observed" else land.true_cvs
        self.record = record if record is not None else Record(
            getattr(land, "name", ""), "swarm_runner", None, self.budget)
        self._walkers: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        self._next = 0

    @property
    def steps_used(self) -> int:
        return self.engine.steps_used

    # ---- handles ------------------------------------------------------------
    def _add(self, x, v):
        h = self._next
        self._next += 1
        self._walkers[h] = (np.array(x, dtype=float), None if v is None else np.array(v, dtype=float))
        return h

    def new_walkers(self, latent_or_coords, n):
        x = np.atleast_2d(np.asarray(latent_or_coords, dtype=float))
        if x.shape[0] == 1:
            x = np.repeat(x, n, axis=0)
        elif x.shape[0] != n:
            raise ValueError("need one start row or exactly n rows")
        v = maxwell_boltzmann(self.land, n, self.engine.mass, self.rng) if self.scheme == "baoab" else None
        return [self._add(x[i], None if v is None else v[i]) for i in range(n)]

    def clone(self, h):
        x, v = self._walkers[h]
        return self._add(x, v)

    def release(self, hs) -> None:
        for h in np.atleast_1d(hs).tolist() if not isinstance(hs, (list, tuple)) else hs:
            self._walkers.pop(h, None)

    def latent(self, hs) -> np.ndarray:
        return np.array([self._walkers[h][0] for h in hs]).reshape(len(hs), -1)

    def features(self, hs) -> np.ndarray:
        return np.asarray(self._feat(self.latent(hs)), dtype=float)

    def velocities(self, hs):
        return None if self.scheme != "baoab" else np.array([self._walkers[h][1] for h in hs])

    # ---- running ------------------------------------------------------------
    def run_until(self, hs, max_steps, stop_fn, rng=None, check_every=10, record_stride=None,
                  parents=None, kind="md", state=-1, weights=None) -> RunUntilResult:
        rng = self.rng if rng is None else rng
        hs = list(hs)
        n = len(hs)
        if n == 0:
            return RunUntilResult([], np.zeros(0, int), np.zeros(0, bool), np.zeros((0, 0)), [])
        x0 = self.latent(hs)
        v0 = self.velocities(hs)
        stride = record_stride if record_stride is not None else 10 * check_every
        start = self.engine.steps_used
        remaining = self.budget - start
        xf, vf, steps, stopped, frames, fsteps = self.engine.run_until(
            x0, v0, int(max_steps), rng, stop_fn, check_every=check_every, stride=stride,
            feature_fn=self._feat, max_total_steps=max(0, remaining))
        for i, h in enumerate(hs):
            self._walkers[h] = (xf[i].copy(), None if vf is None else vf[i].copy())
        exhausted = bool(((~stopped) & (steps < max_steps)).any())
        wts = np.broadcast_to(np.asarray(1.0 if weights is None else weights, dtype=float), (n,))
        ends = ["exit" if stopped[i] else ("budget" if exhausted and steps[i] < max_steps else "")
                for i in range(n)]
        obs_f = [np.asarray(self._feat(f), dtype=np.float32) for f in frames] if self.keep_obs else None
        ids = []
        for i in range(n):
            par = None if parents is None or parents[i] is None else [parents[i]]
            sid = self.record.add_swarm(
                frames[i][None], fsteps[i], start, parents=par, walkers=[hs[i]],
                obs=None if obs_f is None else obs_f[i][None], weights=[wts[i]], kinds=kind,
                states=state, end_events=[ends[i]])[0]
            self.record.segments[sid].n_par = n
            ids.append(sid)
        self.record.steps_used = self.engine.steps_used
        feats = np.asarray(self._feat(xf), dtype=float)
        res = RunUntilResult(hs, steps, stopped, feats, ids)
        if exhausted:
            err = BudgetExhausted(f"budget {self.budget} exhausted after {self.engine.steps_used} steps")
            err.partial = res
            raise err
        return res
