"""PathGennieSwarmRunner: the SwarmRunner protocol on PathGennie's OpenMMEngine (toy systems).

Each walker is one OpenMM State held by ``OpenMMEngine``; ``run_until`` fans the walkers out over a
thread pool (the engine's Context pool is sized to ``n_workers``) using ``OpenMMEngine.run_until``.
PathGennie coordinates are Angstrom, the toy latent coordinates are nm: conversion happens at the
single boundary ``coords_A -> latent``. Budget accounting is exact (see ``run_until``). Intended for
parity checks, not the full benchmark grid (a Python stop check per chunk is slow).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from trails_md.runners.base import BudgetExhausted, RunUntilResult
from trails_md.toy.harness import Record, config
from trails_md.toy.openmm_toys import build_toy_simulation, temperature_K


class PathGennieSwarmRunner:
    def __init__(self, land, budget: int, rng: np.random.Generator, feature: str = "observed",
                 n_workers: int = 4, platform: str = "Reference", record: Record | None = None,
                 dt: float | None = None, integrator: str = "brownian"):
        from pathgennie.backends.openmm.engine import OpenMMEngine

        if feature not in ("observed", "true"):
            raise ValueError("feature must be 'observed' or 'true'")
        self.land, self.rng, self.budget = land, rng, int(budget)
        self.dt = float(dt) if dt is not None else config.default_dt(land)
        self.kT = float(land.kT)
        self.sim, self._to_latent = build_toy_simulation(land, dt=self.dt, platform=platform,
                                                         integrator=integrator)
        self.engine = OpenMMEngine(self.sim, temperature=temperature_K(land), n_workers=n_workers)
        self.n_workers = self.engine.n_workers
        self._feat = land.observe if feature == "observed" else land.true_cvs
        self.record = record if record is not None else Record(
            getattr(land, "name", ""), "pathgennie_openmm", None, self.budget)
        self._walkers: dict[int, int] = {}  # runner id -> engine handle
        self._next = 0
        self._lock = threading.Lock()
        self.steps_used = 0
        self._pool = ThreadPoolExecutor(max_workers=self.n_workers)

    # ---- handles ------------------------------------------------------------
    def _add(self, engine_handle: int) -> int:
        h = self._next
        self._next += 1
        self._walkers[h] = engine_handle
        return h

    def new_walkers(self, latent_or_coords, n):
        from openmm import unit

        x = np.atleast_2d(np.asarray(latent_or_coords, dtype=float))
        if x.shape[0] == 1:
            x = np.repeat(x, n, axis=0)
        elif x.shape[0] != n:
            raise ValueError("need one start row or exactly n rows")
        out = []
        for row in x:
            pos = np.zeros((1, 3))
            pos[0, : row.size] = row  # latent == nm
            out.append(self._add(self.engine.create_state(pos * unit.nanometer)))
        return out

    def clone(self, h):
        return self._add(self.engine.clone_anchor(self._walkers[h]))

    def release(self, hs) -> None:
        for h in np.atleast_1d(hs).tolist() if not isinstance(hs, (list, tuple)) else hs:
            eh = self._walkers.pop(h, None)
            if eh is not None:
                self.engine.release(eh)

    def latent(self, hs) -> np.ndarray:
        return np.array([self._to_latent(self.engine.get_coords(self._walkers[h])) for h in hs]
                        ).reshape(len(hs), -1)

    def features(self, hs) -> np.ndarray:
        return np.asarray(self._feat(self.latent(hs)), dtype=float)

    # ---- running ------------------------------------------------------------
    def _reserve(self, k: int) -> bool:
        with self._lock:
            if self.steps_used + k > self.budget:
                return False
            self.steps_used += k
            return True

    def run_until(self, hs, max_steps, stop_fn, rng=None, check_every=10, record_stride=None,
                  parents=None, kind="md", state=-1, weights=None) -> RunUntilResult:
        rng = self.rng if rng is None else rng
        hs = list(hs)
        n = len(hs)
        if n == 0:
            return RunUntilResult([], np.zeros(0, int), np.zeros(0, bool), np.zeros((0, 0)), [])
        max_steps, check_every = int(max_steps), max(1, int(check_every))
        stride = record_stride if record_stride is not None else 10 * check_every
        every = max(1, stride // check_every)
        start = self.steps_used
        first = min(check_every, max_steps)
        if max_steps > 0 and n * first > self.budget - self.steps_used:  # cannot even start a chunk
            raise BudgetExhausted(f"budget {self.budget} exhausted after {self.steps_used} steps")
        seeds = rng.integers(2**31 - 1, size=n)
        if max_steps > 0:  # reserve every walker's first chunk now; later chunks are reserved as we go
            with self._lock:
                self.steps_used += n * first

        def one(i):
            h = hs[i]
            x0 = self._to_latent(self.engine.get_coords(self._walkers[h]))
            frames, fsteps = [np.array(x0).reshape(-1)], [0]
            st = {"done": 0, "chunk": 0, "budget": False, "hit": False}

            def wrapped(coords):
                lat = self._to_latent(coords)
                st["done"] += min(check_every, max_steps - st["done"])
                st["chunk"] += 1
                hit = bool(np.asarray(stop_fn(np.asarray(self._feat(lat.reshape(1, -1)), dtype=float))
                                      ).reshape(-1)[0])
                last = hit
                if not hit and st["done"] < max_steps:
                    if not self._reserve(min(check_every, max_steps - st["done"])):
                        st["budget"], last = True, True
                else:
                    last = True
                if last or st["chunk"] % every == 0:
                    frames.append(lat.reshape(-1).copy())
                    fsteps.append(st["done"])
                st["hit"] = hit
                return last

            new, steps, _, _ = self.engine.run_until(
                self._walkers[h], max_steps, wrapped, check_every=check_every, seed=int(seeds[i]))
            return new, steps, st["hit"], st["budget"], np.array(frames), np.array(fsteps, dtype=np.int64)

        if max_steps > 0:
            outs = list(self._pool.map(one, range(n)))
        else:
            outs = [(self._walkers[h], 0, False, False,
                     self.latent([h]), np.zeros(1, dtype=np.int64)) for h in hs]
        steps = np.array([o[1] for o in outs], dtype=np.int64)
        stopped = np.array([o[2] for o in outs], dtype=bool)
        budgeted = np.array([o[3] for o in outs], dtype=bool)
        for h, o in zip(hs, outs):
            if o[0] != self._walkers[h]:
                self.engine.release(self._walkers[h])
                self._walkers[h] = o[0]
        wts = np.broadcast_to(np.asarray(1.0 if weights is None else weights, dtype=float), (n,))
        ends = ["exit" if stopped[i] else ("budget" if budgeted[i] else "") for i in range(n)]
        ids = []
        for i in range(n):
            par = None if parents is None or parents[i] is None else [parents[i]]
            sid = self.record.add_swarm(
                outs[i][4][None], outs[i][5], start, parents=par, walkers=[hs[i]], weights=[wts[i]],
                kinds=kind, states=state, end_events=[ends[i]])[0]
            self.record.segments[sid].n_par = n
            ids.append(sid)
        self.record.steps_used = self.steps_used
        res = RunUntilResult(hs, steps, stopped, self.features(hs), ids)
        if budgeted.any():
            err = BudgetExhausted(f"budget {self.budget} exhausted after {self.steps_used} steps")
            err.partial = res
            raise err
        return res

    def close(self) -> None:
        self._pool.shutdown(wait=False)
