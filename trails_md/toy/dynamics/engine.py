"""Batched analogue of PathGennie's Engine protocol for the toy landscapes."""

from __future__ import annotations

import numpy as np

from .integrators import Segment, maxwell_boltzmann, run


class ToyEngine:
    """Runs swarms of walkers on a Landscape and counts every integrated step.

    ``steps_used`` is the budget currency: each walker-step counts one, so
    ``run_swarm`` on n walkers for k steps adds n*k. ``gamma=None`` uses the Einstein
    value kT / (mass D0) (BAOAB only)."""

    def __init__(self, land, scheme: str = "overdamped", dt: float = 1e-3, gamma: float | None = None,
                 mass: float = 1.0, extra_force=None):
        if scheme not in ("overdamped", "baoab"):
            raise ValueError(f"unknown scheme {scheme!r}")
        self.land, self.scheme, self.dt, self.mass = land, scheme, float(dt), float(mass)
        self.gamma = float(gamma) if gamma is not None else land.kT / (mass * land.D0)
        self.extra_force = extra_force
        self.steps_used = 0

    def run_swarm(self, x0s, v0s=None, n_steps: int = 1, rng: np.random.Generator | None = None,
                  stride: int = 1, randomize_velocities: bool = True, extra_force=None) -> Segment:
        if rng is None:
            raise ValueError("an explicit numpy Generator is required")
        x0s = np.atleast_2d(np.asarray(x0s, dtype=float))
        v0 = None
        if self.scheme == "baoab":
            if randomize_velocities or v0s is None:
                v0 = maxwell_boltzmann(self.land, x0s.shape[0], self.mass, rng)
            else:
                v0 = np.atleast_2d(np.asarray(v0s, dtype=float))
        seg = run(self.land, x0s, n_steps, self.dt, rng, scheme=self.scheme, v0=v0, stride=stride,
                  gamma=self.gamma, mass=self.mass, extra_force=extra_force or self.extra_force)
        self.steps_used += x0s.shape[0] * int(n_steps)
        return seg

    def run_until(self, x0s, v0s=None, max_steps: int = 1, rng: np.random.Generator | None = None,
                  stop_fn=None, check_every: int = 10, stride: int | None = None, feature_fn=None,
                  max_total_steps: int | None = None):
        """Variable-length run: each walker is integrated in chunks of ``check_every`` steps
        until ``stop_fn(feature_fn(x_active))`` fires for it (it then freezes at that state) or
        it has taken ``max_steps``. Only the still-active subset is integrated, so
        ``steps_used`` grows by exactly the steps taken (via ``run_swarm``).

        Returns ``(x_final, v_final | None, steps, stopped, frames, frame_steps)``; ``frames`` /
        ``frame_steps`` are per-walker lists (frame 0, then every ``stride`` steps -- default
        ``check_every`` -- and the final state). ``max_total_steps`` caps the walker-steps
        this call may spend (a chunk that would exceed it is not started)."""
        if rng is None:
            raise ValueError("an explicit numpy Generator is required")
        x = np.array(np.atleast_2d(x0s), dtype=float)
        n = x.shape[0]
        baoab = self.scheme == "baoab"
        v = None
        if baoab:
            if v0s is None:
                raise ValueError("BAOAB run_until needs explicit velocities v0s")
            v = np.array(np.atleast_2d(v0s), dtype=float)
        check_every = max(1, int(check_every))
        stride = check_every if stride is None else max(1, int(stride))
        every = max(1, stride // check_every)
        steps = np.zeros(n, dtype=np.int64)
        stopped = np.zeros(n, dtype=bool)
        active = np.ones(n, dtype=bool)
        frames = [[x[i].copy()] for i in range(n)]
        frame_steps = [[0] for _ in range(n)]
        spent, chunk = 0, 0
        cur = 0
        while active.any() and cur < max_steps:
            k = min(check_every, max_steps - cur)
            idx = np.flatnonzero(active)
            if max_total_steps is not None and spent + idx.size * k > max_total_steps:
                break
            seg = self.run_swarm(x[idx], None if v is None else v[idx], k, rng, stride=k,
                                 randomize_velocities=False)
            spent += idx.size * k
            x[idx] = seg.x[:, -1]
            if baoab:
                v[idx] = seg.v_final
            cur += k
            steps[idx] = cur
            chunk += 1
            hit = np.zeros(idx.size, dtype=bool)
            if stop_fn is not None:
                f = x[idx] if feature_fn is None else feature_fn(x[idx])
                hit = np.asarray(stop_fn(f), dtype=bool).reshape(-1)
            record_now = chunk % every == 0 or cur >= max_steps
            for j, i in enumerate(idx):
                if hit[j] or record_now:
                    frames[i].append(x[i].copy())
                    frame_steps[i].append(cur)
            stopped[idx[hit]] = True
            active[idx[hit]] = False
        # make sure every walker's last frame is its final state (budget break / no record at last chunk)
        for i in range(n):
            if frame_steps[i][-1] != steps[i]:
                frames[i].append(x[i].copy())
                frame_steps[i].append(int(steps[i]))
        return (x, v, steps, stopped, [np.asarray(f) for f in frames],
                [np.asarray(f, dtype=np.int64) for f in frame_steps])
