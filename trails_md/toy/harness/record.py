"""Append-only segment log (``Record``) and the budgeted runner (``Sim``) used by baselines.

Budget currency: integrated walker-steps (``engine.steps_used``). A swarm of ``n`` walkers
run for ``k`` steps costs ``n*k``. The "global budget time" of a frame is
``start_step + frame_step * n_par`` where ``start_step`` is ``steps_used`` when the swarm
was launched and ``n_par`` the swarm size, i.e. a swarm is treated as running in parallel
and its walkers' steps are interleaved in the budget ledger.

Methods only ever see ``land.observe(x)``; the latent ``x`` stored in the Record exists for
scoring (basin labels, energies) only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trails_md.toy.dynamics import ToyEngine
from trails_md.toy.harness import config


@dataclass
class SegRec:
    id: int
    walker: int
    parent: int  # parent segment id, -1 for a root
    parent_frame: int  # frame index within the parent segment, -1 for a root
    start_step: int  # engine.steps_used when the swarm containing this segment was launched
    n_par: int  # swarm size (walkers integrated together)
    frame_steps: np.ndarray  # (F,) per-walker integration step of each frame; frame 0 = 0
    x: np.ndarray  # (F, d) latent coordinates (scoring only)
    obs: np.ndarray | None  # (F, m) observed features (float32) or None if not kept
    weight: float = 1.0  # statistical weight of the segment's frames (FV: empirical-QSD weight)
    kind: str = "md"  # "settle" | "fv_dephase" | "fv_qsd" | "fv_probe" | "md"
    state: int = -1  # atlas state the segment belongs to
    end_event: str = ""  # "exit" | "budget" | "stop" | ""

    @property
    def budget_times(self) -> np.ndarray:
        return self.start_step + self.frame_steps * self.n_par


class Record:
    def __init__(self, land_name: str = "", method: str = "", seed=None, budget: int | None = None,
                 params: dict | None = None):
        self.land_name, self.method, self.seed, self.budget = land_name, method, seed, budget
        self.params = params or {}
        self.segments: list[SegRec] = []
        self.steps_used = 0
        self.extra: dict = {}  # method-specific payload (FV atlas: ``Atlas.to_json()``)

    def __len__(self):
        return len(self.segments)

    def add_swarm(self, frames_x, frame_steps, start_step, parents=None, walkers=None, obs=None,
                  weights=None, kinds=None, states=None, end_events=None):
        """Append one segment per walker of a swarm. ``frames_x`` (n, F, d); ``parents`` is
        a sequence of (segment id, frame index) or None for roots; returns the new ids.
        ``kinds``/``states``/``end_events`` may be a scalar (applied to all) or a per-walker sequence."""
        n = frames_x.shape[0]

        def per(v, default):
            if v is None:
                return [default] * n
            if np.isscalar(v) or isinstance(v, str):
                return [v] * n
            return list(v)

        weights, kinds = per(weights, 1.0), per(kinds, "md")
        states, end_events = per(states, -1), per(end_events, "")
        ids = []
        for w in range(n):
            pid, pf = (-1, -1) if parents is None or parents[w] is None else (int(parents[w][0]), int(parents[w][1]))
            sid = len(self.segments)
            self.segments.append(SegRec(
                id=sid, walker=int(walkers[w]) if walkers is not None else w, parent=pid, parent_frame=pf,
                start_step=int(start_step), n_par=int(n), frame_steps=np.asarray(frame_steps, dtype=np.int64),
                x=np.array(frames_x[w], dtype=float),
                obs=None if obs is None else np.asarray(obs[w], dtype=np.float32),
                weight=float(weights[w]), kind=str(kinds[w]), state=int(states[w]),
                end_event=str(end_events[w])))
            ids.append(sid)
        return ids

    # ---- flat views for scoring -------------------------------------------
    def stacked(self):
        """Concatenate all segments. Returns dict with seg (segment index per frame), frame
        (frame index), x (N, d), t (global budget time), w (budget weight of the interval ending
        at the frame; 0 for frame 0), first (bool, frame 0 of its segment), stat_w (per-frame
        statistical weight, the segment's ``weight``), kind (per-frame segment kind)."""
        if not self.segments:
            return dict(seg=np.zeros(0, int), frame=np.zeros(0, int), x=np.zeros((0, 1)), t=np.zeros(0),
                        w=np.zeros(0), first=np.zeros(0, bool), stat_w=np.zeros(0),
                        kind=np.zeros(0, dtype="<U1"))
        seg = np.concatenate([np.full(len(s.frame_steps), s.id) for s in self.segments])
        frame = np.concatenate([np.arange(len(s.frame_steps)) for s in self.segments])
        x = np.concatenate([s.x for s in self.segments])
        t = np.concatenate([s.budget_times for s in self.segments]).astype(float)
        w = np.concatenate([np.diff(s.frame_steps, prepend=0).astype(float) for s in self.segments])
        stat_w = np.concatenate([np.full(len(s.frame_steps), s.weight) for s in self.segments])
        kind = np.concatenate([np.full(len(s.frame_steps), s.kind) for s in self.segments])
        return dict(seg=seg, frame=frame, x=x, t=t, w=w, first=frame == 0, stat_w=stat_w, kind=kind)


@dataclass
class SwarmResult:
    seg_ids: list
    x: np.ndarray  # (n, F, d)
    obs: np.ndarray  # (n, F, m) float64
    frame_steps: np.ndarray
    v_final: np.ndarray | None
    n_steps: int  # steps actually run per walker (may be < requested at the budget end)

    @property
    def n(self):
        return self.x.shape[0]

    def last_refs(self):
        """(segment id, last frame index) of each walker, for use as ``parents``."""
        return [(s, self.x.shape[1] - 1) for s in self.seg_ids]


class Sim:
    """Budget-enforcing wrapper around ``ToyEngine`` + ``Record``."""

    def __init__(self, land, budget: int, rng: np.random.Generator, method: str = "", seed=None,
                 scheme: str = "overdamped", dt: float | None = None, gamma: float | None = None,
                 stride: int | None = None, seg_steps: int | None = None, keep_obs: bool = True,
                 extra_force=None, params: dict | None = None):
        self.land, self.rng, self.budget = land, rng, int(budget)
        self.dt = float(dt) if dt is not None else config.default_dt(land)
        self.seg_steps = int(seg_steps) if seg_steps is not None else config.default_seg_steps(land, self.dt)
        self.stride = int(stride) if stride is not None else max(1, self.seg_steps // 10)
        self.engine = ToyEngine(land, scheme=scheme, dt=self.dt, gamma=gamma, extra_force=extra_force)
        self.keep_obs = keep_obs
        self.record = Record(getattr(land, "name", ""), method, seed, self.budget, params)

    @property
    def remaining(self) -> int:
        return self.budget - self.engine.steps_used

    def swarm(self, x0s, n_steps: int, parents=None, v0s=None, randomize_velocities: bool = True,
              stride: int | None = None, extra_force=None, walkers=None) -> SwarmResult:
        """Run walkers from ``x0s`` (n, d). Never exceeds the budget: if ``n*n_steps`` is more
        than remains, ``n_steps`` is reduced; if even one step of every walker is too many, only
        the first ``remaining`` walkers run one step. Returns what was actually run."""
        x0s = np.atleast_2d(np.asarray(x0s, dtype=float))
        n = x0s.shape[0]
        rem = self.remaining
        if rem <= 0:
            raise RuntimeError("budget exhausted")
        k = min(int(n_steps), rem // n)
        if k < 1:
            n, k = rem, 1
            x0s = x0s[:n]
            parents = None if parents is None else list(parents)[:n]
            if v0s is not None:
                v0s = np.asarray(v0s)[:n]
            if walkers is not None:
                walkers = np.asarray(walkers)[:n]
        start = self.engine.steps_used
        seg = self.engine.run_swarm(x0s, v0s, k, self.rng, stride=stride or self.stride,
                                    randomize_velocities=randomize_velocities, extra_force=extra_force)
        F, d = seg.x.shape[1], seg.x.shape[2]
        obs = self.land.observe(seg.x.reshape(-1, d)).reshape(n, F, -1)
        ids = self.record.add_swarm(seg.x, seg.frame_steps, start, parents, walkers,
                                    obs if self.keep_obs else None)
        self.record.steps_used = self.engine.steps_used
        return SwarmResult(ids, seg.x, obs, seg.frame_steps, seg.v_final, k)
