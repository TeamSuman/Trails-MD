"""State atlas: states, exit events, per-edge rate posteriors, atlas-level escape bound and
certificate. Pure bookkeeping (no dynamics); see docs/fv_atlas_spec.md section 2.6.

Rates for state i -> j are ``n_ij / T_i`` with T_i the QSD-phase exposure (alive walker-time) and
``n_ij`` the QSD exits that were *committed* to state j. Everything leaving the known set (exits
to unresolved candidates plus an upper bound on never-seen channels) is lumped into one sink.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm

from trails_md.atlas.rates import dispersion_inflation, gamma_post, unseen_rate_ub

BAD_FLAGS = {"unsettled", "not_decorrelated", "nonstationary", "omega_dependent"}


@dataclass
class ExitEvent:
    id: int
    state: int
    phase: str  # "settle" | "dephase" | "qsd"
    t_exposure: float
    feats: np.ndarray
    seg_ref: tuple
    outcome: str = "pending"  # "return" | "arrive" | "timeout"
    dest: int | None = None
    probe_steps: int = 0


@dataclass
class StateRecord:
    id: int
    status: str  # "candidate" | "active" | "unsettled" | "merged"
    seed_feats: np.ndarray
    seed_handle: object = None
    seed_ref: tuple | None = None
    domain: object = None
    pop: object = None
    rep_x: np.ndarray | None = None  # latent medoid: SCORING ONLY
    merged_into: int | None = None
    flags: set = field(default_factory=set)


class Atlas:
    def __init__(self, T_h: float, eps: float = 0.05, delta: float = 0.05):
        self.T_h, self.eps, self.delta = float(T_h), float(eps), float(delta)
        self.states: dict[int, StateRecord] = {}
        self.events: list[ExitEvent] = []
        self.start_id: int | None = None

    # ---- construction -------------------------------------------------------
    def add_candidate(self, seed_feats, seed_handle=None, seed_ref=None, from_event: int | None = None) -> int:
        sid = len(self.states)
        self.states[sid] = StateRecord(sid, "candidate", np.asarray(seed_feats, dtype=float), seed_handle, seed_ref)
        if self.start_id is None:
            self.start_id = sid
        if from_event is not None:
            self.resolve(from_event, "arrive", sid)
        return sid

    def activate(self, sid, domain, pop, rep_x=None):
        s = self.states[sid]
        s.status, s.domain, s.pop = "active", domain, pop
        s.rep_x = None if rep_x is None else np.asarray(rep_x, dtype=float)

    def mark_unsettled(self, sid):
        s = self.states[sid]
        s.status = "unsettled"
        s.flags.add("unsettled")

    def root(self, sid: int) -> int:
        while self.states[sid].merged_into is not None:
            sid = self.states[sid].merged_into
        return sid

    def merge(self, src: int, dst: int):
        dst = self.root(dst)
        if src == dst:
            return
        s = self.states[src]
        s.status, s.merged_into = "merged", dst
        for ev in self.events:  # re-resolve events pointing at the merged state
            if ev.dest == src:
                ev.dest = dst
            if ev.state == src:
                ev.state = dst
        if self.start_id == src:
            self.start_id = dst

    def record_exit(self, ev: ExitEvent) -> int:
        ev.id = len(self.events)
        self.events.append(ev)
        return ev.id

    def resolve(self, event_id: int, outcome: str, dest: int | None):
        ev = self.events[event_id]
        ev.outcome, ev.dest = outcome, (None if dest is None else self.root(dest))

    # ---- rates --------------------------------------------------------------
    def modelled_ids(self) -> list[int]:
        """States that carry a population: active or unsettled."""
        return [i for i, s in self.states.items() if s.status in ("active", "unsettled") and s.pop is not None]

    def _T(self, sid) -> float:
        pop = self.states[sid].pop
        return 0.0 if pop is None else float(pop.t_qsd)

    def counts(self, sid: int) -> dict[int, int]:
        """QSD committed exits of ``sid`` by resolved destination (dest != sid)."""
        sid = self.root(sid)
        out: dict[int, int] = {}
        for ev in self.events:
            if ev.phase != "qsd" or ev.dest is None or self.root(ev.state) != sid:
                continue
            d = self.root(ev.dest)
            if d != sid:
                out[d] = out.get(d, 0) + 1
        return out

    def _disp(self, sid) -> float:
        pop = self.states[sid].pop
        return 1.0 if pop is None else dispersion_inflation(pop.batch_kills, pop.batch_T)

    def edge_rates(self, sid: int) -> dict[int, tuple[float, float, float]]:
        T = self._T(sid)
        if T <= 0:
            return {}
        s = np.sqrt(self._disp(sid))
        out = {}
        for d, n in self.counts(sid).items():
            m, lo, hi = gamma_post(n, T)
            out[d] = (m, max(0.0, m - (m - lo) * s), m + (hi - m) * s)
        return out

    def n_singletons(self, sid) -> int:
        return sum(1 for n in self.counts(sid).values() if n == 1)

    def unseen_ub(self, sid) -> float:
        return unseen_rate_ub(self.n_singletons(sid), self._T(sid), self.delta)

    def generator(self, kind: str = "ub"):
        """(Q, ids): rate matrix over modelled states plus one absorbing sink (last row/col).
        ``kind='ub'``: sink = rates to unresolved candidates + upper bound on unseen channels
        (infinite when a state has no exposure); ``'mean'``: sink = candidate rates only."""
        ids = self.modelled_ids()
        n = len(ids)
        pos = {s: k for k, s in enumerate(ids)}
        Q = np.zeros((n + 1, n + 1))
        for s in ids:
            T = self._T(s)
            i = pos[s]
            if T <= 0:
                Q[i, n] = np.inf if kind == "ub" else 0.0
                continue
            for d, (m, _, _) in self.edge_rates(s).items():
                if d in pos:
                    Q[i, pos[d]] += m
                else:  # unresolved candidate (or an unmodelled state): leaves the known set
                    Q[i, n] += m
            if kind == "ub":
                Q[i, n] += self.unseen_ub(s)
        for i in range(n):
            Q[i, i] = -np.sum(Q[i, np.arange(n + 1) != i])
        return Q, ids

    def _finite_Q(self):
        Q, ids = self.generator("ub")
        big = 1e6 / self.T_h
        Q = np.where(np.isinf(Q), big, Q)
        n = len(ids)
        for i in range(n):
            Q[i, i] = -np.sum(Q[i, np.arange(n + 1) != i])
        return Q, ids

    def _start_index(self, ids):
        s = None if self.start_id is None else self.root(self.start_id)
        return ids.index(s) if s in ids else None

    def p_escape(self) -> float:
        """Probability of having left the known atlas by T_h, starting from the start state."""
        Q, ids = self._finite_Q()
        i0 = self._start_index(ids)
        if i0 is None:
            return 1.0
        P = expm(Q * self.T_h)
        return float(min(1.0, max(0.0, P[i0, -1])))

    def occupation(self) -> np.ndarray:
        """int_0^{T_h} p_s(t) dt over modelled states (order of ``generator()`` ids)."""
        Q, ids = self._finite_Q()
        i0 = self._start_index(ids)
        n = len(ids)
        if i0 is None:
            return np.zeros(n)
        M = np.zeros((2 * (n + 1), 2 * (n + 1)))
        M[: n + 1, : n + 1] = Q
        M[: n + 1, n + 1:] = np.eye(n + 1)
        E = expm(M * self.T_h)[: n + 1, n + 1:]
        return E[i0, :n]

    def allocation_scores(self, dT: float) -> dict[int, float]:
        """Expected reduction of the unseen-rate bound weighted by occupation; candidates inf."""
        o = self.occupation()
        ids = self.modelled_ids()
        out: dict[int, float] = {}
        for k, s in enumerate(ids):
            T, n1 = self._T(s), self.n_singletons(s)
            gain = unseen_rate_ub(n1, T, self.delta) - unseen_rate_ub(n1, T + dT, self.delta)
            out[s] = float(o[k] * gain) if np.isfinite(gain) else (np.inf if o[k] > 0 else 0.0)
        for s, rec in self.states.items():
            if rec.status == "candidate":
                out[s] = np.inf
        return out

    def next_target(self, dT: float | None = None) -> int:
        sc = self.allocation_scores(self.T_h if dT is None else dT)
        if not sc:
            return self.start_id
        best = max(sc.values())
        return min(s for s, v in sc.items() if v == best)

    def certified(self) -> tuple[bool, float]:
        p = self.p_escape()
        ids = self.modelled_ids()
        o = self.occupation() if ids else np.zeros(0)
        ok = p < self.eps and bool(ids)
        for k, s in enumerate(ids):
            if o[k] <= self.eps / 10:
                continue
            rec = self.states[s]
            flags = set(rec.flags) | set(getattr(rec.pop, "flags", set()))
            if rec.status != "active" or rec.pop.phase != "qsd" or (flags & BAD_FLAGS):
                ok = False
        return bool(ok), p

    # ---- serialisation ------------------------------------------------------
    def to_json(self) -> dict:
        ok, p = self.certified()
        states = {}
        for i, s in self.states.items():
            pop = s.pop
            states[str(i)] = {
                "status": s.status, "merged_into": s.merged_into, "flags": sorted(s.flags),
                "rep_x": None if s.rep_x is None else np.asarray(s.rep_x).tolist(),
                "domain": None if s.domain is None else s.domain.to_dict(),
                "pop": None if pop is None else {
                    "phase": pop.phase, "t_qsd": pop.t_qsd, "t_dephase": pop.t_dephase,
                    "n_kill_qsd": pop.n_kill_qsd, "tau_dec": pop.tau_dec, "flags": sorted(pop.flags)},
                "edges": {} if s.pop is None else {str(d): list(v) for d, v in self.edge_rates(i).items()},
                "counts": {str(d): n for d, n in self.counts(i).items()} if s.status != "merged" else {},
            }
        return {"T_h": self.T_h, "eps": self.eps, "delta": self.delta, "start": self.start_id,
                "p_escape": p, "certified": ok, "states": states,
                "n_events": len(self.events),
                "events": [{"id": e.id, "state": e.state, "phase": e.phase, "t": e.t_exposure,
                            "outcome": e.outcome, "dest": e.dest, "probe_steps": e.probe_steps}
                           for e in self.events]}
