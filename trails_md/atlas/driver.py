"""Atlas driver: settles candidate states, runs Fleming-Viot rounds on active states, probes every
kill for commitment, and stops when the atlas is certified (or the budget is exhausted).

Deliberately outside ``TrailsMD.run_iteration``: it needs variable-length ``run_until``,
synchronous commitment probes, several persistent per-state populations and cross-state budget
allocation (see docs/fv_atlas_spec.md, section 0).

Rates reported are ``k_ij = n_ij / T_s``: QSD-phase exits of state i that were *committed* to
state j (a probe from the exit point reached the core of j before the core of i, or ended its
probe window in j's neighbourhood), over the alive walker-time T_s. The FV genealogy is not used
as an estimator of anything (lineage is provenance only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trails_md.atlas.atlas import Atlas, ExitEvent
from trails_md.atlas.rates import stationarity_pvalue
from trails_md.atlas.state import StateDomain, fit_state_domain
from trails_md.runners.base import BudgetExhausted
from trails_md.spawners.fleming_viot import FVPopulation, fv_sync, gelman_rubin


@dataclass
class FVConfig:
    n_walkers: int = 64
    sync_steps: int = 100
    check_every: int = 10
    c_omega: float = 2.0
    k_max: int = 5
    q: float = 0.99
    settle_min_syncs: int = 10
    settle_max_syncs: int = 200
    split_sep: float = 6.0
    gr_window: int = 20
    gr_tol: float = 1.1
    dephase_max_syncs: int = 300
    round_syncs: int = 200
    commit_min_steps: int = 2000
    commit_tau_mult: float = 2.0
    low_commit_frac: float = 0.01
    low_commit_min_exits: int = 200
    max_enlarge: int = 2
    omega_check: bool = False  # F3 (c_Omega invariance) is not implemented in this driver version
    T_h: float = 1.0
    eps: float = 0.05
    delta: float = 0.05


def _two_means(X: np.ndarray, iters: int = 15):
    """2-means on rows of X (whitened). Returns (labels, separation) or None.
    separation = distance between the cluster means projected on their axis, in units of the
    pooled within-cluster std of that projection."""
    n = X.shape[0]
    if n < 4:
        return None
    mu = X.mean(0)
    c1 = X[np.argmax(((X - mu) ** 2).sum(1))]
    c2 = X[np.argmax(((X - c1) ** 2).sum(1))]
    cen = np.stack([c1, c2])
    lab = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - cen[None]) ** 2).sum(2)
        new = d.argmin(1)
        if (new == lab).all() and _ > 0:
            break
        lab = new
        for k in (0, 1):
            if (lab == k).any():
                cen[k] = X[lab == k].mean(0)
    if lab.min() == lab.max():
        return None
    u = cen[1] - cen[0]
    dist = float(np.linalg.norm(u))
    if dist <= 0:
        return None
    u = u / dist
    p = X @ u
    within = np.sqrt(np.mean((p - np.where(lab == 1, p[lab == 1].mean(), p[lab == 0].mean())) ** 2))
    return lab, dist / max(within, 1e-12)


class AtlasDriver:
    def __init__(self, runner, cfg: FVConfig, rng: np.random.Generator):
        self.runner, self.cfg, self.rng = runner, cfg, rng
        self.atlas = Atlas(cfg.T_h, cfg.eps, cfg.delta)
        self._settle_F: dict[int, np.ndarray] = {}
        self._enlarge: dict[int, int] = {}
        self.steps_to_certify: int | None = None
        self.n_rounds = 0

    # ---- main loop ----------------------------------------------------------
    def run(self, seed_latent) -> Atlas:
        r, atlas = self.runner, self.atlas
        h = r.new_walkers(np.asarray(seed_latent, dtype=float), 1)[0]
        atlas.add_candidate(r.features([h])[0], h, None)
        try:
            while True:
                target = atlas.next_target()
                if atlas.states[target].status == "candidate":
                    self._settle(target)
                else:
                    self._fv_round(target)
                    self.n_rounds += 1
                ok, _ = atlas.certified()
                if ok:
                    self.steps_to_certify = r.steps_used
                    break
        except BudgetExhausted:
            pass
        return atlas

    # ---- settle -------------------------------------------------------------
    def _refs(self, res):
        return [(sid, len(self.runner.record.segments[sid].frame_steps) - 1) for sid in res.seg_ids]

    def _settle(self, cid: int):
        cfg, r, atlas, rng = self.cfg, self.runner, self.atlas, self.rng
        cand = atlas.states[cid]
        N, W = cfg.n_walkers, cfg.gr_window
        hs = [r.clone(cand.seed_handle) for _ in range(N)]
        refs = [cand.seed_ref] * N
        window: list[np.ndarray] = []
        ok_count = split_count = nsync = 0
        settled = False
        never = lambda F: np.zeros(len(F), dtype=bool)  # noqa: E731
        while nsync < cfg.settle_max_syncs:
            res = r.run_until(hs, cfg.sync_steps, never, rng, cfg.check_every, parents=refs,
                              kind="settle", state=cid, weights=np.full(N, 1.0 / N))
            nsync += 1
            hs, refs = list(res.handles), self._refs(res)
            F = np.asarray(res.feats, dtype=float)
            window.append(F.copy())
            del window[:-W]
            if len(window) < W or nsync < cfg.settle_min_syncs:
                continue
            pooled = np.concatenate(window)
            sd = pooled.std(0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            # ---- split detection on the current endpoints
            tm = _two_means((F - pooled.mean(0)) / sd)
            split_count = split_count + 1 if (tm is not None and tm[1] > cfg.split_sep) else 0
            if split_count >= 3:
                lab = tm[0]
                minority = 0 if (lab == 0).sum() <= (lab == 1).sum() else 1
                mi = np.flatnonzero(lab == minority)
                ma = np.flatnonzero(lab != minority)
                cen = F[mi].mean(0)
                med = int(mi[np.argmin(((F[mi] - cen) ** 2).sum(1))])
                ev = atlas.record_exit(ExitEvent(-1, cid, "settle", 0.0, F[med].copy(), refs[med]))
                # the minority may simply be a known state (or a pending candidate): no new candidate
                known = next((t for t in atlas.modelled_ids()
                              if atlas.states[t].domain.contains(F[med][None])[0]), None)
                if known is None:
                    known = next((c for c, rec in atlas.states.items()
                                  if rec.status == "candidate" and c != cid
                                  and np.linalg.norm((rec.seed_feats - F[med]) / sd) <= 3.0), None)
                if known is not None:
                    atlas.resolve(ev, "arrive", known)
                else:
                    atlas.add_candidate(F[med].copy(), r.clone(hs[med]), refs[med], from_event=ev)
                for i in mi:
                    r.release([hs[i]])
                    j = int(rng.choice(ma))
                    hs[i] = r.clone(hs[j])
                    refs[i] = refs[j]
                window.clear()
                ok_count = split_count = 0
                continue
            # ---- GR on the top-3 PC scores of the pooled window + drift between halves
            mu = pooled.mean(0)
            C = np.cov((pooled - mu).T, bias=True).reshape(pooled.shape[1], pooled.shape[1])
            vals, vecs = np.linalg.eigh(C)
            P = vecs[:, np.argsort(vals)[::-1][:3]]
            scores = np.stack([(w - mu) @ P for w in window])  # (W, N, k)
            gr_ok = bool(np.all(gelman_rubin(scores) < cfg.gr_tol))
            h1 = np.concatenate(window[: W // 2]).mean(0)
            h2 = np.concatenate(window[W // 2:]).mean(0)
            drift_ok = float(np.max(np.abs(h2 - h1) / sd)) < 0.5
            ok_count = ok_count + 1 if (gr_ok and drift_ok) else 0
            if ok_count >= 2:
                settled = True
                break
        Fs = np.concatenate(window)
        self._settle_F[cid] = Fs
        dom = fit_state_domain(Fs, cfg.c_omega, cfg.k_max, cfg.q)
        # ---- merge with an existing state?
        for t in atlas.modelled_ids():
            td = atlas.states[t].domain
            if td.in_core(dom.mu[None])[0] or dom.in_core(td.mu[None])[0]:
                r.release(hs)
                atlas.merge(cid, t)
                return
        last = window[-1]
        rep = r.latent([hs[int(np.argmin(((last - Fs.mean(0)) ** 2).sum(1)))]])[0]
        pop = FVPopulation(cid, hs, refs)
        atlas.activate(cid, dom, pop, rep)
        if not settled:
            atlas.mark_unsettled(cid)

    # ---- FV round -----------------------------------------------------------
    def _fv_round(self, sid: int):
        cfg, atlas = self.cfg, self.atlas
        st = atlas.states[sid]
        for _ in range(cfg.round_syncs):
            kills = fv_sync(st.pop, self.runner, st.domain, self.rng, cfg.sync_steps, cfg.check_every,
                            cfg.gr_window, cfg.gr_tol, cfg.dephase_max_syncs)
            if kills:
                self._probe(kills, sid)
        self._diagnose(sid)

    def _probe_steps(self, pop) -> int:
        cfg = self.cfg
        steps = cfg.commit_min_steps
        if pop.tau_dec:
            steps = max(steps, int(np.ceil(cfg.commit_tau_mult * pop.tau_dec / self.runner.dt)))
        return steps

    def _probe(self, kills, sid: int):
        cfg, r, atlas = self.cfg, self.runner, self.atlas
        st = atlas.states[sid]
        pop = st.pop
        doms = [(t, atlas.states[t].domain) for t in atlas.modelled_ids() if t != sid]

        def stop(F):
            hit = st.domain.in_core(F)
            for _, d in doms:
                hit = hit | d.in_core(F)
            return hit

        evs = []
        for k in kills:
            texp = pop.t_qsd if k.phase == "qsd" else pop.t_dephase
            evs.append(atlas.record_exit(ExitEvent(-1, sid, k.phase, float(texp), k.feats, k.seg_ref)))
        hs = [k.handle for k in kills]
        try:
            res = r.run_until(hs, self._probe_steps(pop), stop, self.rng, cfg.check_every,
                              parents=[k.seg_ref for k in kills], kind="fv_probe", state=sid, weights=0.0)
        except BudgetExhausted:
            r.release(hs)
            raise
        for i, k in enumerate(kills):
            ev = atlas.events[evs[i]]
            ev.probe_steps = int(res.steps[i])
            f = np.asarray(res.feats[i])[None]
            keep = False
            if res.stopped[i]:
                if st.domain.in_core(f)[0]:
                    atlas.resolve(ev.id, "return", sid)
                else:
                    for t, d in doms:
                        if d.in_core(f)[0]:
                            atlas.resolve(ev.id, "arrive", t)
                            break
            else:  # timeout: classify the endpoint
                seg_ref = (res.seg_ids[i], len(r.record.segments[res.seg_ids[i]].frame_steps) - 1)
                if st.domain.contains(f)[0]:
                    atlas.resolve(ev.id, "return", sid)
                else:
                    dest = next((t for t, d in doms if d.contains(f)[0]), None)
                    if dest is not None:
                        atlas.resolve(ev.id, "arrive", dest)
                    else:
                        dest = self._attach(st, f[0])
                        if dest is None:
                            dest = atlas.add_candidate(f[0], hs[i], seg_ref)
                            keep = True
                        atlas.resolve(ev.id, "timeout", dest)
            if not keep:
                r.release([hs[i]])

    def _attach(self, st, f):
        """Nearest pending candidate within sqrt(r2_core) of f (whitened by the state's domain)."""
        best, bd = None, st.domain.r2_core
        for cid, c in self.atlas.states.items():
            if c.status != "candidate":
                continue
            d2 = float(st.domain.d2(st.domain.mu + (f - c.seed_feats))[0])
            if d2 <= bd:
                best, bd = cid, d2
        return best

    # ---- diagnostics / failure detection -----------------------------------
    def _committed_events(self, sid):
        a = self.atlas
        return [e for e in a.events if e.phase == "qsd" and a.root(e.state) == sid
                and e.dest is not None and a.root(e.dest) != sid]

    def _diagnose(self, sid: int):
        cfg, atlas = self.cfg, self.atlas
        st = atlas.states[sid]
        pop = st.pop
        st.flags |= set(pop.flags)
        # F2: low commit fraction -> enlarge Omega and restart dephasing
        if pop.n_kill_qsd >= cfg.low_commit_min_exits:
            frac = len(self._committed_events(sid)) / pop.n_kill_qsd
            if frac < cfg.low_commit_frac:
                k = self._enlarge.get(sid, 0)
                if k < cfg.max_enlarge:
                    self._enlarge[sid] = k + 1
                    self._restart(sid, cfg.c_omega * 2.0 ** (k + 1))
                    return
                st.flags.add("low_commit")
        # F4: stationarity of the kill rate and of the committed-exit rate
        if pop.qsd_times and pop.n_kill_qsd >= 20:
            T = pop.t_qsd
            idx = next(i for i, (t, _) in enumerate(pop.qsd_times) if t >= T / 2)
            Te, ne = pop.qsd_times[idx]
            if stationarity_pvalue(ne, Te, pop.n_kill_qsd - ne, T - Te) < 0.01:
                st.flags.add("nonstationary")
            ev = self._committed_events(sid)
            N = len(pop.handles)
            for mult in (1.0, 2.0):
                burn = mult * (pop.tau_dec or 0.0) * N
                if T - burn <= 0 or len(ev) < 10:
                    continue
                mid = burn + (T - burn) / 2
                n1 = sum(1 for e in ev if burn <= e.t_exposure < mid)
                n2 = sum(1 for e in ev if e.t_exposure >= mid)
                if stationarity_pvalue(n1, mid - burn, n2, T - mid) < 0.01:
                    st.flags.add("nonstationary")

    def _restart(self, sid: int, c_omega: float):
        """Refit Omega with a larger c_omega and restart decorrelation; QSD exposure/counts from the
        old Omega are discarded (events re-labelled so they no longer enter the rates)."""
        atlas = self.atlas
        st = atlas.states[sid]
        st.domain = fit_state_domain(self._settle_F[sid], c_omega, self.cfg.k_max, self.cfg.q)
        for e in atlas.events:
            if e.state == sid and e.phase == "qsd":
                e.phase = "qsd_old"
        p = st.pop
        p.phase, p.tau_dec = "dephase", None
        p.t_dephase = p.t_qsd = p.t_sync_qsd = 0.0
        p.n_kill_qsd, p.log_survival = 0, 0.0
        p.batch_kills, p.batch_T, p.qsd_times, p.gr_buf = [], [], [], []
        p.gr_ok, p.n_dephase_syncs, p._b_k, p._b_T, p._b_n = 0, 0, 0, 0.0, 0
        p.flags.discard("not_decorrelated")
