"""Fleming-Viot (generalized ParRep) kernel for the state atlas.

N replicas of one metastable state evolve independently; a replica that leaves the domain Omega
is killed and replaced by a copy of a uniformly chosen survivor (branching copies velocities for
underdamped dynamics). After a decorrelation phase the N-walker empirical measure samples the
quasi-stationary distribution (QSD) of Omega (Binder-Lelievre-Simpson 2015).

Weights are empirical-QSD weights: every walker alive at the start of a sync carries weight 1/N
on that sync's frames (probe frames carry 0). FV genealogy is NOT an estimator of the leading
eigenfunction or of committors: lineage (``parent`` of a segment) is provenance only.

Two exit-rate estimators are exposed for the QSD phase: the kill-count estimator
``n_kill / T_s`` (T_s = alive walker-time) and the Del Moral-type survival estimator
``-sum log(N_alive_end / N) / t_sync``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class FVPopulation:
    state_id: int
    handles: list  # N slots (runner handles)
    seg_refs: list  # per slot: (segment id, frame) of the walker's current state; None for a root
    phase: str = "dephase"  # -> "qsd"
    t_dephase: float = 0.0
    t_qsd: float = 0.0  # exposure T_s: alive walker-time in the QSD phase
    n_kill_qsd: int = 0
    log_survival: float = 0.0  # sum over QSD syncs of log(N_alive_end / N)
    t_sync_qsd: float = 0.0  # physical time spent in QSD syncs (per walker)
    batch_kills: list = field(default_factory=list)  # kills per batch of B syncs
    batch_T: list = field(default_factory=list)  # exposure per batch
    gr_buf: list = field(default_factory=list)  # last gr_window (N, n_obs) observable snapshots
    tau_dec: float | None = None
    flags: set = field(default_factory=set)
    # bookkeeping
    sync_steps: int | None = None  # effective sync length (halved on coarse_sync / all_killed)
    t_elapsed: float = 0.0  # physical time since the population was created
    n_syncs: int = 0
    n_dephase_syncs: int = 0
    gr_ok: int = 0
    batch_syncs: int = 10  # B
    _b_k: int = 0
    _b_T: float = 0.0
    _b_n: int = 0
    qsd_times: list = field(default_factory=list)  # (t_qsd after the sync, cumulative kills) per QSD sync


@dataclass
class KillInfo:
    slot: int
    handle: object
    feats: np.ndarray
    steps_into_sync: int
    seg_ref: tuple
    phase: str


def gelman_rubin(buf) -> np.ndarray:
    """Gelman-Rubin R-hat per observable. ``buf``: (W, N, n_obs) -- W snapshots of N chains."""
    x = np.asarray(buf, dtype=float)
    if x.ndim == 2:
        x = x[:, :, None]
    W, N, _ = x.shape
    if W < 2 or N < 2:
        return np.full(x.shape[2], np.inf)
    means = x.mean(axis=0)  # (N, n_obs)
    B = W * means.var(axis=0, ddof=1)
    Wv = x.var(axis=0, ddof=1).mean(axis=0)
    var_plus = (W - 1) / W * Wv + B / W
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(var_plus / Wv)
    r = np.where(Wv > 0, r, np.where(B > 0, np.inf, 1.0))
    return r


#: window strides (in syncs) tried for decorrelation / settling diagnostics: a state with a slow internal
#: mode needs a window longer than W consecutive syncs before walker means agree (R-hat -> 1)
GR_STRIDES = (1, 2, 4, 8)


def strided_window(hist, W, m):
    """Last ``W`` entries of ``hist`` taken every ``m``-th (newest last), or None if not enough history."""
    if len(hist) < (W - 1) * m + 1:
        return None
    return hist[::-1][::m][:W][::-1]


def fv_observables(domain, F) -> np.ndarray:
    """(N, 3) observables for decorrelation diagnostics: d2, z_1, z_2 (padded with 0)."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    if hasattr(domain, "d2") and hasattr(domain, "scores"):
        z = domain.scores(F)
        d2 = domain.d2(F)
    else:  # stub domains: use raw leading features
        z = F
        d2 = F[:, 0] ** 2
    out = np.zeros((F.shape[0], 3))
    out[:, 0] = d2
    for j in range(min(2, z.shape[1])):
        out[:, 1 + j] = z[:, j]
    return out


def _seg_last_frame(runner, sid: int) -> int:
    return len(runner.record.segments[sid].frame_steps) - 1


def fv_sync(pop: FVPopulation, runner, domain, rng, sync_steps: int = 100, check_every: int = 10,
            gr_window: int = 20, gr_tol: float = 1.1, dephase_max_syncs: int = 300) -> list[KillInfo]:
    """One FV synchronisation: run all N slots for ``sync_steps`` (killing walkers outside the
    domain), then refill killed slots with clones of uniformly chosen survivors' end states.

    Exposure is walker-time up to the check that detected the exit (killed walkers: steps until
    detection; chunk resolution ``check_every``). Returns the kills; their handles are NOT
    released (the driver turns them into commitment probes and releases them)."""
    N = len(pop.handles)
    if pop.sync_steps is None:
        pop.sync_steps = int(sync_steps)
    S = int(pop.sync_steps)
    dt = runner.dt
    phase = pop.phase
    kind = "fv_qsd" if phase == "qsd" else "fv_dephase"
    snapshot = [runner.clone(h) for h in pop.handles]
    stop_fn = lambda F: ~np.asarray(domain.contains(F), dtype=bool)  # noqa: E731
    try:
        res = runner.run_until(pop.handles, S, stop_fn, rng, check_every=check_every,
                               parents=list(pop.seg_refs), kind=kind, state=pop.state_id,
                               weights=np.full(N, 1.0 / N))
    except BaseException:
        runner.release(snapshot)
        raise
    killed = np.asarray(res.stopped, dtype=bool)
    nk = int(killed.sum())
    pop.n_syncs += 1

    if nk == N:  # whole population killed: no survivor to branch from -> roll back, shrink sync
        runner.release(list(res.handles))
        pop.handles = snapshot
        pop.flags.add("all_killed")
        _halve(pop, check_every)
        return []

    runner.release(snapshot)
    steps = np.asarray(res.steps, dtype=float)
    expo = float(steps.sum() * dt)
    pop.t_elapsed += S * dt
    last_ref = [(sid, _seg_last_frame(runner, sid)) for sid in res.seg_ids]
    handles = list(res.handles)
    alive = np.flatnonzero(~killed)
    kills = [KillInfo(slot=int(i), handle=res.handles[i], feats=np.asarray(res.feats[i]).copy(),
                      steps_into_sync=int(res.steps[i]), seg_ref=last_ref[i], phase=phase)
             for i in np.flatnonzero(killed)]
    seg_refs = list(last_ref)
    for i in np.flatnonzero(killed):
        j = int(alive[rng.integers(alive.size)])
        handles[i] = runner.clone(res.handles[j])
        seg_refs[i] = last_ref[j]
    pop.handles, pop.seg_refs = handles, seg_refs

    if phase == "qsd":
        pop.t_qsd += expo
        pop.n_kill_qsd += nk
        pop.log_survival += float(np.log((N - nk) / N))
        pop.t_sync_qsd += S * dt
        pop._b_k += nk
        pop._b_T += expo
        pop._b_n += 1
        pop.qsd_times.append((pop.t_qsd, pop.n_kill_qsd))
        if pop._b_n >= pop.batch_syncs:
            pop.batch_kills.append(pop._b_k)
            pop.batch_T.append(pop._b_T)
            pop._b_k, pop._b_T, pop._b_n = 0, 0.0, 0
    else:
        pop.t_dephase += expo
        pop.n_dephase_syncs += 1

    if nk / N > 0.1:
        pop.flags.add("coarse_sync")
        _halve(pop, check_every)
    elif phase == "dephase":
        F = runner.features(pop.handles)
        pop.gr_buf.append(fv_observables(domain, F))
        del pop.gr_buf[:-((gr_window - 1) * GR_STRIDES[-1] + 1)]
        ok = False
        for m in GR_STRIDES:
            w = strided_window(pop.gr_buf, gr_window, m)
            if w is None:
                continue
            x = np.asarray(w)  # (W, N, n_obs)
            sd = x.reshape(-1, x.shape[2]).std(0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            # R-hat alone cannot see a transient shared by all walkers: also require no drift between window halves
            drift_ok = float(np.max(np.abs(x[gr_window // 2:].mean((0, 1)) - x[: gr_window // 2].mean((0, 1))) / sd)) < 0.5
            if drift_ok and bool(np.all(gelman_rubin(x) < gr_tol)):
                ok = True
                break
        if len(pop.gr_buf) >= gr_window:
            pop.gr_ok = pop.gr_ok + 1 if ok else 0
        if pop.gr_ok >= 2:
            pop.phase, pop.tau_dec = "qsd", pop.t_elapsed
        elif pop.n_dephase_syncs >= dephase_max_syncs:
            pop.flags.add("not_decorrelated")
            pop.phase, pop.tau_dec = "qsd", pop.t_elapsed
    return kills


def _halve(pop, check_every):
    new = max(int(check_every), int(pop.sync_steps) // 2)
    if new != pop.sync_steps:
        pop.sync_steps = new
        pop.gr_buf.clear()
        pop.gr_ok = 0


def lambda_estimates(pop: FVPopulation, dt: float, cl: float = 0.95) -> dict:
    """Exit-rate estimators of Omega from the QSD phase (diagnostics; rates reported per edge come
    from committed exits). ``lam`` = kills / exposure with a Gamma(n + 1/2) credible interval widened
    by the batch dispersion; ``lam_dm`` = -log_survival / t_sync_qsd."""
    from trails_md.atlas.rates import dispersion_inflation, gamma_post

    n, T = pop.n_kill_qsd, pop.t_qsd
    disp = dispersion_inflation(pop.batch_kills, pop.batch_T)
    if T <= 0:
        return {"lam": float("nan"), "lam_lo": 0.0, "lam_hi": float("inf"), "lam_dm": float("nan"),
                "dispersion": disp, "n_kill": n, "T": T}
    mean, lo, hi = gamma_post(n, T, cl=cl)
    lam = n / T
    s = np.sqrt(disp)
    lam_dm = -pop.log_survival / pop.t_sync_qsd if pop.t_sync_qsd > 0 else float("nan")
    return {"lam": lam, "lam_lo": max(0.0, lam - (lam - lo) * s),
            "lam_hi": lam + (hi - lam) * s, "lam_dm": lam_dm, "dispersion": disp, "n_kill": n, "T": T}
