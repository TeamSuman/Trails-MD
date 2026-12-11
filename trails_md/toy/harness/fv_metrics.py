"""Scores for the FV/atlas benchmark: rate accuracy against exact ``RateTruth``, state discovery,
exit-channel recall, cost split and certificate calibration; plus an oracle plain-MD rate estimator
(``md_rate_estimate``) as the comparison for the rates.

``fv_scores`` reads ``rec.extra`` (``Atlas.to_json()`` + driver stats). Latent coordinates
(``rep_x``) are used for scoring only."""

from __future__ import annotations

import numpy as np
from scipy.stats import gamma as _gamma

from trails_md.toy.harness import config, metrics
from trails_md.toy.truth.rates import RateTruth, p_escape_true

MODELLED = ("active", "unsettled")


def _gamma_ci(n, T, a0=0.5, cl=0.95):
    a = (1 - cl) / 2
    return _gamma.ppf(a, n + a0, scale=1.0 / T), _gamma.ppf(1 - a, n + a0, scale=1.0 / T)


def md_rate_estimate(rec, rt: RateTruth, core_frac_kT=None, dt: float | None = None, min_count: int = 5) -> dict | None:
    """Oracle plain-MD rate MLE with core (milestoning) lumping: the kinetic state of a trajectory is
    the last core it visited (``rt.core_of``; falls back to ``rt.label_of`` if the truth has no cores),
    ``k_ab = n_ab / T_a`` with T_a the time spent with last core a. Trajectories are the parent chains
    of the record's segments. ``core_frac_kT`` is accepted for API compatibility; the core definition is
    the one of ``basin_rates`` (``rt.core_of``). Returns counts, times, rates, 95 % Gamma intervals and
    the same error summaries as ``fv_scores`` (edges with n >= ``min_count``)."""
    dt = float(dt if dt is not None else rec.params.get("dt", 0.0) or 0.0)
    if dt <= 0:
        raise ValueError("md_rate_estimate needs dt (pass dt= or set rec.params['dt'])")
    cof = rt.core_of if rt.core_of is not None else rt.label_of
    Kn = rt.K.shape[0]
    n = np.zeros((Kn, Kn))
    T = np.zeros(Kn)
    last: dict[int, np.ndarray] = {}  # segment id -> last-visited-core label per frame (-1 = none yet)
    for s in rec.segments:
        c = np.asarray(cof(s.x), int)
        if s.parent >= 0:
            pl = last[s.parent]
            entry = int(pl[min(max(s.parent_frame, 0), len(pl) - 1)])
        else:
            entry = -1
        F = len(c)
        idx = np.arange(F)
        val = np.where(c >= 0, idx, -1)
        acc = np.maximum.accumulate(val)
        ll = np.where(acc >= 0, c[np.maximum(acc, 0)], entry)
        last[s.id] = ll
        if F < 2:
            continue
        prev, cur = ll[:-1], ll[1:]
        dts = np.diff(s.frame_steps).astype(float) * dt
        ok = prev >= 0
        np.add.at(T, prev[ok], dts[ok])
        tr = ok & (cur >= 0) & (cur != prev)
        np.add.at(n, (prev[tr], cur[tr]), 1.0)
    khat = np.divide(n, T[:, None], out=np.zeros_like(n), where=T[:, None] > 0)
    errs, cov = [], []
    for a in range(Kn):
        for b in range(Kn):
            if a != b and n[a, b] >= min_count and rt.K[a, b] > 0 and T[a] > 0:
                lo, hi = _gamma_ci(n[a, b], T[a])
                errs.append(abs(np.log10(khat[a, b] / rt.K[a, b])))
                cov.append(bool(lo <= rt.K[a, b] <= hi))
    return dict(n=n.tolist(), T=T.tolist(), khat=khat.tolist(), n_edges=len(errs),
                rate_log10_err=float(np.median(errs)) if errs else None,
                rate_coverage95=float(np.mean(cov)) if cov else None,
                n_transitions=int(n.sum()))


def _seg_steps_by_kind(rec) -> dict:
    out: dict = {}
    for s in rec.segments:
        out[s.kind] = out.get(s.kind, 0) + int(s.frame_steps[-1])
    return out


def fv_scores(rec, land, rt: RateTruth | None, T_h: float | None = None, eps: float | None = None,
              summ: dict | None = None, min_count: int = 5) -> dict:
    """Scores of one FV-atlas run (``rec.extra`` = ``Atlas.to_json()``)."""
    ex = rec.extra
    T_h = float(ex["T_h"] if T_h is None else T_h)
    eps = float(ex["eps"] if eps is None else eps)
    if summ is None:
        summ = metrics.summarize(rec, land, max_frames=config.BENCH_MAX_FRAMES)
    states = {int(k): v for k, v in ex["states"].items()}
    modelled = {i: s for i, s in states.items() if s["status"] in MODELLED}
    out = dict(n_found=summ["n_found"], n_basins=summ["n_basins"], first_visit=summ["first_visit"],
               edge_recall=summ["edge_recall"], steps_used=int(rec.steps_used),
               n_states_active=sum(1 for s in modelled.values() if s["status"] == "active"),
               n_unsettled=sum(1 for s in modelled.values() if s["status"] == "unsettled"),
               n_candidates_left=sum(1 for s in states.values() if s["status"] == "candidate"),
               n_merged=sum(1 for s in states.values() if s["status"] == "merged"),
               certified=bool(ex["certified"]), p_claim=float(ex["p_escape"]),
               steps_to_certify=ex.get("steps_to_certify"), n_events=int(ex.get("n_events", 0)))
    flags: dict = {}
    for s in modelled.values():
        for f in set(s["flags"]) | set((s["pop"] or {}).get("flags", [])):
            flags[f] = flags.get(f, 0) + 1
    out["flag_counts"] = flags
    out["state_table"] = [dict(id=i, status=s["status"], label=None if s["rep_x"] is None or rt is None else
                               int(rt.label_of(np.atleast_2d(s["rep_x"]))[0]),
                               t_qsd=(s["pop"] or {}).get("t_qsd"), n_kill_qsd=(s["pop"] or {}).get("n_kill_qsd"),
                               tau_dec=(s["pop"] or {}).get("tau_dec"), flags=sorted(s["flags"]))
                          for i, s in modelled.items()]
    ks = _seg_steps_by_kind(rec)
    tot = max(int(rec.steps_used), 1)
    out["probe_frac"] = ks.get("fv_probe", 0) / tot
    out["settle_frac"] = ks.get("settle", 0) / tot
    out["phase1_frac"] = ks.get("wtmetad", 0) / tot  # WTMetaD phase of the combined protocol (0 for FV alone)
    out["n_seeds"] = ex.get("n_seeds")
    out["dephase_frac"] = ks.get("fv_dephase", 0) / tot
    out["qsd_frac"] = ks.get("fv_qsd", 0) / tot
    if rt is None:
        out.update(rate_log10_err=None, rate_coverage95=None, n_rate_edges=0, escape_log10_err=None,
                   channel_recall=None, n_duplicates=None, p_true=None, false_cert=None, log10_p_ratio=None)
        return out
    lab = {i: int(rt.label_of(np.atleast_2d(s["rep_x"]))[0]) for i, s in modelled.items() if s["rep_x"] is not None}
    out["n_labels_found"] = len(set(lab.values()))
    out["n_kinetic_basins"] = int(rt.K.shape[0])
    out["labels_found"] = sorted(set(lab.values()))
    out["n_duplicates"] = len(lab) - len(set(lab.values()))
    errs, cov, esc_err, found, expected = [], [], [], 0, 0
    for i, s in modelled.items():
        if i not in lab:
            continue
        a = lab[i]
        T_s = float((s["pop"] or {}).get("t_qsd", 0.0))
        tot_rate = 0.0
        hit = set()
        for d, (m, lo, hi) in s["edges"].items():
            d = int(d)
            if d not in lab or lab[d] == a:
                continue
            b = lab[d]
            n_ij = s["counts"].get(str(d), 0)
            tot_rate += m
            hit.add(b)
            if n_ij >= min_count and rt.K[a, b] > 0:
                errs.append(abs(np.log10(m / rt.K[a, b])))
                cov.append(bool(lo <= rt.K[a, b] <= hi))
        if tot_rate > 0:
            esc_err.append(abs(np.log10(tot_rate / -rt.K[a, a])))
        for b in range(rt.K.shape[0]):
            if b != a and rt.K[a, b] * T_s >= 3.0:
                expected += 1
                found += int(b in hit)
    out.update(n_rate_edges=len(errs), rate_log10_err=float(np.median(errs)) if errs else None,
               rate_coverage95=float(np.mean(cov)) if cov else None,
               escape_log10_err=float(np.median(esc_err)) if esc_err else None,
               channel_recall=found / expected if expected else None, n_expected_channels=expected)
    out["fv_edge_table"] = _edge_records(ex, rt, min_count)
    out["no_rate_estimate"] = len(errs) == 0  # run has no edge with n >= min_count: count as a failure, not as missing data
    D = set(lab.values())
    p_true = p_escape_true(rt, D, T_h) if D else 1.0
    out["p_true"] = float(p_true)
    out["false_cert"] = bool(out["certified"] and p_true > eps)
    out["log10_p_ratio"] = float(np.log10(max(out["p_claim"], 1e-12) / max(p_true, 1e-12)))
    return out


def _edge_records(extra: dict, rt: RateTruth, min_count: int = 5) -> list[dict]:
    """JSON-ready per-edge table for every exact edge (a, b) (K[a, b] > 0) whose source basin a holds a
    modelled state: ``status`` is ``estimated`` (n >= min_count), ``low_count`` (0 < n < min_count; the
    value is stored but is not scored) or ``no_estimate`` (the atlas holds no estimate of that edge)."""
    tab = fv_edge_table(extra, rt, min_count=1)
    states = {int(k): v for k, v in extra["states"].items()}
    src = {int(rt.label_of(np.atleast_2d(s["rep_x"]))[0]) for s in states.values()
           if s["status"] in MODELLED and s["rep_x"] is not None}
    out = []
    for a in sorted(src):
        for b in range(rt.K.shape[0]):
            if a == b or rt.K[a, b] <= 0:
                continue
            rec = dict(a=a, b=b, k_exact=float(rt.K[a, b]))
            if (a, b) in tab:
                m, lo, hi, n = tab[(a, b)]
                rec.update(k_hat=float(m), lo=float(lo), hi=float(hi), n=float(n),
                           status="estimated" if n >= min_count else "low_count",
                           log10_err=float(np.log10(m / rt.K[a, b])), covered=bool(lo <= rt.K[a, b] <= hi))
            else:
                rec.update(k_hat=None, lo=None, hi=None, n=0.0, status="no_estimate", log10_err=None, covered=None)
            out.append(rec)
    return out


def fv_edge_table(extra: dict, rt: RateTruth, min_count: int = 5) -> dict:
    """{(a, b): (mean, lo, hi, n)} atlas edge rates between kinetic-basin labels (``rt.label_of`` of
    each modelled state's ``rep_x``); duplicate states of one label are pooled by count-weighted mean."""
    states = {int(k): v for k, v in extra["states"].items()}
    lab = {i: int(rt.label_of(np.atleast_2d(s["rep_x"]))[0]) for i, s in states.items()
           if s["status"] in MODELLED and s["rep_x"] is not None}
    out: dict = {}
    for i, s in states.items():
        if i not in lab:
            continue
        for d, (m, lo, hi) in s["edges"].items():
            d = int(d)
            n = s["counts"].get(str(d), 0)
            if d in lab and lab[d] != lab[i] and n >= min_count:
                out.setdefault((lab[i], lab[d]), []).append((m, lo, hi, n))
    return {k: tuple(np.average(np.array(v), axis=0, weights=[x[3] for x in v])) for k, v in out.items()}
