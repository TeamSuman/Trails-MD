"""Scoring of a ``Record`` against a landscape's exact truth.

Frame k >= 1 of a segment carries the budget weight of the interval (step[k-1], step[k]]; the
state at the frame end is used to classify that interval (basin label, energy). Frame 0 has
weight 0. Global budget time of a frame: see ``record``.
"""

from __future__ import annotations

import numpy as np


class Scored:
    """Per-frame basin labels / energies for a record (computed once).

    ``max_frames``: if the record has more frames than this, every j-th frame of each segment (and
    always the first and last) is scored and the budget weight of the dropped frames is merged
    into the next kept one. This coarsens the time resolution (basin labelling can be expensive
    for gradient-descent landscapes) without changing the total budget."""

    def __init__(self, rec, land, cap: float = 30.0, max_frames: int | None = None):
        self.rec, self.land, self.cap, self.max_frames = rec, land, cap, max_frames
        st = rec.stacked()
        seg, frame, t, w, x = st["seg"], st["frame"], st["t"], st["w"], st["x"]
        if max_frames is not None and len(seg) > max_frames:
            j = int(np.ceil(len(seg) / max_frames))
            last = np.zeros(len(seg), bool)
            last[np.concatenate([np.cumsum([len(s.frame_steps) for s in rec.segments]) - 1])] = True
            keep = (frame % j == 0) | last
            cw = np.cumsum(w)
            idx = np.nonzero(keep)[0]
            wn = np.diff(cw[idx], prepend=0.0)
            wn[frame[idx] == 0] = 0.0
            seg, frame, t, w, x = seg[idx], frame[idx], t[idx], wn, x[idx]
        self.seg, self.frame, self.t, self.w, self.x = seg, frame, t, w, x
        self.first = frame == 0
        self.label = land.basin_of(x).astype(int) if len(x) else np.zeros(0, int)
        vmin = min(m.energy for m in land.truth().minima)
        self.e_above = (land.energy(x) - vmin) / land.kT if len(x) else np.zeros(0)
        self.n_basins = len(land.truth().minima)
        n_seg = len(rec.segments)
        counts = np.bincount(seg, minlength=n_seg) if len(seg) else np.zeros(n_seg, int)
        self.offset = np.concatenate([[0], np.cumsum(counts)])  # kept-frame range of each segment

    def map_frame(self, sid: int, f: int) -> int:
        """Stacked position of the last kept frame of segment ``sid`` at or before frame ``f``."""
        o, e = self.offset[sid], self.offset[sid + 1]
        return int(o + np.searchsorted(self.frame[o:e], f, side="right") - 1)


def _scored(rec, land, cap=30.0, max_frames=None):
    """Cached ``Scored``. A call without ``max_frames`` reuses whatever is cached for (land, cap)."""
    sc = getattr(rec, "_scored", None)
    if sc is None or sc.land is not land or sc.cap != cap or (max_frames is not None and sc.max_frames != max_frames):
        sc = rec._scored = Scored(rec, land, cap, max_frames)
    return sc


def first_visit(rec, land) -> np.ndarray:
    """First global budget time at which each true basin is visited (inf = never)."""
    sc = _scored(rec, land)
    fv = np.full(sc.n_basins, np.inf)
    ok = sc.label >= 0
    if ok.any():
        np.minimum.at(fv, sc.label[ok], sc.t[ok])
    return fv


def n_found(rec, land, at: float | None = None) -> int:
    fv = first_visit(rec, land)
    return int(np.isfinite(fv).sum()) if at is None else int(np.sum(fv <= at))


def kaplan_meier(times, events):
    """Kaplan-Meier survival estimate. ``times`` (n,), ``events`` bool (True = observed, False =
    right-censored at that time). Returns (event_times, S) with S[i] the survival just after
    event_times[i]. Ties: events are processed before censorings at the same time."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=bool)
    order = np.argsort(times, kind="stable")
    times, events = times[order], events[order]
    ut = np.unique(times[events])
    S, s = [], 1.0
    for t in ut:
        at_risk = np.sum(times >= t)
        d = np.sum((times == t) & events)
        s *= 1.0 - d / at_risk
        S.append(s)
    return ut, np.array(S)


def km_median(times, events) -> float:
    """First time S(t) <= 0.5, inf if the curve never gets there (too much censoring)."""
    ut, S = kaplan_meier(times, events)
    idx = np.nonzero(S <= 0.5)[0]
    return float(ut[idx[0]]) if len(idx) else float("inf")


def km_first_visit(first_visits: np.ndarray, budget: float):
    """``first_visits`` (n_seeds, n_basins) with inf for not found. Each basin's time-to-find
    is censored at ``budget`` when never found. Returns list of (event_times, S) per basin."""
    fv = np.asarray(first_visits, dtype=float)
    out = []
    for b in range(fv.shape[1]):
        ev = np.isfinite(fv[:, b])
        t = np.where(ev, fv[:, b], budget)
        out.append(kaplan_meier(t, ev))
    return out


def km_median_first_visit(first_visits: np.ndarray, budget: float) -> np.ndarray:
    fv = np.asarray(first_visits, dtype=float)
    res = []
    for b in range(fv.shape[1]):
        ev = np.isfinite(fv[:, b])
        res.append(km_median(np.where(ev, fv[:, b], budget), ev))
    return np.array(res)


def observed_edges(rec, land):
    """Observed basin-to-basin transitions as {(a, b): count} with a < b.

    A transition is a change of the last-visited basin label (frames labelled -1 are skipped)
    within a segment, or between a parent's label at the branching frame and the child's first
    labelled frame. Limitation: if the parent is unlabelled (-1) from its start up to the
    branching frame the link is not followed further up the ancestry."""
    sc = _scored(rec, land)
    lab, N = sc.label, len(sc.label)
    out: dict = {}
    if N == 0:
        return out
    pos = np.arange(N)
    seg_start = sc.offset[sc.seg]  # stacked position of the first frame of each frame's segment
    val = np.where(lab >= 0, pos, seg_start - 1)
    acc = np.maximum.accumulate(val)
    valid = acc >= seg_start
    ll = np.where(valid, lab[np.maximum(acc, 0)], -1)  # last labelled basin at or before the frame
    prev = np.empty(N, int)
    prev[1:] = ll[:-1]
    prev[0] = -1
    prev = np.where(sc.first, -1, prev)
    inner = (lab >= 0) & (prev >= 0) & (lab != prev)
    pairs = [np.stack([np.minimum(prev[inner], lab[inner]), np.maximum(prev[inner], lab[inner])], 1)]
    # parent -> child
    for s in rec.segments:
        if s.parent < 0:
            continue
        o, e = sc.offset[s.id], sc.offset[s.id + 1]
        L = lab[o:e]
        nz = np.nonzero(L >= 0)[0]
        if len(nz) == 0:
            continue
        pl = ll[sc.map_frame(s.parent, s.parent_frame)]
        if pl >= 0 and L[nz[0]] != pl:
            a, b = sorted((int(pl), int(L[nz[0]])))
            pairs.append(np.array([[a, b]]))
    P = np.concatenate(pairs)
    for a, b in P:
        out[(int(a), int(b))] = out.get((int(a), int(b)), 0) + 1
    return out


def edge_recall(rec, land):
    """(recall, n_true_edges_found, n_observed_pairs_not_in_truth) or (None, 0, 0) when the
    landscape has no truth.edges."""
    edges = land.truth().edges
    if edges is None:
        return None, 0, 0
    truth = {tuple(sorted(e)) for e in edges}
    obs = set(observed_edges(rec, land))
    hit = len(obs & truth)
    return (hit / len(truth) if truth else None), hit, len(obs - truth)


def revisit_fraction(rec, land, frac: float = 0.2, budget: float | None = None) -> float:
    """Share of the budget spent in basins whose first discovery was more than ``frac * budget``
    earlier than the time of the spending."""
    sc = _scored(rec, land)
    budget = float(budget if budget is not None else (rec.budget or rec.steps_used))
    fv = first_visit(rec, land)
    ok = sc.label >= 0
    late = np.zeros(len(sc.label), bool)
    late[ok] = (sc.t[ok] - fv[sc.label[ok]]) > frac * budget
    tot = sc.w.sum()
    return float(sc.w[late].sum() / tot) if tot > 0 else 0.0


def above_cap_fraction(rec, land, cap: float = 30.0) -> float:
    """Share of the budget spent at energy_above_min > cap (kT)."""
    sc = _scored(rec, land)
    tot = sc.w.sum()
    return float(sc.w[sc.e_above > cap].sum() / tot) if tot > 0 else 0.0


def connected_lineage(rec, land, a: int, b: int) -> bool:
    """True if some single lineage (parent chain, truncated at the branching frames) visits basin
    ``a`` and later basin ``b``."""
    sc = _scored(rec, land)
    seen_a = {}  # segment id -> cumulative 'a already visited' flag per frame
    for s in rec.segments:
        o, e = sc.offset[s.id], sc.offset[s.id + 1]
        L = sc.label[o:e]
        entry = seen_a[s.parent][sc.map_frame(s.parent, s.parent_frame) - sc.offset[s.parent]] if s.parent >= 0 else False
        hit_a = (L == a)
        cum = entry | np.maximum.accumulate(hit_a)
        seen_a[s.id] = cum
        # a visited strictly before (or at) an earlier frame, b later
        before = np.concatenate([[entry], cum[:-1]])
        if np.any((L == b) & before):
            return True
    return False


def summarize(rec, land, cap: float = 30.0, budget: float | None = None, max_frames: int | None = None) -> dict:
    sc = _scored(rec, land, cap, max_frames)
    fv = first_visit(rec, land)
    er, hit, extra = edge_recall(rec, land)
    return dict(
        first_visit=[None if not np.isfinite(v) else float(v) for v in fv],
        n_found=int(np.isfinite(fv).sum()), n_basins=sc.n_basins,
        edge_recall=er, edges_hit=hit, edges_false=extra,
        revisit=revisit_fraction(rec, land, budget=budget), above_cap=above_cap_fraction(rec, land, cap),
        steps_used=int(rec.steps_used), budget=int(budget if budget is not None else (rec.budget or rec.steps_used)),
    )
