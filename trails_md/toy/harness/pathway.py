"""Pathway metrics for the dimension scan: what the sampled frames say about transition pathways.

``metrics.observed_edges`` follows only one parent link through unlabelled frames, so a spawner lineage whose frames
spend several generations in the unlabelled transition region loses its edge. Here the ancestry is followed all the
way back: every segment inherits, at its branching frame, the last labelled basin (and the running maximum of the
path energy since that frame) of its whole lineage. Crossing events are then the label changes along lineages.

* ``crossings(rec, land)``      list of events (a, b, barrier_kT_abs, within_segment) with a < b
* ``stitched_edge_recall``     fraction of true edges that have at least one stitched crossing (and false-edge count)
* ``saddle_crossing_fraction`` fraction of true saddles crossed by an UNBIASED segment, i.e. both basins visited
                               inside one unbiased segment (0 for biased methods: their segments are biased dynamics)
* ``barrier_error``            for each true saddle with a stitched crossing, (lowest stitched-path barrier - saddle
                               energy) / kT; the path barrier is the maximum of the path energy over the saved frames
                               from the last frame in basin a to the first frame in basin b (saved-frame resolution:
                               barrier tops between frames are missed, so errors can be negative)

Path energy: ``land.path_energy(x)`` if the landscape defines it (slowfast: free energy of the slow coordinates), else
``land.energy(x)``. Frames are those scored by ``metrics.Scored`` (same ``max_frames`` coarsening as the other metrics).
"""

from __future__ import annotations

import numpy as np

from . import metrics

BIASED_PREFIXES = ("wtmetad", "pbmetad", "opes", "devergne", "adaptive_bandit_bias")


def is_biased(rec) -> bool:
    return str(rec.method).startswith(BIASED_PREFIXES) or getattr(rec, "bias", None) is not None


def _path_energy(land, x):
    fn = getattr(land, "path_energy", None)
    return np.asarray(fn(x) if fn is not None else land.energy(x), float)


def crossings(rec, land, cache=True):
    """Stitched crossing events as a list of (a, b, barrier, within_segment); a < b, barrier in energy units.

    Per segment: ``ll_in`` / ``m_in`` = last labelled basin of the lineage and running maximum of the path energy since
    that frame, inherited from the parent at the branching frame (through any number of unlabelled generations).
    ``within_segment``: both basins labelled inside this one segment (no ancestry needed)."""
    sc = metrics._scored(rec, land)
    if cache and getattr(rec, "_pw_cross", None) is not None and rec._pw_cross[0] is sc:
        return rec._pw_cross[1]
    lab = sc.label
    E = _path_energy(land, sc.x) if len(lab) else np.zeros(0)
    n_seg = len(rec.segments)
    ll_f, m_f = [None] * n_seg, [None] * n_seg  # per-frame lineage state: last labelled basin, running max since then
    events = []
    for s in rec.segments:
        o, e = sc.offset[s.id], sc.offset[s.id + 1]
        n = e - o
        if n == 0:
            ll_f[s.id], m_f[s.id] = np.zeros(0, int), np.zeros(0)
            continue
        cur_l, cur_m = -1, -np.inf
        if s.parent >= 0 and ll_f[s.parent] is not None and len(ll_f[s.parent]):
            j = sc.map_frame(s.parent, s.parent_frame) - sc.offset[s.parent]
            cur_l, cur_m = int(ll_f[s.parent][j]), float(m_f[s.parent][j])
        L, En = lab[o:e], E[o:e]
        ll, mr = np.empty(n, int), np.empty(n)
        for i in range(n):
            if L[i] >= 0:
                stretch = max(cur_m, En[i])
                if cur_l >= 0 and L[i] != cur_l:
                    a, b = sorted((cur_l, int(L[i])))
                    events.append((a, b, float(stretch), False, s.id))
                cur_l, cur_m = int(L[i]), float(En[i])
            else:
                cur_m = max(cur_m, En[i])
            ll[i], mr[i] = cur_l, cur_m
        ll_f[s.id], m_f[s.id] = ll, mr
    # within-segment crossings: label changes between consecutive labelled frames of one segment
    within = set()
    for s in rec.segments:
        o, e = sc.offset[s.id], sc.offset[s.id + 1]
        L = lab[o:e]
        L = L[L >= 0]
        if len(L) > 1:
            for c in np.nonzero(L[1:] != L[:-1])[0]:
                within.add((min(int(L[c]), int(L[c + 1])), max(int(L[c]), int(L[c + 1]))))
    out = [(a, b, bar, (a, b) in within) for a, b, bar, _, _ in events]
    if cache:
        rec._pw_cross = (sc, out)
    return out


def _truth_edges(land):
    ed = land.truth().edges
    return None if ed is None else {tuple(sorted(e)) for e in ed}


def stitched_edge_recall(rec, land):
    """(recall, n_hit, n_false) using ancestry-stitched crossings; (None, 0, 0) without truth edges."""
    truth = _truth_edges(land)
    if truth is None:
        return None, 0, 0
    obs = {(a, b) for a, b, _, _ in crossings(rec, land)}
    hit = len(obs & truth)
    return (hit / len(truth) if truth else None), hit, len(obs - truth)


def saddle_crossing_fraction(rec, land, biased: bool | None = None):
    """Fraction of true saddles (edges) crossed inside a single UNBIASED segment; 0.0 for biased methods."""
    truth = _truth_edges(land)
    if not truth:
        return None
    if (is_biased(rec) if biased is None else biased):
        return 0.0
    within = {(a, b) for a, b, _, w in crossings(rec, land) if w}
    return len(within & truth) / len(truth)


def barrier_error(rec, land):
    """dict(per_edge={(a,b): (barrier - saddle energy)/kT}, mean_abs, median, n) over true saddles with a stitched crossing."""
    t = land.truth()
    if t.saddles is None:
        return dict(per_edge={}, mean_abs=None, median=None, n=0)
    best: dict = {}
    for a, b, bar, _ in crossings(rec, land):
        best[(a, b)] = min(best.get((a, b), np.inf), bar)
    per = {}
    for s in t.saddles:
        key = tuple(sorted(s.connects))
        if key in best:
            per[key] = (best[key] - s.energy) / land.kT
    v = np.array(list(per.values()), float)
    return dict(per_edge={f"{a}-{b}": float(e) for (a, b), e in per.items()}, mean_abs=float(np.abs(v).mean()) if len(v) else None,
                median=float(np.median(v)) if len(v) else None, n=len(v))


def pathway_summary(rec, land, biased: bool | None = None) -> dict:
    r, hit, false = stitched_edge_recall(rec, land)
    be = barrier_error(rec, land)
    return dict(stitched_edge_recall=r, stitched_edges_hit=hit, stitched_edges_false=false,
                saddle_crossed_unbiased=saddle_crossing_fraction(rec, land, biased), barrier_err_mean_abs=be["mean_abs"],
                barrier_err_median=be["median"], barrier_err_n=be["n"], barrier_err=be["per_edge"], biased=bool(is_biased(rec) if biased is None else biased))
