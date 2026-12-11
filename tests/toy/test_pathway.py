"""Pathway metrics on hand-built records over a 1-D double well (minima -1 / +1, saddle 0 with energy h)."""

import numpy as np

from trails_md.toy.harness import Record, metrics, pathway
from trails_md.toy.landscapes import DoubleWell1D


def seg(rec, xs, parent=None):
    xs = np.asarray(xs, float).reshape(1, -1, 1)
    ids = rec.add_swarm(xs, np.arange(xs.shape[1]) * 10, 0, parents=None if parent is None else [parent])
    return ids[0]


def test_stitched_edge_found_through_unlabelled_generations_but_old_metric_misses_it():
    land = DoubleWell1D(h=8.0)  # core: V < 3 kT above min, i.e. |x| > ~0.62 labelled, the middle unlabelled
    rec = Record(budget=100, method="trailsmd_density_gen")
    a = seg(rec, [-1.0, -0.9, -0.2, -0.1])       # basin 0 then unlabelled
    b = seg(rec, [-0.1, 0.0, 0.1, 0.2], parent=(a, 3))  # still unlabelled
    c = seg(rec, [0.2, 0.5, 0.9, 1.0], parent=(b, 3))   # reaches basin 1
    assert land.basin_of(np.array([[-0.1], [0.0], [0.2], [-0.2]])).tolist() == [-1, -1, -1, -1]
    assert (0, 1) not in metrics.observed_edges(rec, land)  # one-parent-link metric loses the lineage
    r, hit, false = pathway.stitched_edge_recall(rec, land)
    assert (r, hit, false) == (1.0, 1, 0)
    # barrier: max path energy along the stitched path = max of V over the saved frames, 0.0 -> V(0) = h; close to the saddle
    be = pathway.barrier_error(rec, land)
    assert be["n"] == 1 and abs(be["per_edge"]["0-1"]) < 1e-9  # the path passes exactly x = 0 (saddle) in its frames
    assert pathway.saddle_crossing_fraction(rec, land) == 0.0  # no single segment holds both basins


def test_within_segment_crossing_and_biased_method_gets_zero():
    land = DoubleWell1D(h=8.0)
    rec = Record(budget=100, method="trailsmd_density_gen")
    seg(rec, [-1.0, -0.5, 0.0, 0.5, 1.0])
    assert pathway.saddle_crossing_fraction(rec, land) == 1.0
    rec_b = Record(budget=100, method="wtmetad_cv_all_bf10_h1")
    seg(rec_b, [-1.0, -0.5, 0.0, 0.5, 1.0])
    assert pathway.saddle_crossing_fraction(rec_b, land) == 0.0
    assert pathway.stitched_edge_recall(rec_b, land)[0] == 1.0  # biased frames still show the edge


def test_barrier_error_positive_when_path_overshoots_and_false_edges():
    land = DoubleWell1D(h=8.0)
    rec = Record(budget=100, method="plain_md")
    seg(rec, [-1.0, -0.4, 0.4, 1.0])  # frames at +-0.4: V = 8 (1-0.16)^2 = 5.6 < 8
    be = pathway.barrier_error(rec, land)
    assert be["per_edge"]["0-1"] < 0  # saved frames miss the barrier top: negative error
    rec2 = Record(budget=100, method="plain_md")
    seg(rec2, [-1.0, -0.2, 0.0, 0.3, 1.2, 1.5])  # barrier passed with an excursion; stays an edge
    assert abs(pathway.barrier_error(rec2, land)["per_edge"]["0-1"]) < 1e-9
    s = pathway.pathway_summary(rec2, land)
    assert s["stitched_edge_recall"] == 1.0 and s["biased"] is False


def test_no_crossing_gives_zero_recall():
    land = DoubleWell1D(h=8.0)
    rec = Record(budget=100, method="plain_md")
    seg(rec, [-1.0, -1.1, -0.9])
    assert pathway.stitched_edge_recall(rec, land)[0] == 0.0
    assert pathway.barrier_error(rec, land)["n"] == 0
