"""Metrics on hand-built Records with known answers, plus runner/budget behaviour."""

import numpy as np
import pytest

from trails_md.toy.harness import Record, Sim, metrics
from trails_md.toy.landscapes import Landscape, Minimum, Truth


class Line(Landscape):
    """Flat 1-D landscape with 3 'basins' at x<1, 1<=x<2 (label 1), 2<=x<3 (label 2), -1 beyond
    (x>=3 or x<0); energy = x**2 so the energy cap is easy to hit."""

    name = "line"
    dim = 1
    bounds = np.array([[0.0], [3.0]])

    def energy(self, x):
        return np.atleast_2d(x)[:, 0] ** 2

    def gradient(self, x):
        return 2 * np.atleast_2d(x)

    def basin_of(self, x):
        v = np.atleast_2d(x)[:, 0]
        lab = np.floor(v).astype(int)
        return np.where((v >= 0) & (v < 3), lab, -1)

    def truth(self):
        return Truth(minima=[Minimum(i, np.array([i + 0.5]), 0.0) for i in range(3)], edges={(0, 1), (1, 2)})


def add(rec, xs, steps, start=0, parent=None, n_par=1):
    xs = np.asarray(xs, float).reshape(1, -1, 1)
    rec.add_swarm(xs, np.asarray(steps), start, parents=None if parent is None else [parent])
    # n_par fixed to 1 here (single-walker swarms)


def test_first_visit_and_found():
    land = Line()
    rec = Record(budget=100)
    add(rec, [0.5, 0.6, 1.5, 1.6], [0, 10, 20, 30])
    add(rec, [0.5, 2.5], [0, 40], start=100)  # budget time 100 + 40 = 140
    rec.steps_used = 100
    fv = metrics.first_visit(rec, land)
    assert fv.tolist() == [0.0, 20.0, 140.0]
    assert metrics.n_found(rec, land) == 3
    assert metrics.n_found(rec, land, at=50) == 2


def test_budget_time_uses_swarm_size():
    land = Line()
    rec = Record(budget=100)
    x = np.array([[[0.5], [1.5]], [[0.5], [0.5]]])  # 2 walkers
    rec.add_swarm(x, [0, 10], 40)
    fv = metrics.first_visit(rec, land)
    assert fv[1] == 40 + 10 * 2


def test_kaplan_meier_hand_calculation():
    # times 2(e) 3(c) 5(e) 7(c) 8(e): at 2 risk5 -> S=4/5; at 5 risk3 -> 0.8*2/3; at 8 risk1 -> 0
    t, S = metrics.kaplan_meier([2, 3, 5, 7, 8], [1, 0, 1, 0, 1])
    assert t.tolist() == [2, 5, 8]
    assert np.allclose(S, [0.8, 0.8 * 2 / 3, 0.0])
    assert metrics.km_median([2, 3, 5, 7, 8], [1, 0, 1, 0, 1]) == 8.0
    # heavy censoring: curve never reaches 0.5
    assert metrics.km_median([1, 10, 10, 10], [1, 0, 0, 0]) == np.inf
    # ties: event and censoring at the same time -> event first
    t, S = metrics.kaplan_meier([4, 4, 6], [1, 0, 1])
    assert np.allclose(S, [2 / 3, 0.0])


def test_km_first_visit_censors_at_budget():
    fv = np.array([[10.0, np.inf], [30.0, np.inf], [np.inf, np.inf], [20.0, 50.0]])
    med = metrics.km_median_first_visit(fv, budget=100)
    # basin 0: events 10, 20, 30, censored 100 -> S: .75, .5 -> median 20
    assert med[0] == 20.0
    assert med[1] == np.inf  # one event of four


def test_edge_recall_within_segment_and_parent_child():
    land = Line()
    rec = Record(budget=100)
    add(rec, [0.5, 3.5, 1.5, 1.6], [0, 1, 2, 3])  # 0 -> (-1) -> 1 : edge (0,1) despite the gap
    add(rec, [1.6, 2.5], [0, 1], parent=(0, 3))  # child at frame 3, goes to basin 2: edge (1,2)
    rec2 = Record(budget=100)
    add(rec2, [0.5, 2.5], [0, 1])  # 0 -> 2: not a true edge
    r, hit, extra = metrics.edge_recall(rec, land)
    assert (r, hit, extra) == (1.0, 2, 0)
    r2, hit2, extra2 = metrics.edge_recall(rec2, land)
    assert (r2, hit2, extra2) == (0.0, 0, 1)
    assert set(metrics.observed_edges(rec, land)) == {(0, 1), (1, 2)}


def test_edge_recall_parent_child_across_gap():
    land = Line()
    rec = Record(budget=100)
    add(rec, [0.5, 3.5], [0, 1])
    # child branches from frame 0 (basin 0) but its first labelled frame is in basin 1
    add(rec, [3.5, 1.5], [0, 1], parent=(0, 0))
    assert (0, 1) in metrics.observed_edges(rec, land)


def test_edge_recall_none_without_truth_edges():
    class NoEdge(Line):
        def truth(self):
            t = super().truth()
            t.edges = None
            return t

    rec = Record(budget=10)
    add(rec, [0.5, 1.5], [0, 1])
    assert metrics.edge_recall(rec, NoEdge())[0] is None


def test_revisit_fraction():
    land = Line()
    rec = Record(budget=100)
    # basin 0 discovered at t=0; intervals ending at t=10 (weight 10), 30 (20), 90 (60), 100 (10)
    add(rec, [0.5, 0.5, 0.5, 0.5, 0.5], [0, 10, 30, 90, 100])
    # revisit if t - 0 > 20: frames at 30 (30>20), 90, 100 -> weights 20 + 60 + 10 = 90 of 100
    assert metrics.revisit_fraction(rec, land) == pytest.approx(0.9)
    # a basin first found late is not a revisit
    rec2 = Record(budget=100)
    add(rec2, [3.5, 3.5, 1.5, 1.5, 1.5], [0, 50, 60, 70, 100])
    # basin 1 found at t=60; frames at 70 (10<=20), 100 (40>20) weight 30 of 100; (50 is -1)
    assert metrics.revisit_fraction(rec2, land) == pytest.approx(30 / 100)


def test_above_cap_fraction():
    land = Line()  # energy x^2, kT=1: x=0.5 -> 0.25 ; cap 1 -> x > 1
    rec = Record(budget=100)
    add(rec, [0.5, 2.0, 0.5, 2.9], [0, 10, 40, 100])  # weights 10 (E=4), 30 (0.25), 60 (E=8.4)
    # truth min energy is 0 -> e_above = x^2
    assert metrics.above_cap_fraction(rec, land, cap=1.0) == pytest.approx(0.7)
    assert metrics.above_cap_fraction(rec, land, cap=5.0) == pytest.approx(0.6)
    assert metrics.above_cap_fraction(rec, land, cap=100.0) == 0.0


def test_connected_lineage():
    land = Line()
    rec = Record(budget=100)
    add(rec, [0.5, 1.5], [0, 1])  # seg 0: visits 0 then 1
    add(rec, [1.5, 2.5], [0, 1], parent=(0, 1))  # seg 1: continues -> 2
    add(rec, [0.5, 2.5], [0, 1])  # seg 2: independent lineage 0 -> 2
    add(rec, [2.5, 0.5], [0, 1])  # seg 3: independent lineage 2 -> 0
    assert metrics.connected_lineage(rec, land, 0, 1)
    assert metrics.connected_lineage(rec, land, 0, 2)
    assert metrics.connected_lineage(rec, land, 2, 0)
    rec_b = Record(budget=100)
    add(rec_b, [0.5, 1.5], [0, 1])
    add(rec_b, [1.5, 2.5], [0, 1])  # no parent link: lineage broken
    assert not metrics.connected_lineage(rec_b, land, 0, 2)


def test_summarize_keys():
    land = Line()
    rec = Record(budget=100)
    add(rec, [0.5, 1.5, 2.5], [0, 50, 100])
    rec.steps_used = 100
    s = metrics.summarize(rec, land)
    assert s["n_found"] == 3 and s["edge_recall"] == 1.0 and s["steps_used"] == 100
    assert s["first_visit"] == [0.0, 50.0, 100.0]


def test_sim_budget_exact_and_truncation():
    from trails_md.toy.landscapes import MullerBrown

    land = MullerBrown()
    sim = Sim(land, 1000, np.random.default_rng(0), seg_steps=100)
    x0 = np.tile(land.start_state(), (7, 1))
    res = sim.swarm(x0, 100)  # 7*100 = 700
    assert sim.engine.steps_used == 700 and res.n_steps == 100
    res = sim.swarm(x0, 100)  # only 300 left: 7 walkers * 42 steps = 294
    assert res.n_steps == 42 and sim.remaining == 6
    res = sim.swarm(x0, 100)  # 6 left < 7 walkers: 6 walkers, 1 step
    assert res.n == 6 and sim.remaining == 0
    assert sim.record.steps_used == 1000
    with pytest.raises(RuntimeError):
        sim.swarm(x0, 1)
    # frames carry the latent state; budget-time of the last frame never exceeds the budget
    assert max(s.budget_times.max() for s in sim.record.segments) <= 1000


def test_methods_see_only_observed_features():
    from trails_md.toy.landscapes import EmbeddedSwitches

    land = EmbeddedSwitches()
    sim = Sim(land, 2000, np.random.default_rng(0), seg_steps=100)
    res = sim.swarm(np.tile(land.start_state(), (4, 1)), 100)
    assert res.obs.shape[-1] == 300 and res.x.shape[-1] == 15
    assert sim.record.segments[0].obs.shape[-1] == 300


def test_max_frames_thinning_preserves_budget_and_visits():
    land = Line()
    rec = Record(budget=100)
    xs = np.concatenate([np.full(30, 0.5), np.full(30, 1.5), np.full(41, 2.5)])
    add(rec, xs, np.arange(101))
    add(rec, [2.5, 0.5, 0.5, 0.5, 0.5], [0, 25, 50, 75, 100], parent=(0, 100))
    rec.steps_used = 200
    full = metrics.summarize(rec, land)
    thin = metrics.summarize(rec, land, max_frames=12)
    sc = metrics._scored(rec, land, 30.0, 12)
    assert len(sc.label) < 105 and sc.w.sum() == pytest.approx(200)
    assert thin["n_found"] == full["n_found"] == 3
    assert thin["edge_recall"] == full["edge_recall"] == 1.0
    assert thin["above_cap"] == pytest.approx(full["above_cap"], abs=0.15)
    assert metrics.connected_lineage(rec, land, 0, 2)


def test_segrec_weight_fields_and_legacy_positional():
    from trails_md.toy.harness import SegRec
    seg = SegRec(0, 0, -1, -1, 0, 1, np.array([0, 10]), np.zeros((2, 1)), None)  # old positional call
    assert (seg.weight, seg.kind, seg.state, seg.end_event) == (1.0, "md", -1, "")
    rec = Record(budget=10)
    x = np.zeros((2, 3, 1))
    rec.add_swarm(x, [0, 5, 10], 0, weights=[0.25, 0.75], kinds="fv_qsd", states=[3, 4], end_events=["exit", ""])
    rec.add_swarm(x[:1], [0, 5, 10], 0)
    st = rec.stacked()
    assert st["stat_w"].tolist() == [0.25] * 3 + [0.75] * 3 + [1.0] * 3
    assert st["kind"].tolist() == ["fv_qsd"] * 6 + ["md"] * 3
    assert rec.segments[0].state == 3 and rec.segments[1].end_event == ""
    assert rec.segments[0].end_event == "exit"
    assert st["w"].shape == st["stat_w"].shape  # budget-weight key unchanged
