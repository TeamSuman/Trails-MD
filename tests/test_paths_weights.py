import numpy as np

from trails_md import paths


def test_framref_weight_roundtrip():
    ref = paths.FrameRef(1, 2, 3, "t.xtc", (0.1, 0.2), parent="1:2:2", weight=0.25, weight_kind="we")
    d = ref.to_dict()
    assert d["weight"] == 0.25 and d["weight_kind"] == "we"
    assert paths.FrameRef.from_dict(d) == ref


def test_old_dict_loads_with_none_weight():
    old = {"key": "0:0:0", "iteration": 0, "walker": 0, "frame": 0, "trajectory": "a", "cv": [1.0], "parent": None}
    ref = paths.FrameRef.from_dict(old)
    assert ref.weight is None and ref.weight_kind is None


def test_build_frame_records_walker_weights():
    pts = np.arange(8, dtype=float).reshape(8, 1)
    recs = paths.build_frame_records(iteration=0, trajectories=["a.dcd", "b.dcd"], points=pts,
                                     walker_parents=[None, None], expected_frames=4,
                                     walker_weights=[0.25, 0.75], weight_kind="we")
    assert [r["weight"] for r in recs] == [0.25] * 4 + [0.75] * 4
    assert {r["weight_kind"] for r in recs} == {"we"}
    plain = paths.build_frame_records(iteration=0, trajectories=["a.dcd", "b.dcd"], points=pts,
                                      walker_parents=[None, None], expected_frames=4)
    assert all(r["weight"] is None and r["weight_kind"] is None for r in plain)
