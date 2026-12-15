"""History entries without matching frame records are dropped, not sliced.

Ported from the 1.2.0 fix: slicing a legacy entry by ``step//stride`` stitches
walkers together whenever the real frame count differs (GROMACS writes
``step//stride + 1``).
"""

from __future__ import annotations

import logging
import types

import numpy as np

from trails_md.core import TrailsMDCore


def _core():
    core = TrailsMDCore.__new__(TrailsMDCore)
    core.config = types.SimpleNamespace(
        space_mode="tica",
        aggregate_memory=True,
        max_adaptive_memory_frames=10**6,
        spawning=types.SimpleNamespace(step=100, stride=10),
    )
    core.feature_memory = []
    core.feature_segment_lengths = []
    core.seed_manager = types.SimpleNamespace(rng=np.random.default_rng(0))
    return core


def _frames(lengths):
    return [{"walker": w} for w, n in enumerate(lengths) for _ in range(n)]


def test_segments_follow_frame_records():
    core = _core()
    proj = np.arange(11 + 9, dtype=float).reshape(-1, 1)
    segs = core._segment_projection_by_walker(proj, _frames([11, 9]))
    assert [len(s) for s in segs] == [11, 9]  # not 10 + 10


def test_missing_or_mismatched_records_drop_the_entry_with_one_warning(caplog):
    core = _core()
    proj = np.zeros((20, 1))
    with caplog.at_level(logging.WARNING):
        assert core._segment_projection_by_walker(proj, None, iteration=3, purpose="MSM") is None
        assert (
            core._segment_projection_by_walker(proj, _frames([5]), iteration=3, purpose="MSM")
            is None
        )
    assert caplog.text.count("History iteration 3 dropped from the MSM") == 1


def test_restored_feature_memory_skips_entries_without_records():
    core = _core()
    good = np.ones((20, 2))
    core.history = {
        0: {"features": good, "frames": _frames([11, 9])},
        1: {"features": np.ones((20, 2))},  # legacy: no frame records
        2: {"features": good, "frames": _frames([10, 10])},
    }
    core._restore_feature_memory_from_history()
    assert core.feature_segment_lengths == [[11, 9], [10, 10]]
    assert len(core.feature_memory) == 2
