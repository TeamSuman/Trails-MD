"""A restored history must be in the current latent map, as the live run holds it.

Delta checkpoints write each history entry once, with the projection of the map in
force when that delta was saved; a later refit re-projects it in memory only.
``restore_checkpoint`` must therefore re-project stale entries. (Ported from the
1.2.0 fix; this version needs neither deeptime nor torch.)
"""

from __future__ import annotations

import logging
import types

import numpy as np

from trails_md.core import TrailsMDCore


class _FakeModel:
    """Linear 'map': project(x) = x * scale."""

    def __init__(self, scale):
        self.scale = scale

    def project(self, x):
        return np.asarray(x) * self.scale


def _core(version):
    core = TrailsMDCore.__new__(TrailsMDCore)
    core.config = types.SimpleNamespace(space_mode="tica", feature_selection=None)
    core.space_model = _FakeModel(scale=10.0)
    core.adaptive_space_version = version
    core._fs_apply = lambda x: x
    return core


def _entry(feats, projection_scale, version):
    feats = np.arange(feats, dtype=float).reshape(-1, 1)
    return {"features": feats, "projection": feats * projection_scale, "space_version": version}


def test_stale_entries_are_reprojected_current_ones_untouched(caplog):
    core = _core(version=2)
    fresh = _entry(3, 10.0, 2)
    fresh_projection = fresh["projection"]
    core.history = {0: _entry(3, 1.0, 0), 1: _entry(3, 5.0, 1), 2: fresh}
    with caplog.at_level(logging.INFO):
        core._refresh_restored_projections()
    for it in (0, 1, 2):
        np.testing.assert_allclose(
            core.history[it]["projection"], core.history[it]["features"] * 10.0
        )
        assert core.history[it]["space_version"] == 2
    assert core.history[2]["projection"] is fresh_projection  # not recomputed
    assert "re-projected history" in caplog.text
    assert "2 of 3 entries" in caplog.text


def test_nothing_stale_is_a_noop(caplog):
    core = _core(version=1)
    core.history = {0: _entry(3, 10.0, 1), 1: _entry(3, 10.0, 1)}
    before = [e["projection"] for e in core.history.values()]
    with caplog.at_level(logging.INFO):
        core._refresh_restored_projections()
    assert all(e["projection"] is b for e, b in zip(core.history.values(), before))
    assert "re-projected history" not in caplog.text


def test_no_model_or_fixed_space_is_a_noop():
    core = _core(version=1)
    core.history = {0: _entry(3, 1.0, 0)}
    core.space_model = None
    core._refresh_restored_projections()
    assert core.history[0]["space_version"] == 0
    core.space_model = _FakeModel(10.0)
    core.config.space_mode = "fixed"
    core._refresh_restored_projections()
    assert core.history[0]["space_version"] == 0
