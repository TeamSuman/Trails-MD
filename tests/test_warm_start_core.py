"""Warm start through the real core loop: the input identity reaches the fit.

Drives ``TrailsMDCore.run_iteration`` (fake GROMACS walkers, as in
``test_segment_lengths.py``) with ``adaptive_model.warm_start: true`` and VAMP-2
feature selection at cadence 1, the selection scripted to change the columns at an
unchanged width. Guards the core wiring of ``input_key``: it must be passed to
``AdaptiveSpaceModel.fit`` and computed AFTER this iteration's feature selection.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_segment_lengths import (  # noqa: E402
    GMX_FRAMES,
    STEP,
    STRIDE,
    _fake_gromacs_runner,
    _write_topology,
)

from trails_md.spaces.feature_selection import FeatureSelection  # noqa: E402
from trails_md.spaces.model import AdaptiveSpaceModel  # noqa: E402

# 5 C-alpha atoms -> 10 pairwise distances. Same width (4), different columns.
SCRIPT = [[0, 1, 2, 3], [4, 5, 6, 7], [4, 5, 6, 7]]


@pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning")
@pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning")
def test_core_warm_start_follows_feature_selection(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    cfg = {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density", "walker": 3, "step": STEP, "stride": STRIDE},
        "space_mode": "vampnet",
        "adaptive_model": {
            "lagtime": 2,
            "latent_dim": 2,
            "epochs": 2,
            "encoder_hidden_dims": [8],
            "warm_start": True,
        },
        "feature_selection": {"enabled": True, "lagtime": 2, "cadence": 1},
        "outdir": str(tmp_path / "run"),
    }
    core = TrailsMDCore(cfg)
    assert core.feature_selector is not None

    calls = iter(SCRIPT)

    def scripted_select(trajs):
        return FeatureSelection(columns=list(next(calls)), score=1.0, method="greedy_vamp")

    monkeypatch.setattr(core.feature_selector, "select", scripted_select)

    seen = []  # (input_key passed to fit, warm_started after the fit)
    real_fit = AdaptiveSpaceModel.fit

    def spy_fit(self, features, segment_lengths, **kw):
        out = real_fit(self, features, segment_lengths, **kw)
        seen.append((kw.get("input_key"), self.last_fit_info.get("warm_started")))
        return out

    monkeypatch.setattr(AdaptiveSpaceModel, "fit", spy_fit)
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, GMX_FRAMES, [True, True, True]),
    )

    walkers = [None, None, None]
    for _ in SCRIPT:
        walkers = core.run_iteration(walkers)["walkers"]

    ftype = core.config.adaptive_feature_type
    assert len(seen) == len(SCRIPT), "the model was not refitted every iteration"
    # The key reaches fit and names THIS iteration's selected columns.
    assert [key for key, _ in seen] == [(ftype, tuple(cols)) for cols in SCRIPT]
    # First fit: nothing to continue. Columns changed at equal width: fresh
    # network. Columns unchanged: warm start proceeds.
    assert [warm for _, warm in seen] == [False, False, True]
    assert np.asarray(core.feature_selection_indices).tolist() == SCRIPT[-1]
