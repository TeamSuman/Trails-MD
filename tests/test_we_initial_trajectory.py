"""WE must not be driven on the initial trajectory.

``generate_initial_walkers`` used to call ``spawner.sample(points, n_walkers, {})`` on
the single initial trajectory. For the WE spawner that is not selection: sample()
resamples the *live ensemble*, so it froze ``basis_cv`` from a bogus "endpoint" of the
initial trajectory, recorded a flux for the initial frames and overwrote the walker
weights. The initial trajectory is not a set of walkers; WE (uses_history = False)
must start from a plain uniform frame selection with pristine state.

trails_md.core needs MDAnalysis & co. at import time, which this environment lacks,
so the heavy modules are stubbed (scoped to this test) -- only the selection logic of
generate_initial_walkers is exercised.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

_ROOTS = ("MDAnalysis", "sklearn", "deeptime", "openmm", "torch", "shapely")


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in _ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = mock.MagicMock()
        m.__path__ = []
        m.__name__ = spec.name
        m.__spec__ = spec
        m.__loader__ = self
        return m

    def exec_module(self, module):  # pragma: no cover
        pass


@pytest.fixture
def core_module():
    before = set(sys.modules)
    finder = _StubFinder()
    sys.meta_path.insert(0, finder)
    try:
        import trails_md.core as core

        yield core
    finally:
        sys.meta_path.remove(finder)
        for name in set(sys.modules) - before:
            del sys.modules[name]


def _fake_core(spawner, n_frames, n_walkers):
    cfg = SimpleNamespace(
        system=SimpleNamespace(
            initial_trajectory="/tmp/init.xtc",
            trajectory_topology_file="/tmp/top.pdb",
            top_file="/tmp/top.pdb",
            project_file="proj",
            feature_selection="name CA",
        ),
        spawning=SimpleNamespace(walker=n_walkers),
        adaptive_feature_pbc="whole",
        adaptive_feature_pbc_link_fraction=0.5,
    )
    points = np.linspace(0.0, 1.0, n_frames).reshape(-1, 1)
    return SimpleNamespace(
        config=cfg,
        spawner=spawner,
        history={},
        _traj_lengths={},
        seed_manager=SimpleNamespace(rng=np.random.default_rng(0)),
        _extract_physical_cvs=lambda trajs: points,
        walker_parents=[],
    )


def test_we_initial_trajectory_does_not_freeze_spawner_state(core_module):
    from trails_md.spawners.we import WESpawner

    n_frames, n_walkers = 40, 4
    spawner = WESpawner(
        n_bins=[5], min_values=[0.0], max_values=[1.0],
        recycle_target=[[0.9, 1.0]], seed=1,
    )
    fake = _fake_core(spawner, n_frames, n_walkers)
    with mock.patch("MDAnalysis.Universe") as universe, mock.patch(
        "trails_md.spaces.FeatureExtractor"
    ):
        universe.return_value.trajectory.__len__.return_value = n_frames
        core_module.TrailsMDCore.generate_initial_walkers(fake)

    assert spawner.basis_cv is None, "basis_cv frozen from the initial trajectory"
    assert spawner.weights is None, "walker weights set from bogus endpoints"
    assert spawner.flux_history == [], "flux booked for the initial trajectory"
    assert spawner.selected_parents is None
    # the initial frames are still injected into permanent history
    assert -1 in fake.history
    assert len(fake.history[-1]["spawn_indices"]) == n_walkers
