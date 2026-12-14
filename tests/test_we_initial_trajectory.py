"""WE must not be driven on the initial trajectory.

``generate_initial_walkers`` used to call ``spawner.sample(points, n_walkers, {})`` on
the single initial trajectory. For the WE spawner that is not selection: sample()
resamples the *live ensemble*, so it froze ``basis_cv`` from a bogus "endpoint" of the
initial trajectory, recorded a flux for the initial frames and overwrote the walker
weights. The initial trajectory is not a set of walkers; WE (selects_initial_frames = False)
must start from a plain uniform frame selection with pristine state.

trails_md.core needs MDAnalysis & co. at import time, which this environment lacks,
so the heavy modules are stubbed (scoped to this test) -- only the selection logic of
generate_initial_walkers is exercised.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

_ROOTS = ("MDAnalysis", "sklearn", "deeptime", "openmm", "torch", "shapely")


def _missing_roots():
    """Only the heavy packages that are really absent get stubbed."""
    return tuple(r for r in _ROOTS if importlib.util.find_spec(r) is None)


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, roots):
        self.roots = tuple(roots)

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.roots:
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
    roots = _missing_roots()
    finder = _StubFinder(roots)
    had_core = "trails_md.core" in sys.modules
    sys.meta_path.insert(0, finder)
    try:
        import trails_md.core as core

        yield core
    finally:
        sys.meta_path.remove(finder)
        # Remove only the stubs this fixture created (never a real module), plus
        # trails_md.core if we imported it, since it is bound to those stubs.
        for name in list(sys.modules):
            mod = sys.modules[name]
            if getattr(mod, "__loader__", None) is finder:
                del sys.modules[name]
        if not had_core and roots:
            sys.modules.pop("trails_md.core", None)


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
    # The file /tmp/init.xtc does not exist; with a real MDAnalysis the XTCReader fails
    # and expected_frames is used, but with a stubbed MDAnalysis it returns a mock
    # (n_frames -> 1), so pin the per-trajectory frame count explicitly.
    with mock.patch("MDAnalysis.Universe") as universe, mock.patch(
        "trails_md.spaces.FeatureExtractor"
    ), mock.patch(
        "trails_md.paths.trajectory_frame_counts", return_value=[n_frames]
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
    expected = [int(i) for i in np.linspace(0, n_frames - 1, n_walkers, dtype=int)]
    assert [int(i) for i in fake.history[-1]["spawn_indices"]] == expected
