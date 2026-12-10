"""Every spawner must pool history through the same window core.py uses.

core.py maps a spawn index through ``pooled_history_iterations(history, dim, window)``;
a spawner that builds its candidate pool from the full history returns indices that
point at different frames (or out of range) once ``history_window`` is set.
"""

import numpy as np
import pytest

from trails_md.spawners.base import SpawnerFactory
from trails_md.spawners.history import pooled_history_iterations

N_HIST, FRAMES = 5, 6


def _history():
    rng = np.random.default_rng(0)
    return {
        i: {"projection": rng.normal(size=(FRAMES, 2)) + i} for i in range(N_HIST)
    }


@pytest.mark.parametrize("name", ["fps", "lof", "voronoi", "msm", "density"])
@pytest.mark.parametrize("window", [0, 1, 2])
def test_spawner_indices_stay_inside_windowed_pool(name, window):
    import trails_md.spawners  # noqa: F401  (registers spawners)

    if name == "voronoi":
        pytest.importorskip("shapely")
    history = _history()
    points = np.random.default_rng(1).normal(size=(FRAMES, 2)) + 10
    pooled = pooled_history_iterations(history, 2, window)
    n_pool = len(pooled) * FRAMES + len(points)
    kwargs = dict(history_window=window, seed=3)
    if name == "voronoi":
        kwargs["n_clusters"] = 4
    spawner = SpawnerFactory.get(name, **kwargs)
    # Record the exact candidate array the spawner scores/selects from, so we can check
    # pool[idx] by value and not merely that indices are in range.
    seen = {}
    mod = __import__(f"trails_md.spawners.{name}", fromlist=["x"])
    orig = mod._cumulative_points

    def recording(pts, hist, win=None):
        out = orig(pts, hist, win)
        seen["pool"] = np.array(out, copy=True)
        return out

    setattr(mod, "_cumulative_points", recording)
    try:
        idx = spawner.sample(points, 4, history)
    finally:
        setattr(mod, "_cumulative_points", orig)
    assert len(idx) == 4
    assert max(idx) < n_pool, f"{name}: index {max(idx)} outside windowed pool {n_pool}"
    # The pool the spawner used must be core's windowed pool: windowed history, then
    # the current frames, in that order.
    expected_pool = np.vstack(
        [history[i]["projection"] for i in pooled] + [points]
    )
    np.testing.assert_array_equal(seen["pool"], expected_pool)


def test_fps_window_zero_selects_only_current_frames():
    import trails_md.spawners  # noqa: F401

    history = _history()
    points = np.random.default_rng(1).normal(size=(FRAMES, 2)) + 10
    spawner = SpawnerFactory.get("fps", history_window=0, seed=3)
    assert all(i < len(points) for i in spawner.sample(points, 3, history))
