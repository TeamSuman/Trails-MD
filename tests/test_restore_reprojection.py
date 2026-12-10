"""A restored history must be in the current latent map, as the live run holds it.

Delta checkpoints write each history entry once, with the projection of the map in
force when that delta was saved; a later refit re-projects it in memory only. Unless
``restore_checkpoint`` re-projects, a resumed run bins and spawns from a history in
mixed maps until its next refit -- with refit cadence 5 and checkpoint cadence 5
that is every resume. ``random`` and the entropy spawner are immune (a fixed map;
probabilities recomputed from features), the learned arms are not, so the bug
would also bias the comparison between arms.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_phase2_resume import _config, _runner, _use_runner  # noqa: E402
from tests.test_segment_lengths import GMX_FRAMES, _write_topology  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


def _snapshot(core):
    return {
        k: (np.array(v["projection"], copy=True), v.get("space_version"))
        for k, v in core.history.items()
    }


@pytest.mark.parametrize(
    "retrain_freq, checkpoint_freq, keep, restore_at",
    [
        (3, 1, None, 3),  # the reviewer's reproduction
        (5, 3, 2, 6),  # refit cadence offset from checkpoint cadence, pruning
        (5, 5, 2, 5),  # the campaign layout
    ],
)
def test_resumed_history_and_spawn_equal_uninterrupted(
    tmp_path, topology, monkeypatch, caplog, retrain_freq, checkpoint_freq, keep, restore_at
):
    from trails_md.core import TrailsMDCore

    extra = dict(retrain_freq=retrain_freq, checkpoint_freq=checkpoint_freq)
    if keep is not None:
        extra["checkpoint_keep"] = keep
    _use_runner(monkeypatch, _runner(topology, [GMX_FRAMES] * 3))

    # Uninterrupted run, snapshotted right after the iteration that will be restored.
    live = TrailsMDCore(_config(tmp_path, topology, name="live", **extra))
    walkers = [None] * 3
    snapshot = None
    for k in range(restore_at + 2):
        walkers = live.run_iteration(walkers)["walkers"]
        if k == restore_at:
            snapshot = _snapshot(live)
    # The scenario is real only if some entry changed map after its delta was saved.
    assert len({v for _, v in snapshot.values()}) == 1  # live: one map
    cfg = _config(tmp_path, topology, name="killed", **extra)
    killed = TrailsMDCore(cfg)
    walkers = [None] * 3
    for _ in range(restore_at + 1):
        walkers = killed.run_iteration(walkers)["walkers"]
    del killed
    _, _, _, raw_hist, _ = TrailsMDCore(cfg, resume=True).checkpoint_manager.load(restore_at)
    assert len({v.get("space_version") for v in raw_hist.values()}) > 1  # stale on disk

    resumed = TrailsMDCore(cfg, resume=True)
    with caplog.at_level(logging.INFO):
        resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    assert resumed.iteration == restore_at + 1
    assert any("re-projected history" in r.getMessage() for r in caplog.records)
    assert sorted(resumed.history) == sorted(snapshot)
    for k, (projection, version) in snapshot.items():
        assert resumed.history[k]["space_version"] == version, k
        np.testing.assert_allclose(resumed.history[k]["projection"], projection, err_msg=str(k))

    # The first resumed iteration is not a refit here, so it bins the restored
    # history as it is: its spawn choice must be the uninterrupted run's.
    assert (restore_at + 1) % retrain_freq != 0
    resumed.run_iteration([None] * 3)
    it = restore_at + 1
    assert list(resumed.history[it]["spawn_indices"]) == list(live.history[it]["spawn_indices"])
    rows = (resumed.outdir / "output.log").read_text().splitlines()
    live_rows = (live.outdir / "output.log").read_text().splitlines()
    occ = [ln.split("\t")[8] for ln in rows if ln[:1].isdigit()]
    live_occ = [ln.split("\t")[8] for ln in live_rows if ln[:1].isdigit()][: it + 1]
    assert occ == live_occ  # occupied_bins, derived from the history projections


def test_restore_without_stale_entries_does_not_reproject(tmp_path, topology, monkeypatch, caplog):
    from trails_md.core import TrailsMDCore

    cfg = _config(tmp_path, topology, retrain_freq=1, checkpoint_freq=1)
    _use_runner(monkeypatch, _runner(topology, [GMX_FRAMES] * 3))
    core = TrailsMDCore(cfg)
    walkers = [None] * 3
    for _ in range(1):
        walkers = core.run_iteration(walkers)["walkers"]
    resumed = TrailsMDCore(cfg, resume=True)
    with caplog.at_level(logging.INFO):
        resumed.restore_checkpoint(0)
    assert not any("re-projected history" in r.getMessage() for r in caplog.records)
