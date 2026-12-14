"""output.log / final-checkpoint consistency across resume.

Ported from the 1.2.0 fix "consistent output.log across resume, final checkpoint"
(original tests need deeptime/torch and 1.2.0-only features; these exercise the
same code paths directly).
"""

from __future__ import annotations

import types

import pytest

from trails_md.core import TrailsMDCore

HEADER = ["# trails-md output log", "iteration\truntime\tother"]


def _bare_core(tmp_path, **cfg):
    core = TrailsMDCore.__new__(TrailsMDCore)
    core.outdir = tmp_path
    core.output_log = tmp_path / "output.log"
    core.config = types.SimpleNamespace(**cfg)
    core.iteration = 0
    core._last_checkpoint_iteration = None
    return core


def _write_log(core, iterations):
    rows = [f"{i}\t1.0\t2.0" for i in iterations]
    core.output_log.write_text("\n".join([*HEADER, *rows]) + "\n", encoding="utf-8")


def _logged(core):
    return [
        int(ln.split("\t")[0])
        for ln in core.output_log.read_text().splitlines()
        if ln[:1].isdigit()
    ]


def test_truncate_drops_rows_newer_than_checkpoint(tmp_path):
    core = _bare_core(tmp_path)
    _write_log(core, range(6))
    core._truncate_output_log(3)
    assert _logged(core) == [0, 1, 2, 3]
    assert core.output_log.read_text().splitlines()[:2] == HEADER
    assert not (tmp_path / "output.log.tmp").exists()


def test_truncate_is_noop_when_log_ends_at_checkpoint(tmp_path):
    core = _bare_core(tmp_path)
    _write_log(core, range(4))
    before = core.output_log.read_text()
    core._truncate_output_log(3)
    assert core.output_log.read_text() == before


def test_truncate_missing_log_is_tolerated(tmp_path):
    _bare_core(tmp_path)._truncate_output_log(3)


def test_truncate_warns_when_checkpoint_row_missing(tmp_path, caplog):
    core = _bare_core(tmp_path)
    _write_log(core, [0, 1])
    with caplog.at_level("WARNING"):
        core._truncate_output_log(5)
    assert "no row for restored checkpoint iteration 5" in caplog.text
    assert _logged(core) == [0, 1]


@pytest.mark.parametrize("checkpointed, expect_na", [(True, False), (False, True)])
def test_log_row_names_checkpoint_by_intent(tmp_path, checkpointed, expect_na):
    """The row is written before the checkpoint, so it must not rely on the dir existing."""
    core = _bare_core(tmp_path)
    _write_log(core, [])
    core._append_iteration_log(
        iteration=2,
        runner_time=1.0,
        other_time=0.5,
        success=[True, True],
        points=[[0.0], [1.0]],
        occupied_bins=1,
        total_bins=4,
        cumulative_frames=2,
        spawn_indices=[0, 1],
        trajectories=[],
        checkpointed=checkpointed,
    )
    last = core.output_log.read_text().splitlines()[-1].split("\t")[-1]
    assert (last == "NA") is expect_na
    if not expect_na:
        assert last.endswith("checkpoints/iter_2")


def test_final_checkpoint_saved_when_last_iteration_not_checkpointed(tmp_path):
    core = _bare_core(tmp_path, checkpoint_freq=5)
    core.iteration = 8  # iterations 0..7 done, last periodic checkpoint was 5
    core._last_checkpoint_iteration = 5
    saved = []
    core._save_checkpoint = lambda it: saved.append(it)
    assert core.save_final_checkpoint() is True
    assert saved == [7]


def test_final_checkpoint_skipped_when_already_saved_disabled_or_empty(tmp_path):
    saved = []
    core = _bare_core(tmp_path, checkpoint_freq=5)
    core._save_checkpoint = lambda it: saved.append(it)
    core.iteration, core._last_checkpoint_iteration = 6, 5
    assert core.save_final_checkpoint() is False  # last == already checkpointed
    core.iteration = 0
    assert core.save_final_checkpoint() is False  # nothing completed
    core.config.checkpoint_freq = 0
    core.iteration = 8
    assert core.save_final_checkpoint() is False  # checkpointing disabled
    assert saved == []


def test_truncate_drops_torn_rows(tmp_path, caplog):
    """A row cut short by a kill (fewer fields / no newline) must not survive a resume."""
    core = _bare_core(tmp_path)
    core.output_log.write_text(
        "\n".join([*HEADER, "0\t1.0\t2.0", "1\t1.0\t2.0", "2\t1.0"]),  # no final newline
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        core._truncate_output_log(1)
    assert _logged(core) == [0, 1]
    assert "torn row" in caplog.text
    assert core.output_log.read_text().endswith("\n")


def test_truncate_drops_rows_with_extra_fields(tmp_path, caplog):
    """A row with MORE fields than the header (two writes glued together) is torn too."""
    core = _bare_core(tmp_path)
    core.output_log.write_text(
        "\n".join([*HEADER, "0\t1.0\t2.0", "1\t1.0\t2.0", "2\t1.0\t2.0\t3\t4"]) + "\n",
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        core._truncate_output_log(2)
    assert _logged(core) == [0, 1]
    assert "torn row" in caplog.text
