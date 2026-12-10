"""Per-phase timing columns of output.log (1.2.0 item 3.1).

Row k: launch_s + md_s == runner_s and extract_s + project_s + fit_s + spawn_s ==
analysis_s (so the six sum to total_s); checkpoint_s is the span between iteration
k-1's analysis end and iteration k's runner start (iteration k-1's checkpoint and
the bookkeeping around it), NA on the first row a process writes. Each phase here
is made to last at least DELAY seconds by a sleep injected into the code it covers,
so a phase that is not timed, timed into the wrong column or left out of the sum
fails the test.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from trails_md import logs

REPO = Path(__file__).resolve().parents[1]
DELAY = 0.25
SIX = ("launch_s", "md_s", "extract_s", "project_s", "fit_s", "spawn_s")


def _recorder():
    spec = importlib.util.spec_from_file_location(
        "record_golden_phase", REPO / "tools" / "record_golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(path: Path):
    lines = path.read_text().splitlines()
    header = next(ln.split("\t") for ln in lines if ln.startswith("iteration\t"))
    return header, [
        dict(zip(header, ln.split("\t"), strict=True)) for ln in lines if ln[:1].isdigit()
    ]


def _slow(monkeypatch, owner, name):
    real = getattr(owner, name)

    def slow(*args, **kwargs):
        time.sleep(DELAY)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, slow)


def test_phase_columns_sum_to_total(tmp_path, monkeypatch):
    pytest.importorskip("deeptime")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    import trails_md.core as core_mod
    from trails_md.checkpoints.manager import CheckpointManager
    from trails_md.core import TrailsMDCore
    from trails_md.execution.base import mark_md_start
    from trails_md.spaces import AdaptiveSpaceModel

    rg = _recorder()
    top = tmp_path / "top.pdb"
    rg.write_topology(top)
    fake = rg.fake_runner(top)

    def runner(*, walkers, outdir, iteration, **kw):
        time.sleep(DELAY)  # launch: worker start, imports, engine prepare
        for idx in range(len(walkers)):
            traj = Path(outdir) / f"iteration_{iteration}_{idx}.xtc"
            mark_md_start(SimpleNamespace(traj_out=str(traj), index=idx))
        time.sleep(DELAY)  # MD
        return fake(walkers=walkers, outdir=outdir, iteration=iteration, **kw)

    monkeypatch.setattr(core_mod, "run_iteration_parallel", runner)
    _slow(monkeypatch, TrailsMDCore, "_extract_adaptive_features")
    _slow(monkeypatch, AdaptiveSpaceModel, "fit")
    _slow(monkeypatch, AdaptiveSpaceModel, "project")
    _slow(monkeypatch, CheckpointManager, "save")

    cfg = rg.build_config("density_tica", top, tmp_path / "run")
    cfg["checkpoint_freq"] = 1
    core = TrailsMDCore(cfg)
    _slow(monkeypatch, core.spawner, "sample")
    walkers = [None] * rg.N_WALKERS
    first_runner_start = time.time()
    for _ in range(4):
        walkers = core.run_iteration(walkers)["walkers"]
    last_analysis_end = core._analysis_end_time

    header, rows = _rows(core.output_log)
    assert tuple(header) == logs.OUTPUT_LOG_COLUMNS
    assert header[-len(logs.PHASE_COLUMNS):] == list(logs.PHASE_COLUMNS)
    refits = {0, 2}  # retrain_freq 2
    covered = 0.0
    for row in rows:
        it = int(row["iteration"])
        six = [float(row[name]) for name in SIX]
        assert sum(six) == pytest.approx(float(row["total_s"]), abs=1e-3), row
        assert six[0] + six[1] == pytest.approx(float(row["runner_s"]), abs=1e-4)
        assert sum(six[2:]) == pytest.approx(float(row["analysis_s"]), abs=1e-4)
        for name in ("launch_s", "md_s", "extract_s", "project_s", "spawn_s"):
            assert float(row[name]) >= DELAY, (it, name, row[name])
        if it in refits:
            assert float(row["fit_s"]) >= DELAY, (it, row["fit_s"])
        assert float(row["launch_s"]) < 2 * DELAY  # the MD sleep is not launch
        covered += sum(six)
        if it == 0:
            assert row["checkpoint_s"] == "NA"  # first row of the process
        else:
            assert float(row["checkpoint_s"]) >= DELAY  # iteration it-1's checkpoint
            covered += float(row["checkpoint_s"])
    # No span of the run is left out: the rows cover the wall clock from the first
    # runner start to the last analysis end (only iteration 0's pre-MD checks,
    # before its runner starts, are outside any row).
    wall = last_analysis_end - first_runner_start
    assert 0.0 <= wall - covered < 1.0, (wall, covered)


def test_resumed_process_first_row_has_no_checkpoint_s(tmp_path, monkeypatch):
    pytest.importorskip("deeptime")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    rg = _recorder()
    top = tmp_path / "top.pdb"
    rg.write_topology(top)
    monkeypatch.setattr(core_mod, "run_iteration_parallel", rg.fake_runner(top))
    cfg = rg.build_config("density_pca", top, tmp_path / "run")
    core = TrailsMDCore(cfg)
    walkers = [None] * rg.N_WALKERS
    for _ in range(3):
        walkers = core.run_iteration(walkers)["walkers"]
    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(2)
    walkers = resumed.resume_walkers()
    for _ in range(2):
        walkers = resumed.run_iteration(walkers)["walkers"]
    _, rows = _rows(resumed.output_log)
    by_it = {int(r["iteration"]): r for r in rows}
    assert by_it[3]["checkpoint_s"] == "NA" and by_it[4]["checkpoint_s"] != "NA"
    # A runner that writes no MD start marks: launch unknown, MD is the runner span.
    assert all(r["launch_s"] == "NA" for r in rows)
    for r in rows:
        assert float(r["md_s"]) == pytest.approx(float(r["runner_s"]), abs=1e-5)


def test_earliest_md_start_ignores_stale_marks(tmp_path):
    from trails_md.execution.base import earliest_md_start, mark_md_start

    (tmp_path / ".md_start_0").write_text(repr(time.time() - 1000.0))  # earlier attempt
    (tmp_path / ".md_start_3").write_text("garbage")
    start = time.time()
    mark_md_start(SimpleNamespace(traj_out=str(tmp_path / "iteration_0_1.xtc"), index=1))
    mark_md_start(SimpleNamespace(traj_out=str(tmp_path / "iteration_0_2.xtc"), index=2))
    first = float((tmp_path / ".md_start_1").read_text())
    assert earliest_md_start(tmp_path, start) == first
    assert not list(tmp_path.glob(".md_start_*"))  # read once, then removed
    assert earliest_md_start(tmp_path, start) is None


def _cvs_run(tmp_path, n):
    import numpy as np

    run = tmp_path / "run"
    for it in range(n):
        d = run / f"iter_{it}"
        d.mkdir(parents=True)
        np.savez(d / "cvs.npz", cvs=np.full((5, 2), 0.1 * it))
    return run


@pytest.mark.parametrize("layout", ["1.1", "1.2"])
def test_log_cli_reads_1_1_and_1_2_logs(tmp_path, layout):
    run = _cvs_run(tmp_path, 3)
    columns = list(logs.OUTPUT_LOG_COLUMNS_1_1 if layout == "1.1" else logs.OUTPUT_LOG_COLUMNS)
    row0 = ["0"] + ["1"] * (len(columns) - 1)
    (run / "output.log").write_text(
        "# Trails-MD run log\n" + "\t".join(columns) + "\n" + "\t".join(row0) + "\n"
    )
    logs.write_exploration_log(
        run_dir=run, n_bins=[4, 4], min_values=[0.0, 0.0], max_values=[1.0, 1.0], append=True
    )
    header, rows = _rows(run / "output.log")
    assert header == columns
    assert [r["iteration"] for r in rows] == ["0", "1", "2"]  # 0 not written twice
    assert rows[2]["cumulative_frames"] == "15"
    if layout == "1.2":
        assert all(rows[2][name] == "NA" for name in logs.PHASE_COLUMNS)

    fresh = tmp_path / "fresh.log"
    logs.write_exploration_log(
        run_dir=run, output=fresh, n_bins=[4, 4], min_values=[0.0, 0.0], max_values=[1.0, 1.0]
    )
    header, rows = _rows(fresh)
    assert tuple(header) == logs.OUTPUT_LOG_COLUMNS and len(rows) == 3


def test_log_cli_append_after_torn_row(tmp_path, caplog):
    """A last row cut short by a kill (no newline) is moved aside (a copy is kept
    next to the log, WARNING) before appending, instead of having the first
    appended row glued onto it."""
    import logging

    run = _cvs_run(tmp_path, 3)
    columns = list(logs.OUTPUT_LOG_COLUMNS)
    row0 = ["0"] + ["1"] * (len(columns) - 1)
    torn = "1\t2.5\t0.3"
    (run / "output.log").write_text(
        "# Trails-MD run log\n" + "\t".join(columns) + "\n" + "\t".join(row0) + "\n" + torn
    )
    with caplog.at_level(logging.WARNING):
        logs.write_exploration_log(
            run_dir=run, n_bins=[4, 4], min_values=[0.0, 0.0], max_values=[1.0, 1.0],
            append=True,
        )
    text = (run / "output.log").read_text()
    data = [ln for ln in text.splitlines() if ln[:1].isdigit()]
    assert all(len(ln.split("\t")) == len(columns) for ln in data), data
    header, rows = _rows(run / "output.log")
    assert header == columns
    assert [r["iteration"] for r in rows] == ["0", "1", "2"]
    kept = sorted(run.glob("output.log.torn_*"))
    assert len(kept) == 1 and kept[0].read_text() == torn
    assert any(
        r.levelno == logging.WARNING and kept[0].name in r.getMessage() for r in caplog.records
    )
