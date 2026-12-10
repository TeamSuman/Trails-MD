"""Tests for ``tools/compact_run.py`` (protein-only retention of finished runs).

The tool is destructive under ``--delete``, so most of these tests are about what it
must NOT delete: nothing whose content is not verifiably in ``compact/``.

The synthetic run mirrors the on-disk layout TRAILS-MD writes (``trails_md/core.py``):
``output.log`` with per-iteration rows (``spawn_indices`` = global frame indices into
the cumulative pool), ``iter_<k>/iteration_<k>_<i>.xtc`` plus sidecars, and
delta checkpoints written by the real ``CheckpointManager`` whose history carries the
core's own lineage records (``walker_parents`` / ``next_walker_parents``).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import compact_run

mda = pytest.importorskip("MDAnalysis")
from MDAnalysis.lib.formats.libmdaxdr import XTCFile  # noqa: E402

from trails_md.checkpoints.manager import (  # noqa: E402
    CheckpointManager,
    reconstruct_history,
)
from trails_md.paths import build_frame_records, frame_key  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
N_PROT, N_WAT = 30, 60
N_ATOMS = N_PROT + N_WAT

# Parents chosen for the default 3-iteration x 2-walker run:
# (iteration, walker) -> (parent iteration, parent walker, parent frame)
DEFAULT_PARENTS = {
    (1, 0): (0, 1, 2),
    (1, 1): (0, 0, 4),
    (2, 0): (0, 0, 1),  # reaches back into history (cumulative pool)
    (2, 1): (1, 1, 3),
}


# --------------------------------------------------------------------------- helpers
def write_topology(path: Path) -> Path:
    n_res = N_PROT // 3 + N_WAT // 3
    resindex = np.repeat(np.arange(n_res), 3)
    u = mda.Universe.empty(N_ATOMS, n_residues=n_res, atom_resindex=resindex, trajectory=True)
    u.add_TopologyAttr("name", ["N", "CA", "C"] * (N_PROT // 3) + ["OW", "HW1", "HW2"] * (N_WAT // 3))
    u.add_TopologyAttr("type", ["N", "C", "C"] * (N_PROT // 3) + ["O", "H", "H"] * (N_WAT // 3))
    u.add_TopologyAttr("resname", ["ALA"] * (N_PROT // 3) + ["SOL"] * (N_WAT // 3))
    u.add_TopologyAttr("resid", np.arange(1, n_res + 1))
    u.atoms.positions = np.random.default_rng(1).uniform(0, 30, (N_ATOMS, 3))
    u.dimensions = [30, 30, 30, 90, 90, 90]
    u.atoms.write(str(path))
    return path


def frame_coords(k: int, w: int, f: int) -> np.ndarray:
    rng = np.random.default_rng(1000 * k + 100 * w + f)
    return np.round(rng.uniform(0.0, 3.0, (N_ATOMS, 3)), 3).astype(np.float32)


def frame_box(k: int, f: int) -> np.ndarray:
    return np.diag([3.0 + 0.01 * k + 0.001 * f, 3.1, 3.2]).astype(np.float32)


def write_segment(path: Path, k: int, w: int, n: int) -> None:
    with XTCFile(str(path), "w") as fh:
        for f in range(n):
            fh.write(frame_coords(k, w, f), frame_box(k, f), f * 5000, f * 10.0)


def read_xtc(path: Path):
    with XTCFile(str(path)) as fh:
        n = len(fh.offsets)
        return [fh.read() for _ in range(n)]


def build_run(
    root: Path,
    frames=None,
    parents=None,
    checkpoints=(0, 1, 2),
    spawn_scheme: str = "uniform",
    sidecars: bool = True,
) -> tuple[Path, Path]:
    """Create a finished synthetic TRAILS-MD run; return (run_dir, topology).

    ``sidecars``: leave MDAnalysis' offset/lock files beside every XTC, as a 1.1.x
    run did (True), or none, as a 1.2 run does (False).
    """
    local = spawn_scheme == "we"  # WE spawn indices are local to the iteration
    frames = frames or [[5, 5], [5, 5], [5, 5]]
    parents = DEFAULT_PARENTS if parents is None else parents
    run = root / "run"
    run.mkdir(parents=True)
    top = write_topology(root / "top.pdb")
    n_iter = len(frames)

    # Global offset of (k, w) in the cumulative pool of iterations 0..K.
    offsets: dict[tuple[int, int], int] = {}
    total = 0
    for k in range(n_iter):
        for w, n in enumerate(frames[k]):
            offsets[(k, w)] = total
            total += n

    history: dict = {}
    mgr = CheckpointManager(str(run / "checkpoints"))
    header = [
        "# Trails-MD run log",
        f"# outdir={run}",
        "# md_engine=gromacs",
        "# space_mode=physical",
        f"# spawn_scheme={spawn_scheme}",
        "# walker=2",
        "iteration\trunner_s\tanalysis_s\ttotal_s\tsuccessful_walkers\tfailed_walkers\t"
        "frames_this_iteration\tcumulative_frames\toccupied_bins\ttotal_bins\t"
        "exploration_fraction\tspawn_indices\tcvs_file\ttrajectory_dir\tcheckpoint_dir\tn_failed",
    ]
    rows = []
    cumulative = 0
    for k in range(n_iter):
        d = run / f"iter_{k}"
        d.mkdir()
        trajs = []
        for w, n in enumerate(frames[k]):
            p = d / f"iteration_{k}_{w}.xtc"
            write_segment(p, k, w, n)
            Path(f"{p}.gpu.json").write_text("{}")
            np.savez(f"{p}.endstate.npz", x=np.zeros(3))
            trajs.append(str(p))
        n_k = sum(frames[k])
        cumulative += n_k
        np.savez_compressed(d / "cvs.npz", cvs=np.zeros((n_k, 2)))
        np.savez_compressed(d / "features.npz", features=np.zeros((n_k, 4)))
        walker_parents = [
            frame_key(*parents[(k, w)]) if (k, w) in parents else None
            for w in range(len(frames[k]))
        ]
        records = build_frame_records(
            iteration=k,
            trajectories=trajs,
            points=np.zeros((n_k, 2)),
            walker_parents=walker_parents,
        )
        # A 1.1.x run left MDAnalysis' hidden .iteration_k_i.xtc_offsets.npz / .lock
        # sidecars beside every XTC. 1.2.0 writes none, but compact_run must still
        # handle runs that have them: open each XTC with MDAnalysis' own reader.
        from MDAnalysis.coordinates.XTC import XTCReader

        for p in trajs:
            if sidecars:
                XTCReader(p).close()
        if k + 1 < n_iter:
            nxt = [parents[(k + 1, w)] for w in range(len(frames[k + 1]))]
            base = offsets[(k, 0)] if local else 0
            spawn = [offsets[(pk, pw)] - base + pf for pk, pw, pf in nxt]
            next_parents = [frame_key(*p) for p in nxt]
        else:
            local_idx = [0, 3]
            base = 0 if local else offsets[(k, 0)]
            spawn = [base + i for i in local_idx]
            next_parents = [records[i]["key"] for i in local_idx]
        history[k] = {
            "projection": np.zeros((n_k, 2)),
            "spawning_scheme": spawn_scheme,
            "trajectories": trajs,
            "spawn_indices": spawn,
            "frames": records,
            "walker_parents": walker_parents,
            "next_walker_parents": next_parents,
        }
        if k in checkpoints:
            mgr.save(iteration=k, space_model=None, scaler=None, bin_state={}, history=dict(history))
        rows.append(
            "\t".join(
                str(v)
                for v in [
                    k, "1.0", "0.1", "1.1", len(frames[k]), 0, n_k, cumulative, 3, 10, "0.3",
                    json.dumps(spawn), d / "cvs.npz", d, run / "checkpoints" / f"iter_{k}", 0,
                ]
            )
        )
    (run / "output.log").write_text("\n".join(header + rows) + "\n")
    return run, top


def run_tool(run: Path, top: Path, *extra: str) -> int:
    return compact_run.main([str(run), "--tpr", str(top), *extra])


def source_files(run: Path) -> dict[str, bytes]:
    """Every file under iter_* (incl. hidden sidecars) and checkpoints/, with content."""
    out = {}
    for sub in sorted(run.iterdir()):
        if sub.name.startswith("iter_") or sub.name == "checkpoints":
            for p in sorted(sub.rglob("*")):
                if p.is_file():
                    out[str(p.relative_to(run))] = p.read_bytes()
    return out


def read_segments(run: Path) -> list[dict[str, str]]:
    lines = (run / "compact" / "segments.tsv").read_text().splitlines()
    cols = lines[0].split("\t")
    return [dict(zip(cols, line.split("\t"), strict=True)) for line in lines[1:]]


def assert_compact_matches_sources(run: Path, frames) -> None:
    """Every frame (not just the sampled ones) of the compact output equals the source."""
    segs = read_segments(run)
    merged_cache: dict[str, list] = {}
    for row in segs:
        k, w = int(row["iteration"]), int(row["walker"])
        n, first = int(row["n_frames"]), int(row["first_frame_index"])
        assert n == frames[k][w]
        merged = merged_cache.setdefault(row["merged_file"], read_xtc(run / "compact" / row["merged_file"]))
        for f in range(n):
            m = merged[first + f]
            assert m.x.shape == (N_PROT, 3)
            np.testing.assert_allclose(m.x, frame_coords(k, w, f)[:N_PROT], atol=1e-3)
            np.testing.assert_allclose(m.box, frame_box(k, f), atol=1e-6)
            assert m.time == pytest.approx(f * 10.0)
            assert m.step == f * 5000


# --------------------------------------------------------------------------- tests
def test_merged_frame_counts_and_coords(tmp_path):
    frames = [[5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames)
    before = source_files(run)

    assert run_tool(run, top, "--merge", "2") == 0

    compact = run / "compact"
    assert (compact / "VERIFIED").exists()
    assert sorted(p.name for p in compact.glob("protein_iter_*.xtc")) == [
        "protein_iter_0-1.xtc",
        "protein_iter_2-2.xtc",
    ]
    assert len(read_xtc(compact / "protein_iter_0-1.xtc")) == 20
    assert len(read_xtc(compact / "protein_iter_2-2.xtc")) == 10
    assert_compact_matches_sources(run, frames)
    pdb = mda.Universe(str(compact / "protein.pdb"))
    assert pdb.atoms.n_atoms == N_PROT
    # Merged files are readable with protein.pdb as topology.
    u = mda.Universe(str(compact / "protein.pdb"), str(compact / "protein_iter_0-1.xtc"))
    assert len(u.trajectory) == 20
    # Without --delete nothing in the run is touched.
    assert source_files(run) == before


def test_segments_table_matches_lineage(tmp_path):
    run, top = build_run(tmp_path)
    assert run_tool(run, top, "--merge", "2") == 0
    segs = read_segments(run)
    assert list(segs[0]) == [
        "iteration", "walker", "parent_iteration", "parent_walker", "parent_frame",
        "n_frames", "merged_file", "first_frame_index",
    ]
    order = [(int(r["iteration"]), int(r["walker"])) for r in segs]
    assert order == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    firsts = [int(r["first_frame_index"]) for r in segs]
    assert firsts == [0, 5, 10, 15, 0, 5]
    for r in segs:
        key = (int(r["iteration"]), int(r["walker"]))
        got = (r["parent_iteration"], r["parent_walker"], r["parent_frame"])
        if key[0] == 0:
            assert got == ("NA", "NA", "NA")
        else:
            assert tuple(int(x) for x in got) == DEFAULT_PARENTS[key]


def test_lineage_from_output_log_when_checkpoint_does_not_cover(tmp_path):
    # Only iteration 0 is checkpointed: it covers walkers of iterations 0 and 1
    # (next_walker_parents); iteration 2's parents must come from output.log's
    # spawn_indices, which are validated against the checkpoint on iteration 1.
    run, top = build_run(tmp_path, checkpoints=(0,))
    assert run_tool(run, top) == 0
    for r in read_segments(run):
        key = (int(r["iteration"]), int(r["walker"]))
        if key[0] > 0:
            got = tuple(int(r[c]) for c in ("parent_iteration", "parent_walker", "parent_frame"))
            assert got == DEFAULT_PARENTS[key]
    manifest = json.loads((run / "compact" / "manifest.json").read_text())
    assert manifest["lineage_source"] == {"0": "none", "1": "checkpoint", "2": "output_log"}


def test_lineage_not_invented_without_cross_check(tmp_path):
    # No checkpoint at all: output.log decoding cannot be cross-validated, so the
    # tool must write NA rather than guess.
    run, top = build_run(tmp_path, checkpoints=())
    assert run_tool(run, top) == 0
    for r in read_segments(run):
        assert (r["parent_iteration"], r["parent_walker"], r["parent_frame"]) == ("NA", "NA", "NA")


def test_unequal_segment_lengths(tmp_path):
    frames = [[5, 7], [3, 6], [4, 2]]
    parents = {(1, 0): (0, 1, 6), (1, 1): (0, 0, 0), (2, 0): (1, 1, 5), (2, 1): (0, 1, 3)}
    run, top = build_run(tmp_path, frames, parents)
    assert run_tool(run, top, "--merge", "2") == 0
    segs = read_segments(run)
    assert [int(r["n_frames"]) for r in segs] == [5, 7, 3, 6, 4, 2]
    assert [int(r["first_frame_index"]) for r in segs] == [0, 5, 12, 15, 0, 4]
    assert_compact_matches_sources(run, frames)
    for r in segs:
        key = (int(r["iteration"]), int(r["walker"]))
        if key in parents:
            assert tuple(int(r[c]) for c in ("parent_iteration", "parent_walker", "parent_frame")) == parents[key]


def test_no_delete_without_verified(tmp_path):
    run, top = build_run(tmp_path)
    assert run_tool(run, top) == 0
    merged = run / "compact" / "protein_iter_0-2.xtc"
    data = bytearray(merged.read_bytes())
    data[len(data) // 2] ^= 0xFF  # corrupt one byte in the middle of the merged file
    merged.write_bytes(bytes(data))
    before = source_files(run)

    assert run_tool(run, top, "--delete") != 0
    assert source_files(run) == before
    assert not (run / "compact" / "VERIFIED").exists()


def test_no_delete_when_merge_writes_wrong_coordinates(tmp_path, monkeypatch, capsys):
    # The copy is wrong but self-consistent (checksum taken of the wrong data, as a
    # mis-read of the source would be): only the comparison against the source,
    # re-read independently during verification, can catch it.
    run, top = build_run(tmp_path)
    before = source_files(run)
    real = compact_run._frame_digest
    seen = {"n": 0}

    def misread(h, xyz, frame):
        if frame.x.shape[0] == N_ATOMS:  # building (source frame), not verifying
            if seen["n"] == 12:  # iteration 1, walker 0, frame 2 = its middle frame
                xyz += 0.01  # in place: the same array is then written
            seen["n"] += 1
        real(h, xyz, frame)

    monkeypatch.setattr(compact_run, "_frame_digest", misread)
    assert run_tool(run, top, "--delete") != 0
    assert "coordinates differ" in capsys.readouterr().err
    assert source_files(run) == before
    assert not (run / "compact" / "VERIFIED").exists()


def test_delete_keeps_last_iteration_and_checkpoints(tmp_path):
    frames = [[5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames)
    # A GROMACS quarantine folder must survive: it is not a verified segment.
    (run / "iter_1" / "failed_walker_7").mkdir()
    (run / "iter_1" / "failed_walker_7" / "iteration_1_7.xtc").write_bytes(b"junk")
    last_before = {p.name: p.read_bytes() for p in (run / "iter_2").iterdir() if p.is_file()}

    assert run_tool(run, top, "--delete") == 0
    for k in (0, 1):
        names = sorted(p.name for p in (run / f"iter_{k}").iterdir())
        endstates = [f"iteration_{k}_{w}.xtc.endstate.npz" for w in (0, 1)]
        assert names == sorted(
            ["cvs.npz", "features.npz", *endstates] + (["failed_walker_7"] if k == 1 else [])
        )
    # Endstates hold full-system positions + velocities not in compact/: never deleted.
    assert (run / "iter_0" / "iteration_0_0.xtc.endstate.npz").exists()
    assert (run / "iter_1" / "failed_walker_7" / "iteration_1_7.xtc").exists()
    # Last iteration untouched, sidecars included.
    assert {p.name: p.read_bytes() for p in (run / "iter_2").iterdir() if p.is_file()} == last_before
    assert any(n.endswith("_offsets.npz") for n in last_before)
    # Last two complete checkpoints kept; the pruned one's history delta is moved to
    # history_archive/ (1.2.0; 1.1 rewrote the oldest kept one self-contained).
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == [
        "history_archive",
        "iter_1",
        "iter_2",
    ]
    assert set(reconstruct_history(run / "checkpoints", 2)) == {0, 1, 2}
    assert (run / "compact" / "VERIFIED").exists()
    assert_compact_matches_sources(run, frames)


def test_delete_on_run_without_offset_sidecars(tmp_path):
    """A 1.2 run has no MDAnalysis offset/lock files; compact --delete still works."""
    frames = [[5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames, sidecars=False)
    hidden = [p for p in run.rglob(".*_offsets.*")]
    assert hidden == []
    assert run_tool(run, top, "--delete") == 0
    for k in (0, 1):
        names = sorted(p.name for p in (run / f"iter_{k}").iterdir())
        endstates = [f"iteration_{k}_{w}.xtc.endstate.npz" for w in (0, 1)]
        assert names == sorted(["cvs.npz", "features.npz", *endstates])
    assert sorted(p.name for p in (run / "iter_2").glob("iteration_2_*.xtc")) == [
        "iteration_2_0.xtc",
        "iteration_2_1.xtc",
    ]
    assert list(run.rglob(".*_offsets.*")) == []
    assert (run / "compact" / "VERIFIED").exists()
    assert_compact_matches_sources(run, frames)


def test_rerun_is_noop(tmp_path):
    run, top = build_run(tmp_path)
    assert run_tool(run, top, "--delete") == 0
    snap = {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in (run / "compact").iterdir()
        if p.is_file() and not p.name.startswith(".")
    }
    src = source_files(run)
    assert run_tool(run, top, "--delete") == 0
    assert run_tool(run, top) == 0
    assert {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in (run / "compact").iterdir()
        if p.is_file() and not p.name.startswith(".")
    } == snap
    assert source_files(run) == src


def test_bank_frames_written_full_system(tmp_path):
    run, top = build_run(tmp_path)
    bank = tmp_path / "bank.tsv"
    rows = [(0, 1, 3), (2, 0, 4), (1, 0, 0)]
    bank.write_text("iteration\twalker\tframe\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in rows))
    assert run_tool(run, top, "--bank-frames", str(bank), "--delete") == 0
    out = read_xtc(run / "compact" / "bank_full.xtc")
    assert len(out) == len(rows)
    for fr, (k, w, f) in zip(out, rows, strict=True):
        assert fr.x.shape == (N_ATOMS, 3)
        np.testing.assert_allclose(fr.x, frame_coords(k, w, f), atol=1e-3)
        np.testing.assert_allclose(fr.box, frame_box(k, f), atol=1e-6)
    assert (run / "compact" / "bank_frames.tsv").read_text() == bank.read_text()
    # Bank survives (and is re-verified by checksum) on a rerun without --bank-frames.
    assert run_tool(run, top, "--delete") == 0
    # A different bank whose sources are gone cannot be built -> failure, no deletion.
    bank.write_text("iteration\twalker\tframe\n0\t0\t1\n")
    src = source_files(run)
    assert run_tool(run, top, "--bank-frames", str(bank), "--delete") != 0
    assert source_files(run) == src


def test_interrupted_run_then_rerun(tmp_path, monkeypatch):
    frames = [[5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames)
    before = source_files(run)

    def crash(*a, **k):
        raise KeyboardInterrupt("simulated crash after merging, before VERIFIED")

    monkeypatch.setattr(compact_run, "_verify_group", crash)
    with pytest.raises(KeyboardInterrupt):
        run_tool(run, top, "--delete", "--merge", "2")
    assert list((run / "compact").glob("protein_iter_*.xtc"))  # merge happened
    assert not (run / "compact" / "VERIFIED").exists()
    assert source_files(run) == before  # nothing deleted

    monkeypatch.undo()
    assert run_tool(run, top, "--delete", "--merge", "2") == 0
    assert (run / "compact" / "VERIFIED").exists()
    assert not (run / "iter_0" / "iteration_0_0.xtc").exists()
    assert (run / "iter_2" / "iteration_2_0.xtc").exists()
    assert_compact_matches_sources(run, frames)
    assert run_tool(run, top, "--delete", "--merge", "2") == 0


def test_interrupted_delete_then_rerun(tmp_path, monkeypatch):
    run, top = build_run(tmp_path)
    real_unlink = compact_run._unlink
    calls = {"n": 0}

    def flaky(path):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("crash mid-delete")
        real_unlink(path)

    monkeypatch.setattr(compact_run, "_unlink", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_tool(run, top, "--delete")
    monkeypatch.undo()
    assert run_tool(run, top, "--delete") == 0
    assert sorted(p.name for p in (run / "iter_0").iterdir()) == [
        "cvs.npz", "features.npz",
        "iteration_0_0.xtc.endstate.npz", "iteration_0_1.xtc.endstate.npz",
    ]
    assert_compact_matches_sources(run, [[5, 5], [5, 5], [5, 5]])


@pytest.mark.parametrize("damage", ["missing", "truncated", "frame_boundary"])
def test_missing_source_segment_fails_without_delete(tmp_path, damage, capsys):
    run, top = build_run(tmp_path)
    victim = run / "iter_1" / "iteration_1_1.xtc"
    if damage == "missing":
        victim.unlink()
    elif damage == "truncated":
        data = victim.read_bytes()
        victim.write_bytes(data[: len(data) - 200])
    else:
        # A clean cut after 4 complete frames: decodes fine, only the frame count
        # recorded in output.log can expose it.
        write_segment(victim, 1, 1, 4)
    before = source_files(run)
    assert run_tool(run, top, "--delete") != 0
    err = capsys.readouterr().err
    if damage == "missing":
        assert "missing source segment" in err
    if damage == "frame_boundary":
        assert "output.log records" in err
    assert source_files(run) == before
    assert not (run / "compact" / "VERIFIED").exists()


def test_source_rewritten_after_partial_delete_is_refused(tmp_path, capsys):
    # Iteration 2 is protected (kept), but it shares a merged file with deleted
    # iterations; if it is rewritten later the stale compact copy cannot be rebuilt.
    run, top = build_run(tmp_path)
    assert run_tool(run, top, "--delete") == 0
    write_segment(run / "iter_2" / "iteration_2_0.xtc", 9, 0, 5)
    assert run_tool(run, top, "--delete") != 0
    assert "cannot be rebuilt" in capsys.readouterr().err
    assert not (run / "compact" / "VERIFIED").exists()
    assert (run / "iter_2" / "iteration_2_0.xtc").exists()


def test_cli_smoke(tmp_path):
    run, top = build_run(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / "compact_run.py"), str(run), "--tpr", str(top)],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert proc.returncode == 0, proc.stderr
    assert "segments" in proc.stdout and "bytes" in proc.stdout


def test_source_rewritten_without_delete_is_rebuilt(tmp_path):
    # All sources still present: a rewritten segment (e.g. an iteration re-run on
    # resume) is simply recompacted.
    frames = [[5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames)
    assert run_tool(run, top) == 0
    write_segment(run / "iter_2" / "iteration_2_0.xtc", 2, 0, 5)  # same content, new mtime
    os.utime(run / "iter_2" / "iteration_2_0.xtc", ns=(1, 1))
    assert run_tool(run, top, "--delete") == 0
    assert_compact_matches_sources(run, frames)


def test_source_changed_between_verification_and_delete(tmp_path, monkeypatch, capsys):
    run, top = build_run(tmp_path)
    victim = run / "iter_0" / "iteration_0_1.xtc"
    real = compact_run._source_bytes

    def tamper(run_dir):  # runs after VERIFIED is written, before the deletion
        os.utime(victim, ns=(5, 5))
        return real(run_dir)

    monkeypatch.setattr(compact_run, "_source_bytes", tamper)
    before = {k: v for k, v in source_files(run).items()}
    assert run_tool(run, top, "--delete") != 0
    assert "changed since verification" in capsys.readouterr().err
    assert source_files(run) == before


def test_lineage_from_output_log_weighted_ensemble(tmp_path):
    parents = {(1, 0): (0, 1, 2), (1, 1): (0, 0, 4), (2, 0): (1, 0, 1), (2, 1): (1, 1, 3)}
    run, top = build_run(tmp_path, parents=parents, checkpoints=(0,), spawn_scheme="we")
    assert run_tool(run, top) == 0
    for r in read_segments(run):
        key = (int(r["iteration"]), int(r["walker"]))
        if key[0] > 0:
            got = tuple(int(r[c]) for c in ("parent_iteration", "parent_walker", "parent_frame"))
            assert got == parents[key]


def extend_run(run: Path, k: int, frames=(5, 5)) -> None:
    """Append a completed iteration k (files + output.log row) to a synthetic run."""
    d = run / f"iter_{k}"
    d.mkdir()
    for w, n in enumerate(frames):
        write_segment(d / f"iteration_{k}_{w}.xtc", k, w, n)
    prev_rows = [ln for ln in (run / "output.log").read_text().splitlines() if ln[:1].isdigit()]
    cumulative = int(prev_rows[-1].split("\t")[7]) + sum(frames)
    row = [k, "1", "0", "1", len(frames), 0, sum(frames), cumulative, 3, 10, "0.3",
           json.dumps([0, 1]), d / "cvs.npz", d, "NA", 0]
    with (run / "output.log").open("a") as fh:
        fh.write("\t".join(str(v) for v in row) + "\n")


def test_extended_run_crash_invalidates_verified(tmp_path, monkeypatch):
    frames = [[5, 5], [5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames[:3])
    assert run_tool(run, top) == 0
    assert (run / "compact" / "VERIFIED").exists()
    extend_run(run, 3)

    def crash(*a, **k):
        raise KeyboardInterrupt("crash while recompacting an extended run")

    monkeypatch.setattr(compact_run, "_verify_group", crash)
    with pytest.raises(KeyboardInterrupt):
        run_tool(run, top, "--delete")
    # compact/ now holds an unverified new file: the old VERIFIED must not vouch for it.
    assert not (run / "compact" / "VERIFIED").exists()
    assert (run / "iter_0" / "iteration_0_0.xtc").exists()
    monkeypatch.undo()
    assert run_tool(run, top, "--delete") == 0
    assert sorted(p.name for p in (run / "compact").glob("protein_iter_*.xtc")) == [
        "protein_iter_0-2.xtc", "protein_iter_3-3.xtc"]
    assert not (run / "iter_2" / "iteration_2_0.xtc").exists()  # no longer the last
    assert (run / "iter_3" / "iteration_3_0.xtc").exists()
    assert_compact_matches_sources(run, frames)


def test_no_delete_when_a_non_sampled_frame_is_wrong(tmp_path, monkeypatch):
    # Frame 11 = iteration 1, walker 0, frame 1: not first/middle/last of its
    # segment, so the sampled source comparison cannot see it. The per-frame
    # checksum taken while copying must.
    run, top = build_run(tmp_path)
    before = source_files(run)
    real = compact_run._write_frame

    def bad_write(fh, frame, xyz, n_written):
        if n_written == 11:
            xyz = xyz + 0.01
        real(fh, frame, xyz, n_written)

    monkeypatch.setattr(compact_run, "_write_frame", bad_write)
    assert run_tool(run, top, "--delete") != 0
    assert source_files(run) == before
    assert not (run / "compact" / "VERIFIED").exists()


# ------------------------------------------------------------- fix round 1 tests
def test_delete_refused_on_possibly_live_run(tmp_path, capsys):
    run, top = build_run(tmp_path)
    (run / "iter_3").mkdir()  # in-flight iteration: no output.log row yet
    write_segment(run / "iter_3" / "iteration_3_0.xtc", 3, 0, 2)
    before = source_files(run)
    assert run_tool(run, top, "--delete") == 1
    assert "--allow-incomplete" in capsys.readouterr().err
    assert source_files(run) == before
    assert not (run / "COMPACTED").exists()
    assert (run / "compact" / "VERIFIED").exists()  # compaction itself is fine

    assert run_tool(run, top, "--delete", "--allow-incomplete") == 0
    assert not (run / "iter_1" / "iteration_1_0.xtc").exists()
    # Both the highest logged iteration and the in-flight one are protected.
    assert (run / "iter_2" / "iteration_2_0.xtc").exists()
    assert (run / "iter_3" / "iteration_3_0.xtc").exists()


def test_symlinked_iter_dir_refuses_delete(tmp_path):
    run, top = build_run(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (run / "iter_0").rename(outside / "iter_0")
    (run / "iter_0").symlink_to(outside / "iter_0", target_is_directory=True)
    outside_before = {p.name: p.read_bytes() for p in (outside / "iter_0").iterdir()}
    run_before = source_files(run)

    assert run_tool(run, top) == 0  # read-only compaction may follow the link
    assert run_tool(run, top, "--delete") == 1
    assert {p.name: p.read_bytes() for p in (outside / "iter_0").iterdir()} == outside_before
    assert source_files(run) == run_before  # whole delete refused, not just iter_0
    assert not (run / "COMPACTED").exists()


def test_symlinked_segment_file_refuses_delete(tmp_path):
    run, top = build_run(tmp_path)
    outside = tmp_path / "elsewhere.xtc"
    victim = run / "iter_1" / "iteration_1_0.xtc"
    victim.rename(outside)
    victim.symlink_to(outside)
    assert run_tool(run, top, "--delete") == 1
    assert outside.exists() and victim.is_symlink()
    assert (run / "iter_0" / "iteration_0_0.xtc").exists()


def test_compacted_marker_written_before_unlink(tmp_path, monkeypatch):
    run, top = build_run(tmp_path)
    seen = []
    real = compact_run._unlink

    def spy(path):
        seen.append((run / "COMPACTED").exists())
        real(path)

    monkeypatch.setattr(compact_run, "_unlink", spy)
    assert run_tool(run, top) == 0
    assert not (run / "COMPACTED").exists()  # nothing deleted -> no marker
    assert run_tool(run, top, "--delete") == 0
    assert seen and all(seen)
    marker = json.loads((run / "COMPACTED").read_text())
    assert marker["iterations_deleted"] == [0, 1]
    assert marker["compact_dir"] == str(run / "compact")
    assert "compacted_at" in marker and "tool_commit" in marker
    mtime = (run / "COMPACTED").stat().st_mtime_ns
    assert run_tool(run, top, "--delete") == 0  # no-op rerun leaves the marker alone
    assert (run / "COMPACTED").stat().st_mtime_ns == mtime


def test_any_exception_clears_verified(tmp_path, monkeypatch):
    run, top = build_run(tmp_path)
    assert run_tool(run, top) == 0

    def boom(*a, **k):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(compact_run, "derive_lineage", boom)
    with pytest.raises(RuntimeError):
        run_tool(run, top)
    assert not (run / "compact" / "VERIFIED").exists()


def test_rebuild_of_unlogged_iteration_is_a_compact_error(tmp_path, capsys):
    run, top = build_run(tmp_path)
    assert run_tool(run, top) == 0
    log_path = run / "output.log"
    lines = log_path.read_text().splitlines()
    log_path.write_text("\n".join(ln for ln in lines if not ln.startswith("2\t")) + "\n")
    os.utime(run / "iter_2" / "iteration_2_0.xtc", ns=(7, 7))  # forces a rebuild
    assert run_tool(run, top) == 1
    assert "no output.log row" in capsys.readouterr().err


def test_usage_errors_exit_2(tmp_path):
    run, top = build_run(tmp_path)
    with pytest.raises(SystemExit) as e:
        run_tool(run, top, "--merge", "0")
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        compact_run.main([str(tmp_path / "nope"), "--tpr", str(top)])
    assert e.value.code == 2


def _core_config(outdir):
    return {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density"},
        "outdir": str(outdir),
    }


def test_core_refuses_to_resume_compacted_run(tmp_path, monkeypatch):
    from trails_md import cli
    from trails_md.core import TrailsMDCore

    (tmp_path / "iter_0").mkdir()
    (tmp_path / "COMPACTED").write_text("{}")
    core = TrailsMDCore(_core_config(tmp_path), resume=True)
    with pytest.raises(RuntimeError, match="compacted"):
        core.restore_checkpoint(0)

    def unreachable(self):
        raise AssertionError("preflight must not run for a compacted resume")

    monkeypatch.setattr(TrailsMDCore, "validate_preflight", unreachable)
    for resume in ("latest", 0):
        with pytest.raises(RuntimeError, match="compacted"):
            cli.run(_core_config(tmp_path), iterations=1, resume=resume)


def test_check_config_still_works_on_compacted_run(tmp_path, monkeypatch):
    from trails_md import cli
    from trails_md.core import TrailsMDCore

    (tmp_path / "iter_0").mkdir()
    (tmp_path / "COMPACTED").write_text("{}")
    monkeypatch.setattr(TrailsMDCore, "validate_preflight", lambda self: None)
    assert cli.check_config(_core_config(tmp_path)) == tmp_path


# ------------------------------------------------------- 1.2.0 item 3.8 (Task 11)
def test_manifest_sha_checked(tmp_path, capsys):
    """VERIFIED vouches for one manifest: a manifest changed afterwards is refused,
    by every later invocation (VERIFIED kept), and nothing is deleted."""
    run, top = build_run(tmp_path)
    assert run_tool(run, top) == 0
    manifest = run / "compact" / "manifest.json"
    verified = run / "compact" / "VERIFIED"
    want = json.loads(verified.read_text())["manifest_sha256"]
    import hashlib

    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == want
    # A change verification alone would not notice (lineage is metadata).
    m = json.loads(manifest.read_text())
    m["lineage"]["1:0"] = [0, 0, 0]
    manifest.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    before = source_files(run)
    verified_before = verified.read_bytes()
    for extra in ((), ("--delete",)):
        assert run_tool(run, top, *extra) == 1
        err = capsys.readouterr().err
        assert "manifest_sha256" in err and "Nothing was deleted" in err
        assert verified.read_bytes() == verified_before
    assert source_files(run) == before
    assert not (run / "COMPACTED").exists()
    # VERIFIED without a readable manifest_sha256 is refused as well.
    verified.write_text("{}\n")
    assert run_tool(run, top) == 1
    assert "manifest_sha256" in capsys.readouterr().err


def test_symlink_refusal_keeps_verified(tmp_path, capsys):
    """A refused --delete (unsafe target) says nothing against compact/: VERIFIED
    stays, byte for byte, and nothing is deleted."""
    run, top = build_run(tmp_path)
    assert run_tool(run, top) == 0
    verified = run / "compact" / "VERIFIED"
    content = verified.read_bytes()
    outside = tmp_path / "elsewhere.xtc"
    victim = run / "iter_1" / "iteration_1_0.xtc"
    victim.rename(outside)
    victim.symlink_to(outside)
    before = source_files(run)
    assert run_tool(run, top, "--delete") == 1
    assert "symlink" in capsys.readouterr().err
    assert verified.read_bytes() == content
    assert source_files(run) == before and outside.exists()
    assert not (run / "COMPACTED").exists()


def test_delete_idempotent_message(tmp_path, capsys):
    """After a successful --delete there is nothing left to delete: a second --delete
    says so and exits 0, also when an in-flight iteration dir would otherwise make it
    refuse (the case that printed a misleading 'refused' before 1.2.0)."""
    run, top = build_run(tmp_path)
    (run / "iter_3").mkdir()  # in-flight iteration: no output.log row
    write_segment(run / "iter_3" / "iteration_3_0.xtc", 3, 0, 2)
    assert run_tool(run, top, "--delete", "--allow-incomplete") == 0
    capsys.readouterr()
    ckpt_before = sorted(p.name for p in (run / "checkpoints").iterdir())
    src_before = source_files(run)

    assert run_tool(run, top, "--delete") == 0
    out = capsys.readouterr()
    assert "nothing left to delete" in out.out
    assert "checkpoints not pruned" in out.out
    assert "refused" not in out.err and "ERROR" not in out.err
    assert source_files(run) == src_before
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == ckpt_before

    # Once the iteration is finished (logged), the same message without that note.
    shutil.rmtree(run / "iter_3")
    assert run_tool(run, top, "--delete") == 0
    out = capsys.readouterr()
    assert "nothing left to delete" in out.out and "not pruned" not in out.out
    assert "ERROR" not in out.err


def _mark_failed_walker(run: Path, k: int, w: int, n_frames: int | None) -> None:
    """Make iteration ``k`` record one failed walker ``w`` (output.log failed_walkers);
    ``n_frames`` leaves a partial trajectory of the failed walker (None: none)."""
    if n_frames is not None:
        write_segment(run / f"iter_{k}" / f"iteration_{k}_{w}.xtc", k, w, n_frames)
    Path(run / f"iter_{k}" / f"iteration_{k}_{w}.xtc.gpu.json").write_text("{}")
    log_path = run / "output.log"
    lines = log_path.read_text().splitlines()
    cols = next(ln.split("\t") for ln in lines if ln.startswith("iteration\t"))
    out = []
    for ln in lines:
        cells = ln.split("\t")
        if ln[:1].isdigit() and int(cells[0]) == k:
            cells[cols.index("failed_walkers")] = "1"
        out.append("\t".join(cells))
    log_path.write_text("\n".join(out) + "\n")


@pytest.mark.parametrize("leftover", [None, 3], ids=["file_removed", "partial_file"])
def test_failed_walker_run_compacts(tmp_path, leftover, caplog):
    """An OpenMM run with a failed walker compacts. OpenMM removes a failed walker's
    trajectory, but one whose minimised-restart recovery fails too leaves a partial
    file in iter_k/: the checkpoint's record of the kept segments tells it apart; it
    is neither compacted nor deleted."""
    frames = [[5, 5], [5, 5], [5, 5]]
    run, top = build_run(tmp_path, frames)
    _mark_failed_walker(run, 1, 2, leftover)
    with caplog.at_level("WARNING"):
        assert run_tool(run, top, "--delete") == 0
    assert_compact_matches_sources(run, frames)
    segs = {(int(r["iteration"]), int(r["walker"])) for r in read_segments(run)}
    assert segs == {(k, w) for k in range(3) for w in range(2)}
    assert not (run / "iter_1" / "iteration_1_0.xtc").exists()  # verified: deleted
    if leftover is not None:
        assert (run / "iter_1" / "iteration_1_2.xtc").exists()  # never deleted
        assert "not among the segments the core kept" in caplog.text
    assert run_tool(run, top) == 0  # and re-verifies


def test_failed_walker_partial_file_without_record_is_refused(tmp_path, capsys):
    """Without the checkpoint record (iteration 2 is after the last checkpoint here)
    a partial failed-walker file cannot be told apart: refused, nothing deleted."""
    run, top = build_run(tmp_path, checkpoints=(0, 1))
    _mark_failed_walker(run, 2, 2, 3)
    before = source_files(run)
    assert run_tool(run, top, "--delete") == 1
    assert "trajectory files" in capsys.readouterr().err
    assert source_files(run) == before


def _digest_1_1(xyz, frame):
    """The per-frame checksum of compact_run as of 1.1 (8b1046b)."""
    import hashlib

    h = hashlib.sha256()
    h.update(np.rint(np.asarray(xyz, dtype=np.float64) * frame.prec).astype("<i8").tobytes())
    h.update(np.asarray(frame.box, dtype="<f4").tobytes())
    h.update(np.asarray([frame.time], dtype="<f4").tobytes())
    h.update(np.asarray([frame.step, frame.prec], dtype="<f8").tobytes())
    return h.hexdigest()


def test_checksum_unchanged_above_nine_atoms(tmp_path):
    """Manifests written before 1.2.0 (real proteins: thousands of atoms) still
    verify: above 9 atoms the per-frame checksum is the 1.1 one, bit for bit."""
    import hashlib

    path = tmp_path / "s.xtc"
    write_segment(path, 0, 0, 3)
    for frame in read_xtc(path):
        assert frame.x.shape[0] > compact_run.XTC_UNCOMPRESSED_MAX_ATOMS
        for sel in (slice(None), slice(0, 10)):
            h = hashlib.sha256()
            compact_run._frame_digest(h, frame.x[sel], frame)
            assert h.hexdigest() == _digest_1_1(frame.x[sel], frame)


def test_checksum_of_tiny_selection_sees_coordinates(tmp_path):
    """At <= 9 atoms XTC stores float32 without a precision; the checksum must fold
    in the coordinates themselves, not the undefined prec read back."""
    import hashlib

    path = tmp_path / "s.xtc"
    write_segment(path, 0, 0, 2)
    a, b = read_xtc(path)
    small_a, small_b = a.x[:5], b.x[:5]
    h1, h2, h3 = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    compact_run._frame_digest(h1, small_a, a)
    compact_run._frame_digest(h2, small_a.copy(), a)
    bumped = small_a.copy()
    bumped[2, 1] += 1e-4  # far below any XTC grid a compressed file would use
    compact_run._frame_digest(h3, bumped, a)
    assert h1.hexdigest() == h2.hexdigest() != h3.hexdigest()


def test_1_1_fixture_full_compact_run(tmp_path, capsys):
    """The full tool on the checked-in 1.1 run dir (5-atom fake engine): compact,
    re-verify, then --delete on the copy; every step exits 0."""
    fixture = REPO / "tests" / "fixtures" / "run_1_1_0"
    root = tmp_path / "fx"
    shutil.copytree(fixture, root)
    run, top = root / "run", root / "top.pdb"
    rows = compact_run.read_output_log(run)[1]
    assert run_tool(run, top, "--merge", "2") == 0
    assert (run / "compact" / "VERIFIED").exists()
    segs = read_segments(run)
    assert sum(int(r["n_frames"]) for r in segs) == sum(
        int(r["frames_this_iteration"]) for r in rows.values()
    )
    # Every frame of the merged files equals its source, bit for bit (float32).
    merged_cache: dict[str, list] = {}
    for r in segs:
        k, w = int(r["iteration"]), int(r["walker"])
        src = read_xtc(run / f"iter_{k}" / f"iteration_{k}_{w}.xtc")
        merged = merged_cache.setdefault(
            r["merged_file"], read_xtc(run / "compact" / r["merged_file"])
        )
        first = int(r["first_frame_index"])
        assert len(src) == int(r["n_frames"])
        for j, sf in enumerate(src):
            np.testing.assert_array_equal(merged[first + j].x, sf.x)
    assert run_tool(run, top, "--merge", "2") == 0  # re-verification
    capsys.readouterr()
    assert run_tool(run, top, "--merge", "2", "--delete") == 0
    out = capsys.readouterr().out
    assert "deleted" in out
    last = max(rows)
    for k in rows:
        left = sorted(p.name for p in (run / f"iter_{k}").glob("iteration_*.xtc"))
        assert (left != []) == (k == last), (k, left)
    assert run_tool(run, top, "--merge", "2") == 0  # verifies with sources deleted
    assert run_tool(run, top, "--merge", "2", "--delete") == 0
    assert "nothing left to delete" in capsys.readouterr().out


def test_verified_state_durable_before_first_unlink(tmp_path, monkeypatch):
    """Item 4.4 (fsync paths): before the first source is unlinked, manifest.json
    and VERIFIED were fsynced, compact/ was fsynced (renames durable), and
    COMPACTED was fsynced and RUN_DIR fsynced after its rename."""
    if not os.path.exists("/proc/self/fd"):
        pytest.skip("needs /proc/self/fd to name fsynced files")
    run, top = build_run(tmp_path)
    events: list[tuple] = []
    real_fsync, real_unlink = os.fsync, compact_run._unlink

    def fsync(fd):
        events.append(("fsync", os.readlink(f"/proc/self/fd/{fd}")))
        return real_fsync(fd)

    def unlink(path):
        events.append(("unlink", str(path)))
        return real_unlink(path)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(compact_run, "_unlink", unlink)
    assert run_tool(run, top, "--delete") == 0
    first = next(i for i, e in enumerate(events) if e[0] == "unlink")
    synced = [e[1] for e in events[:first] if e[0] == "fsync"]
    comp = str(run / "compact")
    assert any(p.startswith(comp + "/.manifest.json.partial") for p in synced), synced
    assert any(p.startswith(comp + "/.VERIFIED.partial") for p in synced), synced
    assert comp in synced  # directory fsync after the renames
    assert str(run / ".COMPACTED.partial") in synced
    assert synced[-1] == str(run)  # RUN_DIR fsynced after COMPACTED's rename
