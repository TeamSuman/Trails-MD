"""Resumed == uninterrupted, per adaptive arm (1.2.0 item 4.1), and the kill and
resume points of item 4.4.

Every arm runs the golden recorder's fake engine (``tools/record_golden.py``: five
C-alpha atoms, ragged frame counts 21/13/20/17, two failed walkers, feature-memory
pruning from iteration 5 on, checkpoints every 2 iterations) with tiny models, in a
fresh interpreter with every thread pool pinned to 1 and ``PYTHONHASHSEED=0``:

- ``uninterrupted``: iterations 0-8, then the final checkpoint;
- ``killed``: iterations 0-7 with no final checkpoint (killed after iteration 7's
  log row), then a new core restores the latest checkpoint, 6 -- past the pruning
  start, so the checkpointed feature-memory kept indices (Task 8a) are what the
  resumed run continues from -- and re-runs iterations 7-8.

For one arm (tica) also:

- ``older_ckpt``: the same kill, then ``--resume 4`` (not the newest checkpoint, 6,
  which is moved to ``checkpoints/abandoned_<UTC>/`` as ``trails-md`` does);
- ``kill_in_checkpoint``: killed while checkpoint 6 is being written (after its
  history delta, before its completion marker); the latest COMPLETE checkpoint is 4;
- ``kill_in_analysis``: killed in iteration 7's analysis phase (after the MD, before
  spawning), so iteration 7 has trajectories but no log row; latest checkpoint 6.

Compared with the golden's rules (``tests/test_equivalence_golden.compare``): exact
for spawn indices, parent frame keys, start-structure sha256, the integer counts
(walker success, segment lengths, feature-memory frame counts) and integer/text log
cells; relative 1e-6 for model floats (projection summaries, ``score``,
``loss_final``, ``overlap_prev``, ``grid_min``/``grid_max``,
``exploration_fraction``). Logs over the 1.1.0 columns named in the golden.

Run as a script (``--arm ARM --out JSON``) it is the driver the tests call.
"""

from __future__ import annotations

import os
import sys

_PINNED_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

_DEEP = {"epochs": 3, "encoder_hidden_dims": [8], "decoder_hidden_dims": [8]}
ARMS: dict[str, dict[str, Any]] = {
    "pca": {"space_mode": "pca", "adaptive_model": {"lagtime": 2, "latent_dim": 2}},
    "tica": {"space_mode": "tica", "adaptive_model": {"lagtime": 2, "latent_dim": 2}},
    "deeptica": {
        "space_mode": "deep-tica",
        "adaptive_model": {
            "lagtime": 2, "latent_dim": 2, "epochs": 3, "deep_tica_hidden_dims": [8],
        },
    },
    "vampnet": {
        "space_mode": "vampnet",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2, "vampnet_n_states": 3, **_DEEP},
    },
    "tvae": {"space_mode": "tvae", "adaptive_model": {"lagtime": 2, "latent_dim": 2, **_DEEP}},
    "spib": {
        "space_mode": "spib",
        "adaptive_model": {
            "lagtime": 2, "latent_dim": 2, "spib_n_states": 3, "spib_refine_rounds": 2,
            **_DEEP,
        },
    },
    "maxent": {
        "space_mode": "vampnet",
        "spawning": {"spawn_scheme": "entropy"},
        "adaptive_model": {"lagtime": 2, "latent_dim": 2, "vampnet_n_states": 3, **_DEEP},
    },
    "random": {"space_mode": "random", "adaptive_model": {"latent_dim": 2}},
}
EXTRA_ARM = "tica"
EXTRA_VARIANTS = ("older_ckpt", "kill_in_checkpoint", "kill_in_analysis")
KILL_AFTER = 7  # killed after this iteration's log row
LATEST = 6  # the newest complete checkpoint then (checkpoint_freq 2); > pruning start
OLDER = 4


class Killed(BaseException):
    """Stands for SIGKILL: not an Exception, so nothing in the core catches it."""


# --------------------------------------------------------------------------- driver
def _recorder():
    sys.path.insert(0, str(ROOT / "tools"))
    import record_golden as rg

    return rg


def _config(rg, arm: str, topology: Path, outdir: Path) -> dict[str, Any]:
    cfg = rg._base_config(topology, outdir)
    for key, value in ARMS[arm].items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    return cfg


def _resume(rg, cfg, topology, restore_from, records_before) -> dict[str, Any]:
    core = rg._new_core(cfg, topology, resume=True)
    latest = core.latest_checkpoint_iteration()
    if restore_from is None:
        restore_from = latest
    ckpt_root = Path(cfg["outdir"]) / "checkpoints"
    at_resume = sorted(p.name for p in ckpt_root.glob("iter_*"))
    core.restore_checkpoint(restore_from)
    # As trails_md.cli._run_locked: checkpoints newer than the one resumed from
    # move to checkpoints/abandoned_<UTC>/ (no-op when it is the newest).
    aside = core.checkpoint_manager.move_newer_aside(restore_from)
    walkers = core.resume_walkers()
    resumed = {
        "latest_complete": int(latest),
        "restored_checkpoint": int(restore_from),
        "next_iteration": int(core.iteration),
        "walker_sha256": [rg.walker_sha256(w) for w in walkers],
        "checkpoint_dirs_at_resume": at_resume,
        "checkpoint_dirs_after_move": sorted(p.name for p in ckpt_root.glob("iter_*")),
        "moved_aside": sorted(p.name for p in aside.iterdir()) if aside else [],
    }
    _, records = rg._run(core, walkers, rg.N_ITERATIONS - core.iteration)
    core.save_final_checkpoint()
    return {
        "before_stop": records_before,
        "resumed": resumed,
        "iterations": records,
        **rg.logs_record(core),
    }


def run_variant(arm: str, variant: str, work: Path) -> dict[str, Any]:
    rg = _recorder()
    topology = work / "top.pdb"
    if not topology.exists():
        rg.write_topology(topology)
    outdir = (work / f"{arm}_{variant}").resolve()
    if outdir.exists():
        shutil.rmtree(outdir)
    cfg = _config(rg, arm, topology, outdir)
    initial = [None] * rg.N_WALKERS

    if variant == "uninterrupted":
        core = rg._new_core(cfg, topology, resume=False)
        _, records = rg._run(core, initial, rg.N_ITERATIONS)
        core.save_final_checkpoint()
        return {"iterations": records, **rg.logs_record(core)}

    first = rg._new_core(cfg, topology, resume=False)
    if variant in ("killed", "older_ckpt"):
        _, before = rg._run(first, initial, KILL_AFTER + 1)
        restore = OLDER if variant == "older_ckpt" else None
    elif variant == "kill_in_checkpoint":
        import trails_md.checkpoints.manager as mgr

        real = mgr._atomic_pickle

        def dying(obj, path):
            path = Path(path)
            if path.name == "sampler_state.pkl" and path.parent.name == f"iter_{LATEST}":
                raise Killed(f"killed while writing {path}")
            return real(obj, path)

        mgr._atomic_pickle = dying
        before = []
        try:
            _, before = rg._run(first, initial, rg.N_ITERATIONS)
            raise AssertionError("the checkpoint kill never fired")
        except Killed:
            pass
        finally:
            mgr._atomic_pickle = real
        restore = None
    elif variant == "kill_in_analysis":
        from trails_md.core import TrailsMDCore

        real = TrailsMDCore._sampling_trajectories

        def dying(self, *a, **k):
            if self.iteration == KILL_AFTER:
                raise Killed(f"killed in iteration {self.iteration}'s analysis")
            return real(self, *a, **k)

        TrailsMDCore._sampling_trajectories = dying
        before = []
        try:
            rg._run(first, initial, rg.N_ITERATIONS)
            raise AssertionError("the analysis kill never fired")
        except Killed:
            pass
        finally:
            TrailsMDCore._sampling_trajectories = real
        restore = None
    else:
        raise ValueError(variant)
    del first
    return _resume(rg, cfg, topology, restore, before)


def driver(argv: list[str]) -> int:
    import argparse
    import logging
    import tempfile

    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--variants", nargs="+", default=["uninterrupted", "killed"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workdir", type=Path, default=None)
    args = p.parse_args(argv)
    rg = _recorder()
    limiter = rg._pin_threads()  # noqa: F841 - kept alive for the whole run
    logging.basicConfig(level=logging.ERROR)
    import trails_md

    print(f"trails_md.__file__ = {trails_md.__file__}", flush=True)
    work = args.workdir or Path(tempfile.mkdtemp(prefix=f"trails_resume_{args.arm}_"))
    work.mkdir(parents=True, exist_ok=True)
    out = {v: run_variant(args.arm, v, work) for v in args.variants}
    out["trails_md_file"] = trails_md.__file__
    args.out.write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    if any(os.environ.get(k) != v for k, v in _PINNED_ENV.items()):
        os.environ.update(_PINNED_ENV)
        os.execv(sys.executable, [sys.executable, *sys.argv])
    sys.path.insert(0, str(ROOT))
    sys.exit(driver(sys.argv[1:]))


# ---------------------------------------------------------------------------- tests
import pytest  # noqa: E402

pytest.importorskip("deeptime")
pytest.importorskip("torch")
pytest.importorskip("openmm")

from tests.test_equivalence_golden import GOLDEN, compare  # noqa: E402


def _golden_columns() -> dict[str, list[str]]:
    """The 1.1.0 log columns (union over the golden's configurations)."""
    golden = json.loads(GOLDEN.read_text())
    cols: dict[str, list[str]] = {"output_log": [], "refit_log": []}
    for cfg in golden["configs"].values():
        for table in cols:
            for c in cfg["variants"]["uninterrupted"][table]["columns"]:
                if c not in cols[table]:
                    cols[table].append(c)
    return cols


def _restrict(table: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    keep = set(columns)
    return {
        "columns": [c for c in table["columns"] if c in keep],
        "rows": [{k: v for k, v in r.items() if k in keep} for r in table["rows"]],
    }


@lru_cache(maxsize=None)
def _record(arm: str, tmp_root: str) -> dict[str, Any]:
    variants = ["uninterrupted", "killed"]
    if arm == EXTRA_ARM:
        variants += list(EXTRA_VARIANTS)
    out = Path(tmp_root) / f"{arm}.json"
    env = dict(os.environ, **_PINNED_ENV)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH")) if p)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--arm", arm, "--out", str(out),
         "--variants", *variants, "--workdir", str(Path(tmp_root) / arm)],
        env=env, cwd=tmp_root, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]
    rec = json.loads(out.read_text())
    assert Path(rec["trails_md_file"]).resolve().is_relative_to(ROOT)
    return rec


@pytest.fixture(scope="module")
def tmp_root(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("resume_equivalence"))


def resume_differences(ref: dict[str, Any], var: dict[str, Any]) -> list[str]:
    """How a resumed variant differs from the uninterrupted run (golden rules)."""
    by_it = {r["iteration"]: r for r in ref["iterations"]}
    diffs: list[str] = []
    nxt = var["resumed"]["next_iteration"]
    if var["resumed"]["walker_sha256"] != by_it[nxt - 1]["walker_sha256"]:
        diffs.append("resumed start structures differ")
    its = [r["iteration"] for r in var["iterations"]]
    if its != list(range(nxt, len(ref["iterations"]))):
        diffs.append(f"iterations {its}")
    for rec in var["iterations"]:
        diffs += compare(by_it[rec["iteration"]], rec, f"it{rec['iteration']}")
    # The iterations run before the stop are the uninterrupted code path.
    for rec in var.get("before_stop", []):
        diffs += compare(by_it[rec["iteration"]], rec, f"before_stop/it{rec['iteration']}")
    cols = _golden_columns()
    for table in ("output_log", "refit_log"):
        r, v = _restrict(ref[table], cols[table]), _restrict(var[table], cols[table])
        missing = [c for c in r["columns"] if c not in v["columns"]]
        diffs += [f"{table}: column {c!r} missing" for c in missing]
        diffs += compare(r, v, table)
    return diffs


@pytest.mark.parametrize("arm", list(ARMS))
def test_resume_equivalence(arm, tmp_root):
    if arm == "deeptica":
        pytest.importorskip("mlcolvar")
    rec = _record(arm, tmp_root)
    ref, var = rec["uninterrupted"], rec["killed"]
    assert var["resumed"]["restored_checkpoint"] == LATEST
    assert var["resumed"]["next_iteration"] == LATEST + 1
    # The run really pruned before the checkpoint it resumed from.
    fm = [r["counts"]["feature_memory_frames"] for r in ref["iterations"]]
    assert sum(fm[LATEST]) < sum(
        sum(r["counts"]["segment_lengths"]) for r in ref["iterations"][: LATEST + 1]
    ), f"no pruning before checkpoint {LATEST}: {fm}"
    diffs = resume_differences(ref, var)
    print(f"RESUME_EQUIV {_summary(arm, ref, var)} differences={len(diffs)}")
    assert not diffs, f"{len(diffs)} difference(s):\n" + "\n".join(diffs[:60])


def _summary(arm: str, ref: dict[str, Any], var: dict[str, Any]) -> str:
    """One line for the report: what was compared and the largest float deviation
    of the resumed projections (0 = bit-identical)."""
    by_it = {r["iteration"]: r for r in ref["iterations"]}
    dev = 0.0
    for rec in var["iterations"]:
        g = by_it[rec["iteration"]]
        for key in ("projection", "history_projection"):
            for stat in ("mean", "std", "min", "max"):
                for a, b in zip(g[key][stat], rec[key][stat], strict=True):
                    dev = max(dev, abs(a - b))
    its = [r["iteration"] for r in var["iterations"]]
    fm = [sum(r["counts"]["feature_memory_frames"]) for r in var["iterations"]]
    refits = sum(1 for r in var["refit_log"]["rows"] if int(r["iteration"]) in its)
    return (
        f"arm={arm} restored={var['resumed']['restored_checkpoint']} "
        f"rerun_iterations={its} memory_frames={fm} refit_rows_rerun={refits} "
        f"max_abs_projection_dev={dev:.3g}"
    )


def test_resume_from_older_checkpoint(tmp_root):
    """``--resume 4`` while checkpoint 6 exists: core restores exactly 4 (it does
    not move to the newest) and continues as the uninterrupted run. The newer
    checkpoint 6 of the abandoned branch is moved to checkpoints/abandoned_<UTC>/
    before the resumed run saves anything (2.19, fixed in 1.2.0), so neither a
    later ``--resume latest`` nor pruning can pick it up. (The campaign launcher
    only ever resumes with RESUME=latest: run_trails_multinode.sbatch.)"""
    rec = _record(EXTRA_ARM, tmp_root)
    var = rec["older_ckpt"]
    assert var["resumed"]["latest_complete"] == LATEST
    assert var["resumed"]["restored_checkpoint"] == OLDER
    assert var["resumed"]["next_iteration"] == OLDER + 1
    assert f"iter_{LATEST}" in var["resumed"]["checkpoint_dirs_at_resume"]
    assert f"iter_{LATEST}" not in var["resumed"]["checkpoint_dirs_after_move"]
    assert var["resumed"]["moved_aside"] == [f"iter_{LATEST}"]
    diffs = resume_differences(rec["uninterrupted"], var)
    assert not diffs, "\n".join(diffs[:60])


def test_kill_during_checkpoint_write(tmp_root):
    """Killed while checkpoint 6 is written: the incomplete iter_6 is never chosen;
    the run resumes from 4, re-runs 5-8 and rewrites iter_6 as the uninterrupted run."""
    rec = _record(EXTRA_ARM, tmp_root)
    var = rec["kill_in_checkpoint"]
    assert var["resumed"]["latest_complete"] == OLDER
    assert var["resumed"]["restored_checkpoint"] == OLDER
    assert f"iter_{LATEST}" in var["resumed"]["checkpoint_dirs_at_resume"]  # torn one
    # Resumed from the newest COMPLETE checkpoint: nothing is moved aside; the
    # torn iter_6 is rewritten in place (its marker was never written).
    assert var["resumed"]["moved_aside"] == []
    diffs = resume_differences(rec["uninterrupted"], var)
    assert not diffs, "\n".join(diffs[:60])


def test_kill_during_analysis(tmp_root):
    """Killed in iteration 7's analysis (trajectories written, no log row): resumes
    from 6 and re-runs 7 as the uninterrupted run."""
    rec = _record(EXTRA_ARM, tmp_root)
    var = rec["kill_in_analysis"]
    assert var["resumed"]["restored_checkpoint"] == LATEST
    assert var["resumed"]["next_iteration"] == KILL_AFTER
    diffs = resume_differences(rec["uninterrupted"], var)
    assert not diffs, "\n".join(diffs[:60])
