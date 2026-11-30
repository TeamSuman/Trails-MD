#!/usr/bin/env python
"""Record a fixed-seed "golden" run of the TRAILS-MD core loop.

The 1.2.0 equivalence rule: with the default configuration, a fixed-seed run must
reproduce what 1.1.x (commit 8b1046b) sampled. This tool drives
``TrailsMDCore.run_iteration`` exactly as ``trails_md.cli`` does, with the MD engine
replaced by a deterministic fake that writes real XTC files, and writes what the run
decided at every iteration:

- the spawn indices and the parent frame keys of the next walkers;
- sha256 of the extracted start structures (positions and box, float64 bytes);
- ``counts``: walker success flags, per-walker segment lengths and the frame
  counts of the feature memory (integers);
- ``projection`` / ``history_projection``: per-dimension n, mean, std, min, max of
  this iteration's latent coordinates and of the pooled history the spawner
  scored (model output, compared to a tolerance by the test);
- the ``output.log`` and ``refit_log.tsv`` rows, by column name, minus timing
  columns (``*_s``, ``*_seconds``) and with the run directory replaced by
  ``<outdir>``.

Fields under ``diag`` and ``info`` are not compared by the equivalence test.

The fake engine: five C-alpha atoms in a 60 A cubic box, placed across the
boundary so that the written (wrapped) frames need whole-making; each walker
continues from its start structure (an overdamped walk restrained to the reference
shape), so a different spawn choice changes every later trajectory. Frame counts
are deliberately ragged (21, 13, 20, 17 frames, rotated by iteration, where OpenMM
would write step//stride = 20) and two walkers fail (iteration 1 walker 2,
iteration 4 walker 0), so the survivor path and the frame-count warning path run.
The frame-count check is a warning (``strict_failures`` is off); it does not stop
the run.

Configurations (``CONFIGS``): density+pca, density+tica, MaxEnt (entropy)+vampnet,
density+spib. MaxEnt seeding requires ``space_mode: vampnet`` in TRAILS-MD, so the
plan's "maxent+spib" is recorded as two configurations. Each runs four variants:

- ``uninterrupted``: iterations 0-8 in one core, then the final checkpoint;
- ``resume_ckpt3``: iterations 0-3 and the final checkpoint (clean stop), then a
  new core restores checkpoint 3 and runs iterations 4-8;
- ``resume_ckpt2_rerun3``: iterations 0-3 with no final checkpoint (killed after
  iteration 3's log row), then a new core restores the latest checkpoint (2) and
  re-runs iterations 3-8;
- ``resume_ckpt6``: iterations 0-6 (checkpoint 6 is periodic), then a new core
  restores checkpoint 6 and runs iterations 7-8. Feature-memory pruning draws
  from ``seed_manager.rng`` from iteration 5 on, so this is the variant that sees
  whether that generator's state survives a resume.

Determinism: the threads of every numerical backend are pinned to 1 and
``PYTHONHASHSEED=0``. Run as a script, it re-executes itself when the interpreter
was started without them; ``main()`` also limits the BLAS/OpenMP pools
(threadpoolctl) and torch to 1 thread, so an importing caller is pinned too
(``PYTHONHASHSEED`` cannot be changed after start-up; the header records it).

Usage::

    python tools/record_golden.py --out golden.json [--configs density_pca ...]

Regenerating only the resumed-path rows (``--update-resumed GOLDEN``)::

    python tools/record_golden.py --update-resumed tests/golden/run_1_1_8b1046b.json \
        --out NEW.json --source-commit <commit of the trails_md/ that runs>

The 1.2.0 ruling for items 2.17/2.18 (resume restored feature memory as float64 and
re-pruned it, so a resumed run was not the uninterrupted one) allows regenerating
the resumed variants only. This mode reruns the three resume variants of each
configuration and replaces their ``resumed``, ``iterations``, ``output_log`` and
``refit_log`` (log rows restricted to the golden's own columns). It never writes
the ``uninterrupted`` variant, and it refuses (exit 1, nothing written) when:

- the rerun ``before_stop`` records (iterations run before the stop, on the
  uninterrupted code path) differ from the golden's -- they are kept as recorded;
- anything outside those four keys of the resumed variants would change (checked
  on the JSON text of everything else, before and after).

The header keeps the original recording's fields (8b1046b) and gains
``resumed_rows`` naming the commit, recorder and environment that wrote the
resumed rows.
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

if __name__ == "__main__" and any(
    os.environ.get(k) != v for k, v in _PINNED_ENV.items()
):
    # Thread counts and hash randomisation are fixed at interpreter/library start.
    os.environ.update(_PINNED_ENV)
    os.execv(sys.executable, [sys.executable, *sys.argv])

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

FORMAT_VERSION = 2
SEED = 2026
N_ITERATIONS = 9  # 0-8: pruning from 5; refits at 6 and 8 fit pruned memory
RESUME_ITERATION = 3
LATE_RESUME_ITERATION = 6  # after pruning has drawn from seed_manager.rng
N_WALKERS = 4
STEP, STRIDE = 200, 10  # OpenMM writes step // stride = 20 frames
FRAME_COUNTS = [21, 13, 20, 17]  # ragged on purpose; rotated by iteration
FAILED = {(1, 2), (4, 0)}  # (iteration, walker) that report failure
BOX_A = 60.0
N_ATOMS = 5
# Overdamped walk restrained to the reference shape (A): stationary spread
# ~ SIGMA / sqrt(2 KAPPA) ~ 1.3 A per coordinate, so links stay far below the
# whole-making bound (0.25 x 60 A).
KAPPA, SIGMA = 0.05, 0.4

# Columns whose values are wall-clock times: never compared.
TIMING_COLUMNS = {"runner_s", "analysis_s", "total_s", "fit_seconds"}


def is_timing_column(name: str) -> bool:
    return name in TIMING_COLUMNS or name.endswith("_s") or name.endswith("_seconds")


def _reference_positions() -> np.ndarray:
    # Chain across the x boundary: written frames are wrapped, features need whole.
    i = np.arange(N_ATOMS, dtype=np.float64)
    return np.stack(
        [52.0 + 3.8 * i, 30.0 + 0.9 * (i % 2), 30.0 + 0.3 * i], axis=1
    )


def write_topology(path: Path) -> None:
    ref = _reference_positions()
    lines = [
        f"CRYST1{BOX_A:9.3f}{BOX_A:9.3f}{BOX_A:9.3f}  90.00  90.00  90.00 P 1           1"
    ]
    for k, (x, y, z) in enumerate(ref):
        lines.append(
            f"ATOM  {k + 1:5d}  CA  ALA A{k + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _make_whole(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    for k in range(1, len(out)):
        d = out[k] - out[k - 1]
        d -= BOX_A * np.rint(d / BOX_A)
        out[k] = out[k - 1] + d
    return out


def fake_runner(topology: Path):
    """Stand-in for ``run_iteration_parallel``: deterministic, start-dependent XTCs."""
    import MDAnalysis as mda
    from openmm.unit import nanometer

    ref = _reference_positions()
    ref_c = ref - ref.mean(axis=0)

    def runner(*, walkers, outdir, iteration, **_):
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        results = []
        for idx, walker in enumerate(walkers):
            if (iteration, idx) in FAILED:
                results.append(False)
                continue
            if walker is None:
                start = ref.copy()
            else:
                start = (
                    np.asarray(walker["positions"].value_in_unit(nanometer), dtype=np.float64)
                    * 10.0
                )
            x = _make_whole(start)
            rng = np.random.default_rng([SEED, iteration, idx])
            n_frames = FRAME_COUNTS[(idx + iteration) % len(FRAME_COUNTS)]
            u = mda.Universe(str(topology))
            path = outdir / f"iteration_{iteration}_{idx}.xtc"
            with mda.Writer(str(path), n_atoms=N_ATOMS) as w:
                for _ in range(n_frames):
                    centred = x - x.mean(axis=0)
                    x = x - KAPPA * (centred - ref_c) + SIGMA * rng.normal(size=x.shape)
                    u.atoms.positions = np.mod(x, BOX_A)
                    u.dimensions = [BOX_A, BOX_A, BOX_A, 90.0, 90.0, 90.0]
                    w.write(u.atoms)
            results.append(True)
        return results

    return runner


def _base_config(topology: Path, outdir: Path) -> dict[str, Any]:
    return {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {
            "spawn_scheme": "density",
            "walker": N_WALKERS,
            "step": STEP,
            "stride": STRIDE,
        },
        "n_bins": [8, 8],
        "random_seed": SEED,
        "retrain_freq": 2,
        "checkpoint_freq": 2,
        "min_success_fraction": 0.5,
        # Small enough that feature-memory pruning (an RNG draw) runs from iteration 5
    # on; the refit at iteration 6 fits the pruned memory.
        "max_adaptive_memory_frames": 100,
        "outdir": str(outdir),
    }


_DEEP = {"epochs": 3, "encoder_hidden_dims": [8], "decoder_hidden_dims": [8]}

CONFIGS: dict[str, dict[str, Any]] = {
    "density_pca": {
        "space_mode": "pca",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
    },
    "density_tica": {
        "space_mode": "tica",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
    },
    "maxent_vampnet": {
        "space_mode": "vampnet",
        "spawning": {"spawn_scheme": "entropy"},
        "adaptive_model": {
            "lagtime": 2,
            "latent_dim": 2,
            "vampnet_n_states": 3,
            **_DEEP,
        },
    },
    "density_spib": {
        "space_mode": "spib",
        "adaptive_model": {
            "lagtime": 2,
            "latent_dim": 2,
            "spib_n_states": 3,
            "spib_refine_rounds": 2,
            **_DEEP,
        },
    },
}


def build_config(name: str, topology: Path, outdir: Path) -> dict[str, Any]:
    cfg = _base_config(topology, outdir)
    for key, value in CONFIGS[name].items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    return cfg


# --------------------------------------------------------------------------- #
# What is recorded
# --------------------------------------------------------------------------- #


def walker_sha256(walker: Any) -> str:
    """sha256 of one start structure: float64 positions (nm) and box vectors (nm)."""
    from openmm.unit import nanometer

    h = hashlib.sha256()
    pos = np.ascontiguousarray(
        np.asarray(walker["positions"].value_in_unit(nanometer), dtype=np.float64)
    )
    h.update(str(pos.shape).encode())
    h.update(pos.tobytes())
    box = walker.get("box_vectors")
    if box is None:
        h.update(b"nobox")
    else:
        vecs = []
        for v in box:
            v = v.value_in_unit(nanometer)
            vecs.append([float(v[0]), float(v[1]), float(v[2])])
        h.update(np.asarray(vecs, dtype=np.float64).tobytes())
    return h.hexdigest()


def _array_sha256(values: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()


def projection_summary(points: Any) -> dict[str, Any]:
    """Per-dimension statistics of latent coordinates (full float precision)."""
    arr = np.asarray(points, dtype=np.float64)
    arr = arr.reshape(len(arr), -1)
    return {
        "n": int(arr.shape[0]),
        "mean": [float(v) for v in arr.mean(axis=0)],
        "std": [float(v) for v in arr.std(axis=0)],
        "min": [float(v) for v in arr.min(axis=0)],
        "max": [float(v) for v in arr.max(axis=0)],
    }


def history_projection(core: Any, points: Any) -> dict[str, Any]:
    """Summary of the pooled history projection the spawner scored at this step."""
    from trails_md.spawners.history import pooled_history_iterations, projection_dim

    dim = projection_dim(points)
    pool = [
        np.asarray(core.history[it]["projection"], dtype=np.float64).reshape(-1, dim)
        for it in pooled_history_iterations(core.history, dim, core._history_window())
    ]
    return projection_summary(np.vstack(pool))


def iteration_record(core: Any, iteration: int, result: dict[str, Any]) -> dict[str, Any]:
    entry = core.history[iteration]
    frames = entry.get("frames") or []
    lengths: dict[int, int] = {}
    for rec in frames:
        lengths[int(rec["walker"])] = lengths.get(int(rec["walker"]), 0) + 1
    return {
        "iteration": iteration,
        "spawn_indices": [int(i) for i in result["spawn_indices"]],
        "next_walker_parents": [str(p) for p in entry["next_walker_parents"]],
        "walker_sha256": [walker_sha256(w) for w in result["walkers"]],
        "counts": {
            "success": [bool(s) for s in result["success"]],
            "segment_lengths": [lengths[k] for k in sorted(lengths)],
            "feature_memory_frames": [len(f) for f in core.feature_memory],
        },
        "projection": projection_summary(result["projection"]),
        "history_projection": history_projection(core, result["projection"]),
        # Not compared by the equivalence test; for locating a difference.
        "diag": {"projection_sha256": _array_sha256(result["projection"])},
    }


def read_table(path: Path, outdir: Path) -> dict[str, Any]:
    """Rows of a TSV log keyed by column name (timing columns dropped)."""
    if not path.exists():
        return {"columns": [], "rows": []}
    columns: list[str] = []
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("iteration\t"):
            columns = line.split("\t")
            continue
        if not line[:1].isdigit():
            continue
        cells = line.split("\t")
        row = {}
        for name, cell in zip(columns, cells, strict=False):
            if is_timing_column(name):
                continue
            row[name] = cell.replace(str(outdir), "<outdir>")
        if len(cells) != len(columns):
            row["__n_cells__"] = str(len(cells))
        rows.append(row)
    return {"columns": [c for c in columns if not is_timing_column(c)], "rows": rows}


def logs_record(core: Any) -> dict[str, Any]:
    return {
        "output_log": read_table(core.output_log, core.outdir),
        "refit_log": read_table(core.refit_log, core.outdir),
    }


# --------------------------------------------------------------------------- #
# Driving the core like trails_md.cli._run_locked (minus engine preparation)
# --------------------------------------------------------------------------- #


def _new_core(cfg: dict[str, Any], topology: Path, resume: bool):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    core_mod.run_iteration_parallel = fake_runner(topology)
    return TrailsMDCore(cfg, resume=resume)


def _run(core: Any, walkers: list[Any], n: int) -> tuple[list[Any], list[dict]]:
    records = []
    for _ in range(n):
        iteration = core.iteration
        result = core.run_iteration(walkers)
        records.append(iteration_record(core, iteration, result))
        walkers = result["walkers"]
    return walkers, records


def run_variant(name: str, variant: str, work: Path) -> dict[str, Any]:
    topology = work / "top.pdb"
    if not topology.exists():
        write_topology(topology)
    outdir = (work / f"{name}_{variant}").resolve()
    if outdir.exists():
        shutil.rmtree(outdir)
    cfg = build_config(name, topology, outdir)
    initial = [None] * N_WALKERS

    if variant == "uninterrupted":
        core = _new_core(cfg, topology, resume=False)
        _, records = _run(core, initial, N_ITERATIONS)
        core.save_final_checkpoint()
        return {"iterations": records, **logs_record(core)}

    stop_after = LATE_RESUME_ITERATION if variant == "resume_ckpt6" else RESUME_ITERATION
    first = _new_core(cfg, topology, resume=False)
    _, first_records = _run(first, initial, stop_after + 1)
    if variant == "resume_ckpt3":
        first.save_final_checkpoint()  # clean stop: checkpoint at iteration 3
        restore_from = RESUME_ITERATION
    elif variant == "resume_ckpt2_rerun3":
        restore_from = None  # killed after iteration 3's log row: latest is 2
    elif variant == "resume_ckpt6":
        first.save_final_checkpoint()  # no-op: 6 is a periodic checkpoint
        restore_from = LATE_RESUME_ITERATION
    else:
        raise ValueError(variant)
    del first

    core = _new_core(cfg, topology, resume=True)
    if restore_from is None:
        restore_from = core.latest_checkpoint_iteration()
    core.restore_checkpoint(restore_from)
    walkers = core.resume_walkers()
    resumed = {
        "restored_checkpoint": int(restore_from),
        "next_iteration": int(core.iteration),
        "walker_sha256": [walker_sha256(w) for w in walkers],
    }
    _, records = _run(core, walkers, N_ITERATIONS - core.iteration)
    core.save_final_checkpoint()
    return {
        "before_stop": first_records,
        "resumed": resumed,
        "iterations": records,
        **logs_record(core),
    }


VARIANTS = ("uninterrupted", "resume_ckpt3", "resume_ckpt2_rerun3", "resume_ckpt6")
COMPARED = ("spawn_indices", "next_walker_parents", "walker_sha256")


def resume_agreement(variants: dict[str, Any]) -> dict[str, Any]:
    """Does each resumed run continue exactly as the uninterrupted one? (by design?)

    Informational (``info``): exact equality, not compared by the test, which
    compares every variant's own record instead.
    """
    ref = {r["iteration"]: r for r in variants["uninterrupted"]["iterations"]}
    out: dict[str, Any] = {}
    for variant in VARIANTS[1:]:
        v = variants[variant]
        prev = ref[v["resumed"]["next_iteration"] - 1]
        per_iter = {
            str(r["iteration"]): {f: r[f] == ref[r["iteration"]][f] for f in COMPARED}
            for r in v["iterations"]
        }
        out[variant] = {
            "resumed_walkers_equal": v["resumed"]["walker_sha256"] == prev["walker_sha256"],
            "iterations_equal": per_iter,
            "output_log_equal": v["output_log"]["rows"]
            == variants["uninterrupted"]["output_log"]["rows"],
            "refit_log_equal": v["refit_log"]["rows"]
            == variants["uninterrupted"]["refit_log"]["rows"],
        }
    return out


RESUMED_VARIANTS = VARIANTS[1:]
# Keys of a resumed variant that --update-resumed may replace.
RESUMED_KEYS = ("resumed", "iterations", "output_log", "refit_log")


def _restrict_table(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    """``new`` log table limited to ``old``'s columns (later columns are not pinned)."""
    cols = list(old["columns"])
    rows = [{k: v for k, v in row.items() if k in cols} for row in new["rows"]]
    return {"columns": cols, "rows": rows}


def _without_resumed_rows(record: dict[str, Any]) -> str:
    """JSON text of everything --update-resumed must leave byte-identical."""
    import copy

    rest = copy.deepcopy(record)
    rest["header"].pop("resumed_rows", None)
    for cfg in rest["configs"].values():
        cfg.get("info", {}).pop("resume_agreement", None)
        for variant in RESUMED_VARIANTS:
            for key in RESUMED_KEYS:
                cfg["variants"][variant].pop(key, None)
    return json.dumps(rest, indent=1, sort_keys=True)


def update_resumed(
    golden: dict[str, Any], configs: list[str], work: Path
) -> tuple[dict[str, Any], list[str]]:
    """Rerun the resumed variants; return (updated record, refusal reasons)."""
    import copy

    updated = copy.deepcopy(golden)
    problems: list[str] = []
    for name in configs:
        cfg_rec = updated["configs"][name]
        for variant in RESUMED_VARIANTS:
            print(f"  {name}/{variant} ...", flush=True)
            new = run_variant(name, variant, work)
            old = cfg_rec["variants"][variant]
            if new["before_stop"] != old["before_stop"]:
                problems.append(
                    f"{name}/{variant}: before_stop (uninterrupted code path) differs "
                    "from the golden"
                )
                continue
            old["resumed"] = new["resumed"]
            old["iterations"] = new["iterations"]
            for table in ("output_log", "refit_log"):
                old[table] = _restrict_table(new[table], old[table])
        cfg_rec.setdefault("info", {})["resume_agreement"] = resume_agreement(
            cfg_rec["variants"]
        )
    if _without_resumed_rows(updated) != _without_resumed_rows(golden):
        problems.append("a key outside the resumed rows would change")
    return updated, problems


def record_config(name: str, work: Path) -> dict[str, Any]:
    variants = {v: run_variant(name, v, work) for v in VARIANTS}
    return {
        "config": CONFIGS[name],
        "variants": variants,
        "info": {"resume_agreement": resume_agreement(variants)},
    }


# --------------------------------------------------------------------------- #
# Header: which source and which environment produced the record
# --------------------------------------------------------------------------- #


def _source_header() -> dict[str, Any]:
    import trails_md

    pkg = Path(trails_md.__file__).resolve().parent
    files = sorted(p for p in pkg.rglob("*.py") if "__pycache__" not in p.parts)
    per_file = {
        str(p.relative_to(pkg.parent)): hashlib.sha1(p.read_bytes()).hexdigest()
        for p in files
    }
    combined = hashlib.sha1(
        "".join(f"{k} {v}\n" for k, v in per_file.items()).encode()
    ).hexdigest()

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(pkg.parent), *args],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except Exception:  # noqa: BLE001 - not a git checkout (archive copy)
            return None

    dirty = git("status", "--porcelain", "--", "trails_md")
    recorder = Path(__file__).resolve()
    recorder_status = git("status", "--porcelain", "--", str(recorder))
    return {
        # This file (CONFIGS, fake engine, recorded fields): the test pins it.
        "recorder_sha1": hashlib.sha1(recorder.read_bytes()).hexdigest(),
        # Git status of the recorder in the tree used ("" clean, "?? ..." untracked
        # when it was copied into a checkout of the source commit; None no git).
        "recorder_git_status": recorder_status,
        "trails_md_file": str(Path(trails_md.__file__).resolve()),
        "trails_md_version": trails_md.__version__,
        "source_commit": git("rev-parse", "HEAD"),
        "trails_md_dirty": None if dirty is None else bool(dirty),
        "trails_md_py_sha1": per_file,
        "trails_md_py_sha1_combined": combined,
    }


def _env_header() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "sklearn", "deeptime", "torch", "MDAnalysis", "openmm"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            versions[mod] = None
    threads: dict[str, Any] = {k: os.environ.get(k) for k in _PINNED_ENV}
    try:
        import torch

        threads["torch_num_threads"] = torch.get_num_threads()
        threads["torch_num_interop_threads"] = torch.get_num_interop_threads()
    except Exception:  # noqa: BLE001
        pass
    threads["hash_randomization"] = sys.flags.hash_randomization
    return {
        "versions": versions,
        "threads": threads,
        "host": platform.node(),
        "cpu_model": cpu_model(),
    }


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _pin_threads() -> Any:
    """Limit BLAS/OpenMP pools and torch to one thread; returns the limiter to keep."""
    limiter = None
    try:
        from threadpoolctl import threadpool_limits

        limiter = threadpool_limits(limits=1)
    except Exception:  # noqa: BLE001 - threadpoolctl absent: env pinning only
        pass
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001 - torch absent, or interop already fixed
        pass
    return limiter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--keep", action="store_true", help="keep the run directories")
    parser.add_argument(
        "--update-resumed",
        type=Path,
        default=None,
        metavar="GOLDEN",
        help="rewrite only the resumed-variant rows of GOLDEN (see the module doc)",
    )
    parser.add_argument(
        "--source-commit",
        default=None,
        help="commit of the trails_md/ that runs (recorded with --update-resumed; "
        "needed when running from a git archive)",
    )
    parser.add_argument(
        "--reason",
        default="1.2.0 items 2.17/2.18: resume restores the checkpointed feature "
        "memory (kept iterations, stored dtype)",
    )
    args = parser.parse_args(argv)

    limiter = _pin_threads()  # noqa: F841 - kept alive for the whole recording
    if os.environ.get("PYTHONHASHSEED") != "0":
        print("WARNING: PYTHONHASHSEED is not 0; run as a script to fix it.", flush=True)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    import trails_md

    print(f"trails_md.__file__ = {trails_md.__file__}", flush=True)

    work = args.workdir or Path(tempfile.mkdtemp(prefix="trails_golden_"))
    work.mkdir(parents=True, exist_ok=True)
    if args.update_resumed is not None:
        return _main_update_resumed(args, work)
    record: dict[str, Any] = {
        "header": {
            "format_version": FORMAT_VERSION,
            "tool": "tools/record_golden.py",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **_source_header(),
            **_env_header(),
            "settings": {
                "seed": SEED,
                "n_iterations": N_ITERATIONS,
                "resume_iteration": RESUME_ITERATION,
                "late_resume_iteration": LATE_RESUME_ITERATION,
                "walkers": N_WALKERS,
                "step": STEP,
                "stride": STRIDE,
                "frame_counts": FRAME_COUNTS,
                "failed_walkers": sorted([list(f) for f in FAILED]),
                "box_A": BOX_A,
                "timing_columns_excluded": sorted(TIMING_COLUMNS) + ["*_s", "*_seconds"],
            },
        },
        "configs": {},
    }
    try:
        for name in args.configs:
            print(f"recording {name} ...", flush=True)
            record["configs"][name] = record_config(name, work)
    finally:
        if not args.keep and args.workdir is None:
            shutil.rmtree(work, ignore_errors=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out}", flush=True)
    return 0


def _main_update_resumed(args: argparse.Namespace, work: Path) -> int:
    golden = json.loads(args.update_resumed.read_text())
    unknown = [c for c in args.configs if c not in golden["configs"]]
    if unknown:
        print(f"REFUSED: configs not in the golden: {unknown}", flush=True)
        return 1
    try:
        updated, problems = update_resumed(golden, args.configs, work)
    finally:
        if not args.keep and args.workdir is None:
            shutil.rmtree(work, ignore_errors=True)
    if problems:
        print("REFUSED (nothing written):\n  " + "\n  ".join(problems), flush=True)
        return 1
    source = _source_header()
    if args.source_commit is not None:
        if source["source_commit"] not in (None, args.source_commit):
            print(
                f"REFUSED: --source-commit {args.source_commit} but the tree is at "
                f"{source['source_commit']}",
                flush=True,
            )
            return 1
        source["source_commit"] = args.source_commit
    updated["header"]["resumed_rows"] = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reason": args.reason,
        "configs": list(args.configs),
        "variants": list(RESUMED_VARIANTS),
        "keys": list(RESUMED_KEYS),
        **{
            k: source[k]
            for k in (
                "recorder_sha1",
                "recorder_git_status",
                "trails_md_file",
                "trails_md_version",
                "source_commit",
                "trails_md_dirty",
                "trails_md_py_sha1_combined",
            )
        },
        **_env_header(),
    }
    for name in args.configs:
        agreement = updated["configs"][name]["info"]["resume_agreement"]
        print(f"{name}: resume_agreement {json.dumps(agreement, sort_keys=True)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(updated, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out} (resumed rows only)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
