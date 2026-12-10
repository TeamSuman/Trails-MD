"""Command line interface for Trails-MD YAML runs."""

from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "trails-md-matplotlib")
)

SYSTEM_PATH_KEYS = (
    "conf_file",
    "top_file",
    "system_file",
    "project_file",
    "trajectory_topology_file",
)


def resolve_config_paths(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve config paths relative to the YAML file location."""
    resolved = copy.deepcopy(config)

    system = resolved.get("system", {})
    for key in SYSTEM_PATH_KEYS:
        value = system.get(key)
        if value and not Path(value).is_absolute():
            system[key] = str((base_dir / value).resolve())

    density_check = system.get("density_check")
    if isinstance(density_check, dict):
        value = density_check.get("topology")
        if value and not Path(value).is_absolute():
            density_check["topology"] = str((base_dir / value).resolve())

    engine = resolved.get("engine", {})
    amber_input = engine.get("amber_input_file")
    if amber_input and not Path(amber_input).is_absolute():
        engine["amber_input_file"] = str((base_dir / amber_input).resolve())

    outdir = resolved.get("outdir")
    if outdir and not Path(outdir).is_absolute():
        resolved["outdir"] = str((base_dir / outdir).resolve())

    return resolved


def load_config(config_path: Path) -> dict[str, Any]:
    import yaml

    with config_path.open("r") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config file did not contain a YAML mapping: {config_path}")
    return resolve_config_paths(config, config_path.parent)


RUN_LOCK_NAME = ".run.lock"


def acquire_run_lock(outdir: Path) -> int:
    """Take an exclusive, non-blocking flock on ``<outdir>/.run.lock``.

    Returns the open descriptor; the lock lives as long as it stays open and the
    kernel drops it when the process exits for any reason. Raises RuntimeError if
    another process holds it (e.g. a requeued job while the first is still alive),
    so two heads never write the same iter_* and checkpoints. The file is hidden
    and is not an ``iter_*`` directory, so it never trips the fresh-run guard.
    """
    import fcntl

    path = Path(outdir) / RUN_LOCK_NAME
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError(
            f"another trails-md process holds {path}: a run is already writing to "
            f"{outdir}. Refusing to start a second one on the same outdir."
        ) from None
    except OSError as exc:  # filesystem without flock support
        logging.warning(
            "Could not lock %s (%s); continuing WITHOUT protection against a "
            "second process on the same outdir.",
            path,
            exc,
        )
    return fd


def run(
    config: dict[str, Any],
    iterations: int,
    resume: str | int | None = None,
    ignore_missing_history: bool = False,
) -> tuple[Path, int]:
    from trails_md.core import IncompleteRunError, TrailsMDCore

    lock_fd = None
    try:
        try:
            sampler = TrailsMDCore(config, resume=resume is not None)
        except IncompleteRunError as exc:
            # A fresh run whose outdir holds only the iteration dirs of a run that
            # completed nothing (e.g. a walker failure in iteration 0, before the
            # first checkpoint): move them aside -- under the run lock, so a live
            # head's iteration is never touched -- and start.
            lock_fd = acquire_run_lock(exc.outdir)
            from trails_md.core import fresh_run_guard

            try:
                fresh_run_guard(exc.outdir)  # re-check under the lock
            except IncompleteRunError as again:
                again.move_aside()
            sampler = TrailsMDCore(config, resume=False)
        if lock_fd is None:
            lock_fd = acquire_run_lock(sampler.outdir)
        return _run_locked(sampler, iterations, resume, ignore_missing_history)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


def _log_thread_counts() -> None:
    """Head-process thread pools at start (refit_log.tsv repeats them per fit)."""
    try:
        from trails_md.spaces.diagnostics import thread_counts

        counts = thread_counts()
        logging.info(
            "Head-process threads at start: torch %s, OpenMP %s, MKL %s "
            "(OMP_NUM_THREADS=%s, MKL_NUM_THREADS=%s; TRAILS-MD sets neither for the head)",
            counts["threads_torch"],
            counts["threads_omp"],
            counts["threads_mkl"],
            os.environ.get("OMP_NUM_THREADS"),
            os.environ.get("MKL_NUM_THREADS"),
        )
    except Exception:  # noqa: BLE001 - log-only
        logging.debug("thread-count log failed", exc_info=True)


def _run_locked(
    sampler: Any,
    iterations: int,
    resume: str | int | None,
    ignore_missing_history: bool,
) -> tuple[Path, int]:
    if resume is not None:
        from trails_md.core import refuse_if_compacted

        refuse_if_compacted(sampler.outdir)  # fail before preflight/engine setup
    # Run header: which source runs, where, with which threads (provenance.json).
    from trails_md.provenance import write_run_header

    write_run_header(sampler, resume=resume)
    sampler.validate_preflight()
    sampler.prepare()
    _log_thread_counts()
    # Multi-node runs: every node sees the outdir and the engine, before any MD.
    sampler.node_preflight()

    if resume is not None:
        checkpoint_iteration = (
            sampler.latest_checkpoint_iteration() if resume == "latest" else int(resume)
        )
        sampler.restore_checkpoint(
            checkpoint_iteration,
            ignore_missing_history=ignore_missing_history,
        )
        # --resume N with N older than the newest complete checkpoint: the newer
        # checkpoints belong to the abandoned run. Move them to
        # checkpoints/abandoned_<UTC>/ (under the run lock, before anything is
        # saved) so a later --resume latest or a prune never picks one up.
        sampler.checkpoint_manager.move_newer_aside(checkpoint_iteration)
        walkers = sampler.resume_walkers()
        print(
            "Resumed from checkpoint "
            f"iter_{checkpoint_iteration}; next iteration is {sampler.iteration}."
        )
    else:
        walkers = sampler.generate_initial_walkers()

    completed_iterations = 0
    for _iteration in range(iterations):
        # run_iteration is the single authority on whether an iteration has
        # enough successful walkers to proceed: it raises when the success rate
        # falls below config.min_success_fraction (1.0 = abort on any failure)
        # and otherwise continues with the survivors.
        result = sampler.run_iteration(walkers)
        completed_iterations += 1
        walkers = result["walkers"]
        if result.get("converged"):
            print(f"Converged: {result.get('convergence_reason')}")
            break

    # With checkpoint_freq > 1 the last iteration is usually not a checkpoint
    # iteration: checkpoint it so the run ends resumable at its last row.
    sampler.save_final_checkpoint()

    # Persist a machine-readable campaign outcome next to the outputs so tooling
    # (validators, analysis, an HPC benchmarking workflow) does not have
    # to scrape the driver log. Written for every backend since cli.run is the
    # single campaign entry point.
    import json

    try:
        (sampler.outdir / "convergence.json").write_text(
            json.dumps(
                {
                    "converged": bool(getattr(sampler, "converged", False)),
                    "convergence_reason": getattr(sampler, "convergence_reason", None),
                    "completed_iterations": completed_iterations,
                    "requested_iterations": iterations,
                },
                indent=2,
            )
        )
    except OSError as exc:
        logging.warning("Could not write convergence.json: %s", exc)

    return sampler.outdir, completed_iterations


def check_config(config: dict[str, Any]) -> Path:
    from trails_md.core import TrailsMDCore

    # check-config only validates: a used outdir is fine, and nothing is written
    # (no outdir, output.log header or checkpoints/ directory).
    sampler = TrailsMDCore(config, resume=True, check_only=True)
    sampler.validate_preflight()
    return sampler.outdir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="YAML config path. Relative paths inside it are resolved from this file.",
    )
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        help=(
            "Resume from a checkpoint. Use --resume for the latest checkpoint "
            "or --resume N for checkpoints/iter_N (newer checkpoints are then "
            "moved to checkpoints/abandoned_<UTC time>/)."
        ),
    )
    parser.add_argument(
        "--ignore-missing-history",
        action="store_true",
        help="Ignore missing or unreadable history deltas when restoring a checkpoint "
        "(an unreadable history_chain.json: merge every archived delta).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate inputs and executables, then exit before running MD.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"),
        type=str.upper,
    )
    args = parser.parse_args(argv)
    if args.iterations < 0:
        parser.error("--iterations must be greater than or equal to 0")
    if args.resume not in (None, "latest"):
        try:
            args.resume = int(args.resume)
        except ValueError:
            parser.error("--resume must be omitted, 'latest', or an integer")
        if args.resume < 0:
            parser.error("--resume checkpoint iteration must be non-negative")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level))

    try:
        config_path = args.config.resolve()
        config = load_config(config_path)
        if args.check:
            outdir = check_config(config)
            print(f"Preflight checks passed. Output directory: {outdir}")
            return
        from trails_md.welcome import print_run_banner

        print_run_banner(
            config,
            config_path=config_path,
            iterations=args.iterations,
            color=sys.stdout.isatty(),
        )
        outdir, completed_iterations = run(
            config,
            args.iterations,
            resume=args.resume,
            ignore_missing_history=args.ignore_missing_history,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    print(f"Completed {completed_iterations} iteration(s). Output: {outdir}")


if __name__ == "__main__":
    main()
