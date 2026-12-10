"""Run-log generation utilities for completed Trails-MD runs."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

# output.log columns of 1.1.x (``n_failed`` from 1.1.0 on; earlier logs lack it).
OUTPUT_LOG_COLUMNS_1_1: tuple[str, ...] = (
    "iteration",
    "runner_s",
    "analysis_s",
    "total_s",
    "successful_walkers",
    "failed_walkers",
    "frames_this_iteration",
    "cumulative_frames",
    "occupied_bins",
    "total_bins",
    "exploration_fraction",
    "spawn_indices",
    "cvs_file",
    "trajectory_dir",
    "checkpoint_dir",
    "n_failed",
)

# Per-phase wall-clock seconds (1.2.0), appended after the structure-monitor
# columns. In row k, launch_s + md_s == runner_s and extract_s + project_s +
# fit_s + spawn_s == analysis_s, so these six sum to total_s. checkpoint_s is the
# span from the end of iteration k-1's analysis to the start of iteration k's
# runner -- iteration k-1's checkpoint save and prune and the bookkeeping around
# it -- which total_s has never included. Boundaries: docs/performance.md,
# "Per-phase timing in output.log".
PHASE_COLUMNS: tuple[str, ...] = (
    "launch_s",
    "md_s",
    "extract_s",
    "project_s",
    "fit_s",
    "spawn_s",
    "checkpoint_s",
)

# The columns a run started by this version writes, in order.
OUTPUT_LOG_COLUMNS: tuple[str, ...] = (
    *OUTPUT_LOG_COLUMNS_1_1,
    "min_image_A_min",
    "frac_image_contact",
    *PHASE_COLUMNS,
)


def read_output_log_columns(path: Path) -> list[str] | None:
    """Column names of an existing output.log (its ``iteration`` header line)."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("iteration\t"):
                return line.rstrip("\n").split("\t")
    return None


def _logged_iterations(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", errors="replace") as handle:
        return {
            int(line.split("\t", 1)[0])
            for line in handle
            if line.split("\t", 1)[0].isdigit() and line.endswith("\n")
        }


def write_exploration_log(
    *,
    run_dir: Path,
    output: Path | None = None,
    n_bins: list[int],
    min_values: list[float],
    max_values: list[float],
    append: bool = False,
) -> Path:
    output = output or run_dir / "output.log"
    output.parent.mkdir(parents=True, exist_ok=True)

    if append and output.exists():
        _set_aside_torn_tail(output)
    mode = "a" if append and output.exists() and output.stat().st_size else "w"
    seen: set[tuple[int, ...]] = set()
    cumulative_frames = 0
    total_bins = int(np.prod(n_bins))
    # Appending: rows take the existing file's own columns (a 1.1 log keeps its 16
    # or 15, a 1.2 log its 25; columns this tool cannot know are NA), and
    # iterations the file already logs are not written again (their frames still
    # count towards the cumulative columns of later rows).
    columns = list(OUTPUT_LOG_COLUMNS)
    already: set[int] = set()
    if mode == "a":
        columns = read_output_log_columns(output) or columns
        already = _logged_iterations(output)

    with output.open(mode, encoding="utf-8") as handle:
        if mode == "w":
            _write_header(handle, run_dir, n_bins, min_values, max_values)

        for iter_dir in _iteration_dirs(run_dir):
            iteration = int(iter_dir.name.split("_", 1)[1])
            cvs_path = iter_dir / "cvs.npz"
            if not cvs_path.exists():
                continue

            cvs = np.asarray(np.load(cvs_path)["cvs"], dtype=float)
            bins = _cv_bins(cvs, n_bins, min_values, max_values)
            seen.update(tuple(row) for row in bins)
            cumulative_frames += len(cvs)
            checkpoint_dir = run_dir / "checkpoints" / f"iter_{iteration}"
            exploration_fraction = len(seen) / total_bins if total_bins else 0.0
            if iteration in already:
                continue
            known = {
                "iteration": iteration,
                "frames_this_iteration": len(cvs),
                "cumulative_frames": cumulative_frames,
                "occupied_bins": len(seen),
                "total_bins": total_bins,
                "exploration_fraction": f"{exploration_fraction:.8f}",
                "cvs_file": str(cvs_path),
                "trajectory_dir": str(iter_dir),
                "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir.exists() else "NA",
            }
            row = [known.get(name, "NA") for name in columns]
            handle.write("\t".join(str(value) for value in row) + "\n")

    return output


def _set_aside_torn_tail(path: Path) -> Path | None:
    """Cut a torn last line (no newline: a kill during an append) off ``path``.

    Appending after it would glue the first new row onto it. The fragment is
    copied to ``<path>.torn_<UTC time>`` first (never deleted), then the file is
    truncated to its last newline; one WARNING names the copy. Returns the copy,
    or None when the file ends with a newline (or is empty).
    """
    with path.open("rb") as handle:
        data = handle.read()
    if not data or data.endswith(b"\n"):
        return None
    keep = data.rfind(b"\n") + 1  # 0: no complete line at all
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    copy = path.with_name(f"{path.name}.torn_{stamp}")
    suffix = 1
    while copy.exists():
        copy = path.with_name(f"{path.name}.torn_{stamp}_{suffix}")
        suffix += 1
    copy.write_bytes(data[keep:])
    with path.open("r+b") as handle:
        handle.truncate(keep)
    logging.warning(
        "%s: its last line was cut short (no newline; a kill while it was being "
        "written): moved the %d-byte fragment to %s before appending.",
        path,
        len(data) - keep,
        copy,
    )
    return copy


def _write_header(
    handle: Any,
    run_dir: Path,
    n_bins: list[int],
    min_values: list[float],
    max_values: list[float],
) -> None:
    lines = [
        "# Trails-MD run log",
        f"# outdir={run_dir}",
        "# source=postprocess",
        f"# n_bins={json.dumps(n_bins)}",
        f"# min_values={json.dumps(min_values)}",
        f"# max_values={json.dumps(max_values)}",
        "\t".join(OUTPUT_LOG_COLUMNS),
    ]
    handle.write("\n".join(lines) + "\n")


def _iteration_dirs(run_dir: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in run_dir.glob("iter_*")
            if path.is_dir() and path.name.split("_", 1)[1].isdigit()
        ],
        key=lambda path: int(path.name.split("_", 1)[1]),
    )


def _cv_bins(
    cvs: np.ndarray,
    n_bins: list[int],
    min_values: list[float],
    max_values: list[float],
) -> np.ndarray:
    n_bins_array = np.asarray(n_bins, dtype=int)
    min_array = np.asarray(min_values, dtype=float)
    max_array = np.asarray(max_values, dtype=float)
    if cvs.ndim != 2:
        raise ValueError(f"Expected 2D CV array, got shape {cvs.shape}.")
    if cvs.shape[1] != len(n_bins_array):
        raise ValueError(
            f"CV dimensionality mismatch: cvs has {cvs.shape[1]} columns, "
            f"n_bins has {len(n_bins_array)} values."
        )

    scaled = (cvs - min_array) / (max_array - min_array)
    bins = np.floor(scaled * n_bins_array).astype(int)
    return np.clip(bins, 0, n_bins_array - 1)
