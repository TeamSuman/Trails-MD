"""Per-node preflight of a multi-node run, before iteration 0 (1.2.0 item 3.3).

In a multi-node run the head process starts each walker's ``gmx mdrun`` on some
node of the SLURM allocation through ``engine.gromacs_mdrun_launcher`` (an ``srun``
line). A node that cannot see the outdir or the engine binary (rbcn037 cannot see
/scratch) then fails its walker in the middle of an iteration, and before the first
checkpoint the run is lost. This module checks every node of the allocation first:
one tiny ``srun --nodes=1 --ntasks=1 -w <node>`` step per node, all at once, each
bounded by :data:`NODE_PREFLIGHT_TIMEOUT_S`. On each node it

* creates and removes a temporary file inside the outdir (the outdir is visible and
  writable there), and
* resolves the engine binary (``command -v`` for a bare name, ``-x`` for a path) and
  the launcher's own wrapper, when its last element is a path (e.g. Phase2_AdK's
  ``mdrun_node.sh``).

It runs only when :func:`node_preflight_plan` finds a multi-node launch: the GROMACS
engine, a launcher whose first element is ``srun``, the local execution backend and
an allocation (``SLURM_JOB_NODELIST``) of two or more nodes. Single-node and local
runs, scheduler backends (walkers are separate array jobs on nodes not known in
advance) and other engines skip it with no change in behaviour.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

#: Seconds one node's check may take before it counts as failed (a hung step or an
#: unresponsive node must not hang the run).
NODE_PREFLIGHT_TIMEOUT_S = 60.0
#: Name prefix of the temporary file the check creates (and removes) in the outdir.
PROBE_PREFIX = ".trails_preflight_"
#: At most this many srun steps are started at once.
MAX_PARALLEL_STEPS = 32

# Positional parameters: $1 outdir, $2... executables. One line on stdout:
# "TRAILS_PREFLIGHT OK <host>" or "TRAILS_PREFLIGHT FAIL <check> <detail>".
_PROBE_SCRIPT = r"""
o=$1; shift
h=$(hostname -s 2>/dev/null || hostname)
t=$(mktemp "$o/.trails_preflight_${h}_XXXXXX" 2>&1) || {
    echo "TRAILS_PREFLIGHT FAIL outdir $o is not visible or not writable on $h: $t"; exit 0; }
rm -f "$t" 2>/dev/null || {
    echo "TRAILS_PREFLIGHT FAIL outdir cannot remove $t on $h"; exit 0; }
for x in "$@"; do
    case "$x" in
    */*) [ -x "$x" ] || {
        echo "TRAILS_PREFLIGHT FAIL executable $x is not visible or not executable on $h"; exit 0; } ;;
    *) command -v "$x" >/dev/null 2>&1 || {
        echo "TRAILS_PREFLIGHT FAIL executable $x is not on PATH on $h"; exit 0; } ;;
    esac
done
echo "TRAILS_PREFLIGHT OK $h"
"""

_RESULT = re.compile(r"^TRAILS_PREFLIGHT (OK|FAIL) ?(\S*) ?(.*)$", re.MULTILINE)


class NodePreflightError(RuntimeError):
    """One or more nodes failed the preflight; ``failures`` maps node -> (check, detail)."""

    def __init__(self, failures: dict[str, tuple[str, str]], n_nodes: int):
        self.failures = dict(failures)
        lines = [f"node {node}: {check} check failed: {detail}" for node, (check, detail) in failures.items()]
        super().__init__(
            f"Node preflight failed on {len(failures)} of {n_nodes} node(s), before any "
            "MD:\n  - " + "\n  - ".join(lines) + "\nExclude the node(s) (sbatch "
            "--exclude=...) or fix the path, then resubmit."
        )


def expand_hostlist(text: str) -> list[str]:
    """Expand a SLURM host list (``rbcn[009-010,016],rbgpu001``) into host names.

    Handles comma-separated groups, one bracketed range list per group and
    zero-padded ranges. ``scontrol show hostnames`` gives the same answer; this
    avoids a subprocess and works where scontrol is missing.
    """
    hosts: list[str] = []
    depth, start = 0, 0
    groups = []
    for i, ch in enumerate(text):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "," and depth == 0:
            groups.append(text[start:i])
            start = i + 1
    groups.append(text[start:])
    for group in (g.strip() for g in groups):
        if not group:
            continue
        m = re.fullmatch(r"([^\[\]]*)\[([^\[\]]+)\]([^\[\]]*)", group)
        if not m:
            if "[" in group or "]" in group:
                raise ValueError(f"cannot expand host list group {group!r} of {text!r}")
            hosts.append(group)
            continue
        prefix, ranges, suffix = m.groups()
        for part in ranges.split(","):
            lo, sep, hi = part.partition("-")
            if not lo.isdigit() or (sep and not hi.isdigit()):
                raise ValueError(f"bad range {part!r} in host list {text!r}")
            width = len(lo)
            for n in range(int(lo), int(hi if sep else lo) + 1):
                hosts.append(f"{prefix}{n:0{width}d}{suffix}")
    return hosts


def node_preflight_plan(config: Any, environ: dict[str, str] | None = None) -> dict | None:
    """What to check where, or None when this is not a multi-node launch.

    Returns ``{"srun": ..., "nodes": [...], "executables": [...]}``.
    """
    env = os.environ if environ is None else environ
    engine = config.engine
    if engine.md_engine != "gromacs":
        return None
    launcher = [str(x) for x in (engine.gromacs_mdrun_launcher or [])]
    if not launcher or os.path.basename(launcher[0]) != "srun":
        return None
    execution = getattr(config, "execution", None)
    if execution is not None and getattr(execution, "backend", "local") != "local":
        return None
    if not env.get("SLURM_JOB_ID"):
        return None
    nodelist = env.get("SLURM_JOB_NODELIST") or env.get("SLURM_NODELIST") or ""
    try:
        nodes = expand_hostlist(nodelist)
    except ValueError as exc:
        logging.warning("Node preflight skipped: %s", exc)
        return None
    if len(nodes) < 2:
        return None
    executables = [str(engine.gromacs_executable)]
    last = launcher[-1]
    if len(launcher) > 1 and "/" in last and not last.startswith("-"):
        executables.append(last)  # the launcher's node-side wrapper
    return {"srun": launcher[0], "nodes": nodes, "executables": executables}


def _srun_command(srun: str, node: str, outdir: str, executables: list[str]) -> list[str]:
    return [
        srun,
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=1",
        "--job-name=trails-preflight",
        "-w",
        node,
        "/bin/sh",
        "-c",
        _PROBE_SCRIPT,
        "trails-preflight",
        outdir,
        *executables,
    ]


def _check_node(
    srun: str, node: str, outdir: str, executables: list[str], timeout: float
) -> tuple[str, str, str]:
    """(status, check, detail) of one node; status "OK" or "FAIL"."""
    cmd = _srun_command(srun, node, outdir, executables)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "FAIL", "response", f"no answer within {timeout:g} s (srun step hung or node unresponsive)"
    except OSError as exc:
        return "FAIL", "srun", f"cannot start {srun!r}: {exc}"
    found = _RESULT.findall(proc.stdout or "")
    if found:
        status, check, detail = found[-1]
        if status == "OK":
            return "OK", "", check  # check field holds the host name
        return "FAIL", check or "unknown", detail.strip()
    tail = " ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
    return "FAIL", "srun", f"step exited {proc.returncode} without a result: {tail or 'no output'}"


def run_node_preflight(
    nodes: list[str],
    outdir: str | Path,
    executables: list[str],
    srun: str = "srun",
    timeout: float | None = None,
) -> dict[str, str]:
    """Check every node; return {node: reported host} or raise NodePreflightError."""
    timeout = NODE_PREFLIGHT_TIMEOUT_S if timeout is None else float(timeout)
    outdir = str(Path(outdir).resolve())
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, min(len(nodes), MAX_PARALLEL_STEPS))) as pool:
        results = list(
            pool.map(lambda n: _check_node(srun, n, outdir, executables, timeout), nodes)
        )
    failures = {
        node: (check, detail)
        for node, (status, check, detail) in zip(nodes, results, strict=True)
        if status != "OK"
    }
    if failures:
        raise NodePreflightError(failures, len(nodes))
    hosts = {node: detail for node, (_, _, detail) in zip(nodes, results, strict=True)}
    logging.info(
        "Node preflight: %d node(s) OK in %.1f s (outdir %s writable; %s resolve): %s",
        len(nodes),
        time.perf_counter() - start,
        outdir,
        ", ".join(executables),
        ", ".join(nodes),
    )
    return hosts
