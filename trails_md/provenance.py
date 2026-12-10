"""Run provenance: which TRAILS-MD source ran, where, with which thread settings (3.4).

Written at the start of every run (fresh or resumed) as the first lines of the
Python log and as one record appended to ``<outdir>/provenance.json`` (a JSON list,
one record per start; earlier records are never rewritten). A record holds:

- ``version`` and ``trails_md_file``: ``trails_md.__version__`` and the real import
  path (a ``PYTHONPATH`` override once made a log name the wrong commit);
- ``source_sha1``: sha1 over the sorted ``trails_md/**/*.py`` files of the imported
  package, computed exactly as
  ``find trails_md -name '*.py' | LC_ALL=C sort | xargs sha1sum | sha1sum`` run in
  the package's parent directory (the campaign launcher's ``py_sha1``), so the two
  can be compared;
- ``git_commit`` / ``git_dirty``: from ``git`` when it is installed and the package
  is the top level of a git work tree, else null (compute nodes have no git).
  ``git_dirty`` is ``git status --porcelain -- trails_md`` non-empty (the source
  that runs), null when it cannot be determined;
- ``thread_env``: the thread-count environment variables of the head process;
- ``gromacs_mdrun_ntomp``: the ``-ntomp`` the GROMACS engine resolves in the head's
  environment and where it came from (config, an environment fallback, or unset);
  walkers launched by the local backend inherit this environment.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROVENANCE_FILE = "provenance.json"
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_NTASKS_PER_NODE",
)
SLURM_ENV_VARS = ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_NUM_NODES")
# GromacsEngine.resolve_ntomp sources that are environment fallbacks.
ENV_NTOMP_SOURCES = ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK")


def package_dir() -> Path:
    import trails_md

    return Path(trails_md.__file__).resolve().parent


def source_sha1(pkg: Path | None = None) -> tuple[str, int]:
    """(sha1, number of files) over ``<pkg>/**/*.py``, as the shell pipeline above."""
    pkg = package_dir() if pkg is None else Path(pkg)
    rel = sorted(
        (str(p.relative_to(pkg.parent)) for p in pkg.rglob("*.py") if p.is_file()),
        key=lambda s: s.encode(),
    )
    listing = "".join(
        f"{hashlib.sha1((pkg.parent / r).read_bytes()).hexdigest()}  {r}\n" for r in rel
    )
    return hashlib.sha1(listing.encode()).hexdigest(), len(rel)


def _git(repo: Path, *args: str) -> str | None:
    if shutil.which("git") is None:
        return None
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(pkg: Path | None = None) -> tuple[str | None, bool | None]:
    """(commit, dirty) of the work tree whose top level holds the package; nulls if unknown."""
    pkg = package_dir() if pkg is None else Path(pkg)
    repo = pkg.parent
    top = _git(repo, "rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() != repo.resolve():
        return None, None
    commit = _git(repo, "rev-parse", "HEAD") or None
    status = _git(repo, "status", "--porcelain", "--", pkg.name)
    return commit, (None if status is None else bool(status))


def collect(core: Any, resume: Any = None) -> dict[str, Any]:
    """One provenance record for this start of ``core``'s run."""
    import trails_md

    sha1, n_files = source_sha1()
    commit, dirty = git_info()
    ntomp: dict[str, Any] | None = None
    engine = getattr(core, "engine", None)
    if hasattr(engine, "resolve_ntomp"):
        value, source = engine.resolve_ntomp()
        ntomp = {"value": value, "source": source}
    return {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resume": resume,
        "version": getattr(trails_md, "__version__", None),
        "trails_md_file": str(Path(trails_md.__file__).resolve()),
        "source_sha1": sha1,
        "source_files": n_files,
        "git_commit": commit,
        "git_dirty": dirty,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "python": platform.python_version(),
        "argv": list(sys.argv),
        "slurm": {k: os.environ.get(k) for k in SLURM_ENV_VARS},
        "thread_env": {k: os.environ.get(k) for k in THREAD_ENV_VARS},
        "md_engine": core.config.engine.md_engine,
        "gromacs_mdrun_ntomp": ntomp,
    }


def append_record(outdir: Path, record: dict[str, Any]) -> Path:
    """Append ``record`` to ``<outdir>/provenance.json`` atomically (tmp + rename).

    A file that cannot be read as a JSON list is never rewritten: the record then
    goes to ``provenance_<UTC>.json`` and a WARNING says why.
    """
    outdir = Path(outdir)
    path = outdir / PROVENANCE_FILE
    records: list = []
    if path.exists():
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(records, list):
                raise ValueError("not a JSON list")
        except (OSError, ValueError) as exc:
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            other = outdir / f"provenance_{stamp}.json"
            suffix = 1
            while other.exists():
                other = outdir / f"provenance_{stamp}_{suffix}.json"
                suffix += 1
            logging.warning(
                "%s is unreadable (%s); left as it is, this run's provenance goes to %s.",
                path,
                exc,
                other,
            )
            path, records = other, []
    records.append(record)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def log_header(record: dict[str, Any]) -> None:
    """The run header: the first INFO lines of the Python log."""
    git = (
        "git commit unknown (no git, or not a work tree)"
        if record["git_commit"] is None
        else f"git commit {record['git_commit']} (dirty: {record['git_dirty']})"
    )
    logging.info(
        "TRAILS-MD %s from %s; source sha1 %s (%d .py files); %s.",
        record["version"],
        record["trails_md_file"],
        record["source_sha1"],
        record["source_files"],
        git,
    )
    threads = ", ".join(f"{k}={v}" for k, v in record["thread_env"].items() if v is not None)
    ntomp = record["gromacs_mdrun_ntomp"]
    logging.info(
        "Run start on %s (pid %d, resume=%s, SLURM job %s): thread env %s%s.",
        record["host"],
        record["pid"],
        record["resume"],
        record["slurm"].get("SLURM_JOB_ID"),
        threads or "none set",
        ""
        if ntomp is None
        else f"; gromacs mdrun -ntomp {ntomp['value']} ({ntomp['source']})",
    )
    if ntomp is not None and ntomp["source"] in ENV_NTOMP_SOURCES:
        logging.warning(
            "engine.gromacs_mdrun_ntomp is not set: mdrun -ntomp %s comes from %s in "
            "the environment (head process; each walker resolves it in its own "
            "environment). Set gromacs_mdrun_ntomp to fix the thread count.",
            ntomp["value"],
            ntomp["source"],
        )


def write_run_header(core: Any, resume: Any = None) -> dict[str, Any] | None:
    """Log the run header and append the record to provenance.json (never raises)."""
    try:
        record = collect(core, resume)
    except Exception as exc:  # noqa: BLE001 - provenance must not stop a run
        logging.warning("Run provenance could not be collected: %s: %s", type(exc).__name__, exc)
        return None
    log_header(record)
    try:
        append_record(core.outdir, record)
    except OSError as exc:
        logging.warning("Could not write %s: %s", Path(core.outdir) / PROVENANCE_FILE, exc)
    return record
