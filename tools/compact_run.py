#!/usr/bin/env python
"""Shrink a finished TRAILS-MD run to protein-only trajectories (optionally deleting
the full-system files once the compact copy has been verified).

Usage::

    python tools/compact_run.py RUN_DIR --tpr REF_TPR [--keep-selection "protein"]
        [--merge 5] [--bank-frames FILE] [--delete [--allow-incomplete]]

Writes into ``RUN_DIR/compact/``:

* ``protein.pdb`` -- topology of the kept selection (coordinates of the first frame);
* ``protein_iter_<a>-<b>.xtc`` -- the selection for every walker segment of
  iterations ``a..b`` (up to ``--merge`` consecutive iterations per file), ordered by
  iteration, then walker, then time. Coordinates, box, step, time and XTC precision
  are copied frame by frame as stored (no unwrapping, no fitting);
* ``segments.tsv`` -- one row per segment: iteration, walker, parent iteration/walker/
  frame (``NA`` when unknown or none), n_frames, merged file, first frame index of the
  segment inside that file;
* ``bank_full.xtc`` + ``bank_frames.tsv`` -- full-system frames listed by
  ``--bank-frames`` (TSV with columns iteration, walker, frame);
* ``manifest.json`` -- the verified state (per-segment source size/mtime, merged-file
  sha256, lineage and its provenance);
* ``VERIFIED`` -- written only when every check of this invocation passed.

Verification (always): per segment the frame count equals the source; the selection
coordinates of the first, middle and last frame equal the source within 0.002 nm (box,
time and step must match too); every frame of every merged file must decode; per
iteration the walker count and total frame count equal ``output.log``.

``--delete`` (only after a fully successful verification in the SAME invocation)
removes, for every verified segment except those of the protected iterations (the
highest ``iter_*`` directory and the highest logged iteration), the source
``iteration_<k>_<i>.xtc``, its ``.gpu.json`` sidecar and the hidden MDAnalysis
``.<name>_offsets.npz``/``.lock`` files; then prunes ``checkpoints/`` to the last two
complete checkpoints through ``CheckpointManager.prune`` (which moves the history
deltas of the pruned checkpoints to ``checkpoints/history_archive/``; 1.1.x made the
oldest kept checkpoint self-contained instead). Nothing else is removed: ``*.endstate.npz`` (full-system
positions + velocities), ``cvs.npz``, ``features.npz``, ``failed_walker_*`` quarantine
folders and stray files stay. Before the first source is unlinked, ``RUN_DIR/COMPACTED``
is written durably; the core refuses to resume a run carrying it.

``--delete`` is refused (exit 1, nothing deleted) when any ``iter_*`` directory has no
``output.log`` row -- the signature of a run still in progress or crashed mid-iteration
-- unless ``--allow-incomplete`` is given; when an earlier ``--delete`` already removed
every candidate, it exits 0 saying so (and prunes no checkpoint under such a run). It
is also refused as a whole when a candidate ``iter_*`` directory or source file is a
symlink or resolves outside RUN_DIR; that refusal leaves ``compact/VERIFIED`` in place
(it says nothing against the verified compact copy).

When ``compact/VERIFIED`` exists, ``manifest.json`` must match its ``manifest_sha256``;
otherwise every invocation refuses (exit 1, VERIFIED kept) until the manifest is
restored or ``compact/`` is moved aside.

An iteration whose ``output.log`` row records failed walkers may hold more trajectory
files than successful walkers (a failed walker's partial file). The checkpoint
history's ``trajectories`` (the segments the core kept) then name the ones to compact;
the others are left untouched. Without that record the iteration is refused.

Lineage (parent of each walker) comes from the core's own records in the checkpoint
history (``walker_parents``/``next_walker_parents``). For iterations no checkpoint
covers, ``output.log``'s ``spawn_indices`` are decoded against the per-segment frame
counts, but only if that decoding reproduces the checkpoint lineage exactly on every
iteration both cover; otherwise the parent is written as ``NA``.

Exit status: 0 on success (including a run with nothing left to do); 1 on any
verification or consistency failure (nothing is deleted), on a refused ``--delete``, or
when checkpoint pruning fails after a verified deletion; 2 on usage errors (bad
arguments, missing RUN_DIR or bank file, ``--merge < 1``).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOL_NM = 0.002
KEEP_CHECKPOINTS = 2
MANIFEST_VERSION = 1
SEG_RE = re.compile(r"^iteration_(\d+)_(\d+)\.xtc$")
ITER_DIR_RE = re.compile(r"^iter_(\d+)$")
KEY_RE = re.compile(r"^(-?\d+):(\d+):(\d+)$")
# Never ``.endstate.npz``: it holds full-system positions AND velocities that are
# not in compact/ (needed to continue dynamics), so it is always kept.
SIDECAR_SUFFIXES = (".gpu.json",)
COMPACTED_MARKER = "COMPACTED"  # must match trails_md.core.COMPACTED_MARKER
SEGMENT_COLUMNS = [
    "iteration",
    "walker",
    "parent_iteration",
    "parent_walker",
    "parent_frame",
    "n_frames",
    "merged_file",
    "first_frame_index",
]

log = logging.getLogger("compact_run")


class CompactError(Exception):
    """A verification or consistency failure: nothing may be deleted."""


class Refusal(CompactError):
    """A refusal that says nothing against ``compact/``: VERIFIED is left as it is.

    Raised for an unsafe ``--delete`` target (symlink, unexpected path) found after
    this invocation verified ``compact/``, and for a ``manifest.json`` that does not
    match the ``manifest_sha256`` recorded in VERIFIED (kept, so that every later
    invocation refuses too instead of trusting the changed manifest)."""


# ----------------------------------------------------------------------------- I/O
def _xtc(path: Path | str, mode: str = "r"):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    return XTCFile(str(path), mode)


def _write_frame(fh: Any, frame: Any, xyz: np.ndarray, n_written: int) -> None:
    """Write one frame, copying box/step/time/precision from the source frame."""
    fh.write(xyz, frame.box, frame.step, frame.time, frame.prec)


def _unlink(path: Path) -> None:
    path.unlink()


# XTC stores frames of at most this many atoms uncompressed, as float32 and with no
# precision field (libmdaxdr then returns an undefined ``prec``, e.g. 3e-41).
XTC_UNCOMPRESSED_MAX_ATOMS = 9


def _frame_digest(h: Any, xyz: np.ndarray, frame: Any) -> None:
    """Fold one frame into a segment checksum: what the merged file stores, box,
    time and step.

    ``xyz`` is the kept selection, so the merged file has ``len(xyz)`` atoms. Above
    ``XTC_UNCOMPRESSED_MAX_ATOMS`` it is compressed on the source's precision grid:
    coordinates are folded in quantised to that grid, plus ``prec`` (unchanged since
    1.1, so existing manifests verify). At or below it the file holds float32 and no
    precision: the float32 coordinates are folded in and ``prec`` (undefined on read)
    is not."""
    arr = np.asarray(xyz)
    if arr.shape[0] <= XTC_UNCOMPRESSED_MAX_ATOMS:
        h.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        h.update(np.asarray(frame.box, dtype="<f4").tobytes())
        h.update(np.asarray([frame.time], dtype="<f4").tobytes())
        h.update(np.asarray([frame.step], dtype="<f8").tobytes())
        return
    h.update(np.rint(np.asarray(xyz, dtype=np.float64) * frame.prec).astype("<i8").tobytes())
    h.update(np.asarray(frame.box, dtype="<f4").tobytes())
    h.update(np.asarray([frame.time], dtype="<f4").tobytes())
    h.update(np.asarray([frame.step, frame.prec], dtype="<f8").tobytes())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> bool:
    """Write ``text`` atomically; skip (return False) when the content is unchanged."""
    if path.exists() and path.read_text() == text:
        return False
    tmp = path.with_name(f".{path.name}.partial")
    with open(tmp, "w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return True


def _stat_sig(path: Path) -> tuple[int, int]:
    st = path.stat()
    return int(st.st_size), int(st.st_mtime_ns)


# ------------------------------------------------------------------------ run scan
def read_output_log(run_dir: Path) -> tuple[dict[str, str], dict[int, dict[str, str]]]:
    path = run_dir / "output.log"
    if not path.is_file():
        raise CompactError(f"{path} not found: cannot tell which iterations completed.")
    meta: dict[str, str] = {}
    cols: list[str] | None = None
    rows: dict[int, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            body = line[1:].strip()
            if "=" in body:
                key, value = body.split("=", 1)
                meta[key.strip()] = value.strip()
        elif line.startswith("iteration\t"):
            cols = line.split("\t")
        elif line[:1].isdigit() and cols:
            parts = line.split("\t")
            # A resumed run may log an iteration twice; the later row describes the
            # files now on disk.
            rows[int(parts[0])] = dict(zip(cols, parts, strict=False))
    if cols is None:
        raise CompactError(f"{path} has no column header line.")
    for needed in ("successful_walkers", "failed_walkers", "frames_this_iteration", "spawn_indices"):
        if needed not in cols:
            raise CompactError(f"{path} lacks the '{needed}' column.")
    return meta, rows


def check_manifest_against_verified(compact_dir: Path) -> None:
    """When ``compact/VERIFIED`` exists, ``manifest.json`` must be the manifest it
    vouches for: its sha256 equals VERIFIED's ``manifest_sha256``. Raises Refusal
    (VERIFIED kept) otherwise; no VERIFIED, nothing to check."""
    verified = compact_dir / "VERIFIED"
    if not verified.is_file():
        return
    manifest = compact_dir / "manifest.json"
    try:
        want = json.loads(verified.read_text())["manifest_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refusal(
            f"{verified} is unreadable or names no manifest_sha256 ({exc}); inspect "
            "compact/, or move it aside to rebuild"
        ) from exc
    if not manifest.is_file():
        raise Refusal(f"{verified} exists but {manifest} is missing; inspect compact/")
    have = _sha256(manifest)
    if have != want:
        raise Refusal(
            f"{manifest} does not match the manifest_sha256 recorded in {verified} "
            f"({have[:12]} != {want[:12]}): it changed after verification. Restore it, "
            "or move compact/ aside to rebuild"
        )


def survivor_walkers(run_dir: Path) -> dict[int, list[int]]:
    """Walker file indices the core kept per iteration (checkpoint history
    ``trajectories``: the surviving segments, in order); {} when unavailable."""
    root = run_dir / "checkpoints"
    iters = _complete_checkpoint_iters(root)
    if not iters:
        return {}
    try:
        from trails_md.checkpoints.manager import reconstruct_history

        history = reconstruct_history(root, iters[-1])
    except Exception as exc:  # noqa: BLE001 - optional evidence; refuse without it
        log.warning("checkpoint history unreadable (%s); survivors unavailable", exc)
        return {}
    out: dict[int, list[int]] = {}
    for k, entry in history.items():
        if not (isinstance(k, int) and isinstance(entry, dict)):
            continue
        idx = []
        for t in entry.get("trajectories") or []:
            m = SEG_RE.match(Path(str(t)).name)
            if m is None or int(m.group(1)) != k:
                idx = []
                break
            idx.append(int(m.group(2)))
        if idx:
            out[k] = idx
    return out


def _int_field(row: dict[str, str], key: str) -> int:
    try:
        return int(row[key])
    except (KeyError, ValueError) as exc:
        raise CompactError(f"output.log row {row.get('iteration')}: bad '{key}' value") from exc


def scan_iter_dirs(run_dir: Path) -> dict[int, Path]:
    out = {}
    for path in run_dir.iterdir():
        m = ITER_DIR_RE.match(path.name)
        if m and path.is_dir():
            out[int(m.group(1))] = path
    return out


def scan_segments(iter_dir: Path, k: int) -> dict[int, Path]:
    out = {}
    for path in iter_dir.iterdir():
        m = SEG_RE.match(path.name)
        if m and int(m.group(1)) == k and path.is_file():
            out[int(m.group(2))] = path
    return out


# -------------------------------------------------------------------- build/verify
def _build_group(
    run_dir: Path,
    compact: Path,
    iterations: list[int],
    present: dict[int, dict[int, Path]],
    sel_idx: np.ndarray,
    n_top: int,
) -> dict[str, Any]:
    name = f"protein_iter_{iterations[0]}-{iterations[-1]}.xtc"
    tmp = compact / f".{name}.partial"
    segments: list[dict[str, Any]] = []
    n_written = 0
    try:
        with _xtc(tmp, "w") as out:
            for k in iterations:
                for w in sorted(present[k]):
                    src = present[k][w]
                    sig_before = _stat_sig(src)
                    first = n_written
                    digest = hashlib.sha256()
                    with _xtc(src) as fh:
                        if fh.n_atoms != n_top:
                            raise CompactError(
                                f"{src}: {fh.n_atoms} atoms, topology has {n_top}"
                            )
                        n_off = len(fh.offsets)
                        for _ in range(n_off):
                            frame = fh.read()
                            xyz = frame.x[sel_idx]
                            _frame_digest(digest, xyz, frame)
                            _write_frame(out, frame, xyz, n_written)
                            n_written += 1
                    if n_off == 0:
                        raise CompactError(f"{src} contains no frames")
                    if _stat_sig(src) != sig_before:
                        raise CompactError(f"{src} changed while it was being read")
                    segments.append(
                        {
                            "iteration": k,
                            "walker": w,
                            "source": str(src.relative_to(run_dir)),
                            "n_frames": n_written - first,
                            "first_frame_index": first,
                            # every frame of the source as read, to be matched
                            # against every frame of the merged file
                            "frames_sha256": digest.hexdigest(),
                        }
                    )
    except OSError as exc:
        raise CompactError(f"reading/writing failed while building {name}: {exc}") from exc
    _fsync_file(tmp)
    os.replace(tmp, compact / name)
    return {"file": name, "iterations": list(iterations), "segments": segments}


def _check_frame(label: str, src_frame: Any, merged_frame: Any, src_xyz: np.ndarray) -> None:
    diff = float(np.max(np.abs(src_xyz - merged_frame.x))) if src_xyz.size else 0.0
    if not diff <= TOL_NM:  # also catches NaN
        raise CompactError(f"{label}: coordinates differ by {diff:.4g} nm (> {TOL_NM})")
    if not np.allclose(src_frame.box, merged_frame.box, rtol=0, atol=1e-6):
        raise CompactError(f"{label}: box differs")
    if not np.isclose(src_frame.time, merged_frame.time, rtol=1e-7, atol=1e-6):
        raise CompactError(f"{label}: time {merged_frame.time} != source {src_frame.time}")
    if int(src_frame.step) != int(merged_frame.step):
        raise CompactError(f"{label}: step differs")


def _verify_group(
    run_dir: Path,
    compact: Path,
    group: dict[str, Any],
    sel_idx: np.ndarray,
    n_top: int,
    require_sources: bool,
) -> None:
    """Verify one merged file against its sources; fills sha256/size/n_frames and
    each present source's size/mtime signature. Raises CompactError on any failure."""
    path = compact / group["file"]
    if not path.is_file():
        raise CompactError(f"{path} is missing")
    segs = group["segments"]
    wanted: dict[int, tuple[dict[str, Any], int]] = {}
    ends: list[int] = []  # exclusive end index of each segment in the merged file
    running = 0
    for seg in segs:
        n = int(seg["n_frames"])
        if n <= 0 or int(seg["first_frame_index"]) != running:
            raise CompactError(f"{group['file']}: inconsistent segment table")
        if not seg.get("frames_sha256"):
            raise CompactError(f"{group['file']}: segment without frame checksum")
        for j in sorted({0, n // 2, n - 1}):
            wanted[running + j] = (seg, j)
        running += n
        ends.append(running)
    try:
        with _xtc(path) as fh:
            if fh.n_atoms != len(sel_idx):
                raise CompactError(f"{path}: {fh.n_atoms} atoms, selection has {len(sel_idx)}")
            n = len(fh.offsets)
            if n != running:
                raise CompactError(f"{path}: {n} frames, segments sum to {running}")
            merged: dict[int, Any] = {}
            s = 0
            digest = hashlib.sha256()
            # Decode EVERY frame: proves the file is intact end to end, and checks each
            # frame against the checksum of the source frames taken while copying.
            for i in range(n):
                frame = fh.read()
                _frame_digest(digest, frame.x, frame)
                if i in wanted:
                    merged[i] = frame
                if i + 1 == ends[s]:
                    if digest.hexdigest() != segs[s]["frames_sha256"]:
                        raise CompactError(
                            f"{group['file']} iteration {segs[s]['iteration']} walker "
                            f"{segs[s]['walker']}: merged frames differ from the source "
                            "frames copied (per-frame checksum mismatch)"
                        )
                    s += 1
                    digest = hashlib.sha256()
    except OSError as exc:
        raise CompactError(f"{path} cannot be decoded: {exc}") from exc

    for seg in segs:
        src = run_dir / seg["source"]
        label = f"{group['file']} iteration {seg['iteration']} walker {seg['walker']}"
        if not src.exists():
            if require_sources:
                raise CompactError(f"{label}: source {src} is missing")
            continue  # deleted after an earlier verification; covered by sha256
        sig = _stat_sig(src)
        n_seg = int(seg["n_frames"])
        try:
            with _xtc(src) as fh:
                if fh.n_atoms != n_top:
                    raise CompactError(f"{src}: {fh.n_atoms} atoms, topology has {n_top}")
                n_src = len(fh.offsets)
                if n_src != n_seg:
                    raise CompactError(f"{label}: source has {n_src} frames, compact {n_seg}")
                for j in sorted({0, n_seg // 2, n_seg - 1}):
                    fh.seek(j)
                    sf = fh.read()
                    _check_frame(
                        f"{label} frame {j}", sf, merged[seg["first_frame_index"] + j], sf.x[sel_idx]
                    )
        except OSError as exc:
            raise CompactError(f"{label}: source {src} cannot be read: {exc}") from exc
        if _stat_sig(src) != sig:
            raise CompactError(f"{src} changed while it was being verified")
        seg["src_size"], seg["src_mtime_ns"] = sig
    group["n_frames"] = running
    group["size"] = path.stat().st_size
    group["sha256"] = _sha256(path)


def read_bank_rows(path: Path) -> list[tuple[int, int, int]]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise CompactError(f"{path} is empty")
    header = lines[0].split()
    try:
        cols = [header.index(c) for c in ("iteration", "walker", "frame")]
    except ValueError as exc:
        raise CompactError(f"{path}: header must name iteration, walker, frame") from exc
    rows = []
    for ln in lines[1:]:
        parts = ln.split()
        try:
            rows.append(tuple(int(parts[c]) for c in cols))
        except (IndexError, ValueError) as exc:
            raise CompactError(f"{path}: bad row {ln!r}") from exc
    if not rows:
        raise CompactError(f"{path} lists no frames")
    return rows  # type: ignore[return-value]


def _build_bank(
    run_dir: Path, compact: Path, rows: list[tuple[int, int, int]], present, n_frames_of
) -> dict[str, Any]:
    tmp = compact / ".bank_full.xtc.partial"
    entries = []
    try:
        with _xtc(tmp, "w") as out:
            for i, (k, w, f) in enumerate(rows):
                src = present.get(k, {}).get(w)
                if src is None:
                    raise CompactError(f"bank frame {(k, w, f)}: source segment not on disk")
                if not 0 <= f < n_frames_of[(k, w)]:
                    raise CompactError(f"bank frame {(k, w, f)}: frame out of range")
                with _xtc(src) as fh:
                    fh.seek(f)
                    frame = fh.read()
                _write_frame(out, frame, frame.x, i)
                entries.append({"row": [k, w, f], "source": str(src.relative_to(run_dir))})
    except OSError as exc:
        raise CompactError(f"building bank_full.xtc failed: {exc}") from exc
    _fsync_file(tmp)
    os.replace(tmp, compact / "bank_full.xtc")
    return {"file": "bank_full.xtc", "rows": [list(r) for r in rows], "entries": entries}


def _verify_bank(run_dir: Path, compact: Path, bank: dict[str, Any], n_top: int) -> None:
    path = compact / bank["file"]
    if not path.is_file():
        raise CompactError(f"{path} is missing")
    try:
        with _xtc(path) as fh:
            if fh.n_atoms != n_top:
                raise CompactError(f"{path}: {fh.n_atoms} atoms, full system has {n_top}")
            n = len(fh.offsets)
            if n != len(bank["entries"]):
                raise CompactError(f"{path}: {n} frames, {len(bank['entries'])} requested")
            frames = [fh.read() for _ in range(n)]
    except OSError as exc:
        raise CompactError(f"{path} cannot be decoded: {exc}") from exc
    for frame, entry in zip(frames, bank["entries"], strict=True):
        src = run_dir / entry["source"]
        if not src.exists():
            continue  # source deleted after an earlier verification; sha256 covers it
        k, w, f = entry["row"]
        try:
            with _xtc(src) as fh:
                fh.seek(f)
                sf = fh.read()
        except OSError as exc:
            raise CompactError(f"bank source {src} cannot be read: {exc}") from exc
        _check_frame(f"bank frame {(k, w, f)}", sf, frame, sf.x)
    bank["size"] = path.stat().st_size
    bank["sha256"] = _sha256(path)


# ------------------------------------------------------------------------- lineage
def _complete_checkpoint_iters(root: Path) -> list[int]:
    out = []
    if root.is_dir():
        for path in root.iterdir():
            m = ITER_DIR_RE.match(path.name)
            if m and path.is_dir() and (path / "format_version").exists():
                out.append(int(m.group(1)))
    return sorted(out)


def _parse_key(key: Any) -> tuple[int, int, int] | None:
    m = KEY_RE.match(str(key)) if key is not None else None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def checkpoint_lineage(
    run_dir: Path, walkers: dict[int, list[int]], n_frames: dict[tuple[int, int], int]
) -> dict[int, dict[int, tuple[int, int, int] | None]]:
    """Lineage recorded by the core in the (delta-reconstructed) checkpoint history.

    History keys are ``iteration:walker:frame`` where ``walker`` is the position among
    that iteration's SURVIVING walkers; it is mapped back to the file index through the
    entry's ``trajectories`` list. An iteration whose records do not match the files
    is left out (-> NA) rather than guessed.
    """
    root = run_dir / "checkpoints"
    iters = _complete_checkpoint_iters(root)
    if not iters:
        return {}
    try:
        from trails_md.checkpoints.manager import reconstruct_history

        history = reconstruct_history(root, iters[-1])
    except Exception as exc:  # noqa: BLE001 - lineage is metadata; NA beats a crash
        log.warning("checkpoint history unreadable (%s); lineage from it unavailable", exc)
        return {}
    hist = {k: v for k, v in history.items() if isinstance(k, int) and isinstance(v, dict)}

    def raw_walker(i: int, s: int) -> int | None:
        if i == -1:
            return 0 if s == 0 else None  # the single initial trajectory
        trajs = (hist.get(i) or {}).get("trajectories")
        if trajs:
            if s >= len(trajs):
                return None
            m = SEG_RE.match(Path(str(trajs[s])).name)
            return int(m.group(2)) if m and int(m.group(1)) == i else None
        survivors = walkers.get(i)
        return survivors[s] if survivors and s < len(survivors) else None

    def resolve(key: Any) -> tuple[int, int, int] | None | str:
        parsed = _parse_key(key)
        if parsed is None:
            return None if key in (None, "initial") else "bad"
        pi, ps, pf = parsed
        pw = raw_walker(pi, ps)
        if pw is None:
            return "bad"
        if pi >= 0 and not 0 <= pf < n_frames.get((pi, pw), -1):
            return "bad"
        return (pi, pw, pf)

    out: dict[int, dict[int, Any]] = {}
    for k in sorted(i for i in hist if i >= 0 and i in walkers):
        entry = hist[k]
        parents = entry.get("walker_parents")
        if parents is None or len(parents) != len(walkers[k]):
            continue
        row = {}
        for s, key in enumerate(parents):
            w = raw_walker(k, s)
            p = resolve(key)
            if w is None or p == "bad":
                row = None
                break
            row[w] = p
        if row is not None and sorted(row) == walkers[k]:
            out[k] = row
    # next_walker_parents of the newest entry are the parents of the next iteration;
    # walker j of that iteration is file index j (survivors keep their index).
    top = max((i for i in hist if i >= 0), default=None)
    if top is not None and top + 1 in walkers and top + 1 not in out:
        nxt = hist[top].get("next_walker_parents") or []
        row = {}
        for w in walkers[top + 1]:
            p = resolve(nxt[w]) if w < len(nxt) else "bad"
            if p == "bad":
                row = None
                break
            row[w] = p
        if row is not None:
            out[top + 1] = row
    return out


def log_lineage(
    meta: dict[str, str],
    rows: dict[int, dict[str, str]],
    walkers: dict[int, list[int]],
    n_frames: dict[tuple[int, int], int],
) -> dict[int, dict[int, tuple[int, int, int]]]:
    """Decode ``spawn_indices`` of row k into parents of iteration k+1.

    Pool model: the core's cumulative pool (all iterations <= k, survivors in file
    order), or the current iteration only for weighted ensemble. History windows,
    an injected initial trajectory or dropped iterations break this model; the
    caller only trusts the result after cross-checking it against the checkpoint.
    """
    local = meta.get("spawn_scheme") == "we"
    out: dict[int, dict[int, tuple[int, int, int]]] = {}
    for k in sorted(rows):
        if k + 1 not in walkers or k not in walkers:
            continue
        try:
            spawn = [int(x) for x in json.loads(rows[k]["spawn_indices"])]
        except (ValueError, TypeError):
            continue
        pool_iters = [k] if local else [i for i in sorted(walkers) if i <= k]
        if not local and pool_iters != list(range(k + 1)):
            continue
        pool = [(i, w, n_frames[(i, w)]) for i in pool_iters for w in walkers[i]]
        total = sum(n for _, _, n in pool)
        if not local:
            try:
                if int(rows[k].get("cumulative_frames", "")) != total:
                    continue
            except ValueError:
                continue
        row = {}
        for w in walkers[k + 1]:
            if w >= len(spawn) or not 0 <= spawn[w] < total:
                row = None
                break
            idx = spawn[w]
            for i, pw, n in pool:
                if idx < n:
                    row[w] = (i, pw, idx)
                    break
                idx -= n
        if row is not None:
            out[k + 1] = row
    return out


def derive_lineage(run_dir, meta, rows, walkers, n_frames):
    ck = checkpoint_lineage(run_dir, walkers, n_frames)
    lg = log_lineage(meta, rows, walkers, n_frames)
    overlap = [k for k in lg if k in ck and k >= 1]
    agree = bool(overlap) and all(lg[k] == ck[k] for k in overlap)
    if overlap and not agree:
        log.warning("output.log spawn_indices disagree with checkpoint lineage; not using them")
    lineage: dict[tuple[int, int], Any] = {}
    source: dict[int, str] = {}
    for k in sorted(walkers):
        if k in ck:
            row, src = ck[k], "checkpoint"
        elif k in lg and agree:
            row, src = lg[k], "output_log"
        else:
            row, src = {}, "none"
        for w in walkers[k]:
            lineage[(k, w)] = row.get(w)
        source[k] = src if any(v is not None for v in row.values()) else "none"
    return lineage, source


# ---------------------------------------------------------------------------- main
def _write_protein_pdb(top: str, sel_idx: np.ndarray, merged: Path, out: Path) -> None:
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader
    from MDAnalysis.lib.mdamath import triclinic_box

    with _xtc(merged) as fh:
        frame = fh.read()
    u = mda.Universe(top)
    coords = np.zeros((1, u.atoms.n_atoms, 3), dtype=np.float32)
    coords[0, sel_idx] = frame.x * 10.0
    u.load_new(coords, format=MemoryReader)
    u.dimensions = triclinic_box(*(frame.box * 10.0))
    tmp = out.with_name(f".{out.name}.partial.pdb")
    u.atoms[sel_idx].write(str(tmp))
    _fsync_file(tmp)
    os.replace(tmp, out)


def _sidecars(src: Path) -> list[Path]:
    return [Path(f"{src}{s}") for s in SIDECAR_SUFFIXES] + [
        src.parent / f".{src.name}_offsets.npz",
        src.parent / f".{src.name}_offsets.lock",
    ]


def _human(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024  # type: ignore[assignment]
    return str(n)


def _source_bytes(run_dir: Path) -> int:
    total = 0
    for k, d in scan_iter_dirs(run_dir).items():
        for p in scan_segments(d, k).values():
            total += p.stat().st_size
    return total


def compact(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()  # resolved ONCE; all paths derive from it
    compact_dir = run_dir / "compact"
    compact_dir.mkdir(exist_ok=True)
    lock_fd = os.open(str(compact_dir / ".compact.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(lock_fd)
        raise CompactError(f"another compact_run holds {compact_dir}/.compact.lock") from exc
    try:
        return _compact_locked(args, run_dir, compact_dir)
    except Refusal:
        raise  # says nothing against compact/: VERIFIED stays as it is
    except BaseException:  # noqa: BLE001 - any failure leaves compact/ unvouched
        verified = compact_dir / "VERIFIED"
        if verified.exists():
            verified.unlink()
        raise
    finally:
        os.close(lock_fd)


def _compact_locked(args: argparse.Namespace, run_dir: Path, compact_dir: Path) -> int:
    import MDAnalysis as mda

    for stale in compact_dir.glob(".*.partial*"):
        stale.unlink()  # our own temp files from an interrupted invocation

    meta, rows = read_output_log(run_dir)
    iter_dirs = scan_iter_dirs(run_dir)
    if not rows:
        raise CompactError("output.log records no completed iteration")
    manifest_path = compact_dir / "manifest.json"
    check_manifest_against_verified(compact_dir)
    prev = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if prev is not None and prev.get("version") != MANIFEST_VERSION:
        raise CompactError(f"{manifest_path}: unsupported manifest version")

    u = mda.Universe(args.tpr)
    n_top = int(u.atoms.n_atoms)
    sel_idx = np.asarray(u.select_atoms(args.keep_selection).indices, dtype=np.int64)
    if sel_idx.size == 0:
        raise CompactError(f"selection {args.keep_selection!r} matches no atoms")
    sel_sha = hashlib.sha256(sel_idx.tobytes()).hexdigest()
    if prev is not None and (
        prev["n_atoms_topology"] != n_top or prev["selection_sha256"] != sel_sha
    ):
        raise CompactError(
            "topology/selection differ from the ones compact/ was built with "
            f"({prev['selection']!r}, {prev['n_atoms_topology']} atoms)"
        )

    completed = sorted(rows)
    protected = {max(rows)} | ({max(iter_dirs)} if iter_dirs else set())
    skipped = sorted(k for k in iter_dirs if k not in rows)
    if skipped:
        log.warning("iter dirs without an output.log row (left untouched): %s", skipped)

    prev_groups = list(prev["groups"]) if prev else []
    prev_iter = {k: g for g in prev_groups for k in g["iterations"]}

    # Current source files of every completed iteration, checked against output.log.
    present: dict[int, dict[int, Path]] = {}
    survivors: dict[int, list[int]] | None = None
    for k in completed:
        present[k] = scan_segments(iter_dirs[k], k) if k in iter_dirs else {}
        row = rows[k]
        n_ok = _int_field(row, "successful_walkers")
        known_ws = (
            {s["walker"] for s in prev_iter[k]["segments"] if s["iteration"] == k}
            if k in prev_iter
            else None
        )
        suspicious = len(present[k]) > n_ok or (
            known_ws is not None and bool(set(present[k]) - known_ws)
        )
        if suspicious and _int_field(row, "failed_walkers") > 0:
            # A failed walker may leave its partial trajectory in iter_k/ (OpenMM:
            # a recovery attempt that fails again). The core's own record of the
            # surviving segments tells them apart; without it, refuse below.
            if survivors is None:
                survivors = survivor_walkers(run_dir)
            ok = survivors.get(k)
            if ok is not None and len(ok) == n_ok:
                left = sorted(set(present[k]) - set(ok))
                if left:
                    log.warning(
                        "iteration %d: walker file(s) %s are not among the segments "
                        "the core kept (failed walkers); left untouched, not "
                        "compacted.", k, left,
                    )
                present[k] = {w: f for w, f in present[k].items() if w in set(ok)}
        if k in prev_iter:
            known = {s["walker"] for s in prev_iter[k]["segments"] if s["iteration"] == k}
            extra = sorted(set(present[k]) - known)
            if extra:
                raise CompactError(f"iteration {k}: walker files {extra} are not in the manifest")
        else:
            if len(present[k]) != n_ok:
                raise CompactError(
                    f"iteration {k}: output.log records {n_ok} successful walkers, "
                    f"found {len(present[k])} trajectory files {sorted(present[k])} "
                    "(missing source segment?)"
                )
            if _int_field(row, "failed_walkers") == 0 and sorted(present[k]) != list(range(n_ok)):
                raise CompactError(f"iteration {k}: unexpected walker indices {sorted(present[k])}")

    # Plan: keep verified groups, rebuild changed ones whose sources all exist, build new.
    keep, rebuild = [], []
    for g in prev_groups:
        srcs = [run_dir / s["source"] for s in g["segments"]]
        all_present = all(p.exists() for p in srcs)
        changed = [
            str(p)
            for p, s in zip(srcs, g["segments"], strict=True)
            if p.exists() and _stat_sig(p) != (s.get("src_size"), s.get("src_mtime_ns"))
        ]
        if changed and not all_present:
            raise CompactError(
                f"{g['file']}: source(s) {changed} changed after compaction but other "
                "sources of this merged file were already deleted; it cannot be rebuilt. "
                "Inspect manually."
            )
        if changed:
            unlogged = [k for k in g["iterations"] if k not in present]
            if unlogged:
                raise CompactError(
                    f"{g['file']}: sources changed but iteration(s) {unlogged} have no "
                    "output.log row; cannot rebuild"
                )
        (rebuild if changed else keep).append(g)
    new_iters = [k for k in completed if k not in prev_iter]
    chunks: list[list[int]] = [list(g["iterations"]) for g in rebuild]
    cur: list[int] = []
    for k in new_iters:
        if cur and (len(cur) == args.merge or k != cur[-1] + 1):
            chunks.append(cur)
            cur = []
        cur.append(k)
    if cur:
        chunks.append(cur)

    bank_rows = read_bank_rows(Path(args.bank_frames)) if args.bank_frames else None
    prev_bank = prev.get("bank") if prev else None
    if bank_rows is not None and prev_bank is not None and prev_bank["rows"] != [list(r) for r in bank_rows]:
        raise CompactError(
            "compact/bank_full.xtc already holds a different frame list; move it "
            "(and bank_frames.tsv) away first if you really want to replace it"
        )
    build_bank = bank_rows is not None and prev_bank is None

    pdb = compact_dir / "protein.pdb"
    if chunks or build_bank or not pdb.exists():
        verified = compact_dir / "VERIFIED"
        if verified.exists():
            verified.unlink()  # compact/ is about to change: unverified until proven

    built = [
        _build_group(run_dir, compact_dir, chunk, present, sel_idx, n_top) for chunk in chunks
    ]
    groups = sorted(keep + built, key=lambda g: g["iterations"][0])
    built_ids = {id(g) for g in built}

    # Verify everything (built groups must have every source; kept ones may not).
    errors: list[str] = []
    for g in groups:
        is_built = id(g) in built_ids
        expected_sha = None if is_built else g.get("sha256")
        try:
            _verify_group(run_dir, compact_dir, g, sel_idx, n_top, require_sources=is_built)
            if expected_sha is not None and g["sha256"] != expected_sha:
                raise CompactError(
                    f"{g['file']}: checksum differs from the verified one (modified or corrupted)"
                )
        except CompactError as exc:
            errors.append(str(exc))
    if errors:
        raise CompactError("verification failed:\n  " + "\n  ".join(errors))

    seg_n = {(s["iteration"], s["walker"]): int(s["n_frames"]) for g in groups for s in g["segments"]}
    walkers: dict[int, list[int]] = {}
    for k, w in sorted(seg_n):
        walkers.setdefault(k, []).append(w)
    for k in completed:
        n_ok = _int_field(rows[k], "successful_walkers")
        n_fr = _int_field(rows[k], "frames_this_iteration")
        got = sum(seg_n[(k, w)] for w in walkers.get(k, []))
        if len(walkers.get(k, [])) != n_ok or got != n_fr:
            raise CompactError(
                f"iteration {k}: compact holds {len(walkers.get(k, []))} segments / {got} "
                f"frames, output.log records {n_ok} / {n_fr}"
            )

    bank = None
    if build_bank:
        bank = _build_bank(run_dir, compact_dir, bank_rows, present, seg_n)
    elif prev_bank is not None:
        bank = dict(prev_bank)
    if bank is not None:
        expected_sha = None if build_bank else bank.get("sha256")
        _verify_bank(run_dir, compact_dir, bank, n_top)
        if expected_sha is not None and bank["sha256"] != expected_sha:
            raise CompactError("bank_full.xtc: checksum differs from the verified one")
        if build_bank:
            _atomic_write_text(compact_dir / "bank_frames.tsv", Path(args.bank_frames).read_text())

    if not pdb.exists():
        _write_protein_pdb(args.tpr, sel_idx, compact_dir / groups[0]["file"], pdb)
    if mda.Universe(str(pdb)).atoms.n_atoms != len(sel_idx):
        raise CompactError(f"{pdb} does not hold the {len(sel_idx)} selected atoms")

    lineage, lineage_src = derive_lineage(run_dir, meta, rows, walkers, seg_n)
    old_lineage = (prev or {}).get("lineage", {})
    old_src = (prev or {}).get("lineage_source", {})
    for (k, w), p in lineage.items():
        stored = old_lineage.get(f"{k}:{w}")
        if p is None and stored is not None:  # e.g. checkpoint lost since last run
            lineage[(k, w)] = tuple(stored)
            lineage_src[k] = old_src.get(str(k), lineage_src[k])

    tsv = ["\t".join(SEGMENT_COLUMNS)]
    for g in groups:
        for s in g["segments"]:
            p = lineage.get((s["iteration"], s["walker"]))
            parent = [str(x) for x in p] if p else ["NA"] * 3
            tsv.append(
                "\t".join(
                    [str(s["iteration"]), str(s["walker"]), *parent, str(s["n_frames"]),
                     g["file"], str(s["first_frame_index"])]
                )
            )
    manifest = {
        "version": MANIFEST_VERSION,
        "selection": args.keep_selection,
        "n_atoms_topology": n_top,
        "n_atoms_selection": int(len(sel_idx)),
        "selection_sha256": sel_sha,
        "tolerance_nm": TOL_NM,
        "groups": groups,
        "bank": bank,
        "lineage": {f"{k}:{w}": list(p) for (k, w), p in sorted(lineage.items()) if p},
        "lineage_source": {str(k): v for k, v in sorted(lineage_src.items())},
    }
    manifest_text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    _atomic_write_text(compact_dir / "segments.tsv", "\n".join(tsv) + "\n")
    _atomic_write_text(manifest_path, manifest_text)
    _atomic_write_text(
        compact_dir / "VERIFIED",
        json.dumps(
            {
                "manifest_sha256": hashlib.sha256(manifest_text.encode()).hexdigest(),
                "segments": len(seg_n),
                "frames": sum(seg_n.values()),
                "tolerance_nm": TOL_NM,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n",
    )

    _fsync_dir(compact_dir)  # every rename above is durable before anything is unlinked

    bytes_before = _source_bytes(run_dir)
    deleted: int = 0
    pruned: Any = []
    pending = _pending_sources(run_dir, groups, protected) if args.delete else []
    refused_live = bool(args.delete and skipped and not args.allow_incomplete and pending)
    # Nothing left to delete (an earlier --delete did it): a live-looking iteration
    # dir is no reason to refuse, but checkpoints are not pruned under a run that
    # may still be writing them.
    idle_live = bool(args.delete and skipped and not args.allow_incomplete and not pending)
    if args.delete and not refused_live and not idle_live:
        deleted, pruned = _delete(run_dir, compact_dir, groups, protected)
    bytes_after = _source_bytes(run_dir)
    compact_bytes = sum(p.stat().st_size for p in compact_dir.iterdir() if p.is_file())

    print(f"compact_run: {run_dir}")
    print(
        f"  segments: {len(seg_n)} in {len(groups)} merged file(s) "
        f"(iterations {completed[0]}-{completed[-1]}; {len(built)} file(s) built this run)"
    )
    print(f"  frames: {sum(seg_n.values())}; atoms kept: {len(sel_idx)}/{n_top}")
    print(f"  lineage source per iteration: {manifest['lineage_source']}")
    print(
        f"  full-system xtc bytes before: {_human(bytes_before)}, after: {_human(bytes_after)}; "
        f"compact/ bytes: {_human(compact_bytes)}"
    )
    if args.delete and not pending:
        print("  --delete: nothing left to delete (every verified source outside the "
              f"protected iterations {sorted(protected)} is already deleted)"
              + (f"; checkpoints pruned: {pruned}" if not idle_live else
                 f"; checkpoints not pruned: iteration dir(s) {skipped} have no "
                 "output.log row (run may be live)"))
    elif args.delete and not refused_live:
        print(f"  deleted {deleted} file(s); protected iterations {sorted(protected)}; "
              f"checkpoints pruned: {pruned}")
    if skipped:
        print(f"  WARNING: iteration dirs without output.log row left untouched: {skipped}")
    print("  status: VERIFIED")
    if refused_live:
        print(
            f"compact_run: ERROR: iteration dir(s) {skipped} have no output.log row: the run "
            "may still be running (or crashed mid-iteration). --delete refused, nothing "
            "deleted; compact/ is verified. Re-run with --allow-incomplete if the run is "
            "certainly finished.",
            file=sys.stderr,
        )
        return 1
    if isinstance(pruned, str):
        print(f"compact_run: ERROR: checkpoint pruning {pruned}; trajectories were deleted "
              "as verified, checkpoints/ left as the manager left it.", file=sys.stderr)
        return 1
    return 0


def _tool_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001 - provenance only
        return None


def _write_compacted_marker(run_dir: Path, compact_dir: Path, iterations: list[int]) -> None:
    """Durably mark RUN_DIR as compacted BEFORE the first source is unlinked: the core
    refuses to resume such a run (its cumulative spawning pool is gone)."""
    import datetime

    marker = run_dir / COMPACTED_MARKER
    previous: list[int] = []
    if marker.exists():
        try:
            previous = [int(k) for k in json.loads(marker.read_text()).get("iterations_deleted", [])]
        except (ValueError, TypeError, AttributeError):
            previous = []
    payload = {
        "compacted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tool": "tools/compact_run.py",
        "tool_commit": _tool_commit(),
        "iterations_deleted": sorted(set(previous) | set(iterations)),
        "compact_dir": str(compact_dir),
    }
    tmp = marker.with_name(f".{marker.name}.partial")
    with open(tmp, "w") as handle:
        handle.write(json.dumps(payload, indent=1) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, marker)
    _fsync_dir(run_dir)


def _pending_sources(
    run_dir: Path, groups: list[dict[str, Any]], protected: set[int]
) -> list[Path]:
    """Verified source XTCs of unprotected iterations still on disk (what
    ``--delete`` would remove; sidecars aside)."""
    out = []
    for g in groups:
        for s in g["segments"]:
            if int(s["iteration"]) in protected:
                continue
            src = run_dir / s["source"]
            if src.exists() or src.is_symlink():
                out.append(src)
    return out


def _delete(
    run_dir: Path, compact_dir: Path, groups: list[dict[str, Any]], protected: set[int]
) -> tuple[int, Any]:
    """Remove verified full-system sources. Every candidate is checked before the
    first deletion; any surprise aborts with nothing removed."""
    if not (compact_dir / "VERIFIED").is_file():
        raise CompactError("VERIFIED missing; refusing to delete")
    plan: list[Path] = []
    xtc_iters: set[int] = set()
    for g in groups:
        for s in g["segments"]:
            k, w = int(s["iteration"]), int(s["walker"])
            if k in protected:
                continue
            iter_dir = run_dir / f"iter_{k}"
            src = run_dir / s["source"]
            m = SEG_RE.match(src.name)
            if (
                src.parent != iter_dir
                or m is None
                or (int(m.group(1)), int(m.group(2))) != (k, w)
            ):
                raise Refusal(f"refusing to delete unexpected path {src}")
            # Never follow links out of RUN_DIR: refuse the whole delete instead.
            if iter_dir.is_symlink() or src.is_symlink():
                raise Refusal(f"{iter_dir} or {src} is a symlink; refusing to delete")
            if iter_dir.exists() and iter_dir.resolve() != iter_dir:
                raise Refusal(f"{iter_dir} resolves outside RUN_DIR; refusing to delete")
            if src.exists():
                if src.resolve().parent != iter_dir.resolve():
                    raise Refusal(f"{src} resolves outside {iter_dir}; refusing to delete")
                if _stat_sig(src) != (s.get("src_size"), s.get("src_mtime_ns")):
                    raise CompactError(f"{src} changed since verification; refusing to delete")
                plan.append(src)
                xtc_iters.add(k)
            plan.extend(p for p in _sidecars(src) if p.exists())
    if xtc_iters:
        _write_compacted_marker(run_dir, compact_dir, sorted(xtc_iters))
    for path in plan:
        _unlink(path)
    pruned: list[int] = []
    ckpt = run_dir / "checkpoints"
    if ckpt.is_dir():
        from trails_md.checkpoints.manager import CheckpointManager

        try:
            pruned = CheckpointManager(str(ckpt)).prune(KEEP_CHECKPOINTS)
        except Exception as exc:  # noqa: BLE001 - report, keep compact/ verified
            return len(plan), f"FAILED ({exc})"
    return len(plan), pruned


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compact a finished TRAILS-MD run to protein-only trajectories."
    )
    p.add_argument("run_dir")
    p.add_argument("--tpr", required=True, help="reference topology (any MDAnalysis-readable)")
    p.add_argument("--keep-selection", default="protein")
    p.add_argument("--merge", type=int, default=5, help="iterations per merged file")
    p.add_argument("--bank-frames", help="TSV (iteration, walker, frame) of full-system frames to keep")
    p.add_argument("--delete", action="store_true", help="delete verified full-system sources")
    p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="allow --delete although some iter_* directory has no output.log row "
        "(i.e. the run may still be running or crashed mid-iteration)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.merge < 1:
        parser.error("--merge must be >= 1")  # exit 2
    if not Path(args.run_dir).is_dir():
        parser.error(f"{args.run_dir} is not a directory")
    if args.bank_frames and not Path(args.bank_frames).is_file():
        parser.error(f"--bank-frames {args.bank_frames} not found")
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        return compact(args)
    except CompactError as exc:
        print(f"compact_run: ERROR: {exc}\nNothing was deleted.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # Run as a script from a checkout: make ``trails_md`` importable.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
