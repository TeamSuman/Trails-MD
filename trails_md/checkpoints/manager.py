import json
import logging
import os
import pickle
import shutil
import time
from pathlib import Path
from typing import Any

# NOTE: ``torch`` is imported lazily inside the methods that need it so that
# checkpoint bookkeeping (scanning for the resume target, reconstructing the
# delta history) works in a light environment without torch — e.g. a CPU-only
# login node running ``trails-md-path`` — and only the neural-CV save/load paths
# pull it in.

# On-disk checkpoint format version. Bump when the layout changes; ``load``
# tolerates older checkpoints (a missing version file is treated as v1).
# 3 (1.2.0): pruning moves the history delta of a deleted checkpoint into
# ``history_archive/`` instead of rewriting the oldest kept delta (see ``prune``);
# version 2 (1.1.x) directories are read and pruned the same way.
CHECKPOINT_FORMAT_VERSION = 3

# Where ``prune`` keeps the history deltas of deleted checkpoints, as
# ``delta_<iteration>.pkl`` (moved there by rename, never rewritten).
HISTORY_ARCHIVE = "history_archive"

# Stored in ``scaler.pkl`` (format 3) when the scaler is the space model's own
# ``scaler`` attribute: it is pickled once, inside ``space_model.pkl``, and
# ``load`` returns that same object.
SCALER_IN_SPACE_MODEL = "trails_md:scaler-is-space_model.scaler"

# Marker file written last by ``save``; its presence is the sole signal that a
# checkpoint directory is complete and safe to resume from.
_COMPLETION_MARKER = "format_version"

# Temporary name of a checkpoint directory being deleted by ``prune``.
_PRUNING_PREFIX = ".pruning_"

# ``checkpoints/abandoned_<UTC time>/``: where ``move_newer_aside`` puts the
# checkpoints newer than the one a run resumed from (never read as checkpoints:
# resume, history reconstruction and prune only look at ``checkpoints/iter_*``).
ABANDONED_PREFIX = "abandoned_"

# CV methods whose projection network lives in ``space_model.fitted`` as a
# torch module and is additionally snapshotted as ``model.pt``.
_TORCH_ENCODER_MODES = ("tvae", "vampnet", "spib")


def _open_fresh(tmp: Path, mode: str = "wb"):
    """Open ``tmp`` for writing as a NEW inode: unlink, then O_CREAT|O_EXCL.

    A temporary file left by a kill can be a hard link to another checkpoint's
    file (``_save_space_model`` links ``space_model.pkl.tmp`` to the previous
    model before renaming it). Opening it with "wb" would truncate and rewrite
    that shared inode, i.e. the older, complete checkpoint. Every temporary file
    this module writes goes through here.
    """
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    return os.fdopen(fd, mode)


def _atomic_write_text(text: str, path: Path) -> None:
    """Write ``text`` to a fresh ``<path>.tmp``, fsync it, then rename it onto
    ``path`` (the rename is made durable by the caller's directory fsync)."""
    tmp = path.with_name(path.name + ".tmp")
    with _open_fresh(tmp, "w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_pickle(obj: Any, path: Path) -> None:
    """Pickle ``obj`` to ``path`` atomically (write tmp, fsync, then os.replace).

    Prevents a crash mid-write (e.g. an HPC walltime kill) from leaving a
    truncated file — important for delta history, where every checkpoint's
    ``history.pkl`` is needed to reconstruct the full history on resume. The
    ``fsync`` before the rename means the bytes are durable even across a node
    power-loss / networked-FS client failover, not just a process kill.
    """
    tmp = path.with_name(path.name + ".tmp")
    with _open_fresh(tmp) as handle:
        pickle.dump(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    """``_atomic_pickle`` for bytes already pickled."""
    tmp = path.with_name(path.name + ".tmp")
    with _open_fresh(tmp) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _fsync_dir(path: Path) -> None:
    """Make renames inside ``path`` durable (best effort; not all filesystems)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _is_complete_checkpoint(iter_dir: Path) -> bool:
    """A checkpoint dir is resumable only once its completion marker exists."""
    return (iter_dir / _COMPLETION_MARKER).exists()


def _iter_number(path: Path) -> int:
    return int(path.name.removeprefix("iter_"))


def _complete_checkpoint_iters(checkpoint_root: Path) -> list[int]:
    """Iteration numbers of *complete* checkpoint directories, ascending."""
    return sorted(
        _iter_number(path)
        for path in checkpoint_root.glob("iter_*")
        if path.is_dir()
        and path.name.removeprefix("iter_").isdigit()
        and _is_complete_checkpoint(path)
    )


def _archived_delta_iters(checkpoint_root: Path) -> list[int]:
    """Iterations whose history delta ``prune`` moved into ``history_archive/``."""
    archive = checkpoint_root / HISTORY_ARCHIVE
    if not archive.is_dir():
        return []
    out = []
    for path in archive.glob("delta_*.pkl"):
        number = path.name.removeprefix("delta_").removesuffix(".pkl")
        if number.isdigit():
            out.append(int(number))
    return sorted(out)


def _delta_file(checkpoint_root: Path, iteration: int) -> Path | None:
    """The history delta written by checkpoint ``iteration``: in its own directory,
    or in ``history_archive/`` once that checkpoint was pruned. None if neither."""
    own = checkpoint_root / f"iter_{iteration}" / "history.pkl"
    if own.exists():
        return own
    archived = checkpoint_root / HISTORY_ARCHIVE / f"delta_{iteration}.pkl"
    return archived if archived.exists() else None


def reconstruct_history(
    checkpoint_root: Path, iteration: int, ignore_missing: bool = False
) -> dict[Any, Any]:
    """Merge the delta history files (for all iterations ``<= iteration``) into
    the full cumulative history.

    A delta lives in its checkpoint's ``iter_<k>/history.pkl``, or in
    ``history_archive/delta_<k>.pkl`` after that checkpoint was pruned. The deltas
    merged are those of the complete checkpoints ``<= iteration`` plus the archived
    ones that the checkpoint's ``history_chain.json`` lists (all archived ones
    ``<= iteration`` for a checkpoint without a chain file). Each key normally
    lives in exactly one delta; on overlap the newer checkpoint wins. If required
    deltas are missing or unreadable, or the chain file itself cannot be read (it
    alone says which archived deltas belong to this checkpoint), raises
    RuntimeError unless ``ignore_missing=True`` is passed; then an unreadable chain
    file is logged as an ERROR and every archived delta ``<= iteration`` is merged.
    """
    iters = {it for it in _complete_checkpoint_iters(checkpoint_root) if it <= iteration}

    # Integrity check: each checkpoint records the delta chain it depends on. If a
    # required delta was pruned/lost after the fact, the reconstructed history is
    # incomplete — surface that LOUDLY instead of silently dropping keys.
    chain_file = checkpoint_root / f"iter_{iteration}" / "history_chain.json"
    required: list[int] | None = None
    if chain_file.exists():
        try:
            listed = json.loads(chain_file.read_text())
            if not isinstance(listed, list):
                raise ValueError(f"not a list: {type(listed).__name__}")
            required = [int(x) for x in listed]
        except (json.JSONDecodeError, OSError, ValueError, TypeError) as exc:
            # Never read an unreadable chain as an empty one: that dropped every
            # archived delta (the pruned iterations) without a word.
            msg = (
                f"Delta-checkpoint history chain {chain_file} is unreadable ({exc}): "
                "which archived history deltas (under "
                f"{checkpoint_root / HISTORY_ARCHIVE}) belong to checkpoint "
                f"iter_{iteration} is unknown. Resume from another complete "
                "checkpoint, or pass ignore_missing=True (--ignore-missing-history) to "
                f"merge every archived delta <= {iteration}."
            )
            if not ignore_missing:
                raise RuntimeError(msg) from exc
            logging.error("%s Merging every archived delta.", msg)
            required = None
    if required is not None:
        missing = [r for r in required if _delta_file(checkpoint_root, r) is None]
        if missing:
            msg = (
                f"Delta-checkpoint history chain is broken: history deltas for "
                f"iteration(s) {missing} are missing (pruned or lost). The reconstructed "
                f"history would be INCOMPLETE and lineage/MSM over those iterations "
                f"is unreliable — resume from a self-contained/earlier checkpoint or pass ignore_missing=True."
            )
            if not ignore_missing:
                raise RuntimeError(msg)
            logging.error(msg)
    archived = [it for it in _archived_delta_iters(checkpoint_root) if it <= iteration]
    if required is not None:
        archived = [it for it in archived if it in set(required)]
    iters.update(archived)

    full: dict[Any, Any] = {}
    for it in sorted(iters):
        hist_file = _delta_file(checkpoint_root, it)
        if hist_file is None:
            continue
        try:
            with open(hist_file, "rb") as handle:
                part = pickle.load(handle)
        except Exception as exc:  # noqa: BLE001 - tolerate a corrupt delta
            msg = f"Unreadable history delta {hist_file}: {exc}"
            if not ignore_missing:
                raise RuntimeError(msg) from exc
            logging.warning("Skipping unreadable history delta %s: %s", hist_file, exc)
            continue
        if isinstance(part, dict):
            full.update(part)
    return full


class CheckpointManager:
    """Handles serialization and reconstruction of the sampler state to allow exact deterministic restarts."""

    def __init__(self, checkpoint_dir: str, keep: int | None = None, create: bool = True):
        if keep is not None and keep < 1:
            raise ValueError("keep must be >= 1 (or None to keep every checkpoint)")
        self.keep = keep
        self.checkpoint_dir = Path(checkpoint_dir)
        # Bytes, path and stat of the model pickle this manager wrote last.
        self._last_model: dict[str, Any] | None = None
        if create:  # False: read-only use (``trails-md --check``)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        iteration: int,
        space_model: Any,
        scaler: Any,
        bin_state: dict[str, Any],
        history: dict[str, Any],
        sampler_state: dict[str, Any] | None = None,
    ) -> None:
        """Save a complete state snapshot."""
        start = time.perf_counter()
        iter_dir = self.checkpoint_dir / f"iter_{iteration}"
        iter_dir.mkdir(exist_ok=True)
        # Rewriting an existing directory (a resumed run reaching this iteration
        # again, or a checkpoint torn by a kill): take its completion marker away
        # first, durably, so a kill during the rewrite leaves an incomplete
        # checkpoint, never a complete-looking mix of the old and new files.
        marker = iter_dir / _COMPLETION_MARKER
        if marker.exists():
            marker.unlink()
            _fsync_dir(iter_dir)

        # 1. Save Space Model (TVAE or TICA). The pickle holds the whole model:
        # TICA estimator, torch encoder and scaler included. Nothing of it is
        # written a second time: no ``model.pkl`` (1.0), no ``model.pt`` (1.1.x, a
        # copy of the encoder weights already in the pickle), and the scaler file
        # names the model's scaler instead of pickling it again. ``load`` still
        # reads those files from older checkpoints. A model whose pickle is
        # byte-identical to the previous checkpoint's (no refit in between) is a
        # hard link to that file instead of a second copy (``_save_space_model``).
        model_note = ""
        if space_model is not None:
            model_note = self._save_space_model(space_model, iter_dir / "space_model.pkl")
        stale_pt = iter_dir / "model.pt"
        if stale_pt.exists():  # left by an older version in a rewritten directory
            stale_pt.unlink()

        # 2. Save Feature Scaler (a marker when it is the model's own scaler).
        if space_model is not None and scaler is getattr(space_model, "scaler", None):
            _atomic_pickle(SCALER_IN_SPACE_MODEL, iter_dir / "scaler.pkl")
        else:
            _atomic_pickle(scaler, iter_dir / "scaler.pkl")

        # 3. Save Bins & Spawn History
        _atomic_pickle(bin_state, iter_dir / "bin_state.pkl")

        # Delta checkpointing: each file stores only the history since the last
        # checkpoint. load()/reconstruct_history() merge the deltas back into the
        # full history. Writes are atomic so a crash can't truncate a delta and
        # break the chain.
        last_ckpt = self._get_latest_checkpoint_before(iteration)
        delta_history = {
            k: v for k, v in history.items() if k > last_ckpt and k <= iteration
        }
        _atomic_pickle(delta_history, iter_dir / "history.pkl")

        # Record the delta chain this checkpoint depends on (all prior complete
        # checkpoints plus this one). reconstruct_history() uses it to detect and
        # loudly report a broken chain (a delta pruned/lost after the fact) rather
        # than silently returning an incomplete history.
        # Deltas archived by pruning stay part of the chain.
        chain = sorted(
            {it for it in _complete_checkpoint_iters(self.checkpoint_dir) if it < iteration}
            | {it for it in _archived_delta_iters(self.checkpoint_dir) if it < iteration}
            | {iteration}
        )
        _atomic_write_text(json.dumps(chain), iter_dir / "history_chain.json")

        if sampler_state is not None:
            _atomic_pickle(sampler_state, iter_dir / "sampler_state.pkl")

        # Write the format marker last: its presence signals a complete checkpoint.
        # Every file above was fsynced before its rename; one directory fsync makes
        # those renames durable before the marker can be, one more the marker.
        _fsync_dir(iter_dir)
        _atomic_write_text(str(CHECKPOINT_FORMAT_VERSION), iter_dir / _COMPLETION_MARKER)
        _fsync_dir(iter_dir)
        logging.info(
            "Checkpoint iter_%d saved in %.2f s (%d bytes written%s).",
            iteration,
            time.perf_counter() - start,
            sum(
                p.stat().st_size
                for p in iter_dir.iterdir()
                if p.is_file() and not (model_note and p.name == "space_model.pkl")
            ),
            model_note,
        )

        if self.keep is not None:
            self.prune(self.keep)

    def _save_space_model(self, space_model: Any, path: Path) -> str:
        """Write the model pickle, or hard-link the previous checkpoint's identical one.

        Returns a note for the log when linked ("" when written). The model is
        pickled once, to bytes, which are compared with the bytes of the model file
        this manager wrote last (kept in memory: a byte comparison costs ~0.1 s for a
        0.7 GB TICA model, a digest ~0.8 s). Equal bytes: the new file is a hard
        link to that file (checked unchanged since: inode, size, mtime). Checkpoint
        files are only ever replaced, never modified in place, so linked bytes
        cannot change under a link. Any failure to link (file gone, another
        filesystem, no hard links) falls back to writing.
        """
        data = pickle.dumps(space_model)
        last = self._last_model
        if last is not None and last["path"] != path and last["data"] == data:
            tmp = path.with_name(path.name + ".tmp")
            try:
                st = os.stat(last["path"])
                if (st.st_ino, st.st_size, st.st_mtime_ns) == last["stat"]:
                    tmp.unlink(missing_ok=True)
                    os.link(last["path"], tmp)
                    # rename() onto a link of the same inode does nothing and
                    # leaves tmp behind (POSIX): the target already holds the bytes.
                    os.replace(tmp, path)
                    if tmp.exists():
                        tmp.unlink()
                    self._last_model = {**last, "path": path}
                    return f"; model unchanged, hard-linked to {last['path'].parent.name}"
            except OSError:
                pass
        _atomic_write_bytes(data, path)
        st = os.stat(path)
        self._last_model = {
            "data": data,
            "path": path,
            "stat": (st.st_ino, st.st_size, st.st_mtime_ns),
        }
        return ""

    def prune(self, keep: int) -> list[int]:
        """Delete all but the newest ``keep`` complete checkpoints; return those deleted.

        History is stored as backward-chaining deltas, so a deleted checkpoint's
        delta is still needed by every newer one. It is moved (one rename, the bytes
        unchanged) to ``history_archive/delta_<k>.pkl`` before the directory is
        removed; ``reconstruct_history`` reads it there. No kept file is rewritten:
        neither a kept delta nor a kept ``history_chain.json`` (1.1.0 rewrote the
        oldest kept delta to the full history, O(history) bytes per prune). A crash
        at any point leaves a loadable set: a delta is in its directory or in the
        archive, and an interrupted deletion is finished by the next prune.
        Incomplete directories are never touched.
        """
        self._finish_interrupted_prunes()
        iters = _complete_checkpoint_iters(self.checkpoint_dir)
        if len(iters) <= keep:
            return []
        start = time.perf_counter()
        doomed = iters[:-keep]
        archive = self.checkpoint_dir / HISTORY_ARCHIVE
        archive.mkdir(exist_ok=True)
        moved = moved_bytes = 0
        for it in doomed:
            delta = self.checkpoint_dir / f"iter_{it}" / "history.pkl"
            if delta.exists():
                moved_bytes += delta.stat().st_size
                os.replace(delta, archive / f"delta_{it}.pkl")
                moved += 1
        _fsync_dir(archive)
        _fsync_dir(self.checkpoint_dir)

        for it in doomed:
            # Rename first (atomic), then delete: a kill during the deletion leaves
            # a hidden ``.pruning_iter_N`` (never read as a checkpoint; removed by
            # the next prune), not a half-deleted ``iter_N``.
            doomed_dir = self.checkpoint_dir / f"iter_{it}"
            trash = self.checkpoint_dir / f"{_PRUNING_PREFIX}iter_{it}"
            if trash.exists():
                shutil.rmtree(trash)
            os.replace(doomed_dir, trash)
            shutil.rmtree(trash)
        logging.info(
            "Pruned checkpoints %s in %.2f s (%d history delta(s), %d bytes, moved "
            "unchanged to %s/; no kept file rewritten).",
            doomed,
            time.perf_counter() - start,
            moved,
            moved_bytes,
            HISTORY_ARCHIVE,
        )
        return doomed

    def move_newer_aside(self, iteration: int) -> Path | None:
        """Move every checkpoint directory newer than ``iteration`` (complete or
        not) into ``checkpoints/abandoned_<UTC time>/``, when ``iteration`` is older
        than the newest complete checkpoint; return that directory (None: nothing
        to move).

        Called by ``trails-md --resume N`` after restoring checkpoint N, under the
        run lock and before the resumed run saves anything. The newer checkpoints
        belong to the abandoned branch: left in place, a later ``--resume latest``
        would load one of them, pruning would count them among the newest kept,
        and a save reaching one of their iterations would rewrite it. They are
        moved unchanged (one rename each), never deleted. ``history_archive/``
        holds only deltas older than every kept checkpoint, so nothing in it moves.
        """
        complete = _complete_checkpoint_iters(self.checkpoint_dir)
        if not complete or iteration >= complete[-1]:
            return None
        newer = sorted(
            (
                path
                for path in self.checkpoint_dir.glob("iter_*")
                if path.is_dir()
                and path.name.removeprefix("iter_").isdigit()
                and _iter_number(path) > iteration
            ),
            key=_iter_number,
        )
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        backup = self.checkpoint_dir / f"{ABANDONED_PREFIX}{stamp}"
        suffix = 1
        while backup.exists():
            backup = self.checkpoint_dir / f"{ABANDONED_PREFIX}{stamp}_{suffix}"
            suffix += 1
        backup.mkdir()
        for path in newer:
            os.replace(path, backup / path.name)
        _fsync_dir(backup)
        _fsync_dir(self.checkpoint_dir)
        logging.warning(
            "Resumed from checkpoint iter_%d, older than the newest complete checkpoint "
            "iter_%d: moved the %d newer checkpoint(s) of the abandoned run (%s) to %s "
            "(nothing deleted).",
            iteration,
            complete[-1],
            len(newer),
            ", ".join(p.name for p in newer),
            backup,
        )
        return backup

    def _finish_interrupted_prunes(self) -> None:
        """Delete what an interrupted prune left under its temporary names."""
        if not self.checkpoint_dir.is_dir():
            return
        for trash in self.checkpoint_dir.glob(f"{_PRUNING_PREFIX}iter_*"):
            if trash.is_dir():
                shutil.rmtree(trash)
                logging.info("Removed %s left by an interrupted checkpoint prune.", trash)

    def load(
        self,
        iteration: int,
        space_model: Any = None,
        ignore_missing_history: bool = False,
    ) -> tuple[Any, Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Restore the state exactly as it was at the specified iteration."""
        iter_dir = self.checkpoint_dir / f"iter_{iteration}"
        if not iter_dir.exists():
            raise FileNotFoundError(
                f"Checkpoint for iteration {iteration} not found at {iter_dir}"
            )
        if not _is_complete_checkpoint(iter_dir):
            raise FileNotFoundError(
                f"Checkpoint {iter_dir} is incomplete (no '{_COMPLETION_MARKER}' "
                "marker) — it was likely truncated by a crash mid-save. Resume "
                "from an earlier complete checkpoint or remove this directory."
            )
        self._check_format_version(iter_dir)

        # 1. Load model weights
        if (iter_dir / "space_model.pkl").exists():
            with open(iter_dir / "space_model.pkl", "rb") as f:
                space_model = pickle.load(f)
        elif hasattr(space_model, "type"):
            if space_model.type in _TORCH_ENCODER_MODES:
                import torch

                if not (iter_dir / "model.pt").exists():
                    raise FileNotFoundError(
                        f"{space_model.type} model checkpoint missing in {iter_dir}"
                    )
                # map_location="cpu" so a GPU-trained checkpoint can be restored
                # on a CPU-only node (analysis / login node) or one with a
                # different GPU count; the module is moved back to its device by
                # the caller if needed.
                space_model.fitted.load_state_dict(
                    torch.load(iter_dir / "model.pt", map_location="cpu")
                )
                space_model.fitted.eval()
            elif space_model.type == "tica":
                if not (iter_dir / "model.pkl").exists():
                    raise FileNotFoundError(
                        f"TICA model checkpoint missing in {iter_dir}"
                    )
                with open(iter_dir / "model.pkl", "rb") as f:
                    space_model.model = pickle.load(f)

        # 2. Load scaler (format 3: the model's own scaler, stored once).
        with open(iter_dir / "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        if isinstance(scaler, str) and scaler == SCALER_IN_SPACE_MODEL:
            if space_model is None or not hasattr(space_model, "scaler"):
                raise RuntimeError(
                    f"{iter_dir}/scaler.pkl refers to the space model's scaler, "
                    "but the checkpoint holds no space model."
                )
            scaler = space_model.scaler

        # 3. Load bins & reconstruct the full (delta-checkpointed) history.
        with open(iter_dir / "bin_state.pkl", "rb") as f:
            bin_state = pickle.load(f)

        history = reconstruct_history(
            self.checkpoint_dir, iteration, ignore_missing=ignore_missing_history
        )

        state_path = iter_dir / "sampler_state.pkl"
        if state_path.exists():
            with open(state_path, "rb") as f:
                sampler_state = pickle.load(f)
        else:
            sampler_state = {}

        return space_model, scaler, bin_state, history, sampler_state

    @staticmethod
    def _check_format_version(iter_dir: Path) -> None:
        version_file = iter_dir / "format_version"
        version = 1
        if version_file.exists():
            try:
                version = int(version_file.read_text().strip())
            except ValueError:
                version = 1
        if version > CHECKPOINT_FORMAT_VERSION:
            logging.warning(
                "Checkpoint %s was written with format version %d, newer than the "
                "supported version %d; restore may be incomplete.",
                iter_dir,
                version,
                CHECKPOINT_FORMAT_VERSION,
            )

    def latest_iteration(self) -> int:
        # Only *complete* checkpoints are resumable: an incomplete ``iter_N``
        # (crash mid-save, missing the completion marker) must never be selected
        # as the resume target, otherwise ``load`` reads torn/absent files.
        complete = _complete_checkpoint_iters(self.checkpoint_dir)
        if not complete:
            raise FileNotFoundError(
                f"No complete checkpoints found under {self.checkpoint_dir}"
            )
        return complete[-1]

    def _get_latest_checkpoint_before(self, iteration: int) -> int | float:
        previous = [
            it
            for it in _complete_checkpoint_iters(self.checkpoint_dir)
            if it < iteration
        ]
        return previous[-1] if previous else -float("inf")
