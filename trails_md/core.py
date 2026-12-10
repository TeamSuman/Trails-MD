import importlib.util
import json
import logging
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

# Suppress common non-critical warnings from dependencies
warnings.filterwarnings(
    "ignore", message="Non-optimal GB parameters detected for GB model HCT"
)
warnings.filterwarnings("ignore", message="Reload offsets from trajectory")
warnings.filterwarnings("ignore", message=".*Reader has no dt information.*")
from typing import Any

import numpy as np
from pydantic import ValidationError

from trails_md.checkpoints.manager import CheckpointManager
from trails_md.config import TrailsMDConfig
from trails_md.engines.amber import amber_trajectory_suffix
from trails_md.engines.base import EngineFactory
from trails_md.logs import OUTPUT_LOG_COLUMNS, PHASE_COLUMNS
from trails_md.paths import build_frame_records, map_global_frame
from trails_md.reporting import IterationReporter
from trails_md.spaces import FeatureExtractor
from trails_md.spaces.registry import is_adaptive_space
from trails_md.spawners.base import SpawnerFactory
from trails_md.spawners.history import pooled_history_iterations, projection_dim
from trails_md.utils.seeds import SeedManager
from trails_md.workflows.parallel import run_iteration_parallel

COMPACTED_MARKER = "COMPACTED"  # written by tools/compact_run.py before deleting sources


def refuse_if_compacted(outdir: Path) -> None:
    """Raise if ``outdir`` was compacted: its cumulative spawning pool is gone."""
    marker = Path(outdir) / COMPACTED_MARKER
    if marker.exists():
        raise RuntimeError(
            f"{outdir} was compacted (see {marker}): its full-system trajectories were "
            "deleted after protein-only retention, so the run cannot be resumed or "
            "extended with cumulative-history spawning. Start a new run instead."
        )


# Settings that may legitimately differ between a checkpoint and the config of the
# run that resumes it; ``restore_checkpoint`` does not report them (nor does
# ``strict_resume`` refuse them). Dotted paths; an entry also covers every key below
# it. Where and how walkers are launched, how often checkpoints are kept, when the
# run stops and the outdir's spelling do not change what is sampled.
RESUME_IGNORED_SETTINGS: tuple[str, ...] = (
    "outdir",  # the resumed run's own directory (spelling may differ)
    "strict_resume",
    "checkpoint_freq",
    "checkpoint_keep",
    "refit_heldout_every",  # a diagnostic; never changes what is sampled
    "execution",  # scheduler, walltime, partition, workers, head pinning
    "spawning.convergence_patience",  # stop criteria
    "msm.convergence_criteria",
    "msm.convergence_mode",
    "msm.convergence_patience",
)

# projection_dtype: float32 only: history re-projection in chunks of at most this
# many bytes of float32 input per call (rows = bytes // (4 * input columns)); small
# enough to keep the scaled copy and the projection in cache.
PROJECTION_CHUNK_BYTES = 4 * 2**20

PRE_1_2_MEMORY_WARNING = (
    "resume from pre-1.2 checkpoint: feature memory rebuilt; not bit-equivalent"
)


def _flatten_settings(value: Any, prefix: str = "") -> dict[str, Any]:
    """Nested config dict -> {dotted.path: leaf value} (lists are leaves)."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, sub in value.items():
            out.update(_flatten_settings(sub, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def _resume_ignored(key: str) -> bool:
    return any(key == ign or key.startswith(ign + ".") for ign in RESUME_IGNORED_SETTINGS)


def _setting_text(value: Any) -> str:
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return repr(value)


def _log_data_rows(path: Path) -> list[int]:
    """Iterations of the data rows of an output.log (empty when absent)."""
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        field = line.split("\t", 1)[0]
        if field.isdigit() and "\t" in line:
            rows.append(int(field))
    return rows


# Outdir-level files a first attempt writes before its first output.log row
# (besides iter_0/), which a fresh run would read, append to or overwrite. When a
# fresh run finds them with iter_0/ and nothing else of the run, they are moved,
# with iter_0/, to ``incomplete_<UTC time>/`` (see :class:`IncompleteRunError`).
FIRST_ATTEMPT_ARTEFACTS: tuple[str, ...] = (
    r"iter_0",  # the iteration directory (trajectories, features, cvs)
    r"output\.log(\.tmp)?",  # header only: a row means a completed iteration
    r"refit_log\.tsv(\.tmp)?",  # the iteration-0 refit row
    r"refit_\d+_saliency(\.tmp)?\.npz",
    r"recycling_basis_state\.npz(\.tmp\.npz)?",  # reloaded by a later run
    r"convergence\.json",
    # One record per start (trails_md.provenance); like a header-only output.log it
    # alone does not mean a started run (e.g. a run stopped by a preflight).
    r"provenance(_[0-9TZ_]+)?\.json(\.tmp)?",
)
# Written before any MD; alone they do not make an outdir a started run.
_NOT_STARTED = (r"output\.log", r"provenance(_[0-9TZ_]+)?\.json(\.tmp)?")
# Never moved and never a reason to refuse: lock files (the run lock), an empty
# checkpoints/, earlier incomplete_* backups and a node preflight's probe file
# (created and removed at once; left only by a kill in between).
_LOCK_SUFFIX = ".lock"
_BACKUP_PREFIX = "incomplete_"
_PREFLIGHT_PREFIX = ".trails_preflight_"


def _first_attempt_artefact(path: Path) -> bool:
    import re

    if path.name == "iter_0":
        return path.is_dir()
    return path.is_file() and any(
        re.fullmatch(pattern, path.name) for pattern in FIRST_ATTEMPT_ARTEFACTS[1:]
    )


class IncompleteRunError(FileExistsError):
    """A fresh run's outdir holds exactly the leftovers of a first attempt that
    completed no iteration (no output.log row, no checkpoint): ``iter_0/`` and/or
    the files of ``FIRST_ATTEMPT_ARTEFACTS``, nothing else of a run. E.g. a walker
    failure or a kill in iteration 0. ``trails_md.cli.run`` moves them aside under
    the run lock and starts; other callers see the same refusal as for a used
    outdir."""

    def __init__(self, outdir: Path, items: list[Path]):
        self.outdir = Path(outdir)
        self.items = list(items)
        super().__init__(
            f"outdir {outdir} holds the leftovers of a first attempt that completed "
            f"no iteration (no output.log row, no checkpoint): "
            f"{', '.join(p.name for p in self.items)}. Move them aside, or rerun with "
            "the trails-md command, which moves them to incomplete_<UTC time>/."
        )

    def move_aside(self) -> Path:
        """Move every leftover to ``<outdir>/incomplete_<UTC time>/`` (never delete)."""
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        backup = self.outdir / f"{_BACKUP_PREFIX}{stamp}"
        suffix = 1
        while backup.exists():
            backup = self.outdir / f"{_BACKUP_PREFIX}{stamp}_{suffix}"
            suffix += 1
        backup.mkdir()
        for path in self.items:
            os.replace(path, backup / path.name)
        logging.warning(
            "outdir %s: a first attempt completed no iteration; moved its leftovers to "
            "%s: %s. Starting a fresh run.",
            self.outdir,
            backup,
            ", ".join(p.name for p in self.items),
        )
        return backup


def fresh_run_guard(outdir: Path) -> None:
    """Refuse a fresh run in an outdir that holds any trace of a completed iteration.

    Used (FileExistsError): a checkpoint under ``checkpoints/`` (complete or not),
    a data row in ``output.log``, an ``iter_*`` directory other than ``iter_0``, or
    leftovers of a first attempt next to anything not in
    ``FIRST_ATTEMPT_ARTEFACTS`` (lock files, an empty ``checkpoints/``, earlier
    ``incomplete_*`` backups and node-preflight probe files aside). Leftovers of a
    first attempt alone raise :class:`IncompleteRunError`. A header-only
    ``output.log`` and ``provenance.json`` alone (a run stopped before any MD, e.g.
    in preflight) do not count, as in 1.1; the next start appends its provenance.
    """
    outdir = Path(outdir)
    if not outdir.is_dir():
        return
    hint = "Use a new outdir, or --resume to continue the run."
    ckpt_root = outdir / "checkpoints"
    ckpts = (
        sorted(p.name for p in ckpt_root.iterdir() if p.name.startswith("iter_"))
        if ckpt_root.is_dir()
        else []
    )
    if ckpts:
        raise FileExistsError(
            f"outdir {outdir} already holds checkpoints ({ckpt_root}/{ckpts[-1]}, "
            f"{len(ckpts)} in all); a fresh run would mix with or overwrite them. {hint}"
        )
    rows = _log_data_rows(outdir / "output.log")
    if rows:
        raise FileExistsError(
            f"outdir {outdir} already holds a run: output.log logs {len(rows)} "
            f"iteration(s) (last {rows[-1]}). {hint}"
        )
    later = sorted(
        p.name for p in outdir.glob("iter_*") if p.is_dir() and p.name != "iter_0"
    )
    attempt: list[Path] = []
    other: list[str] = []
    for path in sorted(outdir.iterdir(), key=lambda p: p.name):
        name = path.name
        if (
            name.endswith(_LOCK_SUFFIX)
            or name.startswith(_PREFLIGHT_PREFIX)
            or (path.is_dir() and name.startswith(_BACKUP_PREFIX))
        ):
            continue
        if name == "checkpoints" and path.is_dir() and not any(path.iterdir()):
            continue
        if _first_attempt_artefact(path):
            attempt.append(path)
        else:
            other.append(name + ("/" if path.is_dir() else ""))
    if later:
        raise FileExistsError(
            f"outdir {outdir} holds iteration dir(s) {later} with no output.log row and "
            "no checkpoint: not the leftovers of a first attempt (only iter_0 can be), "
            f"so nothing is moved. {hint}"
        )
    import re

    started = [
        p for p in attempt if not any(re.fullmatch(pat, p.name) for pat in _NOT_STARTED)
    ]
    if not started:
        return  # nothing, or a header-only output.log (+ provenance): a fresh run starts
    if other:
        raise FileExistsError(
            f"outdir {outdir} holds the leftovers of a first attempt "
            f"({', '.join(p.name for p in attempt)}) next to entries that are not a "
            f"TRAILS-MD run's own: {', '.join(other)}; nothing is moved. Move them "
            f"yourself. {hint}"
        )
    raise IncompleteRunError(outdir, attempt)


class TrailsMDCore:
    """Main orchestrator for the Trails-MD framework."""

    def __init__(
        self,
        config_dict: dict[str, Any],
        resume: bool = False,
        check_only: bool = False,
    ):
        """``check_only``: validation only (``trails-md --check``); nothing is
        written, not even the outdir."""
        try:
            self.config = TrailsMDConfig(**config_dict)
        except ValidationError as e:
            logging.error(f"Configuration validation failed: {e}")
            raise
        # The settings as given, before the run mutates any (adaptive n_bins);
        # saved in every checkpoint and compared on resume (strict_resume).
        self._input_settings = self.config.model_dump(mode="json")

        self.outdir = Path(self.config.outdir)
        if not resume and not check_only:
            fresh_run_guard(self.outdir)
        self.output_log = self.outdir / "output.log"
        # One row per refit of a learned space (see _write_refit_diagnostics).
        self.refit_log = self.outdir / "refit_log.tsv"
        if not check_only:
            self.outdir.mkdir(parents=True, exist_ok=True)
            self._ensure_output_log_header()

        # Initialize SeedManager
        self.seed_manager = SeedManager(self.config.random_seed)
        self.seed_manager.set_seed()

        # Initialize Checkpoint Manager
        self.checkpoint_manager = CheckpointManager(
            str(self.outdir / "checkpoints"),
            keep=self.config.checkpoint_keep,
            create=not check_only,
        )
        if self.config.checkpoint_freq == 0:
            logging.warning(
                "checkpoint_freq=0: periodic checkpointing is DISABLED (only iteration 0 "
                "is checkpointed). A walltime kill or node failure will lose every "
                "iteration after 0."
            )

        # Terminal progress reporter (presentation only).
        self.reporter = IterationReporter()

        # Trajectory path -> (frames, size, mtime) for the whole run, handed to every
        # FeatureExtractor and checkpointed: mapping a spawn index to its frame then
        # reads only new or changed files, not the whole history each iteration.
        self._traj_lengths: dict[str, tuple[int, int, float]] = {}

        # Initialize Engine
        _engine_kwargs = {
            k: v for k, v in self.config.engine.model_dump().items() if k != "md_engine"
        }
        self.engine = EngineFactory.get(self.config.engine.md_engine, **_engine_kwargs)

        # Structure monitor (config.structure_monitor): built at start-up from the
        # trajectory topology (_start_structure_monitor); None when disabled.
        self._monitor = None
        self._monitor_started = False
        self._monitor_start_gap_A: float | None = None
        self._image_cutoff_A = (
            self._resolve_image_contact_cutoff_A()
            if self.config.structure_monitor
            else None
        )
        if (
            self.config.exclude_image_contact_from_spawning
            and self._image_cutoff_A is None
        ):
            raise ValueError(
                "exclude_image_contact_from_spawning needs the non-bonded cut-off, but "
                "image_contact_cutoff_nm is not set and the cut-off is unknown: "
                f"{getattr(self, '_image_cutoff_unknown', 'not resolved')}. Set "
                "image_contact_cutoff_nm (nm)."
            )

        is_adaptive = is_adaptive_space(self.config.space_mode)
        # Initialize Spawner
        self.spawner = SpawnerFactory.get(
            self.config.spawning.spawn_scheme,
            n_bins=self.config.n_bins,
            min_values=None if is_adaptive else self.config.min_values,
            max_values=None if is_adaptive else self.config.max_values,
            mode=self.config.spawning.search_mode,
            probabilistic=self.config.spawning.spawn_type != "hard",
            target=self.config.spawning.target,
            recent_window=self.config.spawning.recent_density_window,
            history_window=self._history_window(),
            n_clusters=self.config.spawning.voronoi_clusters,
            periodic=self.config.spawning.voronoi_periodic,
            grid_size=self.config.spawning.voronoi_grid_size,
            n_neighbors=self.config.spawning.lof_neighbors,
            target_per_bin=self.config.spawning.we_target_per_bin,
            recycle_target=self.config.spawning.recycle_target,
            recycle_basis_index=self.config.spawning.recycle_basis_index,
            alpha=self.config.msm.spawn_alpha,
            leverage=self.config.msm.spawn_leverage,
            uncertainty=self.config.msm.spawn_uncertainty,
            seed=self.config.random_seed,
        )

        # Landscape-adaptive binning (opt-in via config.binning.scheme); supplied
        # to the density / WE spawners. `uniform` leaves the spawners on the grid.
        binning_cfg = getattr(self.config, "binning", None)
        if (
            binning_cfg is not None
            and binning_cfg.scheme != "uniform"
            and hasattr(self.spawner, "binner")
        ):
            from trails_md.binning.adaptive import make_binner

            self.spawner.binner = make_binner(
                binning_cfg.scheme,
                n_bins=self.config.n_bins,
                min_values=None if is_adaptive else self.config.min_values,
                max_values=None if is_adaptive else self.config.max_values,
                target=self.config.spawning.target
                if self.config.spawning.search_mode == "target"
                else None,
                n_fine=binning_cfg.n_fine,
                smoothing=binning_cfg.smoothing,
            )

        # State variables
        self.iteration = 0
        self.history = {}
        # Structure a recycled walker restarts from (source->sink kinetics mode).
        # Captured once, on the first spawn, and thereafter held fixed -- see
        # `_recycling_basis_state` for why a frame index cannot carry this.
        self._basis_state: dict[str, Any] | None = None
        self.occupancy_history = []
        self.bin_state = {}
        self.scaler = None
        self.space_model = None
        self.feature_memory = []
        # Per-walker frame counts of each feature_memory entry (parallel list, pruned
        # together): lagged pairs must never straddle two walkers' trajectories.
        self.feature_segment_lengths: list[list[int]] = []
        # History iteration of each feature_memory entry (parallel list, pruned
        # together). Checkpointed: a restore takes exactly these entries instead of
        # re-pruning the whole history in one draw (which kept other iterations).
        self.feature_memory_iterations: list[int] = []
        self.adaptive_space_version = 0
        self.walker_parents = []
        self.last_occupied_bins = None
        self.convergence_stall_count = 0
        self.converged = False
        self.convergence_reason = None
        # Iteration of the newest checkpoint this process saved or restored; lets
        # save_final_checkpoint() skip an iteration that is already checkpointed.
        self._last_checkpoint_iteration: int | None = None
        # End of the last analysis phase this process ran (checkpoint_s of the
        # next output.log row); None until then, and again after a restore.
        self._analysis_end_time: float | None = None
        # Iteration of the newest refit of the learned space (checkpointed): the
        # frames that existed then are the reference set of the next refit's
        # overlap_prev.
        self._last_refit_iteration: int | None = None
        # spawn_scheme entropy: per-iteration state probabilities, keyed by
        # iteration -> (adaptive_space_version, probabilities). Not checkpointed;
        # rebuilt from history features after a resume.
        self._state_prob_cache: dict[int, tuple[int, np.ndarray]] = {}

        # VAMP-2 input-feature selection (opt-in via config.feature_selection).
        self.feature_selector = None
        self.feature_selection_indices = None
        self.last_feature_selection = None
        self.selected_feature_type = None
        # (previous, new) when THIS iteration's feature-type ranking changed the
        # selected type; forces a refit on fresh memory (reset every iteration).
        self._feature_type_switch: tuple[str, str] | None = None
        fs_cfg = getattr(self.config, "feature_selection", None)
        if fs_cfg is not None and fs_cfg.enabled:
            from trails_md.spaces.feature_selection import FeatureSelector

            self.feature_selector = FeatureSelector(
                lagtime=fs_cfg.lagtime,
                method=fs_cfg.method,
                max_features=fs_cfg.max_features,
                dim=fs_cfg.dim,
                min_gain=fs_cfg.min_gain,
            )

        # Adaptive CV-retraining policy (VAMP-2 driven when configured).
        from trails_md.spaces.retraining import RetrainController

        self.retrain_controller = RetrainController(
            policy=self.config.retrain_policy,
            retrain_freq=self.config.retrain_freq,
            vamp_tol=self.config.vamp_retrain_tol,
            min_interval=self.config.retrain_min_interval,
            max_interval=self.config.retrain_max_interval,
        )

        # MSM subsystem (opt-in via config.msm.enabled).
        self.msm_estimator = None
        self.msm_monitor = None
        self.last_msm_result = None
        msm_cfg = getattr(self.config, "msm", None)
        if msm_cfg is not None and msm_cfg.enabled:
            from trails_md.msm import MSMEstimator, build_monitor_from_config

            self.msm_estimator = MSMEstimator(
                lagtime=msm_cfg.lagtime,
                n_microstates=msm_cfg.n_microstates,
                cluster_method=msm_cfg.cluster_method,
                estimator=msm_cfg.estimator,
                n_metastable=msm_cfg.n_metastable,
                n_timescales=msm_cfg.n_timescales,
                lagtimes=msm_cfg.lagtimes,
                n_bayesian_samples=msm_cfg.n_bayesian_samples,
                stable_clustering=getattr(msm_cfg, "stable_clustering", False),
                seed=self.config.random_seed,
            )
            self.msm_monitor = build_monitor_from_config(msm_cfg)

    def prepare(self):
        """Prepare the simulation system."""
        self.engine.prepare(
            conf=Path(self.config.system.conf_file),
            top=Path(self.config.system.top_file),
            system_file=Path(self.config.system.system_file)
            if self.config.system.system_file
            else None,
        )
        logging.info("System prepared successfully.")

    def validate_preflight(self) -> None:
        """Validate local inputs before launching any production walkers."""
        errors: list[str] = []

        self._require_file(errors, "system.conf_file", self.config.system.conf_file)
        self._require_file(errors, "system.top_file", self.config.system.top_file)
        self._require_optional_file(
            errors, "system.system_file", self.config.system.system_file
        )
        self._require_optional_file(
            errors,
            "system.trajectory_topology_file",
            self.config.system.trajectory_topology_file,
        )
        self._validate_project_file(errors)
        self._validate_engine_preflight(errors)
        self._validate_sampling_settings(errors)

        if errors:
            joined = "\n  - ".join(errors)
            raise RuntimeError(f"Preflight checks failed:\n  - {joined}")

        # Runs on fresh starts and resumes alike, before any MD is launched.
        self._check_start_density()

    def _check_start_density(self) -> None:
        """Refuse to start when the start box density is outside the allowed range."""
        check = self.config.system.density_check
        if check is None:
            return
        from trails_md.preflight import density_g_cm3, box_vectors_nm

        conf = Path(self.config.system.conf_file)
        density = density_g_cm3(check.topology, conf)
        logging.info(
            "Start box vectors (nm) of %s: %s", conf, box_vectors_nm(conf)
        )
        logging.info(
            "Start density of %s: %.4f g/cm3 (allowed [%g, %g])",
            conf,
            density,
            check.min,
            check.max,
        )
        if not check.min <= density <= check.max:
            raise ValueError(
                f"Start density {density:.4f} g/cm3 of {conf} is outside the "
                f"allowed range [{check.min:g}, {check.max:g}] g/cm3 "
                "(system.density_check); the start box is likely stale or wrong."
            )

    def _adaptive_model_kwargs(self) -> dict:
        kwargs = self.config.adaptive_model.model_dump()
        kwargs["space_mode"] = self.config.space_mode
        kwargs["seed"] = self.config.random_seed  # reproducible CV training
        # The softmax state network is trained only for MaxEnt seeding; the 2-D
        # VAMPNet lobe is trained identically either way.
        kwargs["vampnet_state_head"] = self.config.spawning.spawn_scheme == "entropy"
        return kwargs

    def restore_checkpoint(self, iteration: int, ignore_missing_history: bool = False):
        """Restore sampler state from a saved checkpoint and resume at the next iteration."""
        refuse_if_compacted(self.outdir)
        restored_model = self.space_model
        if restored_model is None and is_adaptive_space(self.config.space_mode):
            from trails_md.spaces import AdaptiveSpaceModel

            restored_model = AdaptiveSpaceModel(**self._adaptive_model_kwargs())

        (
            self.space_model,
            self.scaler,
            self.bin_state,
            self.history,
            sampler_state,
        ) = (
            self.checkpoint_manager.load(
                iteration=iteration,
                space_model=restored_model,
                ignore_missing_history=ignore_missing_history,
            )
        )
        self._check_resume_settings(sampler_state, iteration)
        if self.space_model is not None:
            if hasattr(self.space_model, "ensure_config_defaults"):
                self.space_model.ensure_config_defaults(
                    **self._adaptive_model_kwargs()
                )
            self.space_model.scaler = self.scaler
        if (sampler_state or {}).get("selected_feature_type") is not None:
            # The memory rebuilt next holds only entries of the selected type.
            self.selected_feature_type = sampler_state["selected_feature_type"]
        self._restore_feature_memory_from_history(sampler_state)
        self._restore_walker_parents_from_history()
        self._restore_sampler_state(sampler_state)
        # After the sampler state, so _fs_apply uses the restored feature-selection
        # columns. Delta checkpoints store each history entry once, with the
        # projection of the map in force when that delta was written; a later refit
        # re-projected it in memory only. Bring every entry into the restored map,
        # as the uninterrupted run holds it, before anything bins or spawns from it.
        self._refresh_restored_projections()
        self.iteration = iteration + 1
        self._last_checkpoint_iteration = iteration
        self._analysis_end_time = None
        # Iterations after the checkpoint are re-run: drop their log rows so the
        # log holds each iteration once (the re-run appends the row again).
        self._truncate_output_log(iteration)
        self._truncate_refit_log(iteration)
        if (sampler_state or {}).get("n_failed") is not None:
            # Counted up to the checkpoint; output.log rows are not re-read (a log
            # left with a duplicated row by an older version would count it twice).
            self._failed_so_far = int(sampler_state["n_failed"])
        self._state_prob_cache = {}

    def _check_resume_settings(self, state: dict[str, Any] | None, iteration: int) -> None:
        """Compare the checkpoint's settings with this run's, key by key.

        Changed settings are listed in one WARNING (``strict_resume``: refused with
        a ValueError, before anything is restored or rewritten). Keys in
        ``RESUME_IGNORED_SETTINGS`` are not compared. A checkpoint written before
        1.2.0 holds no settings: one WARNING says they cannot be compared.
        """
        saved = (state or {}).get("config")
        if not isinstance(saved, dict):
            logging.warning(
                "Checkpoint iter_%d holds no settings (written before 1.2.0): settings "
                "changed since then cannot be detected on this resume.",
                iteration,
            )
            return
        old, new = _flatten_settings(saved), _flatten_settings(self._input_settings)
        changes = [
            f"{key}: {_setting_text(old.get(key, '<unset>'))} -> "
            f"{_setting_text(new.get(key, '<unset>'))}"
            for key in sorted(set(old) | set(new))
            if not _resume_ignored(key) and old.get(key, "<unset>") != new.get(key, "<unset>")
        ]
        if not changes:
            return
        text = (
            f"{len(changes)} setting(s) differ from checkpoint iter_{iteration}: "
            + "; ".join(changes)
        )
        if self.config.strict_resume:
            raise ValueError(
                f"Resume refused (strict_resume: true): {text}. Restore the checkpoint's "
                "settings, or set strict_resume: false to continue with the new ones."
            )
        logging.warning("Resume: %s. The run continues with the new values.", text)

    def _refresh_restored_projections(self) -> None:
        if self.space_model is None or not is_adaptive_space(self.config.space_mode):
            return
        stale = sorted(
            it
            for it, entry in self.history.items()
            if isinstance(entry, dict)
            and (entry.get("features") is not None or "space_version" in entry)
            and entry.get("space_version") != self.adaptive_space_version
        )
        # An entry saved without features (older checkpoints) cannot be
        # re-projected. It keeps its stored projection: dropping it here would take
        # its frames out of the pool the checkpoint's spawn indices refer to.
        no_features = [
            it
            for it in stale
            if self.history[it].get("features") is None
            and self.history[it].get("projection") is not None
        ]
        if no_features:
            logging.warning(
                "Restore: history iteration(s) %s have no stored features and cannot "
                "be re-projected into the current map (space_version %d); they keep "
                "their stored projection (an older map).",
                no_features if len(no_features) <= 10
                else f"{no_features[:5]}...{no_features[-5:]}",
                self.adaptive_space_version,
            )
        stale = [
            it for it in stale if self.history[it].get("features") is not None
        ]
        if not stale:
            return
        start = time.perf_counter()
        self._refresh_adaptive_history_projections(only=set(stale))
        logging.info(
            "Restore: re-projected history into the current map (space_version %d); "
            "%d of %d entries were in an older map (iterations %s); %.2f s.",
            self.adaptive_space_version,
            len(stale),
            len(self.history),
            stale if len(stale) <= 10 else f"{stale[:5]}...{stale[-5:]}",
            time.perf_counter() - start,
        )

    def latest_checkpoint_iteration(self) -> int:
        return self.checkpoint_manager.latest_iteration()

    def resume_walkers(self) -> list[Any]:
        """Rebuild next walkers from the latest restored checkpoint history."""
        if not self.history:
            return [self.engine.positions for _ in range(self.config.spawning.walker)]

        latest_iteration = max(self.history)
        latest_entry = self.history[latest_iteration]
        if not isinstance(latest_entry, dict):
            raise RuntimeError(
                f"Checkpoint history entry {latest_iteration} is not resumable."
            )

        spawn_indices = latest_entry.get("spawn_indices")
        if spawn_indices is None:
            raise RuntimeError(
                f"Checkpoint history entry {latest_iteration} has no spawn_indices."
            )

        # These spawn indices were computed at ``latest_iteration`` against the
        # pool of history frames matching that iteration's projection dimension.
        # Rebuild the trajectory list over the same iterations so the indices
        # still resolve to the intended frames after a resume.
        latest_projection = latest_entry.get("projection")
        target_dim = (
            projection_dim(latest_projection)
            if latest_projection is not None
            else None
        )
        trajectories = self._sampling_trajectories([], target_dim=target_dim)
        if not trajectories:
            raise RuntimeError(
                f"Checkpoint history entry {latest_iteration} has no trajectories."
            )
        self._validate_sampling_trajectories(trajectories, context="resume")

        trajectory_topology = (
            self.config.system.trajectory_topology_file or self.config.system.top_file
        )
        feature_extractor = FeatureExtractor(
            topology=trajectory_topology,
            selection=self.config.system.feature_selection,
            pbc=self.config.adaptive_feature_pbc,
            link_fraction=self.config.adaptive_feature_pbc_link_fraction,
            length_cache=self._traj_lengths,
        )
        return feature_extractor.extract_positions_by_indices(
            trajectories,
            list(spawn_indices),
        )


    def generate_initial_walkers(self) -> list[Any]:
        if not self.config.system.initial_trajectory:
            return [self.engine.positions for _ in range(self.config.spawning.walker)]

        import logging
        from pathlib import Path

        import MDAnalysis as mda
        import numpy as np

        from trails_md.spaces import FeatureExtractor

        traj_path = str(Path(self.config.system.initial_trajectory).resolve())
        logging.info(f"Initializing walkers from trajectory: {traj_path}")

        trajectory_topology = (
            self.config.system.trajectory_topology_file or self.config.system.top_file
        )

        u = mda.Universe(trajectory_topology, traj_path)
        n_frames = len(u.trajectory)
        n_walkers = self.config.spawning.walker

        if n_frames == 0:
            raise ValueError(f"Initial trajectory {traj_path} contains 0 frames.")

        points = None
        if hasattr(self, "_extract_physical_cvs") and self.config.system.project_file:
            try:
                points = self._extract_physical_cvs([traj_path])
            except Exception as e:
                logging.warning(f"Failed to extract CVs from initial trajectory, falling back to random sampling: {e}")

        # A spawner with uses_history = False (WE) resamples the LIVE walker ensemble
        # and keeps state across calls (basis_cv, walker weights, flux). The initial
        # trajectory is one trajectory, not an ensemble, so sampling it would freeze
        # that state from bogus "endpoints"; use the uniform selection instead.
        spawner_selects_frames = getattr(self.spawner, "uses_history", True)
        if spawner_selects_frames and points is not None and len(points) > n_walkers:
            logging.info(f"Selecting {n_walkers} starting walkers from {n_frames} frames using spawning scheme...")
            try:
                # the spawner might require history for some things, but mostly just points.
                # Since history is empty, pass it empty.
                spawn_indices = self.spawner.sample(points, n_walkers, history={})
            except Exception as e:
                logging.warning(f"Spawning scheme failed on initial trajectory: {e}. Falling back to uniform.")
                spawn_indices = list(np.linspace(0, n_frames - 1, n_walkers, dtype=int))
        else:
            if n_frames >= n_walkers:
                logging.info(f"Using uniform sampling for {n_walkers} starting walkers from {n_frames} frames.")
                spawn_indices = list(np.linspace(0, n_frames - 1, n_walkers, dtype=int))
            else:
                logging.info(f"Only {n_frames} frames available for {n_walkers} walkers; replicating randomly.")
                spawn_indices = [
                    int(i)
                    for i in self.seed_manager.rng.integers(0, n_frames, size=n_walkers)
                ]

        feature_extractor = FeatureExtractor(
            topology=trajectory_topology,
            selection=self.config.system.feature_selection,
            pbc=self.config.adaptive_feature_pbc,
            link_fraction=self.config.adaptive_feature_pbc_link_fraction,
            length_cache=self._traj_lengths,
        )
        walkers = feature_extractor.extract_positions_by_indices(
            [traj_path], spawn_indices
        )

        if points is not None:
            from trails_md.core import build_frame_records
            frames = build_frame_records(
                iteration=-1,
                trajectories=[traj_path],
                points=np.asarray(points),
                walker_parents=["initial"],
                expected_frames=n_frames,
            )

            next_walker_parents = [frames[idx]["key"] for idx in spawn_indices]

            self.history[-1] = {
                "projection": points,
                "spawning_scheme": "initial",
                "trajectories": [traj_path],
                "spawn_indices": list(spawn_indices),
                "frames": frames,
                "walker_parents": ["initial"],
                "next_walker_parents": next_walker_parents,
            }
            self.walker_parents = next_walker_parents
            logging.info(f"Injected {n_frames} frames from initial trajectory into permanent history (iteration -1).")

        return walkers

    def _traj_suffix(self) -> str:
        if self.config.engine.md_engine == "amber":
            return amber_trajectory_suffix(
                self.config.engine.amber_trajectory_format,
                self.config.engine.amber_executable,
            )
        return "xtc"

    def _inherit_walker_states(self, parents: list[int], fallback: list) -> list:
        """Build velocity-inheriting start states for the next iteration's walkers.

        ``parents[i]`` is the current-iteration walker index that spawned walker
        ``i`` (from the WE spawner). Each walker wrote its endpoint State beside its
        trajectory as ``<traj>.endstate.npz``; we load positions/velocities/box from
        the selected parents so the next segment continues the parent's dynamics.
        Split children share a parent State and decorrelate through the Langevin
        noise -- the standard weighted-ensemble split. Any walker whose endstate is
        missing (e.g. it failed) falls back to its position-only start state, so a
        single bad walker degrades to a fresh-velocity restart rather than aborting.
        """
        import numpy as np
        from openmm import unit

        iter_dir = self.outdir / f"iter_{self.iteration}"
        suffix = self._traj_suffix()
        states: list = []
        for i, parent in enumerate(parents):
            if parent < 0:
                # Recycled walker: a NEW trajectory launched from the basis state, so
                # it must draw fresh Maxwell-Boltzmann velocities rather than inherit
                # a parent's. Inheriting here would continue the very trajectory that
                # was just terminated at the target, breaking the steady state.
                states.append(fallback[i])
                continue
            # `parent` indexes the LIVE ensemble, but endstate files are named by the
            # RAW walker index. Those coincide only when nothing failed; after a drop
            # they diverge, and the walker would silently inherit velocities from a
            # different trajectory than its positions -- continuous-looking dynamics
            # stitched from two different walkers.
            live = getattr(self, "_live_walker_indices", None)
            raw = live[parent] if live is not None and parent < len(live) else parent
            endstate = iter_dir / f"iteration_{self.iteration}_{raw}.{suffix}.endstate.npz"
            if not endstate.exists():
                states.append(fallback[i])
                continue
            data = np.load(endstate)
            states.append(
                {
                    "positions": data["positions"] * unit.nanometer,
                    "velocities": data["velocities"] * (unit.nanometer / unit.picosecond),
                    "box_vectors": data["box"] * unit.nanometer,
                }
            )
        return states

    def _recycling_basis_state(
        self,
        feature_extractor,
        sampling_trajectories: list[str],
        basis_index: int,
        expected_cv: Any = None,
        observed_cv: Any = None,
    ) -> dict[str, Any]:
        """Structure a recycled walker restarts from, captured once and held fixed.

        A recycled walker is a new trajectory launched from the basis (source) state,
        and its weight is booked as flux into the target. The spawner names it by
        frame index -- but WE does not pool history, so an index only ever addresses
        the CURRENT iteration's frames. At iteration N, `basis_index` therefore
        resolves to wherever walker `basis_index` happens to be *now*, which is not
        the basis. If that walker has drifted toward the target, the recycled walker
        restarts next to the sink, re-enters almost immediately, and the flux -- hence
        MFPT = 1/flux -- is biased fast. The index cannot carry this; only the
        structure can.

        Capturing on the first spawn matches `WESpawner.basis_cv`, which freezes on
        its first call for exactly the same reason, so the CV a recycled walker is
        binned at and the structure it actually restarts from are the same state.
        Persisted to disk so a resumed run reloads the original basis instead of
        re-capturing from a mid-run frame.
        """
        import numpy as np
        from openmm import Vec3
        from openmm.unit import nanometer

        if self._basis_state is not None:
            return self._basis_state

        path = self.outdir / "recycling_basis_state.npz"
        if path.exists():
            data = np.load(path)
            box = data["box"]
            self._basis_state = {
                "positions": data["positions"] * nanometer,
                "box_vectors": (
                    None
                    if box.shape[0] == 0
                    else tuple(Vec3(*row) * nanometer for row in box)
                ),
            }
            return self._basis_state

        # Fresh capture. The CV a recycled walker is BINNED at (the spawner's frozen
        # `basis_cv`) and the structure it RESTARTS from (captured here) live in two
        # separate persistence paths -- the spawner checkpoint and an .npz -- so
        # nothing but this check keeps them describing the same state. On a fresh run
        # they agree by construction. They disagree exactly when the spawner restored
        # `basis_cv` from a checkpoint but the .npz is absent (an interrupted or
        # hand-moved run dir): the structure would then be re-captured from a mid-run
        # frame while the CV stayed original, reinstating the very drift this exists to
        # prevent -- and doing it silently, since a plausible structure is still
        # produced. Refuse rather than emit a biased rate.
        if expected_cv is not None and observed_cv is not None:
            expected_arr = np.asarray(expected_cv, dtype=float)
            observed_arr = np.asarray(observed_cv, dtype=float)
            if not np.allclose(expected_arr, observed_arr):
                raise RuntimeError(
                    "Recycling basis is inconsistent: the spawner is binning recycled "
                    f"walkers at CV {expected_arr.tolist()}, but frame {basis_index} of "
                    f"this iteration -- the frame the basis structure would be captured "
                    f"from -- is at CV {observed_arr.tolist()}. This usually means the "
                    "run resumed from a checkpoint while "
                    f"'{path.name}' was missing, so the structure would come from a "
                    "mid-run frame and the recycled walkers would restart somewhere "
                    "other than the source, biasing MFPT = 1/flux. Restore that file "
                    "from the original run directory, or start a fresh run."
                )

        state = feature_extractor.extract_positions_by_indices(
            sampling_trajectories, [basis_index]
        )[0]
        box_vectors = state.get("box_vectors")
        box_array = (
            np.zeros((0, 3), dtype=float)
            if box_vectors is None
            else np.array(
                [list(v.value_in_unit(nanometer)) for v in box_vectors], dtype=float
            )
        )
        # np.savez appends ".npz" to a name that lacks it, which silently breaks an
        # atomic rename onto `path`; write to a temp that already carries the suffix.
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(
            tmp,
            positions=np.asarray(state["positions"].value_in_unit(nanometer), dtype=float),
            box=box_array,
        )
        tmp.replace(path)
        self._basis_state = state
        return self._basis_state

    def run_iteration(self, walkers: list[Any]):
        """Run a single adaptive sampling iteration."""

        # Before any MD: fail at once if the feature selection cannot be made whole.
        self._check_feature_selection_whole()
        # Box adequacy and the monitor's own selection (warnings only, never raises).
        self._start_structure_monitor()

        # 1. Run production MD
        import time

        runner_start_time = time.time()
        # checkpoint_s of this row: the span since the previous iteration's analysis
        # ended (its post-analysis bookkeeping, log row, checkpoint save and prune,
        # banner, and this iteration's pre-MD checks). Unknown on the first
        # iteration a process runs.
        previous_end = getattr(self, "_analysis_end_time", None)
        between_time = None if previous_end is None else runner_start_time - previous_end
        from trails_md.execution.base import clear_md_start_marks, earliest_md_start

        iteration_dir_md = self.outdir / f"iter_{self.iteration}"
        clear_md_start_marks(iteration_dir_md)

        engine_kwargs = {
            k: v for k, v in self.config.engine.model_dump().items() if k != "md_engine"
        }
        if engine_kwargs.get("seed") is None:
            engine_kwargs["seed"] = self.config.random_seed
        # Kinetics mode: ask the engine to persist each walker's endpoint State so
        # the next segment can inherit its velocities (continuous WE dynamics).
        if getattr(self.config.spawning, "inherit_velocities", False):
            engine_kwargs["save_endstate"] = True
        if self.config.strict_failures:
            engine_kwargs["strict_failures"] = True
        prepare_kwargs = {
            "conf": Path(self.config.system.conf_file),
            "top": Path(self.config.system.top_file),
            "system_file": Path(self.config.system.system_file)
            if self.config.system.system_file
            else None,
        }

        # Head-node core sharing (item 1.4): the probe only reads /proc; the pin is
        # applied only when execution.head_process_cores is set (default None: no
        # affinity call, mdrun command unchanged).
        from contextlib import nullcontext

        from trails_md.execution.head_node import HeadCorePin, HeadNodeProbe

        execution_cfg = getattr(self.config, "execution", None)
        head_cores = getattr(execution_cfg, "head_process_cores", None)
        if not head_cores:
            # Whether mdrun goes through the head-cores wrapper is the config's
            # decision alone: an inherited TRAILS_MD_HEAD_* (e.g. from a shell
            # started during another run's pinned MD) is dropped. When set,
            # HeadCorePin exports the head's own values (and restores them after).
            self._clear_inherited_head_env()
        probe = HeadNodeProbe(head_cores)
        with HeadCorePin(head_cores) if head_cores else nullcontext():
            probe.start()
            try:
                results = run_iteration_parallel(
                    engine_name=self.config.engine.md_engine,
                    engine_kwargs=engine_kwargs,
                    prepare_kwargs=prepare_kwargs,
                    walkers=walkers,
                    steps=self.config.spawning.step,
                    stride=self.config.spawning.stride,
                    outdir=self.outdir / f"iter_{self.iteration}",
                    iteration=self.iteration,
                    max_workers=self.config.spawning.max_workers,
                    gpu_ids=self.config.engine.gpu_ids,
                    execution=execution_cfg,
                )
            finally:
                head_report = probe.stop()
        self._log_head_node(head_report)

        runner_end_time = time.time()
        runner_time = runner_end_time - runner_start_time
        md_start = earliest_md_start(iteration_dir_md, runner_start_time)
        phases: dict[str, float | None] = {name: 0.0 for name in PHASE_COLUMNS}
        if md_start is None:
            # No walker reported its MD start (a custom runner): launch unknown,
            # the whole runner span is counted as MD.
            phases["launch_s"] = None
            phases["md_s"] = runner_time
        else:
            md_start = min(md_start, runner_end_time)
            phases["launch_s"] = md_start - runner_start_time
            phases["md_s"] = runner_end_time - md_start
        phases["checkpoint_s"] = between_time
        n_walkers = len(results)
        n_ok = sum(1 for ok in results if ok)
        min_fraction = getattr(self.config, "min_success_fraction", 1.0)
        if self.config.strict_failures and n_ok < n_walkers:
            failed_idx = [idx for idx, ok in enumerate(results) if not ok]
            raise RuntimeError(
                f"strict_failures: iteration {self.iteration}: walker(s) "
                f"{failed_idx} of {n_walkers} failed; refusing to replace or drop "
                "them. Failed scratch files (GROMACS) are quarantined under "
                f"iter_{self.iteration}/failed_walker_<i>/."
            )
        # Abort only when too few walkers succeeded. With the default
        # min_success_fraction=1.0 this fires on any failure (strict legacy
        # behaviour); a lower threshold lets a long HPC campaign shrug off a few
        # transient walker failures per iteration and continue with the
        # survivors instead of discarding days of progress.
        if n_ok == 0 or n_ok < min_fraction * n_walkers:
            failed = n_walkers - n_ok
            iteration_dir = self.outdir / f"iter_{self.iteration}"
            expected = [
                iteration_dir / f"iteration_{self.iteration}_{idx}.{self._traj_suffix()}"
                for idx, ok in enumerate(results)
                if not ok
            ]
            missing = [str(path) for path in expected if not path.exists()]
            detail = (
                f" Missing trajectory files: {', '.join(missing[:5])}"
                if missing
                else ""
            )
            hint = ""
            if failed == n_walkers and self.iteration == 0:
                # Every walker died on the very first iteration. Overwhelmingly the
                # cause is an unrelaxed starting structure (steric clashes -> NaN),
                # not a broken engine or GPU. Say so, instead of leaving the user with
                # N identical OpenMM NaN tracebacks to interpret.
                hint = (
                    "\nHINT: all walkers failed on iteration 0. The most common cause is a "
                    "starting structure that has not been energy-minimized/equilibrated "
                    "(steric clashes integrate to NaN on the first steps). Minimize and "
                    "equilibrate the structure before the campaign, set 'engine.equilibrate: "
                    "true', or reduce 'engine.dt'. A NaN here is almost never a force-field "
                    "or GPU fault."
                )
            raise RuntimeError(
                f"{failed}/{n_walkers} walker(s) failed during iteration "
                f"{self.iteration} (min_success_fraction={min_fraction}); "
                "stopping before CV extraction." + detail + hint
            )
        other_start_time = time.time()
        # Analysis phases: each lap adds the time since the previous lap to one
        # column, so extract+project+fit+spawn == analysis_s exactly.
        lap_time = [other_start_time]

        def lap(name: str, now: float | None = None) -> None:
            now = time.time() if now is None else now
            phases[name] += now - lap_time[0]
            lap_time[0] = now

        if len(self.walker_parents) != len(walkers):
            self.walker_parents = [None for _ in walkers]

        # Keep only the walkers that produced usable trajectories; drop the
        # failed ones (and their lineage parents) so downstream indexing stays
        # consistent. When every walker succeeds this is a no-op.
        ok_indices = [idx for idx, ok in enumerate(results) if ok]
        # Publish the survivor mapping for spawners that carry per-walker state across
        # iterations (weighted ensemble carries WEIGHTS). Walker i of the live ensemble
        # is walker ok_indices[i] of the previous resampling; without that mapping a
        # spawner can only guess, and a wrong guess re-attaches weights to the wrong
        # trajectories while sum(w) == 1 still holds -- silent, and fatal to a rate.
        self._live_walker_indices = list(ok_indices)
        if len(ok_indices) < n_walkers:
            logging.warning(
                "Iteration %d: %d/%d walkers failed; continuing with %d survivors.",
                self.iteration,
                n_walkers - n_ok,
                n_walkers,
                n_ok,
            )
            self.walker_parents = [self.walker_parents[i] for i in ok_indices]

        # 2. Extract and project coordinates
        trajectories = [
            str(
                self.outdir
                / f"iter_{self.iteration}"
                / f"iteration_{self.iteration}_{idx}.{self._traj_suffix()}"
            )
            for idx in ok_indices
        ]
        self._validate_trajectory_files(trajectories)
        # Segments an engine recovered by a minimised restart (OpenMM, non-strict)
        # report success but are replacements: counted as failures in n_failed.
        recovered = [
            idx
            for idx, path in zip(ok_indices, trajectories, strict=True)
            if Path(f"{path}.recovered").exists()
        ]
        if recovered:
            logging.warning(
                "Iteration %d: walker(s) %s were recovered by a minimised restart "
                "(see <trajectory>.recovered); their segments are replacements, "
                "counted in n_failed.",
                self.iteration,
                recovered,
            )
        trajectory_topology = (
            self.config.system.trajectory_topology_file or self.config.system.top_file
        )
        feature_extractor = FeatureExtractor(
            topology=trajectory_topology,
            selection=self.config.system.feature_selection,
            pbc=self.config.adaptive_feature_pbc,
            link_fraction=self.config.adaptive_feature_pbc_link_fraction,
            length_cache=self._traj_lengths,
        )
        self._check_segment_frame_counts(feature_extractor, trajectories, ok_indices)
        if self._monitor is not None:
            # The monitor sees the frames the feature extraction reads anyway.
            self._monitor.begin(
                sum(feature_extractor._trajectory_length(p) for p in trajectories)
            )
            feature_extractor.frame_observer = self._monitor.observe

        if is_adaptive_space(self.config.space_mode):
            # Real frame count of each surviving walker's file. Not step//stride:
            # GROMACS writes the t=0 frame (step//stride + 1), and failed walkers
            # have already been dropped from ``trajectories``.
            segment_lengths = [
                feature_extractor._trajectory_length(path) for path in trajectories
            ]
            self._feature_type_switch = None
            features = self._extract_adaptive_features(
                feature_extractor, trajectories, segment_lengths
            )
            self._check_feature_rows(features, segment_lengths)
            switch = self._feature_type_switch

            if self.config.save_features:
                np.savez_compressed(
                    self.outdir / f"iter_{self.iteration}" / "features.npz",
                    features=features,
                )

            if self.config.aggregate_memory:
                if switch is not None:
                    # Features of the previous type can neither be stacked with
                    # nor fitted alongside the new type's.
                    self.feature_memory = []
                    self.feature_segment_lengths = []
                    self.feature_memory_iterations = []
                self.feature_memory.append(features)
                self.feature_segment_lengths.append(list(segment_lengths))
                self.feature_memory_iterations.append(self.iteration)
                self._prune_feature_memory()

            lap("extract_s")
            # Train or update the Space Model (cadence decided by RetrainController)
            has_model = self.space_model is not None
            # tica_min_frames_per_feature: an interim PCA map is not "the model";
            # the first TICA fit is tried every iteration until it is possible.
            interim = has_model and getattr(self.space_model, "interim_pca", False)
            if switch is not None and has_model:
                # The map was trained on the previous type: it cannot project (or
                # be scored on) this iteration's features. Refit now.
                do_retrain = True
                self.retrain_controller.last_reason = (
                    f"feature type changed ({switch[0]} -> {switch[1]}); "
                    "refit forced in the same iteration"
                )
            else:
                current_cv_score = None
                if (
                    has_model
                    and not interim
                    and self.config.retrain_policy == "vamp_adaptive"
                ):
                    current_cv_score = self._cv_vamp_score(features, segment_lengths)
                do_retrain = self.retrain_controller.should_retrain(
                    self.iteration, has_model and not interim, current_cv_score
                )

            if do_retrain:
                if self.space_model is None:
                    from trails_md.spaces import AdaptiveSpaceModel

                    logging.info(f"Training new {self.config.space_mode} model...")
                    self.space_model = AdaptiveSpaceModel(
                        **self._adaptive_model_kwargs()
                    )
                else:
                    reason = self.retrain_controller.last_reason or "scheduled"
                    logging.info(
                        "Retraining %s model (iteration %d): %s",
                        self.config.space_mode,
                        self.iteration,
                        reason,
                    )

                if self.config.aggregate_memory:
                    self._prune_feature_memory()
                    fit_features = np.vstack(self.feature_memory)
                    fit_lengths = [
                        n for lengths in self.feature_segment_lengths for n in lengths
                    ]
                else:
                    fit_features = features
                    fit_lengths = list(segment_lengths)

                # Old-map projection of the overlap reference set, taken before
                # feature selection or the fit can change the map. Across a
                # feature-type change the two maps share no inputs: no overlap.
                overlap_ref = [] if switch is not None else self._overlap_reference()
                old_ref_projection = (
                    self._project_reference(overlap_ref) if has_model else None
                )
                self._maybe_select_features(fit_features, fit_lengths)
                from trails_md.spaces.diagnostics import thread_counts

                threads_before = thread_counts()
                fit_start = time.perf_counter()
                # The input identity keys warm start and is recorded by the model,
                # which then refuses to project any other inputs.
                self.space_model.fit(
                    self._fs_apply(fit_features),
                    fit_lengths,
                    input_key=self._adaptive_input_key(),
                )
                fit_seconds = time.perf_counter() - fit_start
                # Recorded AFTER the fit (a fit that changes a pool shows here).
                threads_after = thread_counts()
                self.scaler = self.space_model.scaler
                # A no-op refit (space_mode random after its first fit) leaves the
                # map as it is: no new space version, no re-projection.
                if not self.space_model.last_fit_info.get("noop", False):
                    self.adaptive_space_version += 1
                    self._refresh_adaptive_history_projections()
                self.retrain_controller.notify_retrained(
                    self._cv_vamp_score(features, segment_lengths)
                )
                refit = {
                    "fit_features": fit_features,
                    "fit_lengths": fit_lengths,
                    "fit_seconds": fit_seconds,
                    "overlap_ref": overlap_ref,
                    "old_ref_projection": old_ref_projection,
                    "threads_before": threads_before,
                    "threads_after": threads_after,
                }
            else:
                self.retrain_controller.notify_skipped()
                refit = None

            lap("fit_s")
            # Project onto latent space (project only current iteration features for history tracking)
            logging.info("Projecting features to latent space...")
            points = self.space_model.project(
                self._fs_apply(features), input_key=self._adaptive_input_key()
            )
            lap("project_s")
            if refit is not None:
                self._write_refit_diagnostics(refit, points)
                self._last_refit_iteration = self.iteration
            lap("fit_s")
        else:
            # Physical fixed space
            if self.config.system.project_file:
                points = self._extract_physical_cvs(trajectories)
            else:
                # Fallback to internal Rg-RMSD
                points = feature_extractor.extract_rg_rmsd(
                    trajectories=trajectories,
                    reference_pdb=self.config.system.conf_file,
                )

        # Always extract physical CVs for evaluation/plotting if project_file is provided
        if (
            is_adaptive_space(self.config.space_mode)
            and self.config.system.project_file
        ):
            try:
                physical_points = self._extract_physical_cvs(trajectories)
                np.savez_compressed(
                    self.outdir / f"iter_{self.iteration}" / "physical_cvs.npz",
                    cvs=physical_points,
                )
            except (ImportError, AttributeError, RuntimeError, OSError, ValueError) as e:
                logging.warning(f"Failed to extract physical CVs for evaluation: {e}")

        np.savez_compressed(
            self.outdir / f"iter_{self.iteration}" / "cvs.npz", cvs=points
        )
        monitor_summary = self._finish_structure_monitor(
            feature_extractor, trajectories, ok_indices
        )
        lap("extract_s")

        expected_frames = self.config.spawning.step // self.config.spawning.stride
        # Spawners that carry walker weights (WE) stamp them on the frame lineage.
        frame_weights = getattr(self.spawner, "weights", None)
        if frame_weights is not None:
            frame_weights = np.asarray(frame_weights, dtype=float).ravel()
            live_idx = getattr(self, "_live_walker_indices", None)
            if live_idx is not None:
                try:
                    frame_weights = frame_weights[list(live_idx)]
                except IndexError:
                    frame_weights = None
            if frame_weights is not None and len(frame_weights) != len(trajectories):
                frame_weights = None
        current_frame_records = build_frame_records(
            iteration=self.iteration,
            trajectories=trajectories,
            points=np.asarray(points),
            walker_parents=self.walker_parents,
            expected_frames=expected_frames,
            walker_weights=frame_weights,
            weight_kind="we" if frame_weights is not None else None,
        )
        self._prune_unusable_history_trajectories()
        # Hand the MSM-guided spawner the previous iteration's MSM + its clustering
        # (consistent with each other; the spawner falls back to least-counts when
        # either is None, e.g. iteration 0 or just after a resume).
        if hasattr(self.spawner, "msm_result"):
            self.spawner.msm_result = self.last_msm_result
            self.spawner.cluster_model = getattr(
                self.msm_estimator, "_cluster_model", None
            )
        # Which of last iteration's walkers survived. A weighted-ensemble spawner
        # cannot infer this from the frame count: failed walkers are dropped, so the
        # frames it receives are the survivors' only, and guessing the ensemble size
        # geometrically misaligns walker <-> weight <-> endpoint (see
        # WESpawner._live_weights). `self._live_walker_indices` is set wherever the
        # failed walkers are dropped, and indexes the PREVIOUS resampling's output.
        if hasattr(self.spawner, "live_walker_indices"):
            self.spawner.live_walker_indices = getattr(
                self, "_live_walker_indices", None
            )
        # Spawners that only ever pick from the CURRENT walkers (weighted ensemble --
        # a historical frame has no well-defined weight) must not be handed the
        # history, and must not have it pooled for index mapping either: pooling costs
        # one file-open per past iteration on every spawn step, so the per-iteration
        # overhead grows without bound (measured: +0.8 s per iteration, 7.9 s at
        # iteration 5 -> 11.1 s at iteration 9), which makes long kinetics runs
        # impossible. Exploration spawners DO reach into history and keep the pooling.
        uses_history = getattr(self.spawner, "uses_history", True)
        if self.config.spawning.spawn_scheme == "entropy":
            self.spawner.state_probabilities = self._pooled_state_probabilities(
                features, projection_dim(points)
            )
        excluding = self.config.exclude_image_contact_from_spawning and hasattr(
            self.spawner, "exclude_mask"
        )
        if excluding:
            self.spawner.exclude_mask = self._spawn_exclusion_mask(
                monitor_summary, len(np.asarray(points)), projection_dim(points)
            )
        try:
            spawn_indices = self.spawner.sample(
                points,
                self.config.spawning.walker,
                history=self.history if uses_history else {},
            )
        finally:
            if excluding:
                self.spawner.exclude_mask = None
        # The spawner pooled historical frames matching the current projection
        # dimension; build the trajectory and frame-record lists over the *same*
        # iterations so each spawn index maps to the frame it was scored on.
        target_dim = projection_dim(points)
        if uses_history:
            sampling_trajectories = self._sampling_trajectories(
                trajectories, target_dim=target_dim
            )
            sampling_frame_records = self._sampling_frame_records(
                current_frame_records, target_dim=target_dim
            )
        else:
            # Indices are already local to this iteration's frames.
            sampling_trajectories = list(trajectories)
            sampling_frame_records = current_frame_records
        self._validate_sampling_trajectories(
            sampling_trajectories,
            context=f"spawning iteration {self.iteration}",
        )
        next_walker_parents = [
            map_global_frame(sampling_frame_records, index)["key"]
            for index in spawn_indices
        ]
        next_walkers = feature_extractor.extract_positions_by_indices(
            sampling_trajectories, spawn_indices
        )
        # Source->sink recycling: a recycled walker (parent -1) must restart from the
        # BASIS structure. `spawn_indices` cannot express that -- see
        # `_recycling_basis_state` -- so substitute the frozen basis here, before
        # velocity inheritance, which already treats parent -1 as a fresh-velocity
        # start and so needs only the right positions underneath it.
        if getattr(self.config.spawning, "recycle_target", None) is not None:
            # Capture on the FIRST spawn, whether or not anything recycled this
            # iteration: the spawner freezes `basis_cv` on its first sample() call,
            # and the CV and the structure must be captured from the same state.
            # Deferring to the first recycling event would re-introduce the very
            # drift this exists to prevent.
            basis_index = int(
                getattr(self.config.spawning, "recycle_basis_index", 0)
            )
            # Cross-check the structure against the CV the spawner froze; see
            # `_recycling_basis_state`. `points` and `sampling_trajectories` index the
            # same frames here (WE does not pool history), so points[basis_index] is
            # the CV of the very frame the structure is taken from.
            basis = self._recycling_basis_state(
                feature_extractor,
                sampling_trajectories,
                basis_index,
                expected_cv=getattr(self.spawner, "basis_cv", None),
                observed_cv=(
                    points[basis_index] if basis_index < len(points) else None
                ),
            )
            parents = getattr(self.spawner, "selected_parents", None)
            if parents is not None:
                for i, parent in enumerate(parents):
                    if parent < 0:
                        next_walkers[i] = dict(basis)
        # Kinetics mode: replace the position-only start states with full endpoint
        # States (positions + velocities + box) of the parent walkers, so the next
        # segment CONTINUES the dynamics instead of redrawing velocities. Only WE
        # exposes `selected_parents` (current-iteration walker indices), and only
        # there is velocity inheritance meaningful, so this is a no-op otherwise.
        if getattr(self.config.spawning, "inherit_velocities", False):
            parents = getattr(self.spawner, "selected_parents", None)
            if parents is not None:
                next_walkers = self._inherit_walker_states(parents, next_walkers)

        # Save the current projection and trajectory files after sampling; spawners
        # combine completed history with current points internally.
        self.history[self.iteration] = {
            "projection": points,
            "spawning_scheme": self.config.spawning.spawn_scheme,
            "trajectories": trajectories,
            "spawn_indices": spawn_indices,
            "frames": current_frame_records,
            "walker_parents": list(self.walker_parents),
            "next_walker_parents": next_walker_parents,
        }
        if is_adaptive_space(self.config.space_mode):
            self.history[self.iteration]["features"] = features
            self.history[self.iteration]["space_version"] = self.adaptive_space_version
            # Which feature type the stored features are (a later type change
            # must not feed them to a map trained on another type).
            self.history[self.iteration]["feature_type"] = self._current_feature_type()
        if monitor_summary is not None:
            # Per-frame image distances (exact below cap_A) of this iteration, so a
            # later spawn step (also after a resume) can exclude contact frames.
            self.history[self.iteration]["structure_monitor"] = {
                "min_image_A": monitor_summary["min_image_A"],
                "cap_A": float(monitor_summary["cap_A"]),
            }

        self.iteration += 1
        self.walker_parents = next_walker_parents
        other_end_time = time.time()
        other_time = other_end_time - other_start_time
        lap("spawn_s", other_end_time)
        self._analysis_end_time = other_end_time

        # Compute bin occupancy for logging
        occupied_bins = None
        total_bins = None
        cumulative_frames = None
        try:
            from trails_md.binning.spatial import RegularBinner

            is_adaptive = is_adaptive_space(self.config.space_mode)
            binner = RegularBinner(
                n_bins=self.config.n_bins,
                min_values=None if is_adaptive else self.config.min_values,
                max_values=None if is_adaptive else self.config.max_values,
            )
            # Gather historical projections in the current CV dimension only, so a
            # lower-dimensional initial-trajectory injection cannot make vstack
            # raise and silently disable occupancy/convergence tracking.
            cumulative_points = [
                np.asarray(self.history[iteration]["projection"])
                for iteration in pooled_history_iterations(
                    self.history, projection_dim(points)
                )
            ]
            if cumulative_points:
                all_points = np.vstack(cumulative_points)
                table = binner.fit(all_points)
                occupied_bins = len(table.occupied_indices)
                total_bins = len(table.ids)
                cumulative_frames = len(all_points)
            else:
                occupied_bins = 0
                total_bins = np.prod(binner.n_bins)
                cumulative_frames = 0
            bin_occupancy_str = f"{occupied_bins}/{total_bins}"

        except Exception as e:
            bin_occupancy_str = "N/A"
            # WARNING, not DEBUG: occupancy is a reported diagnostic, and at the
            # default log level a DEBUG line is invisible.
            logging.warning(
                "Iteration %d: failed to compute bin occupancy: %s",
                self.iteration,
                e,
            )

        # Adaptive resolution + convergence. Deliberately OUTSIDE the occupancy
        # try/except that used to enclose it: any exception raised while computing
        # occupancy also disabled resolution bumps AND convergence detection for the
        # remainder of the run, visible only as "bin_occupancy: N/A" plus a DEBUG
        # line -- so a campaign could run to completion having silently never
        # evaluated convergence. A failure here is worth surfacing on its own.
        try:
            self._update_resolution_and_convergence(occupied_bins)
        except Exception as e:
            logging.warning(
                "Iteration %d: resolution/convergence update failed: %s. "
                "Convergence was NOT evaluated for this iteration.",
                self.iteration,
                e,
            )

        # MSM estimation + MSM-based convergence (opt-in).
        self._maybe_build_msm()

        current_iteration = self.iteration - 1
        # Iteration 0 is always checkpointed (also with checkpoint_freq 0): a run
        # that dies later is then resumable without starting over.
        do_checkpoint = current_iteration == 0 or (
            self.config.checkpoint_freq > 0
            and current_iteration % self.config.checkpoint_freq == 0
        )

        # The log row goes BEFORE the checkpoint. A kill between the two leaves a
        # row for an iteration newer than the newest complete checkpoint, which
        # restore_checkpoint() drops (that iteration is re-run). The reverse order
        # lost the row of an iteration whose checkpoint completed (kill during
        # prune, after the completion marker): resume then skipped that iteration
        # and the log had a gap.
        self._append_iteration_log(
            iteration=current_iteration,
            runner_time=runner_time,
            other_time=other_time,
            success=results,
            points=points,
            occupied_bins=occupied_bins,
            total_bins=total_bins,
            cumulative_frames=cumulative_frames,
            spawn_indices=spawn_indices,
            trajectories=trajectories,
            checkpointed=do_checkpoint,
            monitor_summary=monitor_summary,
            recovered_walkers=len(recovered),
            phases=phases,
        )

        # Save the checkpoint LAST, after occupancy/resolution/convergence and
        # MSM bookkeeping have run, so a resumed ``iter_N`` reflects the fully
        # completed iteration N (an adaptive n_bins bump or a convergence flag
        # set during post-processing would otherwise be lost on resume).
        if do_checkpoint:
            self._save_checkpoint(current_iteration)

        # Informative per-iteration banner (presentation extracted to reporting).
        self.reporter.print_summary(
            iteration=self.iteration - 1,
            runner_time=runner_time,
            other_time=other_time,
            occupancy=bin_occupancy_str,
        )

        # Kinetics mode: surface the running rate estimate so the user can watch the
        # flux converge (only fires when source->sink recycling has booked flux).
        self._log_kinetics_progress()

        return {
            "success": results,
            "spawn_indices": spawn_indices,
            "walkers": next_walkers,
            "projection": points,
            "converged": self.converged,
            "convergence_reason": self.convergence_reason,
        }

    def _save_checkpoint(self, iteration: int) -> None:
        self.checkpoint_manager.save(
            iteration=iteration,
            space_model=self.space_model,
            scaler=self.scaler,
            bin_state=self.bin_state,
            history=self.history,
            sampler_state=self._checkpoint_state(),
        )
        self._last_checkpoint_iteration = iteration

    def save_final_checkpoint(self) -> bool:
        """Checkpoint the last completed iteration if it is not checkpointed yet.

        With ``checkpoint_freq > 1`` the iteration a run ends on is usually not a
        checkpoint iteration; without this a later ``--resume`` would re-run the
        iterations after the last periodic checkpoint. No-op when checkpointing is
        disabled, when no iteration has completed, or when the last completed
        iteration was saved (or restored) by this process. Returns True if saved.
        """
        last = self.iteration - 1
        if (
            self.config.checkpoint_freq <= 0
            or last < 0
            or self._last_checkpoint_iteration == last
        ):
            return False
        self._save_checkpoint(last)
        logging.info("Saved final checkpoint for iteration %d.", last)
        return True

    def _expected_segment_frames(self) -> int | None:
        """Frames a successful walker's trajectory holds, or None if not reliable.

        GROMACS writes the t=0 frame: ``step//stride + 1`` (``nstxout-compressed``;
        the smoke runs show 101 frames for step 125000, stride 1250). OpenMM's
        XTCReporter first reports after ``stride`` steps: ``step//stride``. AMBER is
        not checked: no run or test in this repository pins its count (``ntwx``
        semantics plus a user ``amber_input_file`` template).
        """
        step, stride = self.config.spawning.step, self.config.spawning.stride
        engine = self.config.engine.md_engine
        if engine == "gromacs":
            return step // stride + 1
        if engine == "openmm":
            return step // stride
        return None

    def _check_segment_frame_counts(
        self, feature_extractor: Any, trajectories: list[str], walker_indices: list[int]
    ) -> None:
        """Refuse (strict) or report a successful walker with a wrong frame count."""
        expected = self._expected_segment_frames()
        if expected is None:
            return
        for walker, path in zip(walker_indices, trajectories, strict=True):
            actual = feature_extractor._trajectory_length(path)
            if actual == expected:
                continue
            msg = (
                f"iteration {self.iteration}: walker {walker} reported success but "
                f"its trajectory holds the wrong number of frames: expected "
                f"{expected} ({self.config.engine.md_engine}, step="
                f"{self.config.spawning.step}, stride={self.config.spawning.stride}), "
                f"found {actual} in {path}"
            )
            if self.config.strict_failures:
                raise RuntimeError(f"strict_failures: {msg}.")
            logging.warning("%s.", msg)

    def _history_window(self) -> int | None:
        """Configured spawning history window (None = full cumulative history).

        Read through one accessor because the spawner's candidate pool and the
        trajectory/frame-record mapping must agree exactly; if they used different
        windows a spawn index would resolve to the wrong conformation silently.
        """
        return getattr(self.config.spawning, "history_window", None)

    def _sampling_trajectories(
        self, current_trajectories: list[str], target_dim: int | None = None
    ) -> list[str]:
        # ``target_dim`` selects the same historical iterations the spawner pooled
        # (via pooled_history_iterations), so a spawn index maps to the intended
        # trajectory even when history mixes projection dimensionalities.
        trajectories: list[str] = []
        for iteration in pooled_history_iterations(
            self.history, target_dim, self._history_window()
        ):
            entry = self.history[iteration]
            stored = entry.get("trajectories")
            if stored:
                trajectories.extend(str(path) for path in stored)
                continue
            trajectories.extend(
                self._infer_iteration_trajectories(iteration, entry["projection"])
            )
        trajectories.extend(current_trajectories)
        return trajectories

    def _sampling_frame_records(
        self,
        current_frame_records: list[dict[str, Any]],
        target_dim: int | None = None,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for iteration in pooled_history_iterations(
            self.history, target_dim, self._history_window()
        ):
            entry = self.history[iteration]
            stored = entry.get("frames")
            if stored:
                records.extend(stored)
                continue
            inferred = build_frame_records(
                iteration=iteration,
                trajectories=self._infer_iteration_trajectories(
                    iteration, entry["projection"]
                ),
                points=np.asarray(entry["projection"]),
                walker_parents=[],
                expected_frames=self.config.spawning.step
                // self.config.spawning.stride,
            )
            records.extend(inferred)
        records.extend(current_frame_records)
        return records

    def _infer_iteration_trajectories(
        self, iteration: int, projection: Any
    ) -> list[str]:
        projection = np.asarray(projection)
        frames_per_walker = self.config.spawning.step // self.config.spawning.stride
        if frames_per_walker <= 0:
            return []
        n_walkers = int(np.ceil(len(projection) / frames_per_walker))
        return [
            str(self.outdir / f"iter_{iteration}" / f"iteration_{iteration}_{idx}.{self._traj_suffix()}")
            for idx in range(n_walkers)
        ]

    def _refresh_adaptive_history_projections(
        self, only: set[int] | None = None
    ) -> None:
        """Keep cumulative adaptive sampling history in the current latent space.

        ``only`` restricts the re-projection to those iterations (restore: the
        entries saved in an older map; the others are already exactly the live
        run's and are left bit-identical).
        """
        if self.space_model is None:
            return

        key = self._adaptive_input_key()
        other_type: list[int] = []
        todo: list[int] = []
        for iteration in sorted(self.history):
            if only is not None and iteration not in only:
                continue
            entry = self.history[iteration]
            if not isinstance(entry, dict):
                continue
            features = entry.get("features")
            if features is None:
                if entry.get("projection") is not None:
                    logging.warning(
                        "Dropping iteration %s from adaptive sampling history because "
                        "its raw features are unavailable after retraining.",
                        iteration,
                    )
                    entry["projection"] = None
                continue
            if not self._history_entry_in_current_type(entry):
                # Kept (features and all): it rejoins if its type is selected again.
                if entry.get("projection") is not None:
                    other_type.append(iteration)
                entry["projection"] = None
                continue
            todo.append(iteration)
        projections = self._project_history_entries(
            [self.history[it]["features"] for it in todo],
            lambda block: self.space_model.project(block, input_key=key),
        )
        for iteration, projection in zip(todo, projections, strict=True):
            self.history[iteration]["projection"] = projection
            self.history[iteration]["space_version"] = self.adaptive_space_version
        if other_type:
            logging.warning(
                "History iteration(s) %s hold features of another feature type than "
                "the current %r: their frames leave the spawning pool (they rejoin if "
                "that feature type is selected again).",
                other_type if len(other_type) <= 10 else f"{other_type[:5]}...{other_type[-5:]}",
                self._current_feature_type(),
            )

    def _project_history_entries(
        self, arrays: list[np.ndarray], project: Any
    ) -> list[np.ndarray]:
        """``project`` of each history entry's (selected) features.

        ``projection_dtype: float64`` (default): one float64 call per entry, the
        1.1 code path. Entries are deliberately neither stacked nor split: with
        MKL and torch the bits of a row's projection depend on how many rows
        share its call (measured for pca, tica, tvae, vampnet, deep-tica and spib;
        1.2.0 Task 10),
        so any other batch shape would change spawn decisions. Memory is bounded
        by the largest entry (one iteration's frames), not by the history.
        ``float32``: the stored features are projected without the float64 copy,
        in chunks of at most ``PROJECTION_CHUNK_BYTES`` of float32 input (cache
        sized: faster, bounded memory). Chunks start at each entry's first row, so
        an entry's projection depends on that entry only (a restore that
        re-projects a subset gives the live run's bits).
        """
        if getattr(self.config, "projection_dtype", "float64") != "float32":
            return [
                project(self._fs_apply(np.asarray(array, dtype=float))) for array in arrays
            ]
        out: list[np.ndarray] = []
        for array in arrays:
            array = np.asarray(array)
            cols = (
                len(self.feature_selection_indices)
                if self.feature_selection_indices is not None
                else int(array.shape[-1])
            )
            rows = max(1, PROJECTION_CHUNK_BYTES // (4 * max(1, cols)))
            if len(array) <= rows:
                out.append(project(self._fs_apply(np.asarray(array, dtype=np.float32))))
                continue
            out.append(
                np.concatenate(
                    [
                        project(
                            self._fs_apply(np.asarray(array[a : a + rows], dtype=np.float32))
                        )
                        for a in range(0, len(array), rows)
                    ]
                )
            )
        return out

    # ------------------------------------------------------------------ #
    # Per-refit diagnostics: refit_log.tsv and refit_<k>_saliency.npz
    # ------------------------------------------------------------------ #

    def _overlap_reference(self) -> list[tuple[int, np.ndarray]]:
        """Frames that existed at the previous refit, as ``(iteration, rows)``.

        Every history iteration up to and including the previous refit's that
        still holds raw features, at most OVERLAP_MAX_FRAMES frames evenly
        subsampled over their concatenation, in iteration-then-frame order.
        Empty before the first refit.
        """
        from trails_md.spaces.diagnostics import OVERLAP_MAX_FRAMES, even_subsample

        if self._last_refit_iteration is None:
            return []
        blocks = [
            (it, len(self.history[it]["features"]))
            for it in sorted(self.history)
            if isinstance(self.history[it], dict)
            and it <= self._last_refit_iteration
            and self.history[it].get("features") is not None
            and self._history_entry_in_current_type(self.history[it])
        ]
        total = sum(n for _, n in blocks)
        if total == 0:
            return []
        chosen = even_subsample(total, OVERLAP_MAX_FRAMES)
        ref: list[tuple[int, np.ndarray]] = []
        start = 0
        for it, n in blocks:
            local = chosen[(chosen >= start) & (chosen < start + n)] - start
            if len(local):
                ref.append((it, local))
            start += n
        return ref

    def _project_reference(self, ref: list[tuple[int, np.ndarray]]) -> np.ndarray | None:
        """Current-map projection of the reference frames (None if there are none)."""
        if not ref or self.space_model is None:
            return None
        key = self._adaptive_input_key()
        parts = [
            np.asarray(
                self.space_model.project(
                    self._fs_apply(
                        np.asarray(self.history[it]["features"], dtype=float)[rows]
                    ),
                    input_key=key,
                ),
                dtype=float,
            )
            for it, rows in ref
        ]
        return np.vstack([p.reshape(len(p), -1) for p in parts])

    def _write_refit_diagnostics(self, refit: dict[str, Any], points: Any) -> None:
        """Append this refit's row to refit_log.tsv and write its saliency file.

        Diagnostics never stop a run: a failure is logged and the row is still
        written, with NA in the columns that could not be computed.
        """
        from trails_md.spaces.diagnostics import (
            REFIT_LOG_COLUMNS,
            format_value,
            format_vector,
            mean_canonical_correlation,
            thread_counts,
        )

        start = time.perf_counter()
        iteration = self.iteration
        fit_input = self._fs_apply(refit["fit_features"])
        n_frames = len(refit["fit_features"])
        n_features = int(np.shape(fit_input)[-1]) if np.ndim(fit_input) == 2 else None
        row: dict[str, Any] = {
            "iteration": iteration,
            "n_frames": n_frames,
            "fit_seconds": refit["fit_seconds"],
            "score_name": "NA",
            "score": None,
            "loss_final": None,
            "overlap_prev": float("nan"),
            "grid_min": None,
            "grid_max": None,
            "n_features": n_features,
            "frames_per_feature": n_frames / n_features if n_features else None,
            "score_heldout": None,
            "n_states": None,
            "warm_started": None,
        }
        # Thread counts right after the fit (measured here when the caller did not).
        row.update(refit.get("threads_after") or thread_counts())
        # refit_heldout_every: the held-out diagnostic fit on the 1st refit and every
        # k-th after it (0: never); the refit's number is its refit_log row.
        every = int(getattr(self.config, "refit_heldout_every", 1))
        heldout = every > 0 and self._refit_log_rows() % every == 0
        try:
            info = self.space_model.fit_diagnostics(
                fit_input, refit["fit_lengths"], heldout=heldout
            )
            row.update({k: info[k] for k in ("score_name", "score", "loss_final")})
            row.update(
                {k: info.get(k) for k in ("score_heldout", "n_states", "warm_started")}
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics are best-effort
            logging.warning("refit %d: score/loss diagnostics failed: %s", iteration, exc)
        if refit["old_ref_projection"] is not None:
            try:
                new = self._project_reference(refit["overlap_ref"])
                row["overlap_prev"] = mean_canonical_correlation(
                    refit["old_ref_projection"], new
                )
            except Exception as exc:  # noqa: BLE001
                row["overlap_prev"] = None
                logging.warning("refit %d: overlap_prev failed: %s", iteration, exc)
        try:
            dim = projection_dim(points)
            pool = [
                np.asarray(self.history[it]["projection"], dtype=float).reshape(-1, dim)
                for it in pooled_history_iterations(
                    self.history, dim, self._history_window()
                )
            ]
            pool.append(np.asarray(points, dtype=float).reshape(-1, dim))
            pooled = np.vstack(pool)
            row["grid_min"], row["grid_max"] = pooled.min(axis=0), pooled.max(axis=0)
        except Exception as exc:  # noqa: BLE001
            logging.warning("refit %d: grid bounds failed: %s", iteration, exc)
        try:
            sal = self.space_model.saliency(self._fs_apply(refit["fit_features"]))
            indices = np.asarray(sal["indices"])
            if self.feature_selection_indices is not None:
                # Report columns of the full feature vector, not of the subset.
                indices = np.asarray(self.feature_selection_indices)[indices]
            tmp = self.outdir / f"refit_{iteration}_saliency.tmp.npz"
            # 1-based number of this refit = its row in refit_log.tsv (written
            # below). Not adaptive_space_version: a no-op refit (space_mode random
            # after its first fit) leaves the map, and so the version, unchanged.
            refit_index = self._refit_log_rows() + 1
            np.savez_compressed(
                tmp,
                kind=np.array(sal["kind"]),
                indices=indices,
                values=np.asarray(sal["values"]),
                iteration=np.array(iteration),
                refit_index=np.array(refit_index),
                space_mode=np.array(self.config.space_mode),
                feature_type=np.array(
                    self.selected_feature_type or self.config.adaptive_feature_type
                ),
            )
            os.replace(tmp, self.outdir / f"refit_{iteration}_saliency.npz")
        except Exception as exc:  # noqa: BLE001
            logging.warning("refit %d: saliency failed: %s", iteration, exc)

        if not self.refit_log.exists():
            self.refit_log.write_text("\t".join(REFIT_LOG_COLUMNS) + "\n", encoding="utf-8")
        by_name = {
            "iteration": str(row["iteration"]),
            "n_frames": str(row["n_frames"]),
            "fit_seconds": f"{row['fit_seconds']:.3f}",
            "score_name": row["score_name"],
            "score": format_value(row["score"]),
            "loss_final": format_value(row["loss_final"]),
            "overlap_prev": format_value(row["overlap_prev"]),
            "grid_min": format_vector(row["grid_min"]),
            "grid_max": format_vector(row["grid_max"]),
            "n_features": "NA" if row["n_features"] is None else str(row["n_features"]),
            "frames_per_feature": format_value(row["frames_per_feature"]),
            "score_heldout": format_value(row["score_heldout"]),
            "n_states": "NA" if row["n_states"] is None else str(int(row["n_states"])),
            "warm_started": "NA" if row["warm_started"] is None else str(int(row["warm_started"])),
        }
        for key in ("threads_torch", "threads_omp", "threads_mkl"):
            by_name[key] = "NA" if row.get(key) is None else str(int(row[key]))
        # Only the columns this file's header has: a resumed 1.1 log keeps its
        # 1.1 layout (as output.log does).
        cells = [by_name.get(name, "NA") for name in self._refit_log_columns()]
        with self.refit_log.open("a", encoding="utf-8") as handle:
            handle.write("\t".join(cells) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        logging.info(
            "refit %d: %s=%s held-out=%s loss_final=%s overlap_prev=%s "
            "frames/feature=%s threads torch/omp/mkl=%s/%s/%s fit %.2f s, diagnostics %.2f s",
            iteration,
            row["score_name"],
            format_value(row["score"]),
            format_value(row["score_heldout"]),
            format_value(row["loss_final"]),
            format_value(row["overlap_prev"]),
            format_value(row["frames_per_feature"]),
            by_name["threads_torch"],
            by_name["threads_omp"],
            by_name["threads_mkl"],
            row["fit_seconds"],
            time.perf_counter() - start,
        )
        self._log_refit_health(row, refit)

    def _log_refit_health(self, row: dict[str, Any], refit: dict[str, Any]) -> None:
        """Model-health WARNING lines of this refit (one per problem) and, for
        deep-tica, its training vs validation eigenvalues (INFO)."""
        from trails_md.spaces.diagnostics import health_warnings

        method = self.config.space_mode
        if getattr(self.space_model, "interim_pca", False):
            method = "pca"  # tica's interim map (tica_min_frames_per_feature)
        info = getattr(self.space_model, "last_fit_info", {}) or {}
        label = f"refit {row['iteration']} ({self.config.space_mode}, {self.outdir.name})"
        train, valid = info.get("train_eigvals"), info.get("valid_eigvals")
        if train is not None or valid is not None:
            def fmt(values):
                return "NA" if values is None else ",".join(f"{v:.4g}" for v in values)

            logging.info(
                "%s: deep-tica eigenvalues train %s, validation %s", label, fmt(train), fmt(valid)
            )
        # Lagged pairs of a tica fit, as the model counted them from its own fit
        # input (not a log column; used by the underdetermined check).
        checked = dict(
            row,
            n_pairs=info.get("n_pairs"),
            lagtime=getattr(self.space_model, "lagtime", None),
        )
        try:
            problems = health_warnings(
                checked, method, train_eigvals=train, threads_before=refit.get("threads_before")
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics never stop a run
            logging.warning("%s: health check failed: %s", label, exc)
            return
        for problem in problems:
            logging.warning("%s: %s", label, problem)

    def _refit_log_rows(self) -> int:
        """Data rows of refit_log.tsv (0 when absent); truncated with it on resume."""
        if not self.refit_log.exists():
            return 0
        return sum(
            1
            for ln in self.refit_log.read_text(encoding="utf-8").splitlines()
            if ln[:1].isdigit()
        )

    def _refit_log_columns(self) -> list[str]:
        """Column names of the existing refit_log.tsv (its header line)."""
        from trails_md.spaces.diagnostics import REFIT_LOG_COLUMNS

        try:
            with self.refit_log.open(encoding="utf-8") as handle:
                first = handle.readline().rstrip("\n")
        except OSError:
            return list(REFIT_LOG_COLUMNS)
        if first.startswith("iteration\t"):
            return first.split("\t")
        return list(REFIT_LOG_COLUMNS)

    def _truncate_refit_log(self, iteration: int) -> None:
        """Drop refit_log.tsv rows newer than the restored checkpoint (re-run)."""
        if not self.refit_log.exists():
            return
        # The file's own header decides the field count (1.1 logs have 9).
        n_columns = len(self._refit_log_columns())
        lines = self.refit_log.read_text(encoding="utf-8").splitlines()
        kept = []
        for index, ln in enumerate(lines):
            if index == 0 and ln.startswith("iteration\t"):
                kept.append(ln)
                continue
            fields = ln.split("\t")
            # A torn row (killed mid-write) has the wrong field count: drop it.
            if len(fields) != n_columns or not fields[0].isdigit():
                continue
            if int(fields[0]) <= iteration:
                kept.append(ln)
        if len(kept) == len(lines):
            return
        logging.warning(
            "refit_log.tsv: dropped %d row(s) newer than restored checkpoint iter_%d.",
            len(lines) - len(kept),
            iteration,
        )
        tmp = self.refit_log.with_name(self.refit_log.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write("\n".join(kept) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.refit_log)

    def _pooled_state_probabilities(
        self, current_features: np.ndarray, target_dim: int
    ) -> np.ndarray:
        """State probabilities of every spawning candidate, in pool order.

        The pool is the one the spawner builds (pooled_history_iterations with
        the configured window, then the current iteration). A pooled history
        iteration without raw features gets NaN rows, which the entropy spawner
        never picks before a real frame.
        """
        version = self.adaptive_space_version
        parts = []
        for it in pooled_history_iterations(
            self.history, target_dim, self._history_window()
        ):
            entry = self.history[it]
            cached = self._state_prob_cache.get(it)
            if cached is not None and cached[0] == version:
                parts.append(cached[1])
                continue
            feats = entry.get("features")
            if feats is None:
                logging.warning(
                    "entropy spawner: history iteration %s has no features; its "
                    "frames are not candidates.",
                    it,
                )
                n = len(np.asarray(entry["projection"]))
                probs = np.full((n, self.space_model.vampnet_n_states), np.nan)
            else:
                probs = self.space_model.state_probabilities(
                    self._fs_apply(np.asarray(feats, dtype=float)),
                    input_key=self._adaptive_input_key(),
                )
            self._state_prob_cache[it] = (version, probs)
            parts.append(probs)
        current = self.space_model.state_probabilities(
            self._fs_apply(current_features), input_key=self._adaptive_input_key()
        )
        self._state_prob_cache[self.iteration] = (version, current)
        parts.append(current)
        return np.vstack(parts)

    def _prune_feature_memory(self) -> None:
        """Cap feature memory size to prevent O(N) memory growth and slow training."""
        if not getattr(self.config, "aggregate_memory", False) or not self.feature_memory:
            return
        max_frames = getattr(self.config, "max_adaptive_memory_frames", 50000)
        first_len = len(self.feature_memory[0]) if len(self.feature_memory[0]) > 0 else 1
        max_iters = max(5, max_frames // first_len)
        if len(self.feature_segment_lengths) != len(self.feature_memory) or len(
            self.feature_memory_iterations
        ) != len(self.feature_memory):
            raise RuntimeError(
                f"feature_segment_lengths ({len(self.feature_segment_lengths)} "
                f"entries) or feature_memory_iterations "
                f"({len(self.feature_memory_iterations)}) is out of step with "
                f"feature_memory ({len(self.feature_memory)} entries)."
            )
        n_entries = len(self.feature_memory)
        if n_entries > max_iters:
            # Keep initial anchor (0), keep recent quarter, randomly sample middle.
            # Work on entry indices so the segment lengths are pruned identically.
            n_recent = max(1, (max_iters - 1) // 4)
            n_middle = (max_iters - 1) - n_recent
            recent = list(range(n_entries - n_recent, n_entries))
            middle_candidates = (
                list(range(1, n_entries - n_recent)) if n_middle > 0 else []
            )
            if len(middle_candidates) > n_middle:
                # Instance-bound RNG (not the global ``random``) so pruning cannot
                # be desynchronised by external RNG use; chronological order kept.
                picks = sorted(
                    self.seed_manager.rng.choice(
                        len(middle_candidates), size=n_middle, replace=False
                    )
                )
                middle = [middle_candidates[i] for i in picks]
            else:
                middle = middle_candidates
            keep = [0, *middle, *recent]
            self.feature_memory = [self.feature_memory[i] for i in keep]
            self.feature_segment_lengths = [
                self.feature_segment_lengths[i] for i in keep
            ]
            self.feature_memory_iterations = [
                self.feature_memory_iterations[i] for i in keep
            ]

    def _restore_feature_memory_from_history(
        self, state: dict[str, Any] | None = None
    ) -> None:
        """Restore adaptive feature memory: exactly the checkpointed entries when the
        checkpoint names them (1.2.0+), else rebuilt from the whole history.

        Features keep the dtype they were stored with (float32 from extraction), as
        the live run holds them; a float64 copy fits a different model.
        """
        if not is_adaptive_space(self.config.space_mode):
            return

        state = state or {}
        kept = state.get("feature_memory_iterations")
        if kept is not None and self._restore_kept_feature_memory(
            [int(it) for it in kept], state.get("feature_segment_lengths")
        ):
            pass
        else:
            if kept is None and getattr(self.config, "aggregate_memory", False):
                logging.warning(PRE_1_2_MEMORY_WARNING)
            self._rebuild_feature_memory_from_history()

        versions = [
            entry.get("space_version")
            for entry in self.history.values()
            if isinstance(entry, dict) and entry.get("space_version") is not None
        ]
        if versions:
            self.adaptive_space_version = max(int(version) for version in versions)

    def _restore_kept_feature_memory(
        self, kept: list[int], lengths: list[list[int]] | None
    ) -> bool:
        """Memory = the history features of ``kept``, in order, not re-pruned.

        False (memory untouched) with one WARNING when an entry cannot be taken
        as the live run held it; the caller then rebuilds from the history.
        """
        memory, seg_lengths, problems = [], [], []
        for pos, iteration in enumerate(kept):
            entry = self.history.get(iteration)
            features = entry.get("features") if isinstance(entry, dict) else None
            if features is None:
                problems.append(f"{iteration} (no stored features)")
                continue
            if not self._history_entry_in_current_type(entry):
                problems.append(f"{iteration} (another feature type)")
                continue
            features = np.asarray(features)
            stored = (
                [int(n) for n in lengths[pos]]
                if lengths is not None and pos < len(lengths)
                else None
            )
            if stored is not None and sum(stored) == len(features):
                seg = stored
            else:
                segments = self._segment_projection_by_walker(
                    features, entry.get("frames"), iteration=iteration,
                    purpose="feature memory",
                )
                if segments is None:
                    problems.append(f"{iteration} (no matching frame records)")
                    continue
                seg = [len(segment) for segment in segments]
            memory.append(features)
            seg_lengths.append(seg)
        if problems:
            logging.warning(
                "Restore: the checkpointed feature memory names history iteration(s) "
                "that cannot be restored as kept: %s. Feature memory rebuilt from the "
                "history instead; not bit-equivalent to the uninterrupted run.",
                ", ".join(problems),
            )
            return False
        self.feature_memory = memory
        self.feature_segment_lengths = seg_lengths
        self.feature_memory_iterations = list(kept)
        return True

    def _rebuild_feature_memory_from_history(self) -> None:
        """Pre-1.2 restore: every history entry of the current type, re-pruned."""
        self.feature_memory = []
        self.feature_segment_lengths = []
        self.feature_memory_iterations = []
        for iteration in sorted(self.history):
            entry = self.history[iteration]
            if not isinstance(entry, dict):
                continue
            features = entry.get("features")
            if features is None or not self._history_entry_in_current_type(entry):
                continue
            features = np.asarray(features)
            # The stored frame records carry each walker's real frame count.
            segments = self._segment_projection_by_walker(
                features, entry.get("frames"), iteration=iteration, purpose="feature memory"
            )
            if segments is None:
                continue
            self.feature_memory.append(features)
            self.feature_segment_lengths.append([len(segment) for segment in segments])
            self.feature_memory_iterations.append(int(iteration))
        self._prune_feature_memory()

        versions = [
            entry.get("space_version")
            for entry in self.history.values()
            if isinstance(entry, dict) and entry.get("space_version") is not None
        ]
        if versions:
            self.adaptive_space_version = max(int(version) for version in versions)

    def _restore_walker_parents_from_history(self) -> None:
        if not self.history:
            self.walker_parents = []
            return
        latest_iteration = max(self.history)
        latest_entry = self.history[latest_iteration]
        if isinstance(latest_entry, dict):
            self.walker_parents = list(latest_entry.get("next_walker_parents") or [])

    def _checkpoint_state(self) -> dict[str, Any]:
        from trails_md.utils.seeds import capture_rng_state

        return {
            "n_bins": list(self.config.n_bins),
            "voronoi_clusters": self.config.spawning.voronoi_clusters,
            "occupancy_history": list(self.occupancy_history),
            "last_occupied_bins": self.last_occupied_bins,
            "convergence_stall_count": self.convergence_stall_count,
            "converged": self.converged,
            "convergence_reason": self.convergence_reason,
            "msm_monitor": self.msm_monitor.state_dict()
            if self.msm_monitor is not None
            else None,
            "feature_selection_indices": self.feature_selection_indices,
            "selected_feature_type": self.selected_feature_type,
            # Features in the history were computed under this setting; a resume
            # with a different one would mix two feature definitions.
            "adaptive_feature_pbc": self.config.adaptive_feature_pbc,
            "adaptive_feature_pbc_link_fraction": self.config.adaptive_feature_pbc_link_fraction,
            "retrain_controller": self.retrain_controller.state_dict(),
            "last_refit_iteration": self._last_refit_iteration,
            "spawner": self.spawner.state_dict()
            if hasattr(self.spawner, "state_dict")
            else None,
            # RNG state so a resumed run reproduces an uninterrupted one's stream.
            "rng_state": capture_rng_state(),
            # Instance-bound sampling generator (initial-walker replication,
            # feature-memory pruning); separate from the global RNG stream above.
            "seed_manager_rng": self.seed_manager.rng.bit_generator.state,
            # Trajectory lengths by (size, mtime), so a resume does not re-read
            # every history file; entries are re-checked against the files on use.
            "traj_lengths": {
                path: (int(n), int(size), float(mtime))
                for path, (n, size, mtime) in self._traj_lengths.items()
            },
            # The feature memory as the live run holds it: which history entries
            # (after pruning) and their per-walker frame counts. A restore takes
            # exactly these; a checkpoint without them (1.1) is rebuilt and re-pruned.
            "feature_memory_iterations": [int(it) for it in self.feature_memory_iterations],
            "feature_segment_lengths": [
                [int(n) for n in lengths] for lengths in self.feature_segment_lengths
            ],
            # Failed (and recovered) segments up to this iteration: the resumed
            # count starts here, not from re-reading output.log.
            "n_failed": int(self._cumulative_failed()),
            # The settings this run was started with, compared on resume.
            "config": self._input_settings,
        }

    def _pbc_selections_in_use(self) -> list[str]:
        """Atom selections whose whole-making ``adaptive_feature_pbc`` affects."""
        if is_adaptive_space(self.config.space_mode):
            fs_cfg = getattr(self.config, "feature_selection", None)
            types = {self.config.adaptive_feature_type, self.selected_feature_type}
            if fs_cfg is not None and fs_cfg.enabled:
                types.update(fs_cfg.candidate_feature_types or [])
            if types & {"distances", "fitted_coords"}:
                return [self.config.system.feature_selection or "protein and not (type H)"]
            return []
        # Fixed space: the internal Rg/RMSD fallback (on "protein") is affected, a
        # project file is not.
        return [] if self.config.system.project_file else ["protein"]

    def _uses_pbc_sensitive_features(self) -> bool:
        """True if ``adaptive_feature_pbc`` changes this run's features/CVs."""
        return bool(self._pbc_selections_in_use())

    def _check_feature_selection_whole(self) -> None:
        """Start-up check: the configured selection(s) can be made whole.

        Runs once per process, before any MD is launched, on the topology/start
        structure, so a selection that violates the link bound fails at once (naming
        the link, the bound, the atoms and the config key) rather than at some later
        iteration.
        """
        if getattr(self, "_whole_checked", False):
            return
        selections = (
            self._pbc_selections_in_use()
            if self.config.adaptive_feature_pbc == "whole"
            else []
        )
        if selections:
            topology = (
                self.config.system.trajectory_topology_file or self.config.system.top_file
            )
            FeatureExtractor(
                topology=topology,
                selection=self.config.system.feature_selection,
                pbc="whole",
                link_fraction=self.config.adaptive_feature_pbc_link_fraction,
            ).check_start_structure(
                selections, fallback_structure=self.config.system.conf_file
            )
        # Only once the check has passed: a failed check must fail again on retry.
        self._whole_checked = True

    def _resolve_image_contact_cutoff_A(self) -> float | None:
        """Non-bonded cut-off (A) that defines an image contact, or None if unknown.

        ``image_contact_cutoff_nm`` if set; for GROMACS, max(rcoulomb, rvdw) of the
        mdp template (``system.system_file``) or of the engine's built-in mdp. An
        mdp that sets neither key runs at the GROMACS default, 1.0 nm for both
        (:data:`~trails_md.spaces.structure_monitor.GROMACS_DEFAULT_CUTOFF_NM`),
        which is then used (INFO). Unknown (None) when the mdp cannot be read or
        sets a key to a value that is not a number; ``_image_cutoff_unknown`` says
        which, for the error of ``exclude_image_contact_from_spawning``.
        """
        from trails_md.spaces.structure_monitor import (
            GROMACS_DEFAULT_CUTOFF_NM,
            mdp_cutoff_keys,
            mdp_cutoff_nm,
        )

        self._image_cutoff_unknown = (
            "the engine is not GROMACS, so there is no mdp to read it from"
        )
        if self.config.image_contact_cutoff_nm is not None:
            return 10.0 * float(self.config.image_contact_cutoff_nm)
        if self.config.engine.md_engine != "gromacs":
            return None
        mdp = self.config.system.system_file
        try:
            if mdp:
                nm, keys = mdp_cutoff_nm(mdp), mdp_cutoff_keys(mdp)
            else:
                import tempfile

                with tempfile.TemporaryDirectory() as tmp:
                    built_in = Path(tmp) / "default.mdp"
                    self.engine._write_mdp(str(built_in), 1, 1)
                    nm, keys = mdp_cutoff_nm(built_in), mdp_cutoff_keys(built_in)
        except OSError as exc:
            self._image_cutoff_unknown = (
                f"the mdp {mdp} could not be read ({type(exc).__name__}: {exc})"
            )
            logging.warning("Could not read the cut-off from mdp %s: %s", mdp, exc)
            return None
        if nm is None and not keys:
            logging.info(
                "Image-contact cut-off: the mdp %s sets neither rcoulomb nor rvdw; "
                "using the GROMACS default %.1f nm.",
                mdp,
                GROMACS_DEFAULT_CUTOFF_NM,
            )
            nm = GROMACS_DEFAULT_CUTOFF_NM
        if nm is None:
            self._image_cutoff_unknown = (
                f"rcoulomb/rvdw in the mdp {mdp} are not numbers ({', '.join(keys)})"
            )
            return None
        return 10.0 * nm

    def _clear_inherited_head_env(self) -> None:
        """Remove TRAILS_MD_HEAD_* from the environment the walkers inherit."""
        from trails_md.engines.head_cores_exec import ENV_CORES, ENV_HOST, ENV_NODE

        found = {k: os.environ.pop(k) for k in (ENV_HOST, ENV_CORES, ENV_NODE) if k in os.environ}
        if found and not getattr(self, "_head_env_warned", False):
            self._head_env_warned = True
            logging.warning(
                "execution.head_process_cores is not set, but the environment carries "
                "%s (inherited); removed, so mdrun does not go through the head-cores "
                "wrapper.",
                ", ".join(f"{k}={v}" for k, v in found.items()),
            )

    def node_preflight(self) -> None:
        """Multi-node runs: check every node of the allocation before any MD.

        One tiny srun step per node (outdir writable, engine binary resolves);
        raises :class:`~trails_md.execution.node_preflight.NodePreflightError`
        naming each failed node and check. A no-op unless
        :func:`~trails_md.execution.node_preflight.node_preflight_plan` finds a
        multi-node launch (GROMACS, an srun launcher, the local backend and a
        SLURM allocation of two or more nodes).
        """
        from trails_md.execution.node_preflight import (
            node_preflight_plan,
            run_node_preflight,
        )

        plan = node_preflight_plan(self.config)
        if plan is None:
            return
        run_node_preflight(
            plan["nodes"], self.outdir, plan["executables"], srun=plan["srun"]
        )

    def _log_head_node(self, report: dict) -> None:
        """One line per iteration on what the head node did during MD (item 1.4).

        INFO for the first iteration of this process and whenever a non-walker
        process (or the head itself) was busy during MD, or a head-node walker
        used less than WALKER_MIN_CORE_FRACTION of the cores it was given; DEBUG
        otherwise.
        """
        try:
            from trails_md.execution.head_node import HeadNodeProbe

            first = not getattr(self, "_head_node_logged", False)
            self._head_node_logged = True
            level = logging.INFO if first or report.get("slow") else logging.DEBUG
            logging.log(level, "%s", HeadNodeProbe.describe(report, self.iteration))
        except Exception:  # noqa: BLE001 - log-only diagnostic
            logging.debug("head-node report failed", exc_info=True)

    def _start_structure_monitor(self) -> None:
        """Build the structure monitor and run the start-up box-adequacy check.

        Once per process. Warnings only: a monitor that cannot be built (no readable
        topology, empty selection, selection that cannot be made whole on the start
        structure) is disabled with a WARNING saying why; the run goes on. Any other
        error of the start-up (e.g. a degenerate box in the box-adequacy check) also
        disables it with a WARNING: this log-only feature never stops a run or a
        resume.
        """
        if self._monitor_started:
            return
        self._monitor_started = True
        if not self.config.structure_monitor:
            return
        try:
            self._build_structure_monitor()
        except Exception as exc:  # noqa: BLE001 - log-only feature
            self._monitor = None
            self._monitor_start_gap_A = None
            logging.warning(
                "Structure monitor disabled: its start-up failed (%s: %s); the run "
                "continues without it (monitor columns NA).",
                type(exc).__name__,
                exc,
            )

    def _build_structure_monitor(self) -> None:
        """The start-up of :meth:`_start_structure_monitor` (sets ``self._monitor``)."""
        import MDAnalysis as mda

        from trails_md.spaces.features import WholeMoleculeError
        from trails_md.spaces.structure_monitor import (
            StructureMonitor,
            box_adequacy,
            log_box_adequacy,
        )

        topology = self.config.system.trajectory_topology_file or self.config.system.top_file
        start, source = self._monitor_start_structure(topology)
        universe = start
        if universe is None:
            try:
                universe = mda.Universe(topology)
            except Exception as exc:  # noqa: BLE001
                logging.warning(
                    "Structure monitor disabled: cannot read the trajectory topology "
                    "%s (%s).",
                    topology,
                    exc,
                )
                return
        try:
            monitor = StructureMonitor.from_universe(
                universe,
                selection=self.config.structure_monitor_selection,
                fallback_selection=self.config.system.feature_selection,
                link_fraction=self.config.adaptive_feature_pbc_link_fraction,
                cutoff_A=self._image_cutoff_A,
            )
        except Exception as exc:  # noqa: BLE001
            logging.warning("Structure monitor disabled: %s.", exc)
            return
        if start is None:
            logging.warning(
                "Structure monitor: no start structure with coordinates (%s); the "
                "box-adequacy check is NOT run.",
                "; ".join(source) or "nothing to read",
            )
        else:
            positions = start.atoms.positions[monitor.indices]
            try:
                whole = monitor.whole(positions, start.dimensions)
            except WholeMoleculeError as exc:
                logging.warning(
                    "Structure monitor disabled: its selection %s cannot be made whole "
                    "on the start structure (%s). Set structure_monitor_selection to "
                    "one molecule in index order.",
                    monitor.selection,
                    exc,
                )
                return
            log_box_adequacy(
                box_adequacy(whole, start.dimensions, self._image_cutoff_A),
                str(source),
                monitor.selection,
            )
            gaps = monitor.frame_stats(positions, start.dimensions, cap=0.0)["max_ca_gap_A"]
            self._monitor_start_gap_A = None if np.isnan(gaps) else float(gaps)
        logging.info(
            "Structure monitor on %d atoms (%s), %d C-alpha; image-contact cut-off %s.",
            len(monitor.indices),
            monitor.selection,
            len(monitor.ca),
            "unknown (contacts not judged)"
            if self._image_cutoff_A is None
            else f"{self._image_cutoff_A:.2f} A",
        )
        self._monitor = monitor

    def _monitor_start_structure(self, topology: str) -> tuple[Any, Any]:
        """(Universe, source) of the start structure for the monitor's start-up check.

        ``conf_file`` on the trajectory topology first: the box MD starts from is
        conf_file's, and a topology PDB can carry a different, stale box (the tleap
        box of item 2.11). When the topology has its own box and it differs, both
        are logged. Falls back to :meth:`FeatureExtractor.load_start_structure`
        (topology coordinates, then conf_file) when conf_file cannot be read on the
        topology or has no box.
        """
        import MDAnalysis as mda

        conf = self.config.system.conf_file
        fallback = FeatureExtractor(topology=topology, pbc="whole")
        try:
            u = mda.Universe(topology, str(conf)) if str(conf) != str(topology) else None
            if u is not None:
                u.atoms.positions  # noqa: B018 - raises without coordinates
        except Exception:  # noqa: BLE001
            u = None
        if u is None or _box_text(u.dimensions) is None:
            return fallback.load_start_structure(conf)
        try:
            own = _box_text(mda.Universe(topology).dimensions)
        except Exception:  # noqa: BLE001 - the topology alone may hold no coordinates
            own = None
        used = _box_text(u.dimensions)
        if own is not None and own != used:
            logging.info(
                "Structure monitor: the start box of %s (%s) differs from the box in "
                "the trajectory topology %s (%s); the box-adequacy check uses %s's.",
                conf,
                used,
                topology,
                own,
                conf,
            )
        return u, str(conf)

    def _finish_structure_monitor(
        self, feature_extractor: Any, trajectories: list[str], walker_indices: list[int]
    ) -> dict[str, Any] | None:
        """The monitor's summary of this iteration's frames (None if disabled or failed).

        Uses the frames the feature extraction already read; a separate read of the
        trajectories only when that did not see every frame (e.g. physical CVs from
        a project file). Writes ``iter_<n>/structure_monitor.npz`` and logs a
        WARNING for frames in image contact, frames that could not be made whole and
        C-alpha gaps larger than at the start.
        """
        monitor = self._monitor
        feature_extractor.frame_observer = None
        if monitor is None:
            return None
        try:
            if monitor.failed is not None:
                # Raised inside the extractor's frame loop and held there (the
                # extraction went on); no second attempt on the same frames.
                raise monitor.failed
            lengths = [feature_extractor._trajectory_length(p) for p in trajectories]
            separate = not monitor.complete
            read_start = time.perf_counter()
            if separate:
                from trails_md.spaces.features import _load_universe

                monitor.begin(sum(lengths))
                topology = (
                    self.config.system.trajectory_topology_file
                    or self.config.system.top_file
                )
                u = _load_universe(topology, trajectories)
                try:
                    for ts in u.trajectory:
                        monitor.observe(ts)
                finally:
                    u.trajectory.close()
                if monitor.failed is not None:
                    raise monitor.failed
                read_seconds = time.perf_counter() - read_start
                if not getattr(self, "_monitor_separate_warned", False):
                    self._monitor_separate_warned = True
                    logging.warning(
                        "Structure monitor: this run's CVs are not computed from frames "
                        "the feature extractor reads (e.g. a project_file in fixed "
                        "space), so the monitor reads the iteration's trajectories "
                        "itself: %.1f s for %d frames this iteration. Set "
                        "structure_monitor: false to skip it.",
                        read_seconds,
                        sum(lengths),
                    )
            summary = monitor.summary(duplicate=self._restart_frame_mask(lengths))
            if summary["n_frames"] != sum(lengths):
                raise RuntimeError(
                    f"monitor saw {summary['n_frames']} frames, trajectories hold "
                    f"{sum(lengths)}"
                )
        except Exception as exc:  # noqa: BLE001 - log-only diagnostic
            logging.warning(
                "Iteration %d: structure monitor failed (%s: %s); its columns are NA.",
                self.iteration,
                type(exc).__name__,
                exc,
            )
            return None
        walker = np.repeat(np.asarray(walker_indices, dtype=int), lengths)
        frame = np.concatenate([np.arange(n) for n in lengths]) if lengths else np.zeros(0, int)
        summary["walker"], summary["frame"] = walker, frame
        np.savez_compressed(
            self.outdir / f"iter_{self.iteration}" / "structure_monitor.npz",
            min_image_A=summary["min_image_A"],
            rg_A=summary["rg_A"],
            max_ca_gap_A=summary["max_ca_gap_A"],
            contact=summary["contact"],
            judged=summary["judged"],  # frames counted in frac_image_contact
            walker=walker,
            frame=frame,
            cap_A=summary["cap_A"],
            cutoff_A=np.nan if summary["cutoff_A"] is None else summary["cutoff_A"],
        )
        mi = summary["min_image_A"].astype(np.float64)
        where = ""
        if np.isfinite(mi).any():
            k = int(np.nanargmin(mi))
            where = f" (walker {walker[k]}, frame {frame[k]})"
        logging.info(
            "Iteration %d structure monitor: min image distance %s A%s, Rg %s A, "
            "max C-alpha gap %s A, %.3f s%s.",
            self.iteration,
            _log_float(summary["min_image_A_min"], 2),
            where,
            _range_text(summary["rg_A"]),
            _log_float(float(np.nanmax(summary["max_ca_gap_A"])) if np.isfinite(summary["max_ca_gap_A"]).any() else None, 2),
            monitor.seconds,
            f" (+ {time.perf_counter() - read_start:.1f} s reading the frames)"
            if separate
            else " (frames shared with the feature extraction)",
        )
        if summary["frac_image_contact"]:
            hit = summary["contact"] & summary["judged"]
            logging.warning(
                "Iteration %d: %d of %d judged frames (walkers %s) are closer than the "
                "cut-off %.2f A to their own periodic image (minimum %.2f A): the "
                "protein interacts with its image there. Consider a larger box%s.",
                self.iteration,
                int(hit.sum()),
                summary["n_judged"],
                sorted({int(w) for w in walker[hit]}),
                summary["cutoff_A"],
                summary["min_image_A_min"],
                ""
                if self.config.exclude_image_contact_from_spawning
                else " or exclude_image_contact_from_spawning: true",
            )
        if summary["n_not_whole"]:
            logging.warning(
                "Iteration %d: %d frame(s) of the monitored selection %s could not be "
                "made whole; their monitor values are NaN.",
                self.iteration,
                summary["n_not_whole"],
                monitor.selection,
            )
        gaps = summary["max_ca_gap_A"]
        if np.isfinite(gaps).any():
            worst = float(np.nanmax(gaps))
            # Warn on a new record only (not every iteration of a run that has one).
            limit = max(
                4.5,
                (self._monitor_start_gap_A or 0.0) + 0.5,
                getattr(self, "_monitor_gap_warned_A", 0.0) + 0.5,
            )
            if worst > limit:
                self._monitor_gap_warned_A = worst
                logging.warning(
                    "Iteration %d: consecutive C-alpha atoms up to %.2f A apart "
                    "(start structure: %s A; bonded residues: ~3.8 A): a broken chain "
                    "or a chain boundary (warned again only for a larger gap).",
                    self.iteration,
                    worst,
                    _log_float(self._monitor_start_gap_A, 2),
                )
        return summary

    def _restart_frame_mask(self, lengths: list[int]) -> np.ndarray | None:
        """Frames of this iteration that repeat a frame recorded before (or None).

        GROMACS writes the start frame (t=0) of every segment. From iteration 1 on a
        segment starts from a frame recorded in an earlier iteration (a spawn
        target, a resumed walker or the recycling basis state, itself iteration 0's
        start), so its frame 0 is a duplicate and is not judged in
        ``frac_image_contact``. Iteration 0's start frames are the run's genuine
        first frames and are judged. OpenMM's XTCReporter and AMBER (``ntwx``)
        write no start frame: nothing is a duplicate.
        """
        if self.config.engine.md_engine != "gromacs" or self.iteration == 0:
            return None
        mask = np.zeros(int(sum(lengths)), dtype=bool)
        starts = np.cumsum([0, *lengths[:-1]]).astype(int)
        mask[[s for s, n in zip(starts, lengths, strict=True) if n > 0]] = True
        return mask

    def _spawn_exclusion_mask(
        self, current: dict[str, Any] | None, n_current: int, target_dim: int
    ) -> np.ndarray:
        """Image-contact flags over the spawner's pool (history, then current frames).

        The pool is the one the spawner builds (pooled_history_iterations with the
        same window and dimension). Frames without an image-distance record (older
        runs, a failed monitor, a frame that could not be made whole, a value only
        known to be >= a cap above the cut-off) are not excluded; a WARNING says how
        many.
        """
        cutoff = self._image_cutoff_A
        parts: list[np.ndarray] = []
        unknown = 0

        def flags(entry_monitor, n):
            nonlocal unknown
            if not entry_monitor:
                unknown += n
                return np.zeros(n, dtype=bool)
            values = np.asarray(entry_monitor.get("min_image_A", []), dtype=np.float64)
            if values.shape != (n,):
                unknown += n
                return np.zeros(n, dtype=bool)
            cap = float(entry_monitor.get("cap_A", np.inf))
            # Not whole (NaN): no image distance at all.
            unknown += int(np.count_nonzero(np.isnan(values)))
            if cutoff > cap:
                # Values at the cap are only known to be >= cap.
                unknown += int(np.count_nonzero(values >= cap))
            return np.isfinite(values) & (values < cutoff)

        for iteration in pooled_history_iterations(
            self.history, target_dim, self._history_window()
        ):
            entry = self.history[iteration]
            n = len(np.asarray(entry["projection"]))
            parts.append(flags(entry.get("structure_monitor"), n))
        parts.append(
            flags(
                None
                if current is None
                else {"min_image_A": current["min_image_A"], "cap_A": current["cap_A"]},
                n_current,
            )
        )
        if unknown:
            logging.warning(
                "Iteration %d: %d candidate frame(s) have no image-distance record "
                "below the cut-off (no monitor data, not whole, or capped) and are not "
                "excluded from spawning.",
                self.iteration,
                unknown,
            )
        mask = np.concatenate(parts) if parts else np.zeros(0, dtype=bool)
        logging.info(
            "Iteration %d: %d of %d candidate frames excluded from spawning (image "
            "contact < %.2f A).",
            self.iteration,
            int(mask.sum()),
            len(mask),
            cutoff,
        )
        return mask

    def _check_feature_pbc_on_resume(self, state: dict[str, Any]) -> None:
        """Refuse to resume under a different ``adaptive_feature_pbc``.

        The history holds features computed under the checkpointed setting; mixing
        them with features computed under another would silently change the CV
        inputs mid-run. Checkpoints written before the setting existed ("n_bins" is
        in every real sampler state) used the minimum-image definition: "legacy".
        """
        saved = state.get("adaptive_feature_pbc")
        # An empty state is a missing sampler_state.pkl (CheckpointManager.load
        # returns {}): the setting is absent because the file is, so it is an old
        # checkpoint, not "nothing to compare".
        if saved is None and ("n_bins" in state or not state):
            saved = "legacy"
        current = self.config.adaptive_feature_pbc
        if saved is None or not self._uses_pbc_sensitive_features():
            return
        if saved == "whole" and current == "whole":
            saved_frac = float(state.get("adaptive_feature_pbc_link_fraction", 0.25))
            cur_frac = self.config.adaptive_feature_pbc_link_fraction
            if abs(saved_frac - cur_frac) > 1e-12:
                raise ValueError(
                    "Checkpoint features were made whole with "
                    f"adaptive_feature_pbc_link_fraction={saved_frac:g} but the config "
                    f"says {cur_frac:g}. Resuming would mix two feature definitions in "
                    f"one history. Set adaptive_feature_pbc_link_fraction: {saved_frac:g} "
                    "to resume this run, or start a new run."
                )
        if saved == current:
            return
        raise ValueError(
            f"Checkpoint features were computed with adaptive_feature_pbc={saved!r} "
            f"but the config says {current!r}. Resuming would mix two feature "
            f"definitions in one history. Set adaptive_feature_pbc: {saved} to resume "
            "this run, or start a new run."
        )

    def _restore_sampler_state(self, state: dict[str, Any] | None) -> None:
        state = state or {}
        self._check_feature_pbc_on_resume(state)
        if "n_bins" in state:
            self.config.n_bins = list(state["n_bins"])
            if hasattr(self.spawner, "n_bins"):
                self.spawner.n_bins = list(state["n_bins"])
        if "voronoi_clusters" in state:
            self.config.spawning.voronoi_clusters = int(state["voronoi_clusters"])
            if hasattr(self.spawner, "n_clusters"):
                self.spawner.n_clusters = int(state["voronoi_clusters"])
        self.occupancy_history = list(state.get("occupancy_history", []))
        self.last_occupied_bins = state.get("last_occupied_bins")
        self.convergence_stall_count = int(state.get("convergence_stall_count", 0))
        self.converged = bool(state.get("converged", False))
        self.convergence_reason = state.get("convergence_reason")
        if state.get("feature_selection_indices") is not None:
            self.feature_selection_indices = list(state["feature_selection_indices"])
        if state.get("selected_feature_type") is not None:
            self.selected_feature_type = state["selected_feature_type"]
        self.retrain_controller.load_state_dict(state.get("retrain_controller", {}))
        self._last_refit_iteration = state.get("last_refit_iteration")
        if self.msm_monitor is not None and state.get("msm_monitor"):
            self.msm_monitor.load_state_dict(state["msm_monitor"])
        if state.get("spawner") is not None and hasattr(self.spawner, "load_state_dict"):
            self.spawner.load_state_dict(state["spawner"])
        # In place: extractors hold this dict. A checkpoint without the key (1.1)
        # starts empty; each entry is still checked against its file's size and
        # mtime before use, so a file rewritten since the checkpoint is re-read.
        self._traj_lengths.clear()
        self._traj_lengths.update(
            {
                str(path): (int(entry[0]), int(entry[1]), float(entry[2]))
                for path, entry in (state.get("traj_lengths") or {}).items()
            }
        )
        # Restore the RNG stream last so it overrides the base seed set in
        # __init__ — resumed spawn/training draws then match an uninterrupted run.
        if state.get("rng_state") is not None:
            from trails_md.utils.seeds import restore_rng_state

            restore_rng_state(state["rng_state"])
        if state.get("seed_manager_rng") is not None:
            try:
                self.seed_manager.rng.bit_generator.state = state["seed_manager_rng"]
            except (ValueError, KeyError, TypeError) as exc:
                logging.warning(
                    "Could not restore instance sampling RNG on resume: %s", exc
                )

    @staticmethod
    def _trajectory_file_problems(trajectories: list[str]) -> list[str]:
        bad: list[str] = []
        for path in trajectories:
            p = Path(path)
            if not p.is_file():
                bad.append(f"missing: {path}")
            elif p.stat().st_size == 0:
                bad.append(f"empty: {path}")
        return bad

    @staticmethod
    def _validate_trajectory_files(trajectories: list[str]) -> None:
        """Ensure each expected trajectory exists and is non-empty before reading.

        A walker can report success yet leave a missing or truncated file (disk
        full, killed writer); catching it here gives a clear error instead of an
        opaque downstream parse failure.
        """
        bad = TrailsMDCore._trajectory_file_problems(trajectories)
        if bad:
            joined = "\n  - ".join(bad)
            raise RuntimeError(
                "Trajectory files are not usable for CV extraction:\n  - " + joined
            )

    @staticmethod
    def _validate_sampling_trajectories(
        trajectories: list[str], context: str = "sampling"
    ) -> None:
        """Ensure cumulative trajectories are still available before spawning.

        Current iteration outputs are validated before CV extraction. Spawning can
        also sample frames from older history, especially after resume, so check
        the complete sampling pool before handing paths to MDAnalysis.
        """
        try:
            TrailsMDCore._validate_trajectory_files(trajectories)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Cannot extract walker start coordinates during {context}; "
                "one or more sampled-history trajectory files are missing or empty. "
                "Restore the listed files, remove the incomplete run directory, or "
                "resume from a checkpoint whose trajectory files are present.\n"
                f"{exc}"
            ) from exc

    def _prune_unusable_history_trajectories(self) -> None:
        """Drop old history entries whose trajectory files can no longer be read."""
        dropped: list[tuple[int, list[str]]] = []
        for iteration in sorted(list(self.history)):
            entry = self.history[iteration]
            if not isinstance(entry, dict) or entry.get("projection") is None:
                continue
            stored = entry.get("trajectories")
            trajectories = (
                [str(path) for path in stored]
                if stored
                else self._infer_iteration_trajectories(iteration, entry["projection"])
            )
            problems = self._trajectory_file_problems(trajectories)
            if problems:
                dropped.append((iteration, problems))
                del self.history[iteration]

        for iteration, problems in dropped:
            logging.warning(
                "Dropping iteration %s from sampling history because trajectory "
                "files are missing or empty: %s",
                iteration,
                "; ".join(problems[:5]),
            )

    def _current_feature_type(self) -> str:
        return self.selected_feature_type or self.config.adaptive_feature_type

    def _history_entry_in_current_type(self, entry: dict[str, Any]) -> bool:
        """True unless the entry's features are tagged with another feature type
        (entries written before 1.2.0 carry no tag and count as current)."""
        tag = entry.get("feature_type")
        return tag is None or tag == self._current_feature_type()

    def _check_feature_rows(
        self, features: np.ndarray, segment_lengths: list[int], ftype: str | None = None
    ) -> None:
        if sum(segment_lengths) != len(features):
            what = "" if ftype is None else f" ({ftype})"
            raise ValueError(
                f"Iteration {self.iteration}: trajectories hold "
                f"{sum(segment_lengths)} frames {segment_lengths} but "
                f"{len(features)} feature rows{what} were extracted."
            )

    def _adaptive_input_key(self) -> tuple:
        """Which features feed the adaptive model: (feature type, selected columns).

        Passed to ``AdaptiveSpaceModel.fit`` so a warm-started refit falls back to
        a fresh network when feature selection or the feature type changed the
        inputs, even at an unchanged width.
        """
        ftype = self.selected_feature_type or self.config.adaptive_feature_type
        cols = self.feature_selection_indices
        return (ftype, None if cols is None else tuple(int(c) for c in cols))

    def _fs_apply(self, features: np.ndarray) -> np.ndarray:
        """Restrict features to the VAMP-selected columns (no-op if disabled)."""
        if self.feature_selection_indices is None:
            return features
        return np.asarray(features)[:, self.feature_selection_indices]

    def _extract_feature_type(
        self, feature_extractor: FeatureExtractor, trajectories: list[str], ftype: str
    ) -> np.ndarray:
        if ftype == "phi_psi":
            angles = feature_extractor.extract_aib9_phi_psi(trajectories)
            if getattr(self.config, "adaptive_angle_encoding", "raw") == "sincos":
                # Continuous [sin, cos] embedding so the periodic dihedral CVs are
                # not torn at ±pi before scaling / CV learning.
                from trails_md.utils.math import encode_angles_sincos

                return encode_angles_sincos(angles)
            return angles
        if ftype == "fitted_coords":
            return feature_extractor.extract_fitted_coords(trajectories)
        return feature_extractor.extract_pairwise_distances(trajectories)

    def _extract_adaptive_features(
        self,
        feature_extractor: FeatureExtractor,
        trajectories: list[str],
        segment_lengths: list[int],
    ) -> np.ndarray:
        """Extract input features, optionally ranking candidate feature *types* by VAMP-2."""
        fs_cfg = getattr(self.config, "feature_selection", None)
        candidates = list(getattr(fs_cfg, "candidate_feature_types", []) or [])
        default_type = getattr(self.config, "adaptive_feature_type", "distances")

        if not (fs_cfg and fs_cfg.enabled and candidates):
            logging.info("Extracting %s features...", default_type)
            return self._extract_feature_type(
                feature_extractor, trajectories, self.selected_feature_type or default_type
            )

        due = self.selected_feature_type is None or (
            fs_cfg.cadence > 0 and self.iteration % fs_cfg.cadence == 0
        )
        if not due:
            return self._extract_feature_type(
                feature_extractor, trajectories, self.selected_feature_type
            )

        # Extract every candidate type and rank them by VAMP-2.
        from trails_md.spaces.feature_selection import rank_candidates
        from trails_md.spaces.model import _split

        from trails_md.spaces.features import WholeMoleculeError

        extracted: dict[str, np.ndarray] = {}
        for ftype in candidates:
            try:
                extracted[ftype] = self._extract_feature_type(
                    feature_extractor, trajectories, ftype
                )
            except WholeMoleculeError:
                # A frame the extractor cannot make whole is a data error, not an
                # incompatible feature type: never fall back to another type silently.
                raise
            except Exception as exc:  # noqa: BLE001 - skip system-incompatible types
                logging.warning("Skipping feature type %r: %s", ftype, exc)
        if not extracted:
            return self._extract_feature_type(feature_extractor, trajectories, default_type)
        for ftype, feats in extracted.items():
            # Before _split, whose generic error would hide which data is short.
            self._check_feature_rows(feats, segment_lengths, ftype)

        candidate_trajs = {
            ftype: _split(feats, segment_lengths) for ftype, feats in extracted.items()
        }
        ranked = rank_candidates(candidate_trajs, fs_cfg.lagtime)
        best = ranked[0][0]
        if best != self.selected_feature_type:
            # Column indices are tied to a feature type; reset on a type change.
            self.feature_selection_indices = None
            if self.selected_feature_type is not None:
                self._feature_type_switch = (self.selected_feature_type, best)
            logging.info(
                "VAMP-2 feature-type selection -> %s (scores: %s)",
                best,
                ", ".join(f"{n}={s:.3f}" for n, s in ranked),
            )
        self.selected_feature_type = best
        return extracted[best]

    def _cv_vamp_score(
        self, features: np.ndarray, segment_lengths: list[int]
    ) -> float | None:
        """VAMP-2 score of the current CV's latent projection of ``features``."""
        if self.space_model is None:
            return None
        try:
            latent = np.asarray(
                self.space_model.project(
                    self._fs_apply(features), input_key=self._adaptive_input_key()
                )
            )
        except Exception:  # noqa: BLE001 - scoring is best-effort
            return None
        if latent.ndim == 1:
            latent = latent.reshape(-1, 1)
        from trails_md.spaces.feature_selection import vamp2_score
        from trails_md.spaces.model import _split

        lag = self.config.adaptive_model.lagtime
        trajs = [t for t in _split(latent, segment_lengths) if len(t) > lag]
        if not trajs:
            return None
        try:
            return vamp2_score(trajs, lag)
        except (ValueError, np.linalg.LinAlgError):
            return None

    def _maybe_select_features(
        self, fit_features: np.ndarray, segment_lengths: list[int]
    ) -> None:
        """(Re)select input-feature columns by VAMP-2 when due (opt-in)."""
        if self.feature_selector is None:
            return
        cadence = self.config.feature_selection.cadence
        due = self.feature_selection_indices is None or (
            cadence > 0 and self.iteration % cadence == 0
        )
        if not due:
            return

        from trails_md.spaces.model import _split

        trajs = [
            t
            for t in _split(np.asarray(fit_features), segment_lengths)
            if len(t) > self.feature_selector.lagtime
        ]
        if not trajs:
            return
        try:
            selection = self.feature_selector.select(trajs)
        except (ValueError, np.linalg.LinAlgError) as exc:
            logging.warning("Feature selection skipped: %s", exc)
            return
        self.feature_selection_indices = selection.columns
        self.last_feature_selection = selection
        logging.info(
            "VAMP-2 feature selection: kept %d/%d features (score %.3f).",
            len(selection.columns),
            np.asarray(fit_features).shape[1],
            selection.score,
        )

    def _extract_physical_cvs(self, trajectories: list[str]) -> np.ndarray:
        """Load the user project file and extract physical CVs for ``trajectories``.

        Centralises the ``project_file`` import + ``extract_cvs`` call that was
        previously duplicated for both the fixed-space projection and the
        evaluation-only physical CVs.
        """
        project_path = Path(self.config.system.project_file)
        spec = importlib.util.spec_from_file_location(
            "custom_project", str(project_path)
        )
        custom_project = importlib.util.module_from_spec(spec)
        sys.modules["custom_project"] = custom_project
        spec.loader.exec_module(custom_project)
        return custom_project.extract_cvs(
            trajectories=trajectories,
            top_file=self.config.system.top_file,
            conf_file=self.config.system.conf_file,
        )

    def _collect_msm_trajectories(self) -> list[Any]:
        """Split cumulative history projections into continuous per-walker trajectories.

        Each short walker is one continuous trajectory; transition counts are
        pooled across all of them by the estimator. Segmentation uses the stored
        per-walker frame records (``entry["frames"]``), which carry the *actual*
        frame count each walker's trajectory was written with. This matters
        because engines disagree on frame count: GROMACS writes the ``t=0`` frame
        (``step//stride + 1`` frames per walker) while OpenMM and Amber write
        ``step//stride``; an early-terminated walker differs again. Slicing a
        concatenated projection by a *constant* ``step//stride`` would stitch the
        tail of one walker to the head of the next and inject spurious
        inter-walker transitions into the MSM count matrix. Single-frame segments
        are dropped (they carry no transitions).

        Only projections in the current (most recent) CV/latent dimensionality
        are included, so a lower-dimensional initial-trajectory injection (e.g. a
        2-D physical-CV ``iter -1`` alongside an n-D adaptive space) cannot be
        mixed into the clustering.
        """
        trajs: list[Any] = []
        target_dim = self._latest_projection_dim()
        for iteration in sorted(self.history):
            entry = self.history[iteration]
            if not isinstance(entry, dict):
                continue
            projection = entry.get("projection")
            if projection is None:
                continue
            projection = np.asarray(projection, dtype=float)
            if projection.ndim == 1:
                projection = projection.reshape(-1, 1)
            if target_dim is not None and projection.shape[1] != target_dim:
                continue
            segments = self._segment_projection_by_walker(
                projection, entry.get("frames"), iteration=iteration, purpose="MSM"
            )
            for segment in segments or []:
                if len(segment) > 1:
                    trajs.append(segment)
        return trajs

    def _latest_projection_dim(self) -> int | None:
        """Feature dimension of the most recent non-empty projection, or None."""
        for iteration in sorted(self.history, reverse=True):
            entry = self.history[iteration]
            if isinstance(entry, dict) and entry.get("projection") is not None:
                proj = np.asarray(entry["projection"])
                return 1 if proj.ndim == 1 else int(proj.shape[1])
        return None

    def _segment_projection_by_walker(
        self,
        projection: np.ndarray,
        frames: list[dict[str, Any]] | None,
        iteration: Any = None,
        purpose: str = "history",
    ) -> list[np.ndarray] | None:
        """One contiguous segment per walker, or None (entry dropped).

        Uses the stored frame records (row-aligned 1:1 with ``projection``) to
        find exact per-walker boundaries. A legacy entry without frame records,
        or one whose record count does not match its rows, is dropped with a
        WARNING: slicing it by a constant ``step//stride`` would stitch walkers
        together wherever the real frame count differs (GROMACS writes
        ``step//stride + 1``; failed or truncated walkers differ again).
        """
        n = len(projection)
        if frames and len(frames) == n:
            groups: dict[int, list[int]] = {}
            order: list[int] = []
            for row, record in enumerate(frames):
                walker = int(record.get("walker", 0))
                if walker not in groups:
                    groups[walker] = []
                    order.append(walker)
                groups[walker].append(row)
            return [projection[groups[walker]] for walker in order]

        warned = self.__dict__.setdefault("_warned_frame_records", set())
        if (purpose, iteration) not in warned:  # once per entry and use, not per call
            warned.add((purpose, iteration))
            logging.warning(
                "History iteration %s dropped from the %s: %s frame records for %d "
                "rows; per-walker boundaries unknown (not sliced by step//stride).",
                iteration,
                purpose,
                "no" if not frames else len(frames),
                n,
            )
        return None

    def _maybe_build_msm(self) -> None:
        """Estimate the MSM for the just-completed iteration and update convergence."""
        if self.msm_estimator is None or self.msm_monitor is None:
            return

        msm_cfg = self.config.msm
        current_iteration = self.iteration - 1
        if msm_cfg.cadence > 0 and current_iteration % msm_cfg.cadence != 0:
            return

        trajs = self._collect_msm_trajectories()
        total_frames = sum(len(t) for t in trajs)
        if total_frames < msm_cfg.min_frames:
            logging.info(
                "MSM skipped at iteration %d: %d cumulative frames < min_frames %d.",
                current_iteration,
                total_frames,
                msm_cfg.min_frames,
            )
            return

        lag_ok = self._msm_lag_is_assessable(trajs, msm_cfg.lagtime)

        try:
            result = self.msm_estimator.fit(trajs, iteration=current_iteration)
        except Exception as exc:  # noqa: BLE001 - MSM is diagnostic, never fatal
            logging.warning(
                "MSM estimation failed at iteration %d: %s", current_iteration, exc
            )
            return

        self.last_msm_result = result
        logging.info("Iteration %d %s", current_iteration, result.summary())
        self._save_msm_result(current_iteration, result)

        converged = self.msm_monitor.update(result)
        logging.info("MSM convergence %s", self.msm_monitor.status_line())
        if converged and not lag_ok:
            # The criteria are satisfied, but the implied-timescale plateau cannot be
            # assessed within the available segment length -- do NOT certify (see
            # _msm_lag_is_assessable). Convergence across iterations is not the same
            # thing as convergence in lag time.
            logging.warning(
                "MSM criteria satisfied at iteration %d but convergence is NOT certified: "
                "lagtime is too large a fraction of the walker segment length.",
                current_iteration,
            )
            return
        if converged and not self.converged:
            self.converged = True
            self.convergence_reason = self.msm_monitor.reason

    def _msm_lag_is_assessable(self, trajs: list[Any], lagtime: int) -> bool:
        """Can an implied-timescale plateau actually be resolved with these segments?

        Walkers spawn with velocities redrawn from a Maxwell-Boltzmann distribution, which
        severs phase-space continuity at every parent-child boundary. Each walker segment is
        therefore an independent trajectory and the MSM lag time is hard-capped by the segment
        length ``L``: a transition cannot be counted at a lag longer than the trajectory that
        carries it.

        Markovianity additionally requires ``lagtime`` to exceed the momentum relaxation time,
        so the usable window is ``1/gamma << lagtime <= L``. If ``lagtime`` approaches ``L``
        there are too few lagged pairs per segment to see whether the implied timescales have
        plateaued -- and the failure is silent: the convergence monitor watches the ITS across
        *iterations*, so as data accumulate the estimate stops moving and looks converged even
        when it is systematically underestimated.

        We therefore require ``lagtime <= L/5`` before allowing the monitor to certify
        convergence. Campaigns that need a longer lag should lengthen ``spawning.step`` (longer
        walkers) so that ``L`` grows.
        """
        if not trajs:
            return False
        shortest = min(len(t) for t in trajs)
        if lagtime * 5 <= shortest:
            return True
        logging.warning(
            "MSM lagtime=%d is more than 1/5 of the shortest walker segment (%d frames). "
            "The implied-timescale plateau cannot be assessed within a single segment, so "
            "slow timescales may be systematically underestimated. Increase spawning.step "
            "(longer walkers) or reduce msm.lagtime.",
            lagtime,
            shortest,
        )
        return False

    def _save_msm_result(self, iteration: int, result: Any) -> None:
        try:
            vamp2 = np.nan if result.vamp2_score is None else result.vamp2_score
            arrays = {
                "lagtime": np.asarray(result.lagtime),
                "timescales": np.asarray(result.timescales, dtype=float),
                "stationary_distribution": np.asarray(
                    result.stationary_distribution, dtype=float
                ),
                "transition_matrix": np.asarray(
                    result.transition_matrix, dtype=float
                ),
                "cluster_centers": np.asarray(result.cluster_centers, dtype=float),
                "vamp2_score": np.asarray([vamp2], dtype=float),
            }
            if getattr(result, "metastable_populations", None) is not None:
                arrays["metastable_populations"] = np.asarray(
                    result.metastable_populations, dtype=float
                )
            if getattr(result, "count_matrix", None) is not None:
                arrays["count_matrix"] = np.asarray(result.count_matrix, dtype=float)
            if getattr(result, "eigenvectors", None) is not None:
                arrays["eigenvectors"] = np.asarray(result.eigenvectors, dtype=float)
            its = getattr(result, "its", None)
            if its is not None:
                arrays["its_lagtimes"] = np.asarray(its.lagtimes, dtype=float)
                arrays["its_timescales"] = np.asarray(its.timescales, dtype=float)
            np.savez_compressed(self.outdir / f"iter_{iteration}" / "msm.npz", **arrays)
        except Exception as exc:  # noqa: BLE001
            logging.debug("Failed to save msm.npz for iteration %d: %s", iteration, exc)

    def _update_resolution_and_convergence(self, occupied_bins: int | None) -> None:
        if occupied_bins is None:
            return

        self._update_convergence_counter(int(occupied_bins))
        if self.converged:
            return

        self.occupancy_history.append(int(occupied_bins))
        patience = self.config.spawning.resolution_check_patience
        if patience <= 0 or len(self.occupancy_history) < patience:
            return

        recent_occupancies = self.occupancy_history[-patience:]
        if len(set(recent_occupancies)) != 1:
            return

        logging.info(
            "Trigger activated: no exploration for %d consecutive iterations. "
            "Fine-tuning bin space resolution.",
            patience,
        )
        self.occupancy_history = []
        changed = self._increase_sampling_resolution()
        if changed:
            self.convergence_stall_count = 0
        else:
            logging.info(
                "Sampling resolution is already at its configured maximum."
            )

    def _update_convergence_counter(self, occupied_bins: int) -> None:
        if not self._resolution_at_max():
            self.convergence_stall_count = 0
            self.last_occupied_bins = occupied_bins
            return

        if self.last_occupied_bins is None or occupied_bins > self.last_occupied_bins:
            self.convergence_stall_count = 0
        else:
            self.convergence_stall_count += 1
        self.last_occupied_bins = occupied_bins

        patience = self.config.spawning.convergence_patience
        if patience > 0 and self.convergence_stall_count >= patience:
            self.converged = True
            self.convergence_reason = (
                "No new occupied bins for "
                f"{self.convergence_stall_count} iteration(s) after reaching "
                "maximum sampling resolution."
            )
            logging.info("Trails-MD converged: %s", self.convergence_reason)

    def _increase_sampling_resolution(self) -> bool:
        if self.config.spawning.spawn_scheme == "voronoi":
            old_clusters = self.config.spawning.voronoi_clusters
            max_clusters = self.config.spawning.voronoi_max_clusters
            if old_clusters >= max_clusters:
                return False
            new_clusters = min(int(old_clusters * 1.5), max_clusters)
            if new_clusters <= old_clusters:
                new_clusters = min(old_clusters + 1, max_clusters)
            self.config.spawning.voronoi_clusters = new_clusters
            if hasattr(self.spawner, "n_clusters"):
                self.spawner.n_clusters = new_clusters
            logging.info(
                "Increased voronoi clusters from %d to %d",
                old_clusters,
                new_clusters,
            )
            return new_clusters != old_clusters

        old_bins = list(self.config.n_bins)
        max_bins = self.config.spawning.resolution_max_bins
        new_bins = [min(int(b * 1.15), max_bins) for b in old_bins]
        new_bins = [
            min(old + 1, max_bins) if new <= old and old < max_bins else new
            for old, new in zip(old_bins, new_bins, strict=False)
        ]
        if new_bins == old_bins:
            return False
        self.config.n_bins = new_bins
        if hasattr(self.spawner, "n_bins"):
            self.spawner.n_bins = new_bins
        logging.info("Increased regular bins from %s to %s", old_bins, new_bins)
        return True

    def _resolution_at_max(self) -> bool:
        if self.config.spawning.spawn_scheme == "voronoi":
            return (
                self.config.spawning.voronoi_clusters
                >= self.config.spawning.voronoi_max_clusters
            )
        return all(
            int(value) >= self.config.spawning.resolution_max_bins
            for value in self.config.n_bins
        )

    @staticmethod
    def _require_file(errors: list[str], label: str, value: str) -> None:
        path = Path(value)
        if not path.exists():
            errors.append(f"{label} does not exist: {path}")
        elif not path.is_file():
            errors.append(f"{label} is not a file: {path}")

    @classmethod
    def _require_optional_file(
        cls, errors: list[str], label: str, value: str | None
    ) -> None:
        if value:
            cls._require_file(errors, label, value)

    def _validate_project_file(self, errors: list[str]) -> None:
        project_file = self.config.system.project_file
        if not project_file:
            return

        path = Path(project_file)
        self._require_file(errors, "system.project_file", project_file)
        if not path.exists() or not path.is_file():
            return

        spec = importlib.util.spec_from_file_location("trails_md_project_check", path)
        if spec is None or spec.loader is None:
            errors.append(f"system.project_file could not be imported: {path}")
            return

        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:
            errors.append(f"system.project_file import failed for {path}: {exc}")
            return

        if not callable(getattr(module, "extract_cvs", None)):
            errors.append(
                "system.project_file must define callable extract_cvs("
                "trajectories, top_file, conf_file)."
            )

    def _validate_engine_preflight(self, errors: list[str]) -> None:
        engine_name = self.config.engine.md_engine
        if engine_name == "amber":
            self._require_executable(
                errors,
                "engine.amber_executable",
                self.config.engine.amber_executable,
                "Activate an Amber environment or set engine.amber_executable "
                "to a full path such as /path/to/pmemd.cuda, pmemd, or sander.",
            )
            self._require_optional_file(
                errors,
                "engine.amber_input_file",
                self.config.engine.amber_input_file,
            )
            self._validate_amber_template(errors)
        elif engine_name == "gromacs":
            self._require_executable(
                errors,
                "engine.gromacs_executable",
                self.config.engine.gromacs_executable,
                "Load GROMACS or set engine.gromacs_executable to the full gmx path.",
            )
            include_dir = self.config.engine.gromacs_include_dir
            if include_dir and not Path(include_dir).is_dir():
                errors.append(
                    f"engine.gromacs_include_dir is not a directory: {include_dir}"
                )
            self._validate_gromacs_mdrun_options(errors)
        elif engine_name != "openmm":
            errors.append(
                "engine.md_engine must be one of: openmm, amber, gromacs. "
                f"Got: {engine_name!r}"
            )

    @staticmethod
    def _require_executable(
        errors: list[str], label: str, executable: str, hint: str
    ) -> None:
        if not shutil.which(executable):
            errors.append(f"{label} not found on PATH: {executable!r}. {hint}")

    def _validate_amber_template(self, errors: list[str]) -> None:
        template = self.config.engine.amber_input_file
        if not template or not Path(template).exists():
            return

        try:
            Path(template).read_text().format(
                steps=self.config.spawning.step,
                dt=self.config.engine.dt,
                temp=self.config.engine.temperature,
                stride=self.config.spawning.stride,
                ntp=1 if self.config.engine.npt else 0,
                ntb=2 if self.config.engine.npt else 1,
            )
        except KeyError as exc:
            errors.append(
                f"engine.amber_input_file has unsupported placeholder {exc!s}: "
                f"{template}"
            )
        except Exception as exc:
            errors.append(f"engine.amber_input_file could not be rendered: {exc}")

    def _validate_gromacs_mdrun_options(self, errors: list[str]) -> None:
        choices = {
            "gromacs_mdrun_nb": {"auto", "cpu", "gpu"},
            "gromacs_mdrun_pme": {"auto", "cpu", "gpu"},
            "gromacs_mdrun_update": {"auto", "cpu", "gpu"},
            "gromacs_mdrun_bonded": {"auto", "cpu", "gpu"},
            "gromacs_mdrun_pin": {"auto", "on", "off"},
        }
        for field, allowed in choices.items():
            value = getattr(self.config.engine, field)
            if value is not None and value not in allowed:
                errors.append(
                    f"engine.{field} must be one of {sorted(allowed)}; got {value!r}."
                )
        if self.config.engine.gromacs_mdrun_ntmpi <= 0:
            errors.append("engine.gromacs_mdrun_ntmpi must be greater than 0.")
        ntomp = self.config.engine.gromacs_mdrun_ntomp
        if ntomp is not None and ntomp <= 0:
            errors.append("engine.gromacs_mdrun_ntomp must be greater than 0.")

    def _validate_sampling_settings(self, errors: list[str]) -> None:
        if self.config.spawning.walker <= 0:
            errors.append("spawning.walker must be greater than 0.")
        if self.config.spawning.step <= 0:
            errors.append("spawning.step must be greater than 0.")
        if self.config.spawning.stride <= 0:
            errors.append("spawning.stride must be greater than 0.")
        if self.config.spawning.step < self.config.spawning.stride:
            errors.append("spawning.step must be greater than or equal to stride.")
        if self.config.spawning.resolution_check_patience < 0:
            errors.append("spawning.resolution_check_patience must be non-negative.")
        if self.config.spawning.convergence_patience < 0:
            errors.append("spawning.convergence_patience must be non-negative.")
        if self.config.spawning.resolution_max_bins <= 0:
            errors.append("spawning.resolution_max_bins must be greater than 0.")
        if self.config.spawning.voronoi_max_clusters <= 0:
            errors.append("spawning.voronoi_max_clusters must be greater than 0.")

        if self.config.space_mode == "fixed":
            dim = len(self.config.n_bins)
            if self.config.min_values is not None and len(self.config.min_values) != dim:
                errors.append("min_values length must match n_bins for fixed space.")
            if self.config.max_values is not None and len(self.config.max_values) != dim:
                errors.append("max_values length must match n_bins for fixed space.")

    def _log_kinetics_progress(self) -> None:
        """Log the running steady-state MFPT during a recycling (kinetics) run.

        No-op unless the spawner has booked recycled flux (i.e. weighted ensemble with a
        `recycle_target`), so ordinary exploration runs stay quiet.
        """
        flux = getattr(self.spawner, "flux_history", None)
        if not flux:
            return
        from trails_md.spawners.we import steady_state_mfpt

        tau_ps = self.config.spawning.step * self.config.engine.dt
        r = steady_state_mfpt(flux, tau_ps)
        if r.mfpt_ns is None:
            return
        note = "converged" if r.converged else "not yet converged"
        plateau = "n/a" if r.plateau_ratio is None else f"{r.plateau_ratio:.2f}"
        logging.info(
            "Kinetics: MFPT ~ %.3g ns (Hill relation; %d/%d iters recycled, "
            "flux plateau %s, %s). Read the final value with `trails-md-analyze`.",
            r.mfpt_ns, r.n_flux_events, r.n_iterations, plateau, note,
        )

    def _ensure_output_log_header(self) -> None:
        if self.output_log.exists():
            return

        header = [
            "# Trails-MD run log",
            f"# outdir={self.outdir}",
            f"# md_engine={self.config.engine.md_engine}",
            f"# space_mode={self.config.space_mode}",
            f"# spawn_scheme={self.config.spawning.spawn_scheme}",
            f"# spawn_type={self.config.spawning.spawn_type}",
            f"# walker={self.config.spawning.walker}",
            f"# step={self.config.spawning.step}",
            f"# stride={self.config.spawning.stride}",
            f"# dt={self.config.engine.dt}",
            f"# n_bins={json.dumps(self.config.n_bins)}",
            f"# min_values={json.dumps(self.config.min_values)}",
            f"# max_values={json.dumps(self.config.max_values)}",
            f"# adaptive_feature_type={self.config.adaptive_feature_type}",
            f"# adaptive_feature_pbc={self.config.adaptive_feature_pbc}",
            "# adaptive_feature_pbc_link_fraction="
            f"{self.config.adaptive_feature_pbc_link_fraction}",
            (
                "\t".join(OUTPUT_LOG_COLUMNS)
            ),
        ]
        self.output_log.write_text("\n".join(header) + "\n", encoding="utf-8")

    def _truncate_output_log(self, iteration: int) -> None:
        """Keep header lines and data rows with iteration <= ``iteration``.

        Rewritten atomically (temp file, fsync, rename). The row width is the
        file's own header's, so a 1.1 log (with or without n_failed) and a 1.2 log
        (monitor columns appended) are kept as they are. A torn row -- the last line
        without its newline, or a data row with fewer fields than the header, left
        by a kill during the append, or with more (a torn row with the next row glued
        on) -- is dropped whatever iteration it seems to start with (a torn "1" of
        "12" must not pass for iteration 1). The
        cumulative failure counter is reset and rebuilt from the kept rows.
        """
        self._failed_so_far = None
        if not self.output_log.exists():
            return
        text = self.output_log.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        n_columns = next(
            (len(ln.split("\t")) for ln in lines if ln.startswith("iteration\t")), None
        )
        kept: list[str] = []
        dropped: list[int] = []
        torn: list[str] = []
        logged: set[int] = set()
        for index, line in enumerate(lines):
            if line.startswith("#") or line.startswith("iteration\t"):
                kept.append(line)
                continue
            last_unterminated = index == len(lines) - 1 and not text.endswith("\n")
            fields = line.split("\t")
            if (
                last_unterminated
                or not fields[0].isdigit()
                or (n_columns is not None and len(fields) != n_columns)
            ):
                if line.strip():
                    torn.append(line)
                continue
            field = fields[0]
            if int(field) > iteration:
                dropped.append(int(field))
                continue
            logged.add(int(field))
            kept.append(line)
        if torn:
            logging.warning(
                "output.log: dropped %d torn row(s) (cut short by a kill while being "
                "written): %s",
                len(torn),
                "; ".join(repr(t[:60]) for t in torn[:3]),
            )
        if iteration not in logged:
            logging.warning(
                "output.log has no row for restored checkpoint iteration %d "
                "(log written by an older version, or edited).",
                iteration,
            )
        if not dropped and not torn:
            return
        if dropped:
            logging.warning(
                "output.log: dropped rows for iteration(s) %s, newer than restored "
                "checkpoint iter_%d; they are re-run.",
                dropped,
                iteration,
            )
        tmp = self.output_log.with_name(self.output_log.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write("\n".join(kept) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.output_log)
        try:
            dir_fd = os.open(str(self.output_log.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    def _log_columns(self) -> list[str]:
        for line in self.output_log.read_text(encoding="utf-8").splitlines():
            if line.startswith("iteration\t"):
                return line.split("\t")
        return []

    def _log_has_n_failed(self) -> bool:
        # A log started by an older version has no n_failed column; do not append
        # a misaligned field to it on resume.
        return "n_failed" in self._log_columns()

    def _cumulative_failed(self) -> int:
        """Failed segments recorded so far in this run (survives a resume)."""
        if getattr(self, "_failed_so_far", None) is None:
            cols = self._log_columns()
            total = 0
            if "failed_walkers" in cols:
                col = cols.index("failed_walkers")
                # One count per iteration (the last row wins): a log resumed by a
                # version without truncation can hold an iteration twice.
                per_iteration: dict[int, int] = {}
                for line in self.output_log.read_text(encoding="utf-8").splitlines():
                    parts = line.split("\t")
                    if (
                        parts[0].isdigit()
                        and len(parts) == len(cols)
                        and parts[col].isdigit()
                    ):
                        per_iteration[int(parts[0])] = int(parts[col])
                total = sum(per_iteration.values())
            self._failed_so_far = total
        return self._failed_so_far

    def _append_iteration_log(
        self,
        *,
        iteration: int,
        runner_time: float,
        other_time: float,
        success: list[bool],
        points: Any,
        occupied_bins: int | None,
        total_bins: int | None,
        cumulative_frames: int | None,
        spawn_indices: list[int],
        trajectories: list[str],
        checkpointed: bool = False,
        monitor_summary: dict[str, Any] | None = None,
        recovered_walkers: int = 0,
        phases: dict[str, float | None] | None = None,
    ) -> None:
        points_array = np.asarray(points)
        frames_this_iteration = len(points_array)
        successful_walkers = sum(1 for value in success if value)
        failed_walkers = len(success) - successful_walkers
        # n_failed: failed segments plus segments recovered by a minimised restart.
        n_failed = self._cumulative_failed() + failed_walkers + recovered_walkers
        self._failed_so_far = n_failed
        exploration_fraction = (
            occupied_bins / total_bins
            if occupied_bins is not None and total_bins not in (None, 0)
            else None
        )
        iter_dir = self.outdir / f"iter_{iteration}"
        checkpoint_dir = self.outdir / "checkpoints" / f"iter_{iteration}"
        row = [
            iteration,
            f"{runner_time:.6f}",
            f"{other_time:.6f}",
            f"{runner_time + other_time:.6f}",
            successful_walkers,
            failed_walkers,
            frames_this_iteration,
            _log_value(cumulative_frames),
            _log_value(occupied_bins),
            _log_value(total_bins),
            f"{exploration_fraction:.8f}" if exploration_fraction is not None else "NA",
            json.dumps([int(index) for index in spawn_indices]),
            str(iter_dir / "cvs.npz"),
            str(iter_dir),
            # Written before the checkpoint is saved, so name it by intent.
            str(checkpoint_dir) if checkpointed else "NA",
        ]
        columns = self._log_columns()
        if "n_failed" in columns:
            row.append(n_failed)
        # 1.2.0 columns, only into a log whose header has them (a resumed 1.1 log
        # keeps its 1.1 layout).
        monitor_summary = monitor_summary or {}
        if "min_image_A_min" in columns:
            row.append(_log_float(monitor_summary.get("min_image_A_min"), 3))
        if "frac_image_contact" in columns:
            row.append(_log_float(monitor_summary.get("frac_image_contact"), 6))
        phases = phases or {}
        for name in PHASE_COLUMNS:
            if name in columns:
                row.append(_log_float(phases.get(name), 6))
        with self.output_log.open("a", encoding="utf-8") as handle:
            handle.write("\t".join(str(value) for value in row) + "\n")
            # Durable before the checkpoint that follows it (node crash, not
            # only a process kill).
            handle.flush()
            os.fsync(handle.fileno())


def _log_value(value: Any) -> Any:
    return "NA" if value is None else value


def _log_float(value: Any, digits: int) -> str:
    """``value`` with ``digits`` decimals, ``NA`` for None/NaN, ``inf`` kept."""
    if value is None:
        return "NA"
    value = float(value)
    if np.isnan(value):
        return "NA"
    return f"{value:.{digits}f}"


def _box_text(dimensions: Any) -> str | None:
    """``a b c alpha beta gamma`` (A, degrees, 2 decimals) of a usable box, else None."""
    if dimensions is None:
        return None
    box = np.asarray(dimensions, dtype=float)[:6]
    if box.shape != (6,) or not np.all(np.isfinite(box)) or np.any(box[:3] <= 0):
        return None
    return " ".join(f"{v:.2f}" for v in box)


def _range_text(values: Any) -> str:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return "NA"
    return f"{values.min():.2f}-{values.max():.2f}"
