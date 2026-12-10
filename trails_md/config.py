from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Default of ``strict_resume`` (the owner may flip it; keep it in this one place).
# False: a setting changed since the checkpoint is reported with one WARNING and the
# run continues with the new value; True: the resume is refused.
STRICT_RESUME_DEFAULT = False


class DensityCheck(BaseModel):
    """Start-up guard: refuse to run if the start box density is out of range."""

    model_config = ConfigDict(extra="forbid")

    topology: Path
    min: float
    max: float

    @model_validator(mode="after")
    def _ordered(self) -> "DensityCheck":
        if not 0 < self.min <= self.max:
            raise ValueError("density_check requires 0 < min <= max (g/cm^3)")
        return self


class SystemConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conf_file: str
    top_file: str
    topology: str = "amber"
    system_file: str | None = None
    project_file: str | None = None
    initial_trajectory: str | None = None
    trajectory_topology_file: str | None = None
    feature_selection: str = "protein and not (type H)"
    # Optional start-up density guard (g/cm^3), computed from `topology` masses
    # (e.g. a GROMACS .tpr) over the box of `conf_file`.
    density_check: DensityCheck | None = None


class EngineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    md_engine: str = "openmm"
    platform_name: str = "CUDA"
    precision: str = "mixed"
    npt: bool = False
    equilibrate: bool = False
    temperature: float = 300.0
    pressure: float = 1.0
    dt: float = 0.002
    gpu_ids: list[int] | None = None
    gromacs_include_dir: str | None = None
    gromacs_executable: str = "gmx"
    gromacs_mdrun_nb: str | None = None
    gromacs_mdrun_pme: str | None = None
    gromacs_mdrun_update: str | None = None
    gromacs_mdrun_bonded: str | None = None
    gromacs_mdrun_pin: str | None = None
    gromacs_mdrun_ntmpi: int = 1
    gromacs_mdrun_ntomp: int | None = None
    gromacs_mdrun_extra_args: list[str] = []
    # Command prefix for `gmx mdrun` only (never grompp), e.g. an `srun ...` line
    # that places one mdrun per node from a multi-node allocation.
    gromacs_mdrun_launcher: list[str] = []
    # Max grompp warnings tolerated. Default 0 (strict): grompp warnings often
    # flag real problems (net charge, atom/molecule-name or coordinate/topology
    # mismatches). Raise deliberately only if you have vetted the warnings.
    gromacs_grompp_maxwarn: int = 0
    amber_executable: str = "pmemd"
    amber_input_file: str | None = None
    amber_extra_args: list[str] = []
    amber_trajectory_format: str = "auto"
    seed: int | None = None


    @field_validator("gpu_ids")
    @classmethod
    def validate_gpu_ids(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("gpu_ids must contain at least one device id")
        if any(device_id < 0 for device_id in value):
            raise ValueError("gpu_ids must be non-negative integers")
        if len(set(value)) != len(value):
            raise ValueError("gpu_ids must not contain duplicates")
        return value

    @field_validator("amber_trajectory_format")
    @classmethod
    def validate_amber_trajectory_format(cls, value: str) -> str:
        value = value.lower()
        if value not in {"auto", "netcdf", "ascii"}:
            raise ValueError(
                "amber_trajectory_format must be 'auto', 'netcdf', or 'ascii'"
            )
        return value


class SpawningConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spawn_scheme: str = "density"
    spawn_type: str = "hard"
    search_mode: str = "explore"
    n_bins: list[int] | None = None
    walker: int = 10
    step: int = 10000
    stride: int = 100
    max_workers: int = 4
    target: list[float] | None = None
    recent_density_window: int = 5
    # How far back the spawning candidate pool reaches. ``None`` (default) keeps the
    # full accumulated history. ``0`` restricts spawning to the current iteration,
    # reproducing the memoryless, cycle-local selection of PaCS-MD so the two can be
    # compared under an otherwise identical loop. ``N`` keeps the N most recent
    # iterations. Note this bounds *selection* only; coverage/convergence diagnostics
    # continue to measure the whole campaign.
    history_window: int | None = None
    voronoi_clusters: int = 150
    voronoi_periodic: bool = False
    voronoi_grid_size: int = 250
    lof_neighbors: int = 20
    we_target_per_bin: int = 4  # weighted-ensemble walkers per occupied bin
    # Kinetics mode. When True, respawned walkers CONTINUE from their parent's
    # endpoint velocities instead of redrawing Maxwell-Boltzmann. This turns
    # weighted ensemble into an unbiased resampling of unperturbed dynamics, so a
    # rate (MFPT) can be read from the run. Requires spawn_scheme: we (only there
    # is the ensemble a set of continuable live walkers) and the OpenMM engine.
    # Default False = exploration mode (independent restarts; fast discovery, no
    # rate). See the "exploration vs kinetics" section of the docs.
    inherit_velocities: bool = False
    # Source->sink recycling (steady-state rate mode). `recycle_target` is a CV-space
    # box [[lo, hi], ...] per dimension: a walker landing inside it is terminated and
    # its weight restarted from `recycle_basis_index` (a frame index; 0 = the initial
    # structure). This drives a non-equilibrium steady state whose flux into the
    # target gives MFPT = 1/flux (Hill relation) -- the same estimator WESTPA uses,
    # which is what makes the two directly comparable. Requires spawn_scheme: we.
    recycle_target: list[list[float]] | None = None
    recycle_basis_index: int = 0
    resolution_check_patience: int = 5
    resolution_max_bins: int = 150
    voronoi_max_clusters: int = 5000
    convergence_patience: int = 0


class AdaptiveModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lagtime: int = 5
    latent_dim: int = 2
    epochs: int = 50
    batch_size: int | str = "auto"
    learning_rate: float = 0.0005
    encoder_hidden_dims: list[int] = [256, 128]
    decoder_hidden_dims: list[int] = [128, 256]
    dropout_rate: float = 0.1
    deep_tica_hidden_dims: list[int] = [256, 128]
    # TVAE only: weight of the KL term in ``mse + tvae_beta * kld / n_features``.
    # 1.0 reproduces every previously published Trails-MD result; values below 1
    # relax the latent prior and favour reconstruction, values above it favour a
    # smoother, more disentangled latent space at the cost of reconstruction.
    tvae_beta: float = 1.0
    # SPIB (State Predictive Information Bottleneck) hyperparameters.
    spib_n_states: int = 10
    spib_beta: float = 1e-3
    # Rounds of self-consistent relabelling. This loop is what makes SPIB
    # 'state predictive'; 0 reproduces the pre-1.1 fixed-k-means behaviour.
    spib_refine_rounds: int = 5
    # Refinement stops in the first round in which fewer than this fraction of
    # frames change state label (per-frame churn; 0.01 is the 1.1 value).
    spib_refine_tol: float = 0.01
    # False (1.1): the converged round still retrains once on its new labels
    # before stopping. True: stop without that training (one training fewer per
    # converged fit; changes the result whenever refinement converges).
    spib_refine_fix: bool = False
    # Threads of SPIB's initial k-means. 1 (default): the 1.1 single-threaded
    # deeptime k-means, unchanged. Above 1: scikit-learn's seeded k-means on this
    # many threads (another implementation: other initial labels, so another SPIB
    # model; not guaranteed bit-reproducible). The process' OpenMP/BLAS/torch
    # thread counts are restored afterwards. See docs/performance.md.
    spib_kmeans_threads: int = 1
    # spawn_scheme: entropy only: number of softmax outputs (states) of the
    # MaxEnt VAMPNet state network (Kleiman & Shukla, JCTC 2023 used 8).
    vampnet_n_states: int = 8
    # Deep methods (tvae, deep-tica, vampnet, spib, and the MaxEnt state network):
    # a refit continues from the previous network weights instead of a fresh
    # network, provided the inputs (feature type, selected columns, width) and the
    # architecture are unchanged; otherwise it starts fresh. Not carried over: the
    # min-max scaler is refit every time (warm weights see rescaled inputs), and
    # deep-tica keeps its first-fit input normalisation. On resume the value
    # pickled with the model wins over the config, as for every adaptive_model key.
    warm_start: bool = False
    # space_mode tica only; both None (off) reproduce 1.1 exactly.
    # Delay the first TICA fit until the fit pool holds at least this many lagged
    # pairs per input feature (pairs at lagtime within segments, not frames); until then the map is a PCA of the same features (no
    # time lag needed), refitted every iteration until the threshold is reached.
    tica_min_frames_per_feature: float | None = None
    # Regularised TICA: keep only the leading eigen-directions of the
    # instantaneous covariance C0 that carry this fraction (0, 1] of the feature
    # variance (at least latent_dim of them); passed to deeptime as its C0
    # eigenvalue cutoff ``epsilon``. Not deeptime's own ``var_cutoff``, which
    # sets the output dimension and would override latent_dim.
    tica_var_cutoff: float | None = None

    @field_validator("spib_kmeans_threads")
    @classmethod
    def validate_spib_kmeans_threads(cls, value: int) -> int:
        if value < 1:
            raise ValueError("spib_kmeans_threads must be >= 1")
        return value

    @field_validator("tica_min_frames_per_feature")
    @classmethod
    def validate_min_frames_per_feature(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("tica_min_frames_per_feature must be > 0 (or null: off)")
        return value

    @field_validator("tica_var_cutoff")
    @classmethod
    def validate_tica_var_cutoff(cls, value: float | None) -> float | None:
        if value is not None and not 0 < value <= 1:
            raise ValueError("tica_var_cutoff must be in (0, 1] (or null: off)")
        return value

    @field_validator("spib_refine_tol")
    @classmethod
    def validate_spib_refine_tol(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("spib_refine_tol is a fraction of frames: must be in [0, 1]")
        return value

    @field_validator("vampnet_n_states")
    @classmethod
    def validate_n_states(cls, value: int) -> int:
        if value < 2:
            raise ValueError("vampnet_n_states must be >= 2 (entropy needs 2+ states)")
        return value

    @field_validator("lagtime", "latent_dim", "epochs")
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, value: int | str) -> int | str:
        if isinstance(value, str):
            if value != "auto":
                raise ValueError("batch_size must be 'auto' or a positive integer")
            return value
        if value <= 0:
            raise ValueError("batch_size must be 'auto' or a positive integer")
        return value

    @field_validator("learning_rate")
    @classmethod
    def validate_learning_rate(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("learning_rate must be greater than 0")
        return value

    @field_validator("dropout_rate")
    @classmethod
    def validate_dropout_rate(cls, value: float) -> float:
        if value < 0 or value >= 1:
            raise ValueError("dropout_rate must be >= 0 and < 1")
        return value

    @field_validator("tvae_beta", "spib_beta")
    @classmethod
    def validate_beta(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("beta must be greater than 0")
        return value

    @field_validator("encoder_hidden_dims", "decoder_hidden_dims", "deep_tica_hidden_dims")
    @classmethod
    def validate_hidden_dims(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("hidden dimension lists must not be empty")
        if any(dim <= 0 for dim in value):
            raise ValueError("hidden dimensions must be greater than 0")
        return value


class MSMConfig(BaseModel):
    """Configuration for Markov State Model estimation and MSM-based convergence.

    All MSM behaviour is opt-in: with ``enabled=False`` (the default) the
    adaptive loop keeps its legacy bin-occupancy convergence and no MSM is built,
    so existing configs and examples are unaffected.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # How often (in iterations) to (re)estimate the MSM. 1 = every iteration.
    cadence: int = 1
    # Minimum cumulative frames before the first MSM is attempted.
    min_frames: int = 1000
    lagtime: int = 10
    # Optional lag-time ladder for an implied-timescale sweep (diagnostics).
    lagtimes: list[int] | None = None
    n_microstates: int = 100
    cluster_method: str = "kmeans"  # "kmeans" | "regspace"
    estimator: str = "mle"  # "mle" | "bayesian"
    n_bayesian_samples: int = 50
    n_timescales: int = 3
    n_metastable: int | None = None
    # Keep microstate IDs comparable across iterations (seeds k-means from the
    # previous centres) — needed for transition-matrix convergence / spawning.
    stable_clustering: bool = False
    # MSM-guided spawner (spawn_scheme: msm) knobs.
    spawn_alpha: float = 1.0  # weight of the least-counts/exploration term
    spawn_leverage: int = 1  # slow eigenvectors used for the leverage factor
    spawn_uncertainty: bool = True  # include the outflow-uncertainty factor
    # Convergence: list of {name, params} criteria combined with all/any.
    convergence_criteria: list[dict[str, Any]] = Field(
        default_factory=lambda: [
            {"name": "implied_timescales", "params": {"tol": 0.1, "n_timescales": 2}},
            {"name": "vamp2", "params": {"tol": 0.05}},
        ]
    )
    convergence_mode: str = "all"  # "all" | "any"
    convergence_patience: int = 2

    @field_validator("cadence", "lagtime", "n_microstates", "n_timescales")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value

    @field_validator("cluster_method")
    @classmethod
    def _cluster_method(cls, value: str) -> str:
        value = value.lower()
        if value not in {"kmeans", "regspace"}:
            raise ValueError("cluster_method must be 'kmeans' or 'regspace'")
        return value

    @field_validator("estimator")
    @classmethod
    def _estimator(cls, value: str) -> str:
        value = value.lower()
        if value not in {"mle", "bayesian"}:
            raise ValueError("estimator must be 'mle' or 'bayesian'")
        return value

    @field_validator("convergence_mode")
    @classmethod
    def _mode(cls, value: str) -> str:
        value = value.lower()
        if value not in {"all", "any"}:
            raise ValueError("convergence_mode must be 'all' or 'any'")
        return value


class FeatureSelectionConfig(BaseModel):
    """VAMP-2 based selection/optimisation of the input features for the CV/MSM.

    Opt-in (``enabled=False`` by default). When enabled, the adaptive loop
    periodically scores feature columns by VAMP-2 and keeps the subset that best
    resolves the slow dynamics, adaptively updating it every ``cadence``
    iterations.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    method: str = "greedy_vamp"  # "greedy_vamp" | "all"
    lagtime: int = 10
    cadence: int = 5  # re-select every N iterations (adaptive update)
    max_features: int | None = None  # cap on selected columns/groups
    dim: int | None = None  # singular values retained when scoring
    min_gain: float = 1e-4  # minimum VAMP-2 gain to add a feature group
    # Optional: rank these feature *types* by VAMP-2 and use the best one.
    # Empty -> always use the top-level `adaptive_feature_type`.
    candidate_feature_types: list[str] = []

    @field_validator("method")
    @classmethod
    def _method(cls, value: str) -> str:
        if value not in {"greedy_vamp", "all"}:
            raise ValueError("feature_selection.method must be 'greedy_vamp' or 'all'")
        return value

    @field_validator("candidate_feature_types")
    @classmethod
    def _candidate_types(cls, value: list[str]) -> list[str]:
        valid = {"distances", "fitted_coords", "phi_psi"}
        bad = [v for v in value if v not in valid]
        if bad:
            raise ValueError(
                "feature_selection.candidate_feature_types must be a subset of "
                f"{sorted(valid)}; got invalid {bad}"
            )
        return value

    @field_validator("lagtime", "cadence")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value


class ExecutionConfig(BaseModel):
    """Where and how walker MD jobs are dispatched.

    ``backend: local`` (default) runs walkers as local subprocesses across CPU
    or GPU slots (multi-GPU workstation). ``slurm`` / ``pbs`` submit each
    iteration's walkers as a scheduler array job for CPU-only or GPU HPC
    clusters. Scheduler fields are ignored by the local backend.
    """

    model_config = ConfigDict(extra="forbid")

    backend: str = "local"  # "local" | "slurm" | "pbs"
    # Local backend: kill a walker (and abort the rest of the batch) if it runs
    # longer than this many seconds. None disables the timeout (default). Guards
    # against a hung in-process OpenMM walker stalling the campaign forever.
    walker_timeout: float | None = None
    # Local backend: keep worker processes (and, for OpenMM, warm Contexts) alive
    # across iterations instead of rebuilding them every walker. Rebuilding the
    # Context + CUDA JIT is the dominant per-walker cost for short segments, so
    # this is a large speed-up for the adaptive regime; results are identical
    # (the engine reseeds + reinitializes). Only OpenMM benefits; subprocess
    # engines (GROMACS/Amber) run fresh regardless.
    persistent_workers: bool = False
    # Head-node core sharing (1.2.0). None (default): no affinity is changed and the
    # mdrun command line is as in 1.1. A Linux CPU list such as "0-1": while walkers
    # run, the head process (every thread) and everything it starts -- the walker
    # pool, grompp, srun clients -- are pinned to these cores, and a walker's mdrun
    # that runs on the head node is confined to its own cores minus these, with
    # -ntomp / -pinoffset / OMP_NUM_THREADS adjusted to match. The analysis between
    # segments gets the head's full CPU set back. GROMACS engine only.
    head_process_cores: str | None = None
    # Scheduler resource requests (per array task = one walker).
    partition: str | None = None  # SLURM partition / PBS queue
    account: str | None = None
    walltime: str = "01:00:00"
    cpus_per_task: int = 1
    gpus_per_task: int = 0
    # Explicit SLURM generic-resource request per array element, e.g. "gpu:1".
    # Some sites' gpu partitions require --gres (or --gpus) and reject a bare
    # --gpus-per-task ("you must request at least one GPU"); set `gres` there and
    # leave `gpus_per_task: 0`. Emitted verbatim as `#SBATCH --gres=<gres>`.
    gres: str | None = None
    memory: str | None = None  # e.g. "8G"
    # Robustness / polling.
    max_retries: int = 1  # resubmit failed walkers up to this many times
    poll_interval: float = 30.0  # seconds between scheduler polls
    submit_timeout: float = 60.0  # seconds for a submit/poll command
    # Cap concurrently-running array elements (SLURM `--array=...%N`); None = no
    # cap. Set this when submitting hundreds/thousands of walkers to respect
    # site submit-rate / MaxArraySize policies.
    max_in_flight: int | None = None
    # Split a batch larger than this into multiple sub-arrays, so walkers-per-
    # iteration can exceed the scheduler's array-size cap (SLURM MaxArraySize
    # default 1001; PBS max_array_size). None = one array (legacy).
    max_array_size: int | None = None
    # Overall ceiling (seconds) on waiting for one iteration's array job before
    # it is cancelled and unfinished walkers are marked failed. None derives a
    # generous bound from `walltime`, so a held/never-scheduled job cannot hang
    # the campaign forever.
    wait_timeout: float | None = None
    # Seconds to keep re-checking result markers after the job leaves the queue,
    # absorbing shared-filesystem (NFS/Lustre/GPFS) metadata lag.
    marker_grace: float = 30.0
    # A *transient* submit rejection (a per-user QOS/association submit-job limit
    # such as SLURM `QOSMaxSubmitJobPerUserLimit`, or a scheduler rate limit /
    # transient RPC error) must not abort the whole campaign after good iterations.
    # The submitter retries such rejections up to `submit_retry_limit` times,
    # waiting `submit_retry_interval` seconds between attempts, before giving up.
    # A *permanent* rejection (invalid partition/QOS, malformed script) still fails
    # fast. Set `submit_retry_limit: 0` to restore the fail-immediately behaviour.
    submit_retry_limit: int = 20
    submit_retry_interval: float = 15.0
    module_loads: list[str] = []  # `module load ...` lines for job scripts
    extra_directives: list[str] = []  # raw #SBATCH / #PBS lines
    job_name: str = "trails-md"

    @field_validator("backend")
    @classmethod
    def _backend(cls, value: str) -> str:
        value = value.lower()
        if value not in {"local", "slurm", "pbs"}:
            raise ValueError("execution.backend must be 'local', 'slurm', or 'pbs'")
        return value

    @field_validator("head_process_cores")
    @classmethod
    def _head_process_cores(cls, value: str | None) -> str | None:
        if value is None:
            return value
        from trails_md.engines.head_cores_exec import parse_cpu_list

        try:
            parse_cpu_list(value)
        except ValueError as exc:
            raise ValueError(
                f"head_process_cores must be a CPU list such as '0-1' or '0,2': {exc}"
            ) from None
        return value

    @field_validator("cpus_per_task", "gpus_per_task", "max_retries", "submit_retry_limit")
    @classmethod
    def _non_negative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must be >= 0")
        return value

    @field_validator("max_in_flight", "max_array_size")
    @classmethod
    def _positive_optional_int(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("must be > 0 when set")
        return value

    @field_validator("poll_interval", "submit_timeout", "marker_grace", "submit_retry_interval")
    @classmethod
    def _positive_float(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be > 0")
        return value


class BinningConfig(BaseModel):
    """Landscape-adaptive binning for the density / weighted-ensemble spawners.

    ``uniform`` (default) is the constant-width grid (backward-compatible). The
    adaptive schemes make bins finer in steep / low-density regions (barriers) and
    coarser in flat basins, recomputed every iteration.
    """

    model_config = ConfigDict(extra="forbid")

    scheme: str = "uniform"  # uniform | gradient | mab | eigenvector
    n_fine: int = 100  # histogram resolution for the gradient scheme
    smoothing: int = 3  # density smoothing window for the gradient scheme

    @field_validator("scheme")
    @classmethod
    def _scheme(cls, value: str) -> str:
        valid = {"uniform", "gradient", "mab", "eigenvector"}
        if value not in valid:
            raise ValueError(f"binning.scheme must be one of {sorted(valid)}")
        return value


class TrailsMDConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: SystemConfig
    engine: EngineConfig
    spawning: SpawningConfig
    msm: MSMConfig = Field(default_factory=MSMConfig)
    binning: BinningConfig = Field(default_factory=BinningConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    feature_selection: FeatureSelectionConfig = Field(
        default_factory=FeatureSelectionConfig
    )
    space_mode: str = "fixed"
    n_bins: list[int] = [30, 30]
    min_values: list[float] | None = None
    max_values: list[float] | None = None
    outdir: str = "runs/sampler_output"
    random_seed: int = 42
    checkpoint_freq: int = 1
    # Fraction of walkers that must succeed for an iteration to proceed instead
    # of aborting the campaign. 1.0 (default) keeps the strict legacy behaviour
    # (any failure stops the run). Lower it (e.g. 0.9) for long HPC campaigns so
    # a few transient node/GPU/integrator failures per iteration do not throw
    # away days of progress; failed walkers are dropped and sampling continues.
    min_success_fraction: float = 1.0
    # When True ANY failed segment raises RuntimeError (naming iteration and walker)
    # before a replacement trajectory can be used, and engines that would otherwise
    # recover a failed segment by a minimised restart (OpenMM) fail the walker
    # instead. Use for benchmarks, where a silently substituted segment corrupts the
    # study. Overrides min_success_fraction.
    strict_failures: bool = False
    # Keep only the newest N checkpoints/iter_* directories (None = keep all).
    # Older checkpoints are deleted after each write; the oldest kept one is made
    # self-contained (full history) so every kept checkpoint stays loadable.
    checkpoint_keep: int | None = None
    # On --resume the settings saved in the checkpoint are compared key by key with
    # this config (keys that legitimately change at a resume are ignored, see
    # trails_md.core.RESUME_IGNORED_SETTINGS). False: one WARNING lists every
    # changed setting; True: the resume is refused.
    strict_resume: bool = STRICT_RESUME_DEFAULT
    save_features: bool = True
    retrain_freq: int = 1
    # CV-retraining policy: "fixed" (every retrain_freq iters) or "vamp_adaptive"
    # (retrain when the CV's VAMP-2 score drops by vamp_retrain_tol).
    retrain_policy: str = "fixed"
    vamp_retrain_tol: float = 0.1
    retrain_min_interval: int = 1
    retrain_max_interval: int | None = None
    aggregate_memory: bool = True
    max_adaptive_memory_frames: int = 50000
    # Precision of the re-projection of the whole history after each refit.
    # "float64" (default): one float64 call per history entry, deliberately not
    # batched across entries (the bits of a row depend on how many rows share the
    # call), bit-identical to 1.1. "float32": the stored float32 features are scaled
    # and projected without the float64 copy, in bounded chunks within each entry --
    # less memory traffic, projections differ in the last bits (a spawn choice can
    # differ where two frames are nearly tied).
    projection_dtype: Literal["float64", "float32"] = "float64"
    # Held-out diagnostic fit of pca / tica (refit_log.tsv score_heldout; a second
    # fit on the oldest ~80 % of the fit pool). 1: every refit; k: the 1st refit and
    # every k-th after it (refits 1, k+1, 2k+1, ...); 0: never. NA where it did not
    # run. Diagnostic only: never changes what is sampled.
    refit_heldout_every: int = 1
    adaptive_feature_type: str = "distances"
    # Encoding for angular (phi_psi) input features before CV learning:
    # "raw" (default, legacy) feeds radians directly; "sincos" applies the
    # periodicity-safe [sin, cos] embedding (strongly recommended whenever a
    # dihedral CV can cross ±pi — e.g. the AIB9 phi/psi workflow).
    adaptive_angle_encoding: str = "raw"
    # Periodic-boundary treatment of the coordinate features (pairwise distances,
    # fitted coordinates, internal Rg/RMSD). "whole" (default): the selection is made
    # whole per frame and TRUE intramolecular quantities are computed; a frame that
    # breaks the whole-making assumption raises. "legacy": the pre-fix behaviour,
    # bit-for-bit -- minimum-image distances, which fold every pair separated by more
    # than half a box edge onto a periodic copy. Use only to reproduce old runs.
    adaptive_feature_pbc: str = "whole"
    # Whole-making link bound, as a fraction of the shortest box height: consecutive
    # selected atoms must be closer than this fraction (0 < f <= 0.5). 0.25 detects
    # nearly every link that would alias to a periodic image; a larger value accepts
    # sparser selections or multi-chain ones but leaves more aliasing undetected.
    adaptive_feature_pbc_link_fraction: float = 0.25
    # Per-iteration structure monitor (log only): for every new frame, the minimum
    # distance between the monitored molecule and its own periodic images, its radius
    # of gyration and the largest consecutive C-alpha gap; output.log columns
    # min_image_A_min and frac_image_contact, iter_<n>/structure_monitor.npz, and a
    # start-up box-adequacy check. Never changes what a run samples.
    structure_monitor: bool = True
    # Atoms monitored (made whole by chaining them in index order). None: heavy atoms
    # of "protein" (or of the feature selection if the system has no protein).
    structure_monitor_selection: str | None = None
    # Non-bonded cut-off (nm) defining an image contact. None: max(rcoulomb, rvdw) of
    # the GROMACS mdp (system.system_file, or the built-in mdp); other engines have no
    # mdp, so contacts are then not judged (frac_image_contact = NA).
    image_contact_cutoff_nm: float | None = None
    # Behaviour change (off by default): frames closer to their own image than the
    # cut-off are never chosen as spawn targets (they still count for the density).
    # Requires spawn_scheme density and a known cut-off.
    exclude_image_contact_from_spawning: bool = False
    adaptive_model: AdaptiveModelConfig = Field(default_factory=AdaptiveModelConfig)

    @field_validator("retrain_policy")
    @classmethod
    def _retrain_policy(cls, value: str) -> str:
        if value not in {"fixed", "vamp_adaptive"}:
            raise ValueError("retrain_policy must be 'fixed' or 'vamp_adaptive'")
        return value

    @model_validator(mode="after")
    def _recycling_requirements(self):
        """Recycling drives a source->sink steady state, which only weighted
        ensemble maintains (it needs conserved weights and a live ensemble)."""
        if self.spawning.recycle_target is not None:
            if self.spawning.spawn_scheme != "we":
                raise ValueError(
                    "spawning.recycle_target (steady-state rate mode) requires "
                    "spawn_scheme: we -- recycling only makes sense for a "
                    "weight-conserving weighted-ensemble run."
                )
            for i, box in enumerate(self.spawning.recycle_target):
                if len(box) != 2 or box[0] >= box[1]:
                    raise ValueError(
                        f"spawning.recycle_target[{i}] must be [low, high] with "
                        f"low < high; got {box}."
                    )
            # The sink definition IS the observable: MFPT = 1/flux, and flux is
            # whatever crosses into this box. A box with fewer dimensions than the CV
            # space used to be silently truncated to the dimensions given, leaving the
            # rest UNBOUNDED -- so an unrelated basin that merely shared the specified
            # coordinate was recycled and booked as flux, and the rate came out too
            # fast with no warning. Too many dimensions were silently ignored. Neither
            # is recoverable downstream, so both are hard errors.
            n_dim = len(self.n_bins)
            if len(self.spawning.recycle_target) != n_dim:
                raise ValueError(
                    f"spawning.recycle_target has "
                    f"{len(self.spawning.recycle_target)} dimension(s) but the "
                    f"sampling space has {n_dim} (n_bins={self.n_bins}). The target "
                    f"must be bounded in EVERY dimension: an unbounded dimension "
                    f"silently recycles walkers that never reached the target, "
                    f"inflating the flux and biasing the MFPT fast. Give one "
                    f"[low, high] box per dimension."
                )
        return self

    @model_validator(mode="after")
    def _entropy_and_random_requirements(self):
        """MaxEnt seeding needs the VAMPNet state network; the random arm needs a
        fixed input (its matrix is drawn once for one feature count)."""
        if self.spawning.spawn_scheme == "entropy" and self.space_mode != "vampnet":
            raise ValueError(
                "spawning.spawn_scheme: entropy (MaxEnt VAMPNet seeding) requires "
                f"space_mode: vampnet; got space_mode: {self.space_mode}."
            )
        if self.space_mode == "random" and self.feature_selection.enabled:
            raise ValueError(
                "space_mode: random is a fixed projection of a fixed feature set; "
                "feature_selection.enabled must be false."
            )
        return self

    @model_validator(mode="after")
    def _kinetics_mode_requirements(self):
        """Velocity inheritance (kinetics mode) is only meaningful, and only
        implemented, for weighted-ensemble spawning on the OpenMM engine."""
        if self.spawning.inherit_velocities:
            if self.spawning.spawn_scheme != "we":
                raise ValueError(
                    "spawning.inherit_velocities (kinetics mode) requires "
                    "spawn_scheme: we -- only weighted ensemble resamples a set of "
                    "continuable live walkers. Use exploration mode (any spawner, "
                    "fresh velocities) or switch spawn_scheme to 'we'."
                )
            if self.engine.md_engine != "openmm":
                raise ValueError(
                    "spawning.inherit_velocities (kinetics mode) is currently "
                    "implemented only for the OpenMM engine."
                )
        return self

    @field_validator("checkpoint_freq")
    @classmethod
    def _checkpoint_freq(cls, value: int) -> int:
        # 0 explicitly disables checkpointing; negatives are meaningless
        # (``iteration % negative``). Core logs a loud warning when it is 0 so
        # the disabling is never silent (a walltime kill would otherwise lose
        # the whole allocation with nothing to resume from).
        if value < 0:
            raise ValueError(
                "checkpoint_freq must be >= 0 (0 disables checkpointing)"
            )
        return value

    @field_validator("refit_heldout_every")
    @classmethod
    def _refit_heldout_every(cls, value: int) -> int:
        if value < 0:
            raise ValueError("refit_heldout_every must be >= 0 (0: never)")
        return value

    @field_validator("checkpoint_keep")
    @classmethod
    def _checkpoint_keep(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("checkpoint_keep must be >= 1 (or None to keep all)")
        return value

    @field_validator("min_success_fraction")
    @classmethod
    def _min_success_fraction(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("min_success_fraction must be in (0, 1]")
        return value

    @field_validator("adaptive_feature_pbc")
    @classmethod
    def _feature_pbc(cls, value: str) -> str:
        if value not in {"whole", "legacy"}:
            raise ValueError("adaptive_feature_pbc must be 'whole' or 'legacy'")
        return value

    @field_validator("adaptive_feature_pbc_link_fraction", mode="before")
    @classmethod
    def _feature_pbc_link_fraction(cls, value):
        from trails_md.spaces.features import validate_link_fraction

        return validate_link_fraction(value)

    @field_validator("image_contact_cutoff_nm")
    @classmethod
    def _image_contact_cutoff(cls, value: float | None) -> float | None:
        if value is not None and not (value > 0.0 and value < float("inf")):
            raise ValueError("image_contact_cutoff_nm must be a positive number (nm) or null")
        return value

    @model_validator(mode="after")
    def _image_contact_exclusion_requirements(self):
        """Spawn exclusion needs the monitor, the density spawner and a cut-off."""
        if not self.exclude_image_contact_from_spawning:
            return self
        if not self.structure_monitor:
            raise ValueError(
                "exclude_image_contact_from_spawning requires structure_monitor: true "
                "(the monitor measures the image distances it excludes on)."
            )
        if self.spawning.spawn_scheme != "density":
            raise ValueError(
                "exclude_image_contact_from_spawning is implemented for spawn_scheme: "
                f"density only; got {self.spawning.spawn_scheme!r}."
            )
        if self.image_contact_cutoff_nm is None and self.engine.md_engine != "gromacs":
            raise ValueError(
                "exclude_image_contact_from_spawning needs a cut-off: set "
                "image_contact_cutoff_nm (nm); it is read from the mdp only for "
                f"md_engine gromacs, not {self.engine.md_engine!r}."
            )
        return self

    @model_validator(mode="after")
    def _head_process_cores_engine(self):
        """Only the GROMACS engine knows how to keep a walker off the head cores."""
        if self.execution.head_process_cores is not None and self.engine.md_engine != "gromacs":
            raise ValueError(
                "execution.head_process_cores is implemented for md_engine gromacs only "
                f"(got {self.engine.md_engine!r}): other engines' walkers would inherit "
                "the head pin."
            )
        return self

    @field_validator("adaptive_angle_encoding")
    @classmethod
    def _angle_encoding(cls, value: str) -> str:
        if value not in {"raw", "sincos"}:
            raise ValueError("adaptive_angle_encoding must be 'raw' or 'sincos'")
        return value

    @field_validator("space_mode")
    @classmethod
    def validate_space_mode(cls, value: str) -> str:
        from trails_md.spaces.registry import FIXED_MODE, adaptive_modes

        valid = (FIXED_MODE,) + adaptive_modes()
        if value not in valid:
            raise ValueError(f"space_mode must be one of {valid}; got {value!r}")
        return value

    @model_validator(mode="before")
    @classmethod
    def promote_spawning_n_bins(cls, values: dict[str, Any]) -> dict[str, Any]:
        values = dict(values)
        if "n_bins" not in values:
            spawning = values.get("spawning")
            if isinstance(spawning, dict) and spawning.get("n_bins") is not None:
                values["n_bins"] = spawning["n_bins"]
        return values
