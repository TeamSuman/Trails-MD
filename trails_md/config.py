from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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
    # Committor-guided spawner (spawn_scheme: committor). The
    # source (A) and target (B) basins are CV-space boxes [[lo, hi], ...] with
    # one pair per sampling dimension (the recycle_target format). Each
    # iteration a tabular committor between them is re-estimated from the
    # per-walker CV trajectories, and restart frames are drawn from cells
    # scored by transition-region proximity 4q(1-q), committor posterior
    # uncertainty, and novelty (inverse visit count).
    committor_source: list[list[float]] | None = None
    committor_target: list[list[float]] | None = None
    committor_cells: int = 100  # k-means cells for the tabular discretization
    committor_lag: int = 1  # transition-count lag, in saved frames; must be < step // stride
    committor_w_transition: float = 1.0  # weight of the 4q(1-q) term
    committor_w_uncertainty: float = 1.0  # weight of the posterior-std term
    committor_w_novelty: float = 1.0  # weight of the 1/visits term
    committor_posterior_samples: int = 20  # re-solves for uncertainty
    committor_prior_counts: float = 0.5  # boundary pseudocount in the posterior
    # Isocommittor refinement passes per fit (opt-in): cells with q in
    # [0.2, 0.8] and enough counts to fund two children are split and the
    # committor re-solved (total cells capped at 4x committor_cells). Fixes
    # the front-straddling bias of COARSE or fixed discretizations (halves
    # the error in the exact-solve test); default off because the committor
    # policy already oversamples the front, so k-means concentrates cells
    # there unaided and the measured in-loop gain is marginal.
    committor_refine_rounds: int = 0
    # One entry per CV dimension: the period (e.g. 6.283185307179586 for a
    # radian dihedral) or null. Clustering/assignment then wrap across the
    # branch cut.
    committor_periodic: list[float | None] | None = None
    # "lag" (default): fixed-lag stopped transitions. "first_exit": one count
    # per frame to the first different cell / boundary entered (lag-free).
    committor_counting: str = "lag"
    # Nearest centres sharing each frame (Shepard weights). 1 (default; null is
    # the same) = classic hard nearest-centre cells. > 1 opts in to soft
    # memberships (partition-of-unity Galerkin): lower bias for coarse cells
    # with plenty of data, but unreliable on sparse data. Ignored for
    # first_exit counting.
    committor_membership_k: int | None = 1
    # Soft mode only: minimum membership mass a cell needs to count as solvable.
    committor_min_effective_count: float = 5.0
    # Optional decay of the transition term: its weight is multiplied by
    # 0.5 ** (spawn_calls / halflife). null (default) = no decay.
    committor_transition_halflife: float | None = None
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
    adaptive_feature_type: str = "distances"
    # Encoding for angular (phi_psi) input features before CV learning:
    # "raw" (default, legacy) feeds radians directly; "sincos" applies the
    # periodicity-safe [sin, cos] embedding (strongly recommended whenever a
    # dihedral CV can cross ±pi — e.g. the AIB9 phi/psi workflow).
    adaptive_angle_encoding: str = "raw"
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
    def _committor_requirements(self):
        """The committor spawner needs both boundary basins, each bounded in
        every sampling dimension. An unbounded or partially specified box would
        silently absorb frames from unrelated basins that happen to share the
        specified coordinates -- the same failure mode recycle_target guards
        against -- so malformed boxes are hard errors, not warnings."""
        if self.spawning.spawn_scheme != "committor":
            return self
        if self.spawning.committor_source is None:
            raise ValueError(
                "spawn_scheme: committor requires spawning.committor_source -- "
                "the CV-space box [[low, high], ...] of the source basin A."
            )
        if self.spawning.committor_target is None:
            raise ValueError(
                "spawn_scheme: committor requires spawning.committor_target -- "
                "the CV-space box [[low, high], ...] of the target basin B."
            )
        n_dim = len(self.n_bins)
        for name, boxes in (
            ("committor_source", self.spawning.committor_source),
            ("committor_target", self.spawning.committor_target),
        ):
            if len(boxes) != n_dim:
                raise ValueError(
                    f"spawning.{name} has {len(boxes)} dimension(s) but the "
                    f"sampling space has {n_dim} (n_bins={self.n_bins}). The box "
                    f"must be bounded in EVERY dimension; give one [low, high] "
                    f"pair per dimension."
                )
            for i, box in enumerate(boxes):
                if len(box) != 2 or box[0] >= box[1]:
                    raise ValueError(
                        f"spawning.{name}[{i}] must be [low, high] with "
                        f"low < high; got {box}."
                    )
        if self.space_mode != "fixed":
            raise ValueError(
                "spawn_scheme: committor requires space_mode: fixed. The source "
                "and target boxes live in one fixed CV space; with a learned "
                f"space (space_mode={self.space_mode!r}) the CV changes under "
                "retraining, so boxes and pooled transition counts from "
                "different iterations would refer to different coordinates."
            )
        src, tgt = self.spawning.committor_source, self.spawning.committor_target
        if all(
            s[0] <= t[1] and t[0] <= s[1] for s, t in zip(src, tgt, strict=True)
        ):
            raise ValueError(
                "spawning.committor_source and committor_target boxes overlap "
                f"(source={src}, target={tgt}); a frame cannot be in both basins."
            )
        if (
            self.spawning.committor_membership_k is not None
            and self.spawning.committor_membership_k < 1
        ):
            raise ValueError("spawning.committor_membership_k must be >= 1 or null.")
        if self.spawning.committor_min_effective_count < 0:
            raise ValueError("spawning.committor_min_effective_count must be >= 0.")
        # Conservative frame count: OpenMM/Amber save step // stride frames per segment; GROMACS also
        # writes the initial frame (step // stride + 1), so lag == step // stride is rejected there too.
        frames = self.spawning.step // max(self.spawning.stride, 1)
        if self.spawning.committor_counting == "lag" and self.spawning.committor_lag >= frames:
            raise ValueError(
                f"spawning.committor_lag ({self.spawning.committor_lag}) must be "
                f"< frames per segment (step // stride = "
                f"{self.spawning.step} // {self.spawning.stride} = {frames}); "
                f"otherwise no lag window fits inside a segment and nothing is "
                f"counted."
            )
        if (
            self.spawning.committor_transition_halflife is not None
            and self.spawning.committor_transition_halflife <= 0
        ):
            raise ValueError("spawning.committor_transition_halflife must be > 0 or null.")
        if self.spawning.committor_counting not in ("lag", "first_exit"):
            raise ValueError(
                "spawning.committor_counting must be 'lag' or 'first_exit'; "
                f"got {self.spawning.committor_counting!r}."
            )
        if self.spawning.committor_periodic is not None and len(
            self.spawning.committor_periodic
        ) != len(self.n_bins):
            raise ValueError(
                f"spawning.committor_periodic has "
                f"{len(self.spawning.committor_periodic)} entries but the "
                f"sampling space has {len(self.n_bins)} dimension(s); give one "
                f"period (or null) per dimension."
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

    @field_validator("min_success_fraction")
    @classmethod
    def _min_success_fraction(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("min_success_fraction must be in (0, 1]")
        return value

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
