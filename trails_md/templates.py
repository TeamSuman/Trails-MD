"""Canonical, fully-annotated Trails-MD input file.

``DEFAULT_TEMPLATE`` is the single source of truth for the starter config emitted
by ``trails-md-init`` and mirrored to ``examples/template.yaml``. It documents
every section, the available method choices, and sensible defaults.
"""

from __future__ import annotations

DEFAULT_TEMPLATE = """\
# ============================================================================
# Trails-MD input file
#
# A single YAML file fully describes a run: the system, MD engine, how walkers
# are spawned, the collective-variable (CV) space, optional feature selection
# and MSM-convergence, and where jobs execute. Paths are resolved relative to
# this file. Validate before running:  trails-md --config config.yaml --check
# Full reference: docs/input_file.md and docs/configuration.md
# ============================================================================

# ---- System: structure, topology, and how features are read ----------------
system:
  conf_file: start.gro          # coordinates (.gro/.pdb/.crd/...)
  top_file: topol.top           # topology
  topology: gromacs             # advisory only; format is inferred from extensions
  # system_file: system.py      # optional: custom OpenMM System builder
  # project_file: project.py    # required for space_mode: fixed (defines extract_cvs)
  trajectory_topology_file: start.gro
  feature_selection: "protein and not (type H)"   # MDAnalysis atom selection

# ---- Engine: the MD backend and thermodynamic settings ---------------------
engine:
  md_engine: openmm             # openmm | gromacs | amber
  platform_name: CUDA           # use CPU if OpenMM has no registered CUDA platform
  precision: mixed              # mixed | single | double
  temperature: 300.0            # Kelvin
  pressure: 1.0                 # atm (OpenMM MonteCarloBarostat)
  dt: 0.002                     # ps
  npt: false                    # constant-pressure ensemble
  equilibrate: false
  # seed: 12345                 # deterministic engine RNG seed (else derived from random_seed)
  # gpu_ids: [0, 1]             # explicit GPUs for the local backend
  # --- GROMACS-only ---
  # gromacs_executable: gmx
  # gromacs_include_dir: /path/to/gromacs/top   # also needed when OpenMM reads a GROMACS .top with force-field includes
  # --- Amber-only ---
  # amber_executable: pmemd.cuda
  # amber_input_file: prod.in

# ---- Spawning: how the next walkers are chosen -----------------------------
spawning:
  spawn_scheme: density         # density | voronoi | lof | fps | msm | we | committor
  spawn_type: hard              # hard | probabilistic
  search_mode: explore          # explore | target
  walker: 16                    # walkers per iteration
  step: 5000                    # MD steps per walker
  stride: 50                    # save a frame every N steps
  max_workers: 4                # concurrent walkers (local backend)
  # target: [1.5, -1.2]         # CV target when search_mode: target
  voronoi_clusters: 150         # cells / microstates (voronoi & msm spawners)
  we_target_per_bin: 4          # walkers per bin for spawn_scheme: we
  lof_neighbors: 20
  # history_window: null        # iterations of history the spawner scores over.
                                # null (default) = the whole campaign, which is what
                                # makes a coverage objective definable at all. Set to
                                # a small integer for PaCS-MD-style cycle-local
                                # selection; 0 scores only the current iteration.
  # ---- Committor-guided spawning (spawn_scheme: committor) --------------------
  # Transition refinement between two KNOWN basins (not a discovery method; needs
  # space_mode: fixed): a tabular committor is re-estimated each iteration from the
  # walker trajectories; restarts favour transition-region cells (4q(1-q)),
  # uncertain cells, and novel cells. One [lo, hi] per CV dim:
  # committor_source: [[-2.5, -1.0], [2.0, 3.0]]   # basin A (q = 0)
  # committor_target: [[-2.5, -1.0], [-1.5, 0.0]]  # basin B (q = 1)
  # committor_cells: 100          # k-means cells of the discretization
  # committor_lag: 1              # transition-count lag, in saved frames
  # committor_w_transition: 1.0   # weight of the 4q(1-q) score term
  # committor_w_uncertainty: 1.0  # weight of the posterior-std term
  # committor_w_novelty: 1.0      # weight of the 1/visits term
  # committor_posterior_samples: 20  # re-solves for the uncertainty
  # committor_prior_counts: 0.5     # posterior-only boundary pseudocount (variance floor)
  # committor_refine_rounds: 0      # opt-in: split transition-band cells and re-solve (for coarse grids)
  # committor_periodic: [6.283185307179586, 6.283185307179586]  # period per CV dim (null = aperiodic);
  #                                 # REQUIRED for dihedral CVs, else cells split at the +-pi cut
  # committor_counting: lag         # lag | first_exit (lag-free jump-chain counting)
  # committor_membership_k: 1       # 1 = hard cells (default); >1 = opt-in soft memberships (coarse cells, plenty of data only)
  # committor_min_effective_count: 5  # soft mode only: cells with fewer effective windows stay unsolved
  # committor_transition_halflife: null  # optional decay of the transition term (spawn calls)
  # ---- Kinetics mode (rate / MFPT): spawn_scheme: we + md_engine: openmm --------
  # inherit_velocities: true                   # continue parent velocities (required for a rate)
  # recycle_target: [[-2.5, -1.0], [2.0, 3.0]] # source->sink sink box, one [lo, hi] per CV dim
  # recycle_basis_index: 0                      # source frame walkers restart from
  # See docs/modes.md for how to read MFPT = 1/flux off the run.
  # Coverage-based (legacy) convergence; superseded by msm.* when msm.enabled:
  resolution_check_patience: 5
  convergence_patience: 0

# ---- CV space: fixed physical CVs or a learned latent space ----------------
# space_mode: fixed | pca | tica | tvae | vampnet | spib | deep-tica | deep-lda
space_mode: tica
adaptive_feature_type: distances        # distances | fitted_coords | phi_psi (AIB9-only)
# adaptive_angle_encoding: sincos       # raw | sincos — for phi_psi features, embed
                                        # dihedrals as [sin, cos] so they aren't torn at ±pi
retrain_freq: 5                         # retrain cadence for retrain_policy: fixed
retrain_policy: fixed                   # fixed | vamp_adaptive (retrain on VAMP-2 drop)
# vamp_retrain_tol: 0.1                 # relative VAMP-2 drop that triggers a retrain
# retrain_min_interval: 1
# retrain_max_interval: 20
aggregate_memory: true
max_adaptive_memory_frames: 50000

adaptive_model:                         # hyperparameters for learned CVs
  lagtime: 5                            # in FRAMES, so lag time = lagtime x stride x dt
  latent_dim: 2
  epochs: 50
  learning_rate: 0.0005
  # These are also the built-in defaults, so a config that omits the whole
  # adaptive_model block trains exactly the network described here.
  encoder_hidden_dims: [256, 128]
  decoder_hidden_dims: [128, 256]
  dropout_rate: 0.1
  deep_tica_hidden_dims: [256, 128]
  tvae_beta: 1.0                        # TVAE only: KL weight in mse + beta*kld/n_features
  spib_n_states: 10                     # SPIB only
  spib_beta: 0.001                      # SPIB only

# ---- Feature selection: VAMP-2 optimisation of the input features ----------
feature_selection:
  enabled: false                        # opt-in
  method: greedy_vamp                   # greedy_vamp | all
  lagtime: 10
  cadence: 5                            # re-select every N iterations
  # max_features: 50
  # min_gain: 1.0e-4
  # candidate_feature_types: [distances, fitted_coords]  # rank types by VAMP-2

# ---- MSM: build a Markov State Model and stop on convergence ---------------
msm:
  enabled: false                        # opt-in; stops sampling on convergence
  cadence: 1                            # estimate the MSM every N iterations
  min_frames: 2000                      # wait for this many cumulative frames
  lagtime: 10
  lagtimes: [1, 2, 5, 10, 20]           # implied-timescale sweep (diagnostics)
  n_microstates: 100
  cluster_method: kmeans                # kmeans | regspace
  estimator: mle                        # mle | bayesian (error bars)
  n_timescales: 3
  n_metastable: 4                       # PCCA+ coarse-graining
  stable_clustering: false              # comparable microstate IDs / T_ij across iters
  # MSM-guided spawner (spawn_scheme: msm): uncertainty x leverage x flux
  spawn_alpha: 1.0                      # exploration / least-counts weight
  spawn_leverage: 1                     # slow eigenvectors used for leverage
  spawn_uncertainty: true               # include outflow-uncertainty factor
  convergence_mode: all                 # all | any
  convergence_patience: 3
  convergence_criteria:
    - name: implied_timescales
      params: {tol: 0.1, n_timescales: 2}
    - name: vamp2
      params: {tol: 0.05}
    # - name: transition_matrix          # flux-weighted T_ij statistical convergence
    #   params: {tol: 0.2, min_flux: 1.0e-3}
    # - name: statistical_error          # needs estimator: bayesian
    #   params: {tol: 0.2}

# ---- Binning: landscape-adaptive stratification for density / WE spawners ---
binning:
  scheme: uniform            # uniform | gradient | mab | eigenvector
  # n_fine: 100              # density-histogram resolution (gradient scheme)
  # smoothing: 3             # density smoothing window (gradient scheme)

# ---- Execution: where walkers run ------------------------------------------
execution:
  backend: local                        # local | slurm | pbs
  # walker_timeout: 3600                 # local: kill a walker after N seconds (hang guard)
  # persistent_workers: true             # local: reuse workers + warm OpenMM Contexts across iterations (big speed-up for short segments)
  # --- scheduler settings (slurm/pbs) ---
  # gres: "gpu:1"                        # first-class SLURM --gres (preferred over a raw extra_directive)
  # partition: gpu
  # account: my_alloc
  # walltime: "02:00:00"
  # cpus_per_task: 8
  # gpus_per_task: 1
  # memory: "16G"
  # max_retries: 2
  # max_in_flight: 64                    # cap concurrent array elements (SLURM `%N`)
  # max_array_size: 1000                 # split larger batches into sequential sub-arrays
  # marker_grace: 30                     # tolerate shared-FS metadata lag (seconds)
  # wait_timeout: null                   # ceiling on waiting for one array job; null = derive from walltime
  # module_loads:
  #   - "module load cuda/12.2"
  # extra_directives:                    # raw scheduler lines (e.g. GPU gres / QoS)
  #   - "#SBATCH --gres=gpu:1"

# ---- Run-level settings ----------------------------------------------------
outdir: runs/my_run
random_seed: 42                         # base seed; per-walker seeds derive from it deterministically
checkpoint_freq: 1
# min_success_fraction: 1.0             # HPC: continue an iteration if >= this fraction of walkers succeed
save_features: true
n_bins: [30, 30]                        # binning for coverage / fixed-space grid
# min_values: [-3.14159, -3.14159]      # fixed-space bounds (space_mode: fixed)
# max_values: [3.14159, 3.14159]
"""
