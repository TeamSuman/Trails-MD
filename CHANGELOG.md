# Changelog

All notable changes to Trails-MD are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Isocommittor cell refinement** (`committor_refine_rounds`, opt-in).
  Refinement passes inside `TabularCommittor.fit`: every cell whose committor
  lies in `[0.2, 0.8]` and whose transition counts can fund two children
  (`refine_min_counts`, default 60) is split by 2-means on its member frames
  (periodic-aware) and the committor re-solved; total cells are capped at 4x
  the configured discretization. On a coarse fixed discretization this halves
  the front-straddling error (validated against the exact committor of a
  Metropolis double-well chain, where the front is localized and the bias is
  purely the cell-constant approximation).

  Default 0, by measurement: in-loop on the toy campaigns the committor
  policy already oversamples the transition front, so k-means concentrates
  cells there unaided, and 5-seed refinement changed the well-funded
  (>=100-count) max |dq| by only -0.015 (Wolfe-Quapp, 4/5 seeds better) /
  +0.011 (Muller-Brown, slightly worse -- extra cells dilute counts where 120
  cells already resolve the channel). The residual worst cells are
  low-count/noise-borne, which splitting cannot fund. Use it when the
  discretization is coarse relative to the front (few cells, high-d, fixed
  grids) rather than as a default.

### Removed

- **The geometry spawn terms and their settings** (`committor_trap_penalty`,
  `committor_w_geometry`, `committor_w_frontier`) and the `LocalMoments`
  machinery behind them. They were implemented, benchmarked on landscapes
  built to favour them, found not to improve the policy (see the entry below),
  set to default off, and are now deleted outright -- the committor spawner's
  score is back to its three load-bearing terms
  (`w_t*4q(1-q) + w_u*std(q) + w_n/visits`). What survives: the per-cell
  **escape fraction** (`CommittorResult.escape_fraction`, written to
  `committor.npz`) as the validated confinement diagnostic, and the
  `EntropicCorridor` / `DeadEndWells` toy landscapes as test instruments.
  The full study is retrievable at commit b05ded7.

### Performance

- **Committor spawner no longer re-clusters every iteration.** K-means centers
  are cached and refit only when the pooled data has doubled since the last
  fit (O(log N) fits per campaign; assignment still sees every frame). With
  the stopped-lag transition counting rewritten as one vectorized O(T) pass
  per trajectory (previously O(T * lag) in Python, verified count-identical),
  a 60-iteration toy campaign drops from 27.6 s to 4.9 s and a 250-iteration
  campaign from ~430 s to 31 s. Accuracy gates re-run and pass; Wolfe-Quapp
  time-to-target stays in the established range.

### Added

- **Corridor and dead-end toy landscapes, and the geometry-term verdict.**
  `EntropicCorridor` (flat channel + isotropic side pockets: a purely entropic
  barrier) and `DeadEndWells` (a ~10 kT dead-end well hanging under the saddle
  approach) in `trails_md/toy/potentials.py` -- each built to present exactly
  the failure mode a geometry-derived spawn term targets. Result of the paired
  15-seed benchmarks (`benchmarks/committor_toy/geometry_benchmark.py`):
  **none of the auxiliary terms earned a default**, and all three now default
  to 0 (opt-in):
  - the covariance-anisotropy corridor bonus is falsified at mechanism level
    (channel and pocket cells' anisotropy distributions fully overlap at
    k-means resolution) and null end-to-end;
  - the trap penalty -- now based on the per-cell **escape fraction**
    (`CommittorResult.escape_fraction`, new), which separates a trap core from
    the reactive path by 25x where displacement mobility manages barely 1.5x --
    has nothing to fix: the core committor + bounded-uncertainty + novelty
    score already starves the trap (~4% of respawns) and the penalty did not
    improve time-to-target;
  - the frontier bonus at 0.5 measurably slows Wolfe-Quapp time-to-target and
    at 0.1 is indistinguishable from 0 (6/15 paired wins). The earlier claim
    that `committor_w_frontier: 0.1` improves the speed benchmark to 2.46x is
    **retracted** -- a paired comparison shows it was a favourable seed draw;
    the robust result remains the original one (committor policy ~1.9x faster
    than PathGennie on Wolfe-Quapp, 13/15 seeds, p = 0.007, and every knob
    variant beats PathGennie decisively).
  Local moments (drift, mobility, anisotropy) and escape fractions are still
  computed every iteration and written to `committor.npz` as diagnostics.

- **Adopted from the parallel "local first-exit stitched committor" design**
  (committor_method_report.pdf), keeping this implementation's estimator and
  policy advantages:
  - `committor_periodic` -- one period (or null) per CV dimension. Clustering
    and cell assignment use a sin/cos embedding (circular-mean centroids,
    wrapped nearest-centre lookup) and moment displacements use minimum-image
    differences. **Required for dihedral CVs**: without it the k-means
    discretization splits basins at the +-pi branch cut. Boxes stay in raw
    coordinates and must not straddle the cut.
  - `committor_counting: first_exit` -- lag-free embedded-jump-chain counting
    (each frame contributes one transition to the first different cell or
    boundary its trajectory enters; censored tails contribute nothing).
    Measured on Wolfe-Quapp campaign data it is LESS accurate than the default
    fixed-lag counting (median |dq| 0.058 vs 0.022): rapid cell-boundary
    recrossings bias the jump chain, which the lag integrates over. Available,
    not default.
  - `committor_w_frontier` (default `0.1`) -- flat bonus for cells on the
    solved/unsolved boundary of the discretization (periodic-aware
    nearest-neighbour test). Tuned on the speed benchmark: 0.1 improves
    Wolfe-Quapp time-to-target to a 2.46x median advantage over PathGennie
    (13/15 seeds; was 1.93x), while 0.5 visibly taxes it by diverting budget
    from the committor front.
  - **Alanine-dipeptide TS-recovery check** (real MD):
    `examples/alanine_dipeptide/config_committor_ts.yaml` runs the committor
    spawner on vacuum AlaD at 600 K between the alphaR and alphaL basins with
    periodic phi/psi cells; `check_ts_recovery.py` asserts the recovered
    committor puts q in [0.25, 0.75] at the known Ramachandran saddle
    (phi ~ 0) and the correct boundary values on each basin approach.
    Measured: q(TS) = 0.60, approaches 0.007 / 0.989, 91/100 cells solved
    from 40 iterations (960 ps total).

  Deliberately NOT adopted: the report's split-half total-variation
  Markovianity score (an ad-hoc heuristic; the Dirichlet posterior variance
  and held-out Bellman residual cover its role), and its four-condition
  exploration-to-refinement gate (this spawner self-gates: before the target
  has ever been reached, q is 0/undetermined everywhere, the transition term
  vanishes, and the score is already pure exploration).

- **Per-cell local dynamics moments in the committor spawner** (SBAM section 14,
  moment form -- no perturbation primitive). `TabularCommittor.local_moments`
  estimates, from the same stored bursts as the transition counts, each cell's
  drift over one lag, displacement covariance, mobility (`sqrt(tr Sigma)`, the
  local diffusion length) and covariance anisotropy. The spawner uses them two
  ways, both new settings defaulting on: `committor_trap_penalty` (0.5) scales a
  low-mobility cell's whole score by its mobility relative to the campaign
  median -- a burst launched where the dynamics barely move learns little,
  however uncertain the cell looks; `committor_w_geometry` (0.5) adds an
  anisotropy bonus `a/(1+a)` to cells whose committor is still undetermined,
  steering frontier exploration along corridor-like dynamics where the committor
  itself is silent. `0` disables either. Moments land in `committor.npz`
  (`drift`, `mobility`, `anisotropy`). Speed benchmarks re-checked under the new
  defaults: Wolfe-Quapp median improves slightly (15,965 vs 16,725 steps),
  Muller-Brown unchanged.

### Changed

- **Phase 1 accuracy gates now assert median and 90th-percentile |dq|, not the
  per-cell max.** One or two cells always straddle the steep committor front,
  where the cell-constant approximation carries an irreducible O(cell x |grad q|)
  bias whose size is tessellation luck (observed max 0.08-0.14 across policy
  variants while median/p90 hold at 0.01-0.05; the worst cell has >100 counts
  and posterior std ~0.03, so more sampling cannot fix it -- front refinement in
  Phase 2 is the cure). The gates remain strict where the statistic is
  meaningful: median < 0.05, p90 < 0.1.

- **SBAM Phase 1: toy-landscape validation of the tabular committor.** New
  test/benchmark package `trails_md/toy/` -- Muller-Brown and Wolfe-Quapp
  potentials with analytic gradients (parameters follow PathGennie's MIT-licensed
  versions), a shared overdamped-Langevin propagator (serial and batched), a
  grid-exact reference committor (detailed-balance chain discretization, sparse
  direct solve), and an in-memory committor-guided adaptive campaign with full
  frame lineage (`run_committor_campaign` / `lineage_path`). Acceptance gates in
  `tests/test_toy_landscapes.py` hold the campaign-fitted tabular committor to
  within +-0.1 of the grid-exact committor on every well-sampled cell of both
  landscapes (measured: median |dq| ~ 0.01, max ~ 0.08). New diagnostics module
  `trails_md/analysis/committor_diag.py`: held-out Bellman residual and
  calibration against direct rollouts (SBAM section 36). New estimator/spawner
  setting `committor_prior_counts` (default `0.5`): a posterior-only pseudocount
  over the two boundary outcomes, so a cell observed once cannot read as
  certain; the point estimate is unchanged, `0` restores the previous
  behaviour. Head-to-head benchmarks against the actual PathGennie driver on
  identical dynamics live in `benchmarks/committor_toy/`.

- **`spawn_scheme: committor`** — committor-guided spawning (Phase 0 of the
  short-burst adaptive mapping design, tabular variant). Each iteration a tabular
  committor between two configured CV-space basins (`spawning.committor_source`,
  `spawning.committor_target`) is re-estimated from the per-walker CV trajectories:
  frames are assigned to k-means cells, transitions are counted at
  `committor_lag` with **mid-burst absorption** at either basin (a burst that
  enters a basin and leaves again still counts as absorbed), and the committor is
  obtained by a direct linear solve of the discrete boundary-value problem — no
  temporal-difference iteration. Because each transition-matrix row is estimated
  conditionally on its start cell, adaptive placement of new walkers cannot bias
  the estimate. Restart frames are drawn from cells scored by
  `w_t·4q(1−q) + w_u·std(q) + w_n/visits`, where the per-cell uncertainty comes
  from Dirichlet-posterior re-solves; cells that cannot reach either basin in the
  counted transitions are reported as undetermined (NaN) rather than given a
  number. Frames inside either basin are never selected. Per-iteration
  diagnostics (`committor.npz`: cell centers, committor, posterior variance,
  visits, scores) are written next to `cvs.npz`. New estimator:
  `trails_md/msm/committor.py` (`TabularCommittor`), validated against the
  analytic committor of the symmetric random walk. New settings:
  `committor_source`, `committor_target`, `committor_cells`, `committor_lag`,
  `committor_w_transition`, `committor_w_uncertainty`, `committor_w_novelty`,
  `committor_posterior_samples` (see `docs/configuration.md`).

## [1.1.0] — 2026-08-16

Adds two features that were previously implicit or absent, and one new analysis
module. No behaviour changes for existing configuration files: every new setting
defaults to what the code already did.

### Added

- **`spawning.history_window`** — controls how much of the campaign a spawner scores
  against. The default (`null`) is unchanged: the whole history. Setting it to a small
  integer gives PaCS-MD-style cycle-local selection, and `0` scores only the current
  iteration. This exists because a *coverage* objective is only definable over
  cumulative history, and the setting makes that claim testable under an otherwise
  identical loop. See `docs/configuration.md`.

- **`adaptive_model.tvae_beta`** — the KL weight in the TVAE objective,
  `loss = mse + beta * kld / n_features`. Previously the estimator was constructed
  without this argument, so every run silently used deeptime's default of `1.0` and no
  user could change it; answering "which beta did you use?" required reading a
  dependency's source. The default remains `1.0`, so published results are unaffected,
  and checkpoints written before this release restore to `1.0` rather than to a new
  default. `docs/cv_methods.md` now writes the loss out in full.

- **`adaptive_model.spib_refine_rounds`** — SPIB now performs the iterative
  self-consistent state refinement the method is named for. After each pass the frames are
  relabelled by the current latent classifier and the model is refit, stopping early once the
  labels stop moving or after `spib_refine_rounds` passes (default `5`). Setting it to `0`
  restores the single-pass projection shipped in 1.0.0.

  **This changes SPIB results relative to 1.0.0 under the default**, and it is the one
  behaviour change in this release that is not opt-in. The previous implementation produced a
  projection whose discrete states were never refined against the representation they induced,
  so its states were exploratory rather than converged; `docs/cv_methods.md` said as much. The
  fitted model now also records how many rounds ran and how many labels changed in each, so the
  refinement can be inspected rather than assumed. Note for reproducing the accompanying
  manuscript: SPIB is not used there as a production sampling space, and the SPIB arm of its
  ten-seed learned-coordinate benchmark was run before this change, i.e. with the single-pass
  projection. To reproduce that number, set `spib_refine_rounds: 0`.

- **`trails_md.analysis.riteweight`** — randomized iterative trajectory reweighting
  (Kania *et al.*, PNAS **123**, e2529246123, 2026) for recovering a stationary
  distribution from adaptively-sampled data **without a lag time and without assuming
  cluster-level Markovianity**, complementing the existing MSM route. Independent
  implementation from the published algorithm; the authors' reference code carries no
  licence statement and was deliberately not copied. New page: `docs/reweighting.md`.

### Fixed

- **The shipped template disagreed with the code defaults.** `templates.py` advertised
  `encoder_hidden_dims: [64, 32]` / `decoder_hidden_dims: [32, 64]` /
  `deep_tica_hidden_dims: [64, 32]` while the built-in defaults are `[256, 128]` /
  `[128, 256]` / `[256, 128]`, so a user who copied the template trained a different
  network from one who omitted the block. The template now states the real defaults.

- `trails_md.analysis` did not export anything but `data`, so `riteweight` was
  importable only by full module path.

### Documentation

- `docs/cv_methods.md`: the TVAE loss in full, `beta` and its per-feature
  normalisation, that `lagtime` is counted in **frames** (physical lag =
  `lagtime × stride × dt`), and an explicit statement that time-lagged pairs are built
  per walker and therefore never span a respawn.
- `docs/configuration.md`: `history_window`, `tvae_beta`, `dropout_rate`, decoder
  widths, and the SPIB hyperparameters including `spib_refine_rounds`; plus a section on
  cumulative vs. cycle-local
  selection and why the comparison must be made against aggregate simulation time
  rather than wall-clock time.
- `docs/reweighting.md` (new): when to use MSM reweighting and when RiteWeight, how to
  build segment pairs without crossing a respawn, and the limitation both share —
  neither can fix mis-*coverage*.
- `.zenodo.json` added so the archived release carries proper metadata.

## [1.0.0] — 2026-07-23

**First public release.** It brings a coverage-driven adaptive sampler up to an
**MSM-convergence-driven** framework with a rigorous **weighted-ensemble kinetics
mode** (velocity inheritance + source→sink recycling → an unbiased `MFPT = 1/flux`),
hardens the engineering foundation, and adds first-class **HPC scalability** and
**VAMP-2 feature optimisation**. It also adds a flux-weighted **transition-matrix
convergence** gate with **uncertainty-guided spawning**, and opt-in
**landscape-adaptive binning**. (Everything below — including the earlier internal
baseline — is part of this first public release.)

### Correctness review & HPC feature-test expansion (this pass)

Fixes from a fresh scientific/HPC review, plus a broadened HPC validation suite.

- **MSM segmentation (critical, silent):** `_collect_msm_trajectories` sliced the
  cumulative projection by a constant `step//stride`, which crosses walker
  boundaries for GROMACS (which writes the `t=0` frame, `step//stride + 1` frames)
  and any variable-length walker — injecting spurious inter-walker transitions
  into the MSM count matrix. It now segments by the stored per-walker frame
  records (exact counts) and ignores lower-dimensional projections.
- **Spawner ↔ frame-record misalignment (critical, silent):** the spawner pooled
  historical frames filtered by projection dimension while the core built the
  trajectory/frame-record lists unfiltered, so a spawn index could resolve to the
  wrong conformation when history mixed dimensionalities (e.g. a 2-D
  initial-trajectory injection alongside an n-D adaptive space). A single shared
  `pooled_history_iterations` helper now drives both, keeping them index-synced;
  occupancy tracking gained the same dimension guard.
- **Reproducibility:** core sampling draws (initial-walker replication,
  feature-memory pruning) moved off the global `random` module to an
  instance-bound generator on `SeedManager`, checkpointed for deterministic resume.
- **HPC oversubscription:** GROMACS `mdrun -ntomp` and the OpenMM CPU platform's
  thread count are derived from the walker's CPU allocation
  (`OMP_NUM_THREADS`/`SLURM_CPUS_PER_TASK`/`OPENMM_CPU_THREADS`) when not set
  explicitly; OpenMM OpenCL/HIP now get per-device isolation (not just CUDA).
- **GROMACS scratch hygiene:** `grompp`/`mdrun` no longer leave `mdout.mdp` /
  `state.cpt` / `state_prev.cpt` in the process working directory (the submit dir
  on HPC); they are redirected into the per-walker workdir and cleaned up.
- **HPC test suite:** expanded from OpenMM+fixed+density to a broad feature matrix
  (engines, spawners, learned CVs, MSM, feature selection, adaptive binning,
  resume, path reconstruction) with a **local-backend mirror** runner
  (`hpc_tests/run_local_matrix.py`) so features can be validated off-cluster,
  feature-aware result validators, and a `RUNBOOK.md`.
- **Docs:** corrected `docs/cli.md` (`--log-level` default `WARNING`, `--config`
  default, `--ignore-missing-history`, `trails-md-path` batch flags) and stale
  "no chunking / space-unsafe manifest" claims in `docs/hpc_scaling.md` and
  `hpc_tests/DEBUGGING.md` (array chunking and the TAB-delimited manifest are
  implemented). Removed a hardcoded developer `gmx` path (now `TRAILS_MD_GMX`).

### HPC-scale review & hardening (this pass)

Fixes and features focused on large-scale atomistic MD on CPU/GPU HPC clusters
(SLURM/PBS).

- **SLURM poller fix (critical):** `squeue --array` output (`<jobid>_<taskid>`)
  was never matched by the "job active?" check, so the driver gave up before
  walkers finished and marked them all failed. Now matched line-anchored.
- **Scheduler robustness:** poll-command timeouts are caught (no longer crash the
  campaign); an overall `wait_timeout` cancels a held/unschedulable job instead
  of hanging forever; a non-empty job id is required after submit; `max_in_flight`
  throttles concurrent array elements (SLURM `%N`); `marker_grace` absorbs
  shared-FS metadata lag; `scancel`/`qdel` cancellation hooks added.
- **Scheduler scaling:** `max_array_size` splits a batch larger than the
  scheduler's array-size cap (SLURM `MaxArraySize`, PBS `max_array_size`) into
  sequential sub-arrays; the array manifest is tab-delimited so task/result paths
  containing spaces survive the field split.
- **Deterministic resume:** the Python/NumPy/torch RNG state is checkpointed and
  restored (torch state stored as NumPy so the checkpoint unpickles without
  torch), so a resumed run reproduces an uninterrupted run's spawn/training draws.
- **Delta-checkpoint integrity:** each checkpoint records its delta chain
  (`history_chain.json`); `reconstruct_history` loudly reports a broken chain (a
  delta pruned/lost after the fact) instead of silently returning partial history.
- **GPU binding on schedulers:** array tasks inherit the scheduler's
  `CUDA_VISIBLE_DEVICES` (via a `WalkerTask.device_index = -1` sentinel) instead
  of every task pinning to device 0; OpenMM degrades to CPU on any device-load
  error instead of crashing the iteration.
- **Partial-failure tolerance:** `min_success_fraction` (default `1.0`, unchanged
  behaviour) lets long campaigns continue with the surviving walkers.
- **Checkpoint durability & resume correctness:** the `format_version` completion
  marker is now consulted everywhere, so a torn (crash-mid-save) checkpoint is
  never chosen for resume; `_atomic_pickle` `fsync`s before rename; `torch.load`
  uses `map_location="cpu"`; the checkpoint is written **last** in an iteration so
  a resumed `iter_N` reflects the completed iteration's convergence / resolution /
  MSM state; `torch` is now imported lazily.
- **Engine correctness:** Amber walkers set `tempi=temp0` (no more 0 K cold-start
  transient); triclinic boxes are converted correctly (no orthorhombic collapse)
  for Amber/GROMACS re-seeding; GROMACS `grompp -maxwarn` is configurable and
  strict (`0`) by default; deep-TICA projects in `eval()` mode.
- **Science:** opt-in `adaptive_angle_encoding: sincos` for periodicity-safe
  dihedral (`phi_psi`) CV features.
- **Config validation:** `checkpoint_freq` (0 disables, logged loudly),
  `gpus_per_task`, `max_in_flight`, `min_success_fraction`, `adaptive_angle_encoding`.
- **HPC test suite:** `hpc_tests/` — SLURM + PBS × CPU + GPU end-to-end validation
  with preflight, result validator, and a debugging playbook (`DEBUGGING.md`).
- **Docs:** `docs/hpc_scaling.md` (execution model, limits, and a WESTPA
  comparison/roadmap).

### Added

#### MSM convergence engine (Phase 1)
- New `trails_md/msm/` subsystem built on `deeptime`:
  - `MSMEstimator` — clustering (k-means / regular-space) on the CV/latent
    space → transition counts → MLE **or** Bayesian MSM → implied timescales,
    VAMP-2 score, PCCA+ metastable states, stationary distribution.
  - `diagnostics.py` — serialisable implied-timescale / Chapman-Kolmogorov /
    VAMP results.
  - `ConvergenceMonitor` with composable, pluggable criteria: implied-timescale
    stability, VAMP-2 plateau, stationary-distribution drift, Bayesian
    statistical-error thresholds, and a **flux-weighted transition-matrix**
    criterion (analytic Dirichlet `T_ij` uncertainty) — combined with
    `all` / `any` + patience.
- `MSMSpawner` (`spawn_scheme: msm`) — **uncertainty × leverage × flux**
  microstate seeding (`π_i · |ψ_i| · σ_out,i + α/√c_i`) on the estimator's shared
  clustering, throwing runs at the transitions whose in/out rates are uncertain
  and important; least-counts fallback before the first MSM. Knobs
  `msm.spawn_alpha` / `spawn_leverage` / `spawn_uncertainty`; `msm.stable_clustering`
  keeps microstate IDs comparable across iterations.
- **Weighted-ensemble resampling** — a real `WeightedEnsemble` split/merge core
  (Huber & Kim, weight-conserving) and `WESpawner` (`spawn_scheme: we`,
  `we_target_per_bin`), replacing the former placeholder. CPU is allocated
  bin-balanced (not weight-proportional), the binner is re-fitted to the live
  ensemble each iteration, and weight conservation is an asserted invariant.
- **Kinetics mode** — velocity inheritance (`spawning.inherit_velocities`,
  OpenMM-only) continues a parent's unperturbed dynamics instead of resampling,
  so weighted ensemble resamples true dynamics for an unbiased rate.
- **Source→sink recycling** — `spawning.recycle_target` + `recycle_basis_index`
  drive a non-equilibrium steady state; the recycled weight per τ is the
  probability flux, giving `MFPT = 1/flux` (the Hill relation, WESTPA-comparable).
  See `docs/modes.md`.
- **MFPT reporting** — `trails-md-analyze` now reports the weighted-ensemble rate
  (MFPT, τ, flux-plateau convergence diagnostic) and writes a flux/running-MFPT
  convergence plot; the running estimate is also logged each iteration during a
  kinetics run. Shared estimator `trails_md.spawners.we.steady_state_mfpt`.
- **Persistent workers** — `execution.persistent_workers` (local backend) keeps
  worker processes and warm OpenMM `Context`s alive across iterations, a large
  speed-up for short segments where per-walker startup would otherwise dominate.
- `MSMConfig` — all MSM behaviour is **opt-in** (`msm.enabled: false` by
  default), so existing configs are unaffected.
- Per-iteration MSM results are written to the run directory and checkpointed
  for resume.

#### MSM analysis & plotting
- `trails_md/analysis/` — matplotlib-free data utilities (`load_msm_series`,
  `load_latest_msm`, `load_cv_points`, free energies, free-energy surface) plus
  `plots` (implied timescales, VAMP-2 / timescale convergence, free-energy
  surface, metastable free energies, MSM network) and a one-command
  `trails-md-analyze` CLI producing a multi-panel convergence report.
- `msm.npz` now also stores the implied-timescale sweep and metastable
  populations for plotting.

#### Extensible ML collective variables (Phase 1)
- `trails_md/spaces/registry.py` — single source of truth for CV methods,
  their backends, and availability. Adds **VAMPNet** and **SPIB** (State
  Predictive Information Bottleneck) alongside TICA, TVAE, PCA, deep-TICA, and
  deep-LDA, with actionable errors when an optional backend is missing.

#### HPC execution backends (Phase 3)
- `trails_md/execution/` — pluggable `ExecutionBackend` (factory pattern):
  - `local` — multiprocessing across CPU/GPU slots on one node (multi-GPU
    workstation); preserves the original GPU-slot scheduling.
  - `slurm` / `pbs` — one **array job per iteration**, with completion driven by
    filesystem result markers and automatic **resubmission** of failed walkers
    (`execution.max_retries`).
- `ExecutionConfig` — backend selection plus scheduler resources (partition /
  queue, account, walltime, cpus/gpus per task, memory, module loads, extra
  directives). Defaults to `local`.

#### VAMP-2 input-feature selection
- `trails_md/spaces/feature_selection.py` — `vamp2_score`, `rank_candidates`,
  `greedy_vamp_selection`, and `FeatureSelector`: choose and **adaptively
  update** the input features that best resolve the slow dynamics.
- `FeatureSelectionConfig` (`feature_selection.enabled`, opt-in) — re-selects
  feature columns every `cadence` iterations; selection persisted for resume.

#### Landscape-adaptive binning
- `trails_md/binning/adaptive.py` — `AdaptiveBinner` + `BinnerFactory` with
  `gradient` (equi-resistance: fine bins where the density is low / barriers),
  `mab` (Minimal-Adaptive-Binning style front footholds), and `eigenvector` (bin
  along the leading slow CV coordinate) schemes alongside `uniform`. Selected via
  `binning.scheme`; wired into the density and weighted-ensemble spawners; opt-in,
  default `uniform` reproduces the constant-width grid exactly.

#### Adaptive CV quality & reproducibility (Phase 4)
- **VAMP-2-driven adaptive retraining** (`retrain_policy: vamp_adaptive`):
  `RetrainController` retrains the CV only when its VAMP-2 score on fresh data
  drops by more than `vamp_retrain_tol` below its reference (with
  `retrain_min_interval` / `retrain_max_interval` bounds). Reference score is
  checkpointed. The default `fixed` policy preserves the legacy schedule.
- **Reproducibility:** `SeedManager` now also seeds PyTorch Lightning
  (`seed_everything`, used by deep-TICA/LDA) and documents determinism limits.
- **Feature-type selection:** `feature_selection.candidate_feature_types` ranks
  whole feature types (`distances` / `fitted_coords` / `phi_psi`) by VAMP-2 and
  switches the loop to the best one (re-running column selection on a change).

#### End-user input file & tutorial
- **`trails-md-init`** writes a fully-annotated starter input file
  (`trails_md/templates.py`, mirrored to `examples/template.yaml`) covering
  every section, method choice, and hyperparameter. Documented in
  `docs/input_file.md`.
- **Jupyter notebook tutorial** with rendered plots
  (`examples/notebooks/adaptive_msm_tutorial.ipynb`): input file, VAMP-2 feature
  selection, MSM estimation, convergence, weighted ensemble, and the analysis
  report — all on fast synthetic data.

#### Tooling & docs
- Test suite (`pytest`) covering MSM, CV methods, execution backends, feature
  selection, config, spawners, and hardening (see the "Suite 95 → 118" note
  below for the current count).
- GitHub Actions CI (Python 3.10 / 3.11) running ruff + pytest.
- `ruff` / `black` / `isort` config, `.pre-commit-config.yaml`, `CONTRIBUTING.md`.
- `docs/` site (MkDocs) and tutorials; `CHANGELOG.md`; example run scripts for
  local, SLURM, and PBS.

### Changed (Phase 2 — engineering foundation)
- Refactored the per-iteration UI out of `core.py` into
  `trails_md/reporting.py` (`IterationReporter`); de-duplicated project-file
  CV loading.
- Migrated configuration to **Pydantic v2** (`field_validator` /
  `model_validator`, `model_dump()`); pinned `pydantic>=2.0`.
- Added **checkpoint format versioning** and generalised torch-encoder
  snapshots to tvae / vampnet / spib.
- Made `trails_md.spaces` import lazily so lightweight modules (e.g. the CV
  registry) import without MDAnalysis / torch.

### Production-readiness hardening (pre-release pass)
- **Reproducibility:** threaded the configured seed into all learned-CV training
  (SPIB no longer hardcodes `seed=42`; the torch RNG is reseeded before every
  `fit`), and `SeedManager` now requests deterministic torch algorithms.
- **Robustness:** the local backend tolerates a single walker's failure (and adds
  an opt-in `execution.walker_timeout` hang guard) instead of aborting the batch;
  delta-checkpoint resume reconstructs the full history (fixing a truncated
  `trails-md-path`), writes atomically, and tolerates a corrupt delta; fixed a
  target-mode spawn crash and a deep-TICA device mismatch.
- **Packaging:** OpenMM is now an optional, lazily-imported backend so the base
  `pip install` resolves; full PyPI metadata + single-sourced version;
  `CITATION.cff`; tag-driven PyPI release workflow.
- **CI/quality:** lint the whole tree (was a hand-picked subset), test on Python
  3.10–3.12, build the docs in CI.
- **Docs/examples/tests:** a self-contained CPU-only alanine-dipeptide
  hello-world; example configs for SPIB / deep-TICA / WE / target / PBS; an
  examples index; an API reference, references/citations page, and full CLI
  reference; +23 tests (delta checkpoint, reproducibility, timeout, spawners,
  paths). Suite 95 → 118, then +14 HPC-review regression tests
  (`tests/test_hpc_review_fixes.py`).

### Fixed (Phase 2)
- Renamed `AdaptiveSpaceModel.fited` → `fitted` (with a backwards-compatible
  loader for old checkpoints).
- Added MD subprocess timeouts (`TRAILS_MD_TIMEOUT`) for GROMACS / Amber.
- Validate trajectory files exist and are non-empty before CV extraction.
- Replaced hardcoded `/tmp` with `tempfile.gettempdir()`; narrowed an
  over-broad exception handler.
- Removed the dead `WEResampler` stub.

### Baseline framework (initial foundation, folded into 1.0.0)

Modular adaptive sampling framework: OpenMM / GROMACS / Amber engines, fixed or
learned (TICA / TVAE / PCA / deep-TICA) CV spaces, density / Voronoi / LOF / FPS
spawners, bin-occupancy convergence, checkpoint/restart, and lineage-aware path
reconstruction.
