# Changelog

All notable changes to Trails-MD are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Behaviour changes

- Unknown keys in the configuration are rejected (previously ignored).
- A fresh run refuses an output directory that already holds a run, including the
  Python API `TrailsMDCore(cfg)` without `resume=True`; use a new `outdir` or resume.
- `AdaptiveSpaceModel.fit(features, segment_lengths)` replaces
  `fit(features, walker_length, n_walkers)`. The old `walker_length=` / `n_walkers=`
  arguments still work but are deprecated (`DeprecationWarning`); they map to
  `segment_lengths=[walker_length] * n_walkers`. The deprecated form now raises
  `ValueError` when the rows do not tile `walker_length * n_walkers` (e.g. 63 rows
  for 20 x 3); it previously tolerated the mismatch.
- Learned CVs (TVAE, VAMPnet, SPIB, Deep-TICA, TICA) are not bit-reproduced against
  older versions: time-lagged pairs are now formed within walker segments only.
- `--resume N` truncates `output.log` to iteration N (dropping torn rows) and, when N
  is older than the newest checkpoint, moves the newer checkpoints to
  `checkpoints/abandoned_<UTC time>/` (nothing is deleted) so log and checkpoints agree.
- An `output.log` row whose field count differs from the header's is treated as torn.
  A torn row at the restored iteration N itself is dropped with a warning; N is not
  re-run, so the log then has no row for N.

### Known issues

- The last `output.log` row has `checkpoint_dir` = `NA` although the final checkpoint
  is written (the row is logged before the final checkpoint is saved).
- Pairwise-distance features are computed with the minimum-image convention applied
  to the pairwise distance itself; the correction for this is pending in a separate
  change.

### Fixed

- **`history_window` now applies to every spawner's pool.** FPS, LOF, Voronoi, MSM
  and WE built their candidate pool from the full cumulative history, so with
  `history_window` set their spawn indices pointed at different frames (or beyond
  the pool) from the windowed pool `core.py` maps them through. They now use the
  same `pooled_history_iterations` window. **Runs with `history_window` set that used
  FPS, LOF, Voronoi or MSM selected different frames before this fix; earlier results
  with those configurations are suspect.**
- **RiteWeight no longer lets end-only clusters absorb the stationary
  distribution.** Clusters reached only as segment ends (no starts) used to get a
  self-loop, becoming absorbing and driving the stationary vector onto themselves so
  no weight was updated. Transitions into clusters with no starts are now dropped and
  rows renormalised (clusters left with no outgoing transition are pruned likewise).
  Transient clusters that do have starts still go to ~0 as before. Transitions into
  end-only clusters are dropped; the weights of frontier-adjacent segments are not
  identifiable from the data, are sensitive to `n_clusters`, and can be biased in
  either direction (when an outer cluster holds even one start, leaked ends are lumped
  into it). Interior relative weights are reliable. On frontier-heavy adaptive data,
  check stability across `n_clusters` and seeds. Side effect: the `converged`
  heuristic can now report False on frontier-heavy data where it previously reported
  True.
- **WE no longer runs the spawner on the `initial_trajectory`.** That call froze
  `basis_cv` from initial-trajectory frame 0, booked a flux for the initial frames and
  overwrote the walker weights. WE + `initial_trajectory` + recycling likely failed at
  the first spawn with "Recycling basis is inconsistent"; non-recycling WE runs
  differed only in their initial weights and start frames. WE now starts from evenly
  spaced frames, so fixed-seed WE runs that use `initial_trajectory` start from
  different frames than before and the WE RNG stream shifts (the spawner RNG is no
  longer consumed at start-up). **WE runs with `initial_trajectory` started on an
  older version must be restarted, not resumed**: the checkpoint carries the frozen
  `basis_cv` and walker weights from the buggy start-up.
- **Backported from the 1.2.0 line** (`phase2-adk-benchmark`; hashes are the original
  commits there, each ported with the hunks that touch code present here):
  - **Unknown config keys and reuse of a run directory are rejected** (`d28f3dc`). All
    config models forbid extra keys, so a misspelt option is an error instead of being
    silently ignored; a fresh run refuses an outdir that already holds `iter_*`
    directories (use a new outdir or `--resume`). Configs that carried unused keys now
    fail validation.
  - **Time-lagged pairs are built within walker segments only** (`58c622d`). TICA, TVAE,
    deep-TICA, VAMPnet and SPIB used to cut the pooled features every `step//stride`
    frames, so pairs straddled two walkers whenever the real frame count differed
    (GROMACS writes `step//stride + 1`; failed walkers are dropped; memory pruning removes
    whole iterations). Segment lengths are now recorded per walker and carried through
    feature memory, pruning, restore and feature-type ranking. API change:
    `AdaptiveSpaceModel.fit(features, segment_lengths)` replaces
    `fit(features, walker_length, n_walkers)`. **Learned CVs from earlier runs used
    cross-walker pairs and are not reproduced.**
  - **`output.log` is consistent across resume** (`f3de7ab`, `ba24abd`). Restoring a
    checkpoint drops log rows newer than it (and a row torn by a kill), the iteration's
    row is written and fsynced before its checkpoint, and the last completed iteration is
    checkpointed at the end of a run when `checkpoint_freq > 1`.
  - **A restored history is re-projected into the current map** (`e92af4e`). Delta
    checkpoints store each history entry with the projection of the map in force when it
    was written; a resumed run binned and spawned from a history in mixed maps until its
    next refit.
  - **History entries without matching frame records are dropped, not sliced**
    (`8d1df38`). For MSM trajectories and the feature memory rebuilt on restore, such an
    entry (legacy checkpoints) was cut every `step//stride` frames, stitching walkers
    together; it is now dropped with one WARNING per entry.
  - **Clustering no longer leaves torch single-threaded** (`8b1046b`). deeptime's k-means
    and regular-space kernels reset the OpenMP default to one thread; the thread counts
    are restored after every clustering call (SPIB, MSM spawner, `MSMEstimator`).
  - **Checkpoint hardening** (`9a892f2`). An unreadable `history_chain.json` raises
    instead of being read as an empty chain; `history_chain.json` and the completion
    marker are fsynced; an existing checkpoint's completion marker is removed before the
    directory is rewritten, so a kill mid-rewrite cannot leave a complete-looking mix.

### Added

- **`spawn_scheme: committor` -- transition-refinement spawning between two known
  basins** (experimental). Each iteration a tabular estimate of the forward
  committor `q(x) = P_x(tau_B < tau_A)` between two configured CV-space boxes is
  re-computed from the campaign's walker segments, and restart frames are drawn
  from cells scored by `w_t*4q(1-q) + w_u*std(q) + w_n/visits`. It refines
  sampling around a transition between basins you already have; it does not
  discover basins, and before the target has been reached it only explores.

  Estimator (`trails_md/msm/committor.py`, `TabularCommittor`): k-means cells
  (periodic CVs via `committor_periodic`), stopped-lag transition counts with
  frame-level absorption at either box, and a direct linear solve of the
  discrete boundary-value problem on the cells from which a basin is reachable.
  Hard nearest-centre cells are the default. `committor_membership_k > 1` opts
  in to soft memberships: Shepard weights on the k nearest cells, a
  partition-of-unity Galerkin projection (linear interpolation only in 1-D with
  centres on both sides) that lowers bias on coarse cells with plenty of data
  but is unreliable on sparse data; soft cells need `committor_min_effective_count`
  membership mass to count as solvable, and the posterior prior is a resampled
  pseudo-count.
  Windows crossing a segment end are dropped, not kept-if-absorbed (which biased
  q towards absorption at lag > 1). Mass landing in cells whose committor is
  undetermined is excluded from the solve (reported via `leak_fraction`), not
  counted as reaching A. Uncertainty is a Dirichlet posterior (hard cells, counts
  divided by the lag) or a block bootstrap (soft cells); at lag > 1 it is only
  approximate. Isocommittor refinement (`committor_refine_rounds`, opt-in) targets
  hard cells. `iter_N/committor.npz` and
  `trails_md/analysis/committor_diag.py` (held-out Bellman residual, rollout
  calibration) support inspection.

  Assumes the CVs are Markovian enough for q; it requires `space_mode: fixed`,
  non-overlapping boxes, and ignores `initial_trajectory` frames as transition
  data (they may be steered). The solve is dense, O(cells^3). Settings are
  listed in `docs/configuration.md`. Two CPU-only alanine-dipeptide examples are
  included as usage examples; neither has been run with this version, and no
  result is claimed for them.

  Tested against analytic cases: symmetric random walk, a 1-D double-well
  Langevin with exact committor on a 5-cell grid, a ring walk across the
  periodic cut, and source/target swap complementarity.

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
