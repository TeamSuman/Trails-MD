# Configuration reference

A run is described by a single YAML file (paths are resolved relative to it).
All sections are validated by Pydantic; unknown or invalid values are rejected
at startup. Below, only non-obvious defaults are noted — see
`trails_md/config.py` for the authoritative schema.

## `system`

| Key | Default | Description |
| --- | --- | --- |
| `conf_file` | — | Coordinate file (`.gro`, `.pdb`, …). |
| `top_file` | — | Topology file. |
| `topology` | `amber` | Reserved metadata field; the OpenMM engine infers the input format from file extensions, so this is currently a no-op. |
| `system_file` | `None` | Optional Python module building a custom OpenMM `System`. |
| `project_file` | `None` | Python module with `extract_cvs(...)` for fixed CVs. |
| `trajectory_topology_file` | `None` | Topology used to read trajectories (defaults to `top_file`). |
| `feature_selection` | `protein and not (type H)` | MDAnalysis atom selection for features. |

## `engine`

| Key | Default | Description |
| --- | --- | --- |
| `md_engine` | `openmm` | `openmm` \| `gromacs` \| `amber`. |
| `platform_name` | `CUDA` | OpenMM platform (`CUDA`, `OpenCL`, `HIP`, `CPU`; `Reference` = unaccelerated fallback). |
| `precision` | `mixed` | OpenMM precision. |
| `temperature` / `pressure` / `dt` | `300` / `1.0` / `0.002` | Thermostat / barostat / timestep. |
| `npt` / `equilibrate` | `false` / `false` | Constant-pressure / pre-equilibration. |
| `gpu_ids` | `None` | Explicit GPU device ids for the local backend. |
| `seed` | `None` | Deterministic engine RNG seed (integrator/thermostat/barostat). `None` derives it from the run's `random_seed`. |
| `gromacs_executable` / `gromacs_include_dir` | `gmx` / `None` | GROMACS binary and force-field include dir. **`gromacs_include_dir` is also required when OpenMM reads a GROMACS `.top`** that `#include`s a force field (e.g. `amber99sb.ff/...`). |
| `gromacs_mdrun_nb/pme/update/bonded/pin` | `None` | `mdrun` offload placement (`cpu`/`gpu`/`auto`). |
| `gromacs_mdrun_ntmpi` / `gromacs_mdrun_ntomp` | `1` / `None` | Thread-MPI ranks / OpenMP threads. `gromacs_mdrun_ntomp: None` falls back to `OMP_NUM_THREADS`, then `SLURM_CPUS_PER_TASK`, of the environment each walker runs in (else `mdrun` chooses). A fallback is logged as a WARNING with the value and the variable once per run start, in the run header (resolved in the head's environment, which local-backend walkers inherit; each walker logs its value at DEBUG); the value is recorded in `provenance.json`. Set it explicitly for a reproducible thread count. |
| `gromacs_mdrun_launcher` | `[]` | Command prefix for `gmx mdrun` only (never grompp), e.g. `[srun, --nodes=1, --ntasks=1, ...]`. When its first element is `srun`, the backend is `local` and the SLURM allocation (`SLURM_JOB_NODELIST`) has two or more nodes, a **node preflight** runs before any MD (fresh runs and resumes): one `srun --nodes=1 --ntasks=1 -w <node>` step per node, in parallel, each limited to 60 s, checks that the outdir is writable there (a temporary file is created and removed) and that `gromacs_executable` and the launcher's last element, when it is a path (a node-side wrapper), resolve. A failure stops the run before any MD, naming each failed node and check. |
| `gromacs_mdrun_extra_args` / `gromacs_grompp_maxwarn` | `[]` / `0` | Extra `mdrun` flags / grompp warning tolerance. |
| `amber_executable` / `amber_input_file` | `pmemd` / `None` | Amber binary and custom mdin. |
| `amber_trajectory_format` | `auto` | `auto` \| `netcdf` \| `ascii`. |
| `amber_extra_args` | `[]` | Extra `pmemd` flags. |

!!! tip "MD timeouts"
    Set the `TRAILS_MD_TIMEOUT` environment variable (seconds) to guard
    against hung GROMACS/Amber subprocesses.

## `spawning`

| Key | Default | Description |
| --- | --- | --- |
| `spawn_scheme` | `density` | `density` \| `voronoi` \| `lof` \| `fps` \| `we` (weighted ensemble; the [kinetics-mode](modes.md) spawner) \| `msm` (MSM-guided; needs `msm.enabled`). |
| `spawn_type` | `hard` | `hard` or `probabilistic`. |
| `search_mode` | `explore` | `explore` or `target` (toward `target`). |
| `walker` / `step` / `stride` | `10` / `10000` / `100` | Walkers per iteration / MD steps / save interval. |
| `max_workers` | `4` | Concurrent walkers (local backend). |
| `voronoi_clusters` | `150` | Voronoi cell count (`spawn_scheme: voronoi`). |
| `target` | — | CV-space target `[x, y, …]` when `search_mode: target`. |
| `recent_density_window` | `5` | Bins sampled in the last N iterations are down-weighted (`density`). |
| `lof_neighbors` | `20` | Neighbours for the LOF spawner. |
| `history_window` | `None` | How many past iterations the spawner scores over. `None` (default) uses the entire campaign; an integer `k` keeps only the last `k` iterations, and `0` scores the current iteration alone. See [cumulative vs. cycle-local selection](#cumulative-vs-cycle-local-selection). |
| `voronoi_periodic` | `false` | Wrap Voronoi cells periodically. |
| `voronoi_grid_size` | `250` | Grid resolution for Voronoi cell-area estimation. |
| `voronoi_max_clusters` | `5000` | Upper bound on auto-grown Voronoi cells. |
| `resolution_check_patience` | `5` | Iterations of bin-occupancy stall before refining the grid. |
| `resolution_max_bins` | `150` | Upper bound on per-axis bins when auto-refining. |
| `convergence_patience` | `0` | Bin-occupancy stall patience (legacy convergence). |
| `we_target_per_bin` | `4` | Walkers kept per occupied bin by the `we` spawner. |
| `inherit_velocities` | `false` | **Kinetics mode.** Continue the parent's velocities instead of resampling. Requires `spawn_scheme: we` **and** `md_engine: openmm`. |
| `recycle_target` | `None` | **Kinetics mode.** Source→sink recycling box, one `[lo, hi]` per CV dimension; recycled weight per τ gives `MFPT = 1/flux` (Hill relation). Requires `spawn_scheme: we`; must be bounded in every CV dimension. See [Exploration vs. kinetics](modes.md). |
| `recycle_basis_index` | `0` | Frame index recycled walkers restart from (the source). |

!!! note "Walker timeout (local backend)"
    `execution.walker_timeout` (seconds) kills a walker that runs longer than the
    limit and marks the batch failed — a guard against a hung in-process OpenMM
    walker. Off by default.

### Cumulative vs. cycle-local selection

By default a spawner ranks candidate frames against **every frame the campaign has
ever produced**. This is deliberate, and it is the main structural difference from
the PaCS-MD family, whose selection rules rank only the frames of the current cycle.

The distinction matters because a *coverage* objective is only definable over
cumulative history: "which regions are under-sampled?" is meaningless if the only
frames in view are the ones just generated. Cycle-local schemes therefore use
frontier or extremum objectives (furthest from the start, closest to a target, most
outlying) rather than coverage.

`history_window` exposes the choice so the two can be compared under an otherwise
identical loop:

```yaml
spawning:
  history_window: null   # default: score against the whole campaign
  # history_window: 0    # score only the current iteration (cycle-local)
  # history_window: 5    # sliding window of the last five iterations
```

Cycle-local selection is slightly cheaper per iteration because the candidate pool is
smaller, so comparisons between settings should be made against **aggregate
simulation time, not wall-clock time**.

## `space_mode` and adaptive model

`space_mode`: `fixed` \| `pca` \| `tica` \| `tvae` \| `deep-tica` (+ experimental
`vampnet` \| `spib` \| `deep-lda`; see [Collective variables](cv_methods.md)). For
learned modes:

| Key | Default | Description |
| --- | --- | --- |
| `adaptive_feature_type` | `distances` | `distances` \| `fitted_coords` \| `phi_psi`. **Note:** `phi_psi` is currently specific to the AIB9 peptide (it expects 9 `resname AIB` residues) and will raise on other systems — use `distances` or `fitted_coords` for general systems. |
| `retrain_freq` | `1` | Retrain the CV every N iterations (used when `retrain_policy: fixed`). |
| `retrain_policy` | `fixed` | `fixed` (retrain every `retrain_freq`) or `vamp_adaptive` (retrain when the VAMP-2 score drops by more than `vamp_retrain_tol`). |
| `vamp_retrain_tol` | `0.1` | Relative VAMP-2 drop that triggers a retrain (`vamp_adaptive`). |
| `retrain_min_interval` / `retrain_max_interval` | `1` / `None` | Floor/ceiling on iterations between adaptive retrains. |
| `aggregate_memory` | `true` | Pool historical frames when retraining. |
| `max_adaptive_memory_frames` | `50000` | Cap on pooled frames. |
| `projection_dtype` | `float64` | Precision of the re-projection of the whole history after each refit. `float64`: one float64 call per history entry, bit-identical to 1.1 (entries are never stacked or split: with MKL and torch the bits of a row depend on how many rows share its call). `float32`: the stored float32 features are projected without the float64 copy, in cache-sized chunks within each entry (bounded memory, ~2x faster, see `docs/performance.md`); projections differ in the last bits, so a spawn choice can differ where frames are nearly tied. **Behaviour change when `float32`.** |
| `refit_heldout_every` | `1` | How often the held-out diagnostic fit of pca / tica runs (`refit_log.tsv` `score_heldout`; a second fit on the oldest ~80 % of the pool). `1`: every refit; `k`: the 1st refit and every k-th after it (refits 1, k+1, 2k+1, ...); `0`: never. `NA` where it did not run. deep-tica's held-out score comes free from its validation split and is always reported. Diagnostic only (not compared on resume). |
| `adaptive_model.lagtime` | `5` | Lag time for time-lagged CVs. |
| `adaptive_model.latent_dim` | `2` | CV dimensionality. |
| `adaptive_model.epochs` / `learning_rate` | `50` / `5e-4` | Training. |
| `adaptive_model.encoder_hidden_dims` / `decoder_hidden_dims` | `[256,128]` / `[128,256]` | Network width. |
| `adaptive_model.dropout_rate` | `0.1` | Dropout in the encoder/decoder. |
| `adaptive_model.tvae_beta` | `1.0` | **TVAE only.** Weight of the KL term in `loss = mse + beta * kld / n_features`. `1.0` is the standard VAE objective and the value all published Trails-MD results used; `< 1` favours reconstruction, `> 1` favours a smoother latent space. |
| `adaptive_model.spib_n_states` / `spib_beta` | `10` / `1e-3` | **SPIB only.** Number of initial states for the discrete label assignment, and the information-bottleneck weight. |
| `adaptive_model.spib_refine_rounds` | `5` | **SPIB only.** Maximum rounds of self-consistent relabelling: after each pass frames are relabelled by the current latent classifier and the model is refit, stopping early once the labels stop changing. `0` gives the single-pass behaviour of v1.0.0. |
| `adaptive_model.spib_refine_tol` | `0.01` | **SPIB only.** Refinement stops in the first round in which fewer than this fraction of frames change state label. |
| `adaptive_model.spib_refine_fix` | `false` | **SPIB only.** `false` (1.1): the converged round still refits once on its new labels before stopping. `true`: stop without that refit (one training fewer per converged fit; a different encoder, so opt-in). |
| `adaptive_model.spib_kmeans_threads` | `1` | **SPIB only.** Threads of the initial k-means. `1`: the 1.1 single-threaded deeptime k-means, unchanged. Above 1: scikit-learn's seeded k-means (`random_state` = run seed, one k-means++ start, at most 100 iterations) on that many threads: other initial labels than `1`, so another SPIB model, and not guaranteed bit-reproducible (its centres vary in the last bits from run to run). The process' thread counts are restored afterwards. **Behaviour change when > 1.** |
| `adaptive_model.tica_min_frames_per_feature` | `None` | **TICA only.** Delay the first TICA fit until the fit pool holds at least this many lagged pairs per feature (for TICA the option counts the time-lagged pairs at `lagtime` within segments, not frames, despite its name). Until then the map is a PCA of the same scaled features (logged as `TICA fit delayed ...`; `refit_log.tsv` shows `explained_variance_ratio_sum`), refitted every iteration; the first TICA fit happens at the first iteration that reaches the threshold, then refits follow `retrain_freq`. `None`: off (1.1 behaviour). |
| `adaptive_model.tica_var_cutoff` | `None` | **TICA only.** Regularised TICA: whiten on the leading eigen-directions of the instantaneous covariance C0 that hold this fraction (0, 1] of the feature variance (at least `latent_dim` of them), passed to deeptime as its C0 eigenvalue cutoff `epsilon`. This is not deeptime's own `var_cutoff`, which selects the output dimension and would override `latent_dim`. `None`: off (deeptime's default `epsilon = 1e-6`). |

### `refit_log.tsv`: one row per refit

Learned spaces write `<outdir>/refit_log.tsv`. Columns (1.2.0 appends the last
eight; a run resumed from a 1.1 log keeps the 1.1 layout):

| Column | Meaning |
| --- | --- |
| `iteration`, `n_frames`, `fit_seconds` | Refit iteration, frames in the fit pool, fit wall time. |
| `score_name`, `score` | pca (and tica's interim PCA): `explained_variance_ratio_sum`. Other methods: `vamp2_latent`, the VAMP-2 score (sum of squared singular values, no constant 1) of the latent on the training pairs at `lagtime`. |
| `loss_final`, `overlap_prev`, `grid_min`, `grid_max` | Last training-batch loss (iterative methods), mean canonical correlation with the previous map, bounds of the binned projection. |
| `n_features`, `frames_per_feature` | Input width of the fit (after feature selection) and `n_frames / n_features`. |
| `score_heldout` | The training score's counterpart on frames the model was not fitted on. pca / tica: a separate diagnostic model (own scaler, same estimator settings) fitted on the oldest segments holding ~80 % of the frames (split at the segment boundary nearest 80 %, never shuffled) and scored on the newest ones; tica by the VAMP-2 of its latent on the held-out segments, pca by the fraction of the held-out (mean-free) variance its components capture. NA with fewer than 2 segments. deep-tica: the trainer's own validation split (mlcolvar's random 20 % of the lagged pairs), the sum of the squared final-epoch validation eigenvalues. **Not comparable across methods:** deep-tica's held-out pairs are drawn at random from the same segments as its training pairs (close in time to training data), while pca/tica hold out the newest segments in time order, so a deep-tica `score_heldout` is not a forward-in-time test and must not be compared with tica's. tvae, vampnet, spib, random: NA (no validation split; no second fit is made). The diagnostic fit consumes no global RNG and does not touch the model used for spawning. |
| `n_states` | spib: states left after the self-consistent relabelling. NA otherwise. |
| `warm_started` | Deep methods: 1 if this fit continued from the previous weights (`warm_start`), else 0. NA for pca, tica, random. |
| `threads_torch`, `threads_omp`, `threads_mkl` | Head-process thread counts right after the fit: `torch.get_num_threads()`, and the smallest `num_threads` of the loaded OpenMP runtimes and MKL libraries (threadpoolctl). NA when the library is not loaded. |

Each refit also logs one WARNING line per problem, naming the refit, the method and
the run directory: an underdetermined fit (tica: lagged pairs `<= n_features`, counting the pairs at `lagtime` within the segments of the fit, printed with the frame count; pca: `n_frames <= n_features`);
`score > 5 x score_heldout`; spib `n_states <= 1`; a deep-tica top training
eigenvalue above 1.5 (outside the valid range of a time-lagged autocorrelation; the
training and validation eigenvalues are logged at INFO on every deep-tica refit);
thread counts that differ before and after the fit. Thread counts are also logged at
start-up. TRAILS-MD does not set `OMP_NUM_THREADS` or `MKL_NUM_THREADS` for the head
process: they come from the environment the run is started in. The only thread
variable it sets is `OMP_NUM_THREADS` for a head-node walker under
`execution.head_process_cores`.

## `execution`

Where walkers run (workstation vs HPC). See [Execution](execution.md).

| Key | Default | Description |
| --- | --- | --- |
| `backend` | `local` | `local` \| `slurm` \| `pbs`. |
| `persistent_workers` | `false` | **Local backend:** keep worker processes and warm OpenMM `Context`s alive across iterations instead of rebuilding each walker. Large speed-up for short segments (OpenMM only). |
| `head_process_cores` | `None` | **GROMACS only.** CPU list such as `"0-1"`. While walkers run, the head process (all threads) and what it starts (walker pool, grompp, srun clients) are pinned to these cores; a walker's `mdrun` on the head node runs on its own cores minus these, with `-ntomp`, `-pinoffset`/`-pinstride` (under `-pin on`) and `OMP_NUM_THREADS` adjusted. The head gets its full CPU set back for the analysis. `None`: no affinity change, `mdrun` command line as in 1.1; a `TRAILS_MD_HEAD_*` variable inherited from the environment is removed before MD (one WARNING), so only this setting decides whether `mdrun` goes through the head-cores wrapper. Every iteration logs what the head node did during MD (`Head node ...`: head affinity and threads, head-node walker cores, busiest other processes; INFO on the first iteration, when a non-walker process was busy, and when a head-node walker used less than 0.9 of the cores it was given (min of its threads and its CPU set); DEBUG otherwise). |
| `partition` / `account` / `walltime` | `None` / `None` / `01:00:00` | Scheduler resources. |
| `cpus_per_task` / `gpus_per_task` / `memory` | `1` / `0` / `None` | Per-walker resources. |
| `gres` | `None` | SLURM `--gres` per array element (e.g. `gpu:1`). Use with `gpus_per_task: 0` on sites whose GPU partition requires `--gres`/`--gpus` and rejects `--gpus-per-task`. |
| `max_retries` | `1` | Resubmit failed walkers up to N times. |
| `submit_retry_limit` / `submit_retry_interval` | `20` / `15` | Retries + backoff (s) for *transient* submit rejections (per-user QOS/association submit-job caps, scheduler rate limits); permanent errors still fail fast. |
| `poll_interval` / `submit_timeout` | `30` / `60` | Polling / command timeouts (s). |
| `max_in_flight` | `None` | Cap concurrent array elements (SLURM `%N`); set for large batches. |
| `max_array_size` | `None` | Split batches larger than this into sub-arrays (beat SLURM `MaxArraySize` / PBS `max_array_size`). |
| `wait_timeout` | `None` | Ceiling (s) on waiting for one array job before cancel; `None` derives from `walltime`. |
| `marker_grace` | `30` | Seconds to keep re-checking result markers after the job leaves the queue (shared-FS lag). |
| `module_loads` / `extra_directives` | `[]` / `[]` | `module load` lines / raw scheduler directives. |

See [Execution](execution.md) and [HPC scaling](hpc_scaling.md) for scaling and
fault-tolerance guidance.

## Top-level

| Key | Default | Description |
| --- | --- | --- |
| `outdir` | `runs/sampler_output` | Output directory. |
| `random_seed` | `42` | Global seed. |
| `checkpoint_freq` | `1` | Checkpoint every N iterations. Iteration 0 is always checkpointed. With `checkpoint_freq >= 1` the last completed iteration is also checkpointed when the run ends; with `0` only iteration 0 is (periodic and final checkpoints are disabled; logged loudly at startup). |
| `checkpoint_keep` | `None` | Keep only the newest N checkpoints (`None`: all). The history delta of a pruned checkpoint is moved (renamed, not rewritten) to `checkpoints/history_archive/delta_<k>.pkl`, where the newer checkpoints read it; no kept file is rewritten. A pruned directory is renamed before it is deleted, so a kill never leaves a half-deleted `iter_N`. An unchanged model is a hard link to the previous checkpoint's file: copy or back up `checkpoints/` with hard links preserved (`cp -a`, `rsync -aH`), or the model is stored once per checkpoint. The head process keeps the previous model's pickle in memory for this comparison (about 0.7 GB for a TICA model on 5,671 features). After a 1.2 run has pruned (checkpoint format 3, `history_archive/`), TRAILS-MD 1.1 cannot resume the directory. |
| `strict_resume` | `false` | On `--resume`, the settings saved in the checkpoint are compared key by key (dotted paths) with this config. `false`: one WARNING lists every changed setting and the run continues with the new values; `true`: the resume is refused. Not compared: `outdir`, `strict_resume`, `checkpoint_freq`, `checkpoint_keep`, `execution.*`, `spawning.convergence_patience`, `msm.convergence_criteria`, `msm.convergence_mode`, `msm.convergence_patience` (`trails_md.core.RESUME_IGNORED_SETTINGS`). A checkpoint written before 1.2.0 holds no settings: a WARNING says they cannot be compared. Known issue: the whole saved settings are compared, so a later release that adds a config key reports it as changed (`<unset> -> default`) and, with `true`, refuses to resume a 1.2.0 checkpoint; resume with the release that wrote the run, or use `false`. The default is `trails_md.config.STRICT_RESUME_DEFAULT`. |
| `min_success_fraction` | `1.0` | Fraction of walkers that must succeed to proceed; `< 1.0` tolerates transient failures (see [Execution](execution.md)). |
| `save_features` | `true` | Write the extracted input features (`features.npz`) per iteration. |
| `system.initial_trajectory` | `None` | Seed the sampling history from an existing trajectory instead of the single input structure. |
| `adaptive_angle_encoding` | `raw` | `raw` or `sincos`. Use `sincos` for periodicity-safe dihedral (`phi_psi`) features — strongly recommended whenever an angle can cross ±π. |
| `adaptive_feature_pbc` | `whole` | `whole` or `legacy`. `whole`: the feature selection (and, for the internal Rg/RMSD space, the protein) is made whole per frame by chaining consecutive selected atoms, then true intramolecular distances / fits are computed; a frame whose consecutive selected atoms are more than a quarter of the shortest box height apart raises instead of returning wrong numbers. `legacy`: the pre-fix minimum-image distances (and raw-frame fit, Rg, RMSD), bit-for-bit; these fold every pair farther apart than half a box edge onto a periodic copy, so use it only to reproduce old runs. Written to `output.log` and the checkpoint; a resume with a different value is refused. |
| `adaptive_feature_pbc_link_fraction` | `0.25` | Float, `0 < f <= 0.5`. With `adaptive_feature_pbc: whole`, consecutive selected atoms (index order) must be closer than `f` x the shortest box height, else the run stops with an error naming the atoms, the link, the bound and this key. 0.25 detects nearly every true link that would alias to a periodic image (an undetected one needs length >= 3/4 of a height); a larger value (up to 0.5) accepts sparser or multi-chain selections (e.g. every 4th residue, 13 A links, in a 40 A box needs `>= 0.33`) but widens the band of aliasing links that go undetected. Checked on the start structure before any MD starts, written to `output.log` and the checkpoint, and enforced on resume. |
| `structure_monitor` | `true` | Per-iteration structure monitor, log only. For every new frame, on the heavy atoms of the monitored molecule made whole: the minimum distance to its own periodic images (exact in rectangular, dodecahedron, octahedron and general triclinic cells), the radius of gyration and the largest consecutive C-alpha gap. Writes `iter_<n>/structure_monitor.npz` and the `output.log` columns `min_image_A_min` (exact minimum over the iteration's frames) and `frac_image_contact` (contact frames / judged frames, `NA` without a cut-off or a judged frame; judged frames exclude frames that cannot be made whole and, for GROMACS from iteration 1 on, each segment's frame 0, which repeats the frame the walker restarted from; `iter_<n>/structure_monitor.npz` stores the `judged` mask); warns on image contact, frames that cannot be made whole and C-alpha gaps larger than at the start. At start-up it warns when the box's minimum image distance is smaller than the start structure's heavy-atom span plus the cut-off; the box is `conf_file`'s (read on the trajectory topology; both boxes are logged when the topology carries a different one). Uses the frames the feature extraction reads; never changes what a run samples. An error inside the monitor marks that iteration's monitor failed (columns `NA`, one WARNING naming the exception type) and never stops the feature extraction. |
| `structure_monitor_selection` | `None` | Atoms the monitor uses (made whole by chaining them in index order: one molecule). `None`: heavy atoms of `protein` (hydrogens by element, else by name), or of the feature selection if the system has no protein. A selection that cannot be made whole on the start structure disables the monitor with a warning. |
| `image_contact_cutoff_nm` | `None` | Cut-off (nm) defining an image contact. `None`: `max(rcoulomb, rvdw)` of the GROMACS mdp (`system.system_file`, or the built-in mdp: 1.0 nm); an mdp that sets neither key runs at the GROMACS default, 1.0 nm, which is then used (INFO). An mdp that cannot be read leaves the cut-off unknown (WARNING; `exclude_image_contact_from_spawning` then refuses, naming the read error). Other engines have no mdp: set it, or contacts are not judged (`frac_image_contact` = `NA`; distances are still logged). |
| `exclude_image_contact_from_spawning` | `false` | Behaviour change, off by default. Frames closer to their own image than the cut-off are never chosen as spawn targets; they still count for the bin populations. Requires `structure_monitor: true`, `spawn_scheme: density` and a known cut-off (refused at start-up otherwise). Frames without an image-distance record (e.g. iterations run by 1.1, a failed monitor, frames that could not be made whole) are not excluded; a WARNING counts them. |
| `n_bins` / `min_values` / `max_values` | `[30,30]` / — / — | Binning for coverage / fixed-space bounds. |

!!! tip "GROMACS grompp strictness"
    `engine.gromacs_grompp_maxwarn` (default `0`, strict) controls how many
    grompp warnings are tolerated. grompp warnings often flag real problems (net
    charge, atom/molecule-name or coordinate/topology mismatches); raise it only
    after vetting the warnings.
