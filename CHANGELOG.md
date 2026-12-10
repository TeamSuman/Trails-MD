# Changelog

All notable changes to Trails-MD are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- **`history_window` now applies to every spawner's pool.** FPS, LOF, Voronoi, MSM
  and WE built their candidate pool from the full cumulative history, so with
  `history_window` set their spawn indices pointed at different frames (or beyond
  the pool) from the windowed pool `core.py` maps them through. They now use the
  same `pooled_history_iterations` window.
- **RiteWeight no longer lets frontier-only clusters absorb the stationary
  distribution.** The transition matrix is built on the largest strongly connected
  set of clusters that have outgoing starts (`_largest_connected_set`). Transitions
  leaving the set are dropped (as in deeptime/PyEMMA), which biases stationary weight
  down for clusters that leak more out of the set; segments starting outside it keep
  their previous weight. New `RiteWeightResult.in_core_fraction` reports how often
  each segment's start was in the set, and `outside="zero"` optionally gives such
  segments zero weight per iteration instead.
- **WE no longer runs the spawner on the `initial_trajectory`.** That call froze
  `basis_cv` from a bogus "endpoint", booked a flux for the initial frames and
  overwrote the walker weights. WE now starts from evenly spaced frames.
  Fixed-seed WE runs that use `initial_trajectory` therefore start from different
  frames than before and the WE RNG stream shifts (the spawner RNG is no longer
  consumed at start-up), so results are not reproducible against earlier versions.
  **WE checkpoints written before this fix carry a corrupted `basis_cv`, `weights`
  and `flux_history` and must be restarted, not resumed.** (The spawner state has no
  version field, so a resume does not warn.)

## [1.2.0] — 2026-11-30

### Fixed

- **An unreadable `history_chain.json` no longer drops the archived history.** With
  pruning (`checkpoint_keep`), the deltas of pruned checkpoints live in
  `checkpoints/history_archive/`, and a checkpoint's chain file says which of them
  it needs. A chain file that could not be parsed (empty or truncated, e.g. after a
  node crash) was read as an empty chain, and every archived delta was silently left
  out of the restored history (keep 2, checkpoints every 5 to iteration 20: 10 of 21
  history entries). The restore now stops with a RuntimeError naming the file; with
  `--ignore-missing-history` it logs an ERROR and merges every archived delta up to
  the checkpoint.
- **Checkpoint durability.** `history_chain.json` and the completion marker
  (`format_version`) are now fsynced before their rename, like the data files, and
  the checkpoint directory is fsynced before the marker is renamed in and after it
  (two directory fsyncs per checkpoint), so a node power loss or file-system client
  failure cannot leave a checkpoint that looks complete while a rename inside it was
  lost.
- **A rewritten checkpoint never looks complete while it is being rewritten.** A
  save into an existing `iter_N` (a run resumed from an older checkpoint reaching N
  again) left its old completion marker in place while every file was replaced, so a
  kill during the rewrite left a mix of two runs that `--resume latest` accepted. The
  marker is now removed (and the removal fsynced) before anything is rewritten; such
  a kill leaves an incomplete checkpoint, which is never resumed from.
- **The structure monitor's start-up can no longer stop a run.** Only the known
  failures (unreadable topology, empty selection, selection not whole) were caught;
  any other error at start-up (e.g. a degenerate box in the box-adequacy check)
  raised, at every process start, so a resume failed until `structure_monitor: false`
  was set. Now any start-up error disables the monitor with a WARNING; the monitor
  columns are NA.
- **`trails-md-log --append` after a torn last row.** A last line without its
  newline (a kill during an append) had the first appended row glued onto it, and
  the core's resume truncation accepted the glued row (more fields than the header,
  first field a digit). The tool now copies the fragment to
  `output.log.torn_<UTC time>` and cuts it off before appending (one WARNING), and
  the resume truncation drops any data row whose field count differs from the
  header's, as torn.
- **Whole-molecule start-up check marked done only after it passed.** 1.1 set the
  "checked" flag before running the check, so a check that raised once was skipped on
  any later call in the same process. A start structure that cannot be read or holds
  no coordinates now logs a WARNING naming what was tried instead of skipping the
  check silently.
- **A change of the selected feature type refits at once.** With
  `feature_selection.candidate_feature_types`, 1.1 could switch the feature type at a
  ranking iteration without a refit: the map trained on the old type then projected
  the new type (a width error, or silent garbage at equal width) and `feature_memory`
  stacked both types. Now the switch forces a refit in the same iteration on cleared
  memory; history entries are tagged with their feature type, entries of another type
  leave the spawning pool with a WARNING (kept, and re-projected if their type is
  selected again) and the refit's `overlap_prev` is NA. The model records the inputs
  it was fitted on (feature type, selected columns, width) and `project` /
  `state_probabilities` raise a `ValueError` naming both when asked to map other
  inputs. With feature-type selection on, a frame-count mismatch now raises the
  informative "trajectories hold N frames ... but M feature rows" error instead of
  the generic segment error. Runs with a fixed feature type are unchanged.
- **Warm-start signature includes `vampnet_n_states` and the dropout rate.** A change
  of either no longer continues the old network (the MaxEnt state network kept its
  old output width). A signature pickled by 1.1 still matches when nothing changed.
- **History entries without matching frame records are dropped, not sliced.** For
  MSM trajectories and the feature memory rebuilt on restore, an entry without
  per-walker frame records (or with a record count that does not match its rows) is
  dropped with one WARNING per entry instead of being cut every `step//stride`
  frames, which stitched walkers together whenever the real frame count differed.
  Entries written by 1.1 carry matching records (checked on campaign checkpoints).
- **A resumed run now continues exactly as the uninterrupted run.** 1.1 did not
  checkpoint the pruned feature memory: a restore rebuilt it from the whole history
  and re-pruned it in one draw, so after pruning (more history iterations than
  `max_adaptive_memory_frames` allows) it held other iterations than the live run
  (golden record, restore at 6: [71, 71, 71, 71, 71] frames instead of
  [71, 71, 50, 71, 71]), and the refit and spawns after the resume differed. It also
  rebuilt the memory as float64 where the live run keeps float32, so every refit
  after a resume differed in the 6th-9th digit (VAMPNet grid bounds in the 3rd). The
  checkpoint now holds the kept history iterations and their per-walker frame counts
  (`sampler_state["feature_memory_iterations"]`, `["feature_segment_lengths"]`); the
  restore takes exactly those entries, in their stored dtype, without re-pruning.
  A 1.1 checkpoint is rebuilt as before (float32 kept) with one WARNING
  `resume from pre-1.2 checkpoint: feature memory rebuilt; not bit-equivalent`. Only
  the resumed rows of the golden record were regenerated (`tools/record_golden.py
  --update-resumed`); they now equal the uninterrupted rows.
- **Failure count across a resume.** `n_failed` continues from the count saved in
  the checkpoint instead of re-reading `output.log` (a log holding an iteration
  twice, as an older version's resume left it, was counted twice); a 1.1 checkpoint
  re-reads the log counting each iteration once. A segment that OpenMM (non-strict)
  recovered by a minimised restart now counts in `n_failed`: the engine leaves
  `<trajectory>.recovered` and the core logs a WARNING naming the walkers
  (`failed_walkers` still counts walkers that failed).
- **Checkpoint pruning never leaves a half-deleted checkpoint.** A pruned
  `checkpoints/iter_N` is renamed to `.pruning_iter_N` before it is deleted; a kill
  during the deletion leaves only the hidden directory, which the next prune removes.
- **Outdir guard.** A fresh run also refuses an outdir holding a checkpoint or a
  logged `output.log` row (1.1 looked only for `iter_*` directories). `trails-md
  --check` no longer writes into the outdir (1.1 created the outdir, an
  `output.log` header and `checkpoints/`).
- **Torn `output.log` row.** On resume, a last row without its newline (or a row
  with fewer fields than the header) is dropped with a WARNING; 1.1 kept a torn
  `1` of `12` as a row of iteration 1. 1.1 logs and logs with the 1.2 monitor
  columns are both handled (the row width is the file's own header's).
- **Restore keeps the projection of a history entry saved without features** (older
  checkpoints): it cannot be re-projected and keeps its stored projection with a
  WARNING, instead of leaving the spawning pool.
- **GROMACS quarantine also when the segment raises.** A failed walker's scratch
  files are moved to `iter_<k>/failed_walker_<i>/` in a `finally`, so also when
  `_run_production` raises (1.1 quarantined only on a `False` return; the exception
  still propagates). The glob now also takes GROMACS backups of the walker's files
  (`#_run_<i>.tpr.1#`, ...); `_mdout_<i>.mdp` was already taken (grompp is given
  `-po`, so no bare `mdout.mdp` is written).
- **`refit_index` of `refit_<k>_saliency.npz`** is the 1-based number of the refit,
  i.e. its row in `refit_log.tsv`. 1.1 wrote the map version, which stays at 1 for
  `space_mode: random` (its later refits leave the fixed map unchanged); for the
  other methods the value is unchanged.
- **Short-segment warning once.** "Dropped N of M segment(s) shorter than lagtime +
  1" is a WARNING at the model's first fit that drops segments and DEBUG afterwards
  (1.1 repeated it at every refit; the flag is pickled with the model, so a resume
  does not warn again).
- **mdrun thread-count fallback logged.** With `gromacs_mdrun_ntomp` unset, the
  `-ntomp` taken from `OMP_NUM_THREADS` or `SLURM_CPUS_PER_TASK` is logged as a
  WARNING naming the value and the variable, once per run start, in the run header
  (the head resolves the environment its local-backend walkers inherit); each
  walker logs the value it uses at DEBUG, so non-persistent workers do not repeat
  the WARNING per walker and iteration. Unchanged value and `mdrun` command line.
- **Structure monitor robustness.** An exception inside the monitor's per-frame work
  (it runs inside the feature extractor's frame loops) no longer propagates: that
  iteration's monitor is marked failed (columns NA, one WARNING naming the exception
  type) and the feature extraction goes on. `frac_image_contact` now counts only
  judged frames, in numerator and denominator: frames that could not be made whole
  are no longer counted as "not in contact", and for GROMACS from iteration 1 on each
  segment's frame 0 (the t=0 frame, a repeat of the frame the walker restarted from)
  is not judged; iteration 0's start frames are. The start-up box-adequacy check uses
  `conf_file`'s box (read on the trajectory topology) instead of the trajectory
  topology's own, which can be a stale tleap box, and logs both when they differ.
  Under `exclude_image_contact_from_spawning`, not-whole frames are counted in the
  "no image-distance record" WARNING and, like other frames without a record, are
  not excluded. An unreadable mdp is reported as unreadable (1.1 then said "neither
  rcoulomb nor rvdw was found").
- **Image-contact cut-off of an mdp without `rcoulomb` and `rvdw`.** With
  `image_contact_cutoff_nm` unset, an mdp that sets neither key now gives the
  GROMACS default cut-off, 1.0 nm (`GROMACS_DEFAULT_CUTOFF_NM`, one INFO line),
  which is what such a run uses; 1.1 left the cut-off unknown (`frac_image_contact`
  NA, and `exclude_image_contact_from_spawning` refused to start).
- **The head-cores wrapper is chosen by the config only.** With
  `execution.head_process_cores` unset, a `TRAILS_MD_HEAD_*` variable inherited from
  the environment is removed before MD (one WARNING), so the setting alone decides
  whether `mdrun` goes through the head-cores wrapper (it used to be the variable).
- **The head-node probe cannot stall an iteration.** Its `/proc/<pid>/cmdline` read
  (blocked by a `gmx` in D state) runs in one reusable reader thread and is given up
  after 0.5 s; `stop()` waits at most 1 s, and no new sampler starts while the
  previous one is still alive, so at most one thread is ever left blocked.
- **`tools/compact_run.py`.**
  - Small systems: the per-frame checksum no longer reads the XTC precision of
    selections of at most 9 atoms (XTC stores them uncompressed with no precision;
    the value read back was undefined, so verification failed and coordinates were
    not checksummed). Above 9 atoms the checksum is unchanged, so existing
    manifests verify (checked on two compacted pilot runs).
  - When `compact/VERIFIED` exists, `manifest.json` must match its
    `manifest_sha256`; otherwise every invocation refuses (exit 1) and VERIFIED is
    kept.
  - A `--delete` refused for an unsafe target (symlink, path outside the run)
    keeps VERIFIED: it says nothing against the verified compact copy.
  - `--delete` when an earlier `--delete` already removed everything exits 0 and
    says "nothing left to delete", also when an iteration directory without an
    `output.log` row is present (it used to print a misleading refusal); it then
    prunes no checkpoint.
  - A run with a failed walker whose partial trajectory stayed in `iter_k/` (OpenMM:
    a recovery attempt that fails again) compacts: the checkpoint history's
    `trajectories` name the segments the core kept; the other file is left
    untouched. Without that record the iteration is refused, as before.

### Performance

- **Walker processes no longer import the ML stack.** Each spawned walker seeded
  `random`, `numpy` and, through `SeedManager.set_seed()`, torch and Lightning, so 16
  concurrent workers each imported torch from the Lustre-hosted env before the first
  mdrun started (35-47 s per iteration with cold caches in the AdK segment pilot,
  against 6.5 s for the whole launch early in the run). Walkers now seed
  Python and NumPy only (`set_seed(torch=False)`; the values are unchanged, so the
  golden record holds). Torch is seeded in a walker only if the engine sets
  `needs_torch = True`; none of the shipped engines (GROMACS, Amber, OpenMM) does. The
  core process still seeds torch as before. An engine whose walkers need torch (a
  custom engine driving a torch model inside the walker) sets the class attribute
  `needs_torch = True`; see `docs/api.md`. Measured on compute nodes with 16 spawn
  workers running the walker prelude: 1.1 code 52.7 s import+seed on a fresh node
  and 4.8 s when repeated back to back; this code 0.10-0.13 s fresh (two other
  nodes) and 0.011 s repeated, no torch in any worker. The fresh-node numbers are not
  strictly like for like: before and after ran on different nodes, which had not
  been re-chilled, so the cold-cache share of the saving is not isolated.

- **Trajectory lengths are kept for the whole run.** Mapping a spawn index to its
  frame needs the length of every pooled trajectory. 1.1 rebuilt the length cache
  every iteration, so each spawn step re-opened every history file: O(N²) over a run,
  ~300 s per iteration by iteration 560 of the AdK 100 ps pilot. The core now holds
  one `path -> (frames, size, mtime)` table for the run, passes it to every
  `FeatureExtractor` and saves it in the checkpoint (`sampler_state["traj_lengths"]`;
  a 1.1 checkpoint without it starts empty and fills on first use). An entry is used
  only while the file's size and mtime are unchanged, so a file rewritten after it
  was cached is read again. Measured on a compute node by
  replaying the spawn step of iteration 624 over a copy of the compacted tica_seg100
  history (10,000 protein-only files, 210,000 frames): 1.1 code 52.8–53.6 s per
  spawn step (5.3 ms per file; 69.8 s on the first pass, which also wrote the offset
  files); 1.2.0 0.18–0.19 s with the iteration's 16 new files unread (~290×); 7.6 s
  for the first pass on an empty table (a resume from a 1.1 checkpoint). The
  extracted start structures are identical (sha256). Production files cost more per
  open (30–80 ms in the pilot, larger solvated files under shared Lustre load), so
  the absolute saving there is larger than in this replay.
- **No MDAnalysis offset or lock files beside trajectories.** MDAnalysis 2.x writes a
  hidden `.<name>_offsets.npz` and rewrites `.<name>_offsets.lock` twice on every
  XTC/TRR open; with the history sweep that was ~9,000 opens per iteration, each
  taking the lock twice, on the shared metadata server. Trajectories are now read with the offsets kept in
  memory (a reader subclass passed as MDAnalysis' documented `format=` reader class;
  frame counts via the XDR file without the offset cache; as in 1.1, a file whose
  first two frames cannot be decoded raises instead of reporting a length). Files
  written by 1.1 runs
  are ignored, not deleted. In the replay above, the 1.2.0 passes wrote or touched
  none of the 19,998 sidecar files (count and newest mtime unchanged).
- **Smaller, cheaper checkpoints.** Measured on the AdK pilot
  (`tica_seg100`, iteration 624: 5,671 distance features): a checkpoint was the
  693 MB TICA model plus a 31 MB history delta. The model is not reachable twice
  within one checkpoint (no duplicated array); it was rewritten unchanged at every
  checkpoint between refits, and pruning rewrote the oldest kept delta to the full
  history (4.76 GB, 6.1 s on node-local disk). Now: (1) a model whose pickle is
  byte-identical to the previous checkpoint's is a hard link to that file (one
  serialisation plus a 0.1 s byte comparison; a new model is written as before);
  (2) pruning moves the deltas of the deleted checkpoints, unchanged, to
  `checkpoints/history_archive/` and rewrites no kept file (6.09 s to 0.09 s for the
  pilot set); (3) the scaler is pickled once, inside the model (`scaler.pkl` holds
  a marker; `load` returns the model's own scaler object); (4) no `model.pt` for
  neural CVs (a copy of the encoder weights already in `space_model.pkl`). On
  Lustre, a checkpoint without a refit writes 31 MB instead of 724 MB (0.72 s to
  0.58 s); one after a refit takes 0.98 s instead of 0.73 s (the serialisation is
  no longer streamed). Checkpoint format 3; 1.1.x (format 2) directories resume,
  and are pruned the same way. Sampling is unchanged (golden record). Notes: the
  head process keeps the previous model's pickle in memory for the byte comparison
  (about 0.7 GB for the AdK TICA model); a backup or copy of `checkpoints/` must
  preserve hard links (`cp -a`, `rsync -H`), or the model is stored once per
  checkpoint again; and once a 1.2 run has pruned (format 3, `history_archive/`),
  TRAILS-MD 1.1 can no longer resume that directory.

- **Deep refits fetch each batch at once.** TVAE, VAMPNet and the MaxEnt
  state network were fed by a DataLoader that converted one numpy row per sample and
  stacked them (`torch.stack`, `as_tensor` and deeptime's per-item indexing were
  about half of a TVAE fit and two thirds of a MaxEnt fit at the 50k cap). The same
  sampler (same RNG draws, same batches) now gets each batch with one
  `index_select`: the fitted networks are bit-identical (test and golden record).
  AdK, 48,480 x 5,671 features, arm settings, same node: TVAE fit 96.9 s to 39.9 s,
  MaxEnt fit 141.2 s to 29.2 s (state network 69.9 s to 14.2 s), identical final
  losses and projections; profile in `docs/performance.md`. Costs an extra copy of
  the time-lagged pairs during the fit (about 2.2 GB at that size); MaxEnt holds two
  such copies, one per network (about 4.3 GB at that size).
- **History re-projection.** Stacking or splitting history entries cannot
  be made exact: with MKL and torch the bits of a frame's projection depend on how
  many frames share the call (measured for pca, tica, tvae, vampnet, deep-tica and
  spib), so the default path stays one float64 call per entry (memory bounded by one
  iteration's frames). The opt-in `projection_dtype: float32` (Behaviour) projects
  the stored float32 features in 4 MiB chunks within each entry: at 200k frames x
  5,671 features, tica 14.6 s to 5.0 s, pca 9.1 s to 2.9 s, tvae 7.6 s to 3.5 s,
  vampnet 7.0 s to 3.3 s; numpy peak 283 MiB to 19 MiB (tica).

### Added

- **Per-phase timing in `output.log`.** Seven columns after
  `frac_image_contact`: `launch_s`, `md_s`, `extract_s`, `project_s`, `fit_s`,
  `spawn_s`, `checkpoint_s`. In each row the first six sum to `total_s`
  (`launch_s + md_s = runner_s`, the other four `= analysis_s`). `checkpoint_s`
  of row k is the span between iteration k-1's analysis end and iteration k's
  runner start (iteration k-1's checkpoint save and prune and the bookkeeping
  around it), outside `total_s` as before; it lags one row because a row is
  written before its checkpoint, and is `NA` on the first row a process writes.
  `launch_s` ends when the first walker enters its engine's production call
  (each walker writes `iter_<k>/.md_start_<i>`, read and removed by the core), so
  GROMACS' `grompp` counts in `md_s`. `checkpoint_s` also holds the previous
  iteration's post-analysis bookkeeping (occupancy, convergence, its `output.log`
  row, the banner). Boundaries: `docs/performance.md`, "Per-phase timing in
  output.log". A log
  started by 1.1 keeps its columns on resume.
- **Node preflight before any MD in a multi-node run.** When
  `gromacs_mdrun_launcher` starts with `srun`, the backend is `local` and the SLURM
  allocation has two or more nodes, every node is checked first (fresh runs and
  resumes): one `srun --nodes=1 --ntasks=1 -w <node>` step per node, in parallel,
  each limited to 60 s, creates and removes a temporary file in the outdir and
  resolves `gromacs_executable` and the launcher's node-side wrapper (its last
  element, when a path). A failure stops the run before any MD with one message
  naming each failed node and check (outdir, executable, no answer, srun). Single-node
  and local runs, scheduler backends and other engines skip it.
- **Run header and `provenance.json`.** Every start logs the version, the real
  import path, a sha1 of `trails_md/**/*.py` (equal to the campaign launcher's
  `find ... | sha1sum`), the git commit and dirty flag when git is available (null
  otherwise), the thread environment and, for GROMACS, the `-ntomp` used and its
  source; the record is appended to `<outdir>/provenance.json` (one per start,
  atomic, earlier records never rewritten).
- **`strict_resume`** (default `false`, `trails_md.config.STRICT_RESUME_DEFAULT`). On
  `--resume` the settings saved in the checkpoint (new in 1.2.0) are compared key by
  key, nested keys by dotted path; one WARNING lists every changed setting
  (`key: old -> new`). With `true` the resume is refused. Keys that may legitimately
  change at a resume are not compared: `outdir`, `strict_resume`, `checkpoint_freq`,
  `checkpoint_keep`, `execution.*` and the stop criteria
  (`spawning.convergence_patience`, `msm.convergence_*`).
- **Per-iteration structure monitor** (`structure_monitor`, default on, log only). For
  every new frame, on the protein's heavy atoms made whole: the minimum distance to
  the protein's own periodic images, the radius of gyration and the largest
  consecutive C-alpha gap. The image distance is exact in any reduced cell
  (rectangular, GROMACS dodecahedron and truncated octahedron, general triclinic):
  every lattice translation that can matter is enumerated and pruned by a projection
  bound, not only the 26 neighbours; no MDAnalysis neighbour search is used (its
  `nsgrid`/`pkdtree` miss pairs in triclinic boxes in 2.10). The monitor sees the
  frames the feature extraction already reads. New `output.log` columns
  `min_image_A_min` (exact minimum over the iteration) and `frac_image_contact`
  (fraction of frames closer than the cut-off), appended at the end (a resumed 1.1
  log keeps its layout); per-frame values in `iter_<n>/structure_monitor.npz`;
  warnings for image contact, frames that cannot be made whole and C-alpha gaps
  larger than at the start. Cut-off: `image_contact_cutoff_nm`, or max(rcoulomb,
  rvdw) of the GROMACS mdp. Selection: `structure_monitor_selection`.
- **Head-node core logging and optional head pinning** (`execution.head_process_cores`,
  default `None`: no affinity call, `mdrun` command line as in 1.1). Every iteration
  logs one `Head node ...` line on what the head node did during MD: the head
  process' affinity, threads and CPU used, the cores and CPU use of this job's
  `gmx mdrun` processes there, and the busiest other processes over a 10 s window
  (INFO on the first iteration and when a non-walker process used >= 0.25 core,
  DEBUG otherwise; reads `/proc` only). With a CPU list such as `"0-1"` (GROMACS
  only), the head process and everything it starts (walker pool, grompp, srun
  clients) are pinned to those cores while walkers run, and a head-node walker's
  `mdrun` runs on its own cores minus those, through a stdlib-only wrapper that
  adjusts `-ntomp`, `-pinoffset`/`-pinstride` and `OMP_NUM_THREADS`; the analysis
  gets the full CPU set back. Measured on the rebuilt AdK open system (96,273 atoms,
  2 nodes x 2 walkers x 24 threads, 100 ps segments, tica, 60 iterations): **the
  head-node slowdown seen in the AdK segment pilot (one head-node walker's mdrun
  from 61-63 s to 92-96 s, +41 %, after about iteration 200 of an 8-node, 16-walker
  run) did not appear.** Without pinning, head-node walkers averaged
  148.6 s of mdrun wall time against 151.2 s on the other node (slowest head /
  slowest other 0.979 on average, 0.987 at most); the head process used 0.00 cores
  during MD in all 60 iterations and no other process reached 0.02 core in any probe
  window. With `"0-1"` the head-node walker on cores 2-23 ran 22 threads; head-node
  walkers averaged 151.6 s against 149.7 s (ratio 1.022, up to 1.068). No slowdown
  was reproduced at 2 nodes x 2 walkers x 60 iterations, so pinning fixes nothing
  that this scale shows; its cost is not isolated (the two halves of a node differ
  by about 5 % in either direction). The process behind the pilot's slowdown remains unidentified; the
  per-iteration line is there to name it if it returns at production length.
- **Start-up box-adequacy warning.** Before any MD, a WARNING when the box's minimum
  image distance is smaller than the start structure's heavy-atom span plus the
  cut-off; the numbers are logged at INFO either way.
- **Triclinic audit tests** (`tests/test_triclinic.py`, from an audit of AdK in triclinic boxes):
  whole-making, pairwise distances, spawn-frame box round trip and compaction in
  dodecahedron and octahedron cells. The whole-making docstring now states that in a
  rhombic dodecahedron of image distance D the link bound is 0.25 x D/sqrt(2).
- **Model-health columns and warnings in `refit_log.tsv`.** Each refit row now ends
  with `n_features`, `frames_per_feature`, `score_heldout`, `n_states`,
  `warm_started`, `threads_torch`, `threads_omp` and `threads_mkl` (a resumed 1.1
  log keeps its 1.1 layout; meanings per method in `docs/configuration.md`).
  `score_heldout` for pca/tica comes from a separate diagnostic fit on the oldest
  ~80 % of the segments, scored on the newest ones; for deep-tica it is the
  trainer's own validation split (mlcolvar's random split of the lagged pairs, not
  a forward-in-time hold-out, so not comparable with tica's); NA for the other
  methods. One WARNING line per
  refit and problem: an underdetermined fit (tica: lagged pairs <= features; pca: frames <= features), a train/held-out score
  ratio above 5, SPIB collapsed to <= 1 state, a deep-tica top training eigenvalue
  above 1.5 (train and validation eigenvalues are logged at INFO on every deep-tica
  refit), and thread counts changed by the fit. Head-process thread counts are also
  logged at start-up. The model used for projection and spawning, and every RNG
  stream, are unchanged (the diagnostic fit runs with the global RNG states saved
  and restored); the golden record holds.
- **Head-node line also INFO when a head-node walker is starved**, i.e. uses less
  than 0.9 of the cores it was given (min of its threads and its CPU set) in the
  probe window; healthy walkers in the head-pinning measurements above used 0.995.

- **`refit_heldout_every`** (default `1`: every refit, as before). The held-out
  diagnostic fit of pca / tica (`score_heldout`) costs about one more fit per refit
  (+2.8 s against a 3.0 s fit, measured at 50k frames x 1,598 features: ~47 min
  over 1,000 refits; not measured at the 5,671 features of the AdK campaign). `k` runs
  it on the 1st refit and every k-th after it, `0` never; `NA` where it did not run.
  Diagnostic only: sampling is unchanged and the key is not compared on resume.
- **`adaptive_model.spib_kmeans_threads`** (default `1`). See Behaviour.
- **`projection_dtype`** (default `float64`). See Behaviour.
- **Fit-pool cap test** (`test_fit_pool_cap_applied`): for TVAE and MaxEnt the frames
  given to each refit grow to `max_adaptive_memory_frames` and stay there while the
  history grows past it; `refit_log.tsv` `n_frames` records them.

### Behaviour

- **`--resume N` with N older than the newest complete checkpoint moves the newer
  checkpoints aside.** After restoring N, `trails-md` moves every `checkpoints/iter_M`
  with M > N (complete or not) into `checkpoints/abandoned_<UTC time>/` under the run
  lock, before the resumed run saves anything, with one WARNING naming them; nothing
  is deleted. In 1.1 they stayed in place: a later `--resume latest` could load the
  abandoned run's stale checkpoint, and pruning counted them among the newest kept.
  Resume, history reconstruction and pruning never read `abandoned_*`. `--resume
  latest` (what the campaign launcher uses) never moves anything.
- **`trails-md-log --append` follows the existing file.** Rows take the existing
  `output.log`'s own columns (a 1.1 log keeps its 16, a 1.2 log its 25; columns the
  tool cannot know are `NA`) and iterations already logged are not written again
  (1.1 appended every iteration again, in the 16-column layout). A new file gets
  the 1.2 header.
- **A first attempt that completed no iteration is moved aside, not refused.** When
  a fresh `trails-md` run finds an outdir with no `output.log` row and no
  checkpoint, holding `iter_0/` and/or the first attempt's own outdir-level files
  (`output.log` header, `refit_log.tsv`, `refit_<k>_saliency.npz`,
  `recycling_basis_state.npz`, `convergence.json`, `provenance.json` and their
  `.tmp` files:
  `trails_md.core.FIRST_ATTEMPT_ARTEFACTS`) and nothing else, it moves all of them
  under the run lock to `<outdir>/incomplete_<UTC time>/` (one WARNING naming the
  backup and each item; nothing is deleted; lock files, an empty `checkpoints/` and
  earlier backups stay) and starts. 1.1 refused the outdir (two AdK pilot runs that
  lost a walker in iteration 0 needed a manual move-aside). Any `iter_*` other than
  `iter_0`, or any other entry next to the leftovers (e.g. a campaign script's
  `mdlogs/`), keeps the refusal, naming what was found. A header-only `output.log`
  and `provenance.json` alone (a run stopped in preflight) are kept and reused, as
  in 1.1.
- **Iteration 0 is always checkpointed**, also with `checkpoint_freq: 0` (which now
  disables the periodic and final checkpoints only). With any `checkpoint_freq >= 1` iteration 0
  was already a checkpoint iteration, so those runs write the same checkpoints as in
  1.1.
- **`adaptive_model.tica_min_frames_per_feature`** (default `None`: unchanged
  sampling). When set, the first TICA fit waits until the fit pool holds that many
  lagged pairs per feature (pairs at `lagtime`, not frames); until then the map is a PCA of the same features,
  refitted every iteration, so the early iterations spawn on PCA coordinates.
- **`adaptive_model.tica_var_cutoff`** (default `None`: unchanged sampling). When
  set, TICA whitens on the leading eigen-directions of the instantaneous covariance
  C0 that hold that fraction of the feature variance, keeping at least `latent_dim`
  of them; the cutoff is passed to deeptime as its C0 eigenvalue cutoff `epsilon`
  (it is not deeptime's own `var_cutoff`, which would override `latent_dim`). This
  changes the TICA map of underdetermined and noisy fits.

- **`exclude_image_contact_from_spawning`** (default `false`: unchanged sampling).
  When `true`, frames closer to their own periodic image than the cut-off are never
  chosen as spawn targets by the density spawner; they still count for the bin
  populations. Requires `structure_monitor`, `spawn_scheme: density` and a known
  cut-off.
- **`adaptive_model.spib_refine_fix`** (default `false`: unchanged SPIB results) and
  **`adaptive_model.spib_refine_tol`** (default `0.01`, the 1.1 value). In 1.1 the
  refinement round whose label churn falls below the tolerance still retrains once
  on its new labels before stopping; with `spib_refine_fix: true` it stops without
  that training (one training fewer per converged fit, a different encoder). The
  campaign's "always 5 rounds" was not this: on the AdK smoke pool the per-frame
  churn after the collapse to 2 states fluctuates at 0.007-0.019 per round, so 0.01
  is at the noise floor and was not reached within 5 rounds.
- **`projection_dtype: float32`** (default `float64`: unchanged sampling). The
  history re-projection after each refit uses the stored float32 features without
  the float64 copy, in 4 MiB chunks within each entry (an entry's projection
  depends on that entry only, so a resumed run re-projects as the live run did).
  Projections differ from float64 in the last bits (max 6e-5 for tica, 3e-7 for
  tvae on AdK), so a spawn choice can differ where frames are nearly tied.
- **`adaptive_model.spib_kmeans_threads` > 1** (default `1`: the 1.1
  single-threaded deeptime k-means, unchanged). Above 1 SPIB's initial labels come
  from scikit-learn's seeded k-means on that many threads: another implementation,
  so other initial labels and another SPIB model, and not guaranteed
  bit-reproducible (on AdK its labels were identical across thread counts and runs,
  its centres were not). deeptime's own threaded k-means was rejected: with the
  same seeded k-means++ start its labels changed from call to call in one process.
  AdK, 48,480 x 5,671: 39.1 s (1 thread) to 11.0 s (48 threads). Thread counts are
  restored afterwards.

### Documentation

- **Campaign guidance** (`docs/campaign-guidance.md`): walkers per node, an explicit
  `gromacs_mdrun_ntomp`, the refit interval (about 20 ns of new data per refit),
  segment length (AdK: 500 ps-2 ns best and not separable with one seed per
  setting, 100 ps lowest), the cost of short segments, the checkpoint interval, and
  an isotropic box sized for the largest expected span plus the cut-off, checked
  with the structure monitor.
- **Engine authors:** `MDEngine.needs_torch` and `supports_warm_reuse`
  (`docs/api.md`).

### Known issues

- **`strict_resume: true` across releases.** The resume compares the whole saved
  settings (`model_dump` of the config) key by key, so a checkpoint written by 1.2.0
  and resumed by a later release that adds a config key lists that key as changed
  (`<unset> -> default`) and, under `strict_resume: true`, refuses the resume. With
  the default `false` this is one WARNING. Resume a run with the release that wrote
  it, or set `strict_resume: false` for the cross-release resume.
- **The fit-pool cap is counted in history entries.** `max_adaptive_memory_frames`
  is converted into a number of iterations from the length of the first kept
  entry, so when entries differ in length (variable walker counts, or one iteration
  holding more than cap/5 frames) the pool can hold more frames than the cap.
- **deeptime's threaded k-means is not reproducible**: with `n_jobs > 1` its labels
  changed from call to call in one process, so SPIB's default initial k-means runs
  deeptime with one thread (`spib_kmeans_threads: 1`); above 1 scikit-learn is used
  instead (not guaranteed bit-reproducible either).
- **SPIB refinement rarely reaches its tolerance**: on real data the per-frame label
  churn stays near the default `spib_refine_tol` (0.01), so a fit usually runs the
  configured maximum `spib_refine_rounds`.
- **`tools/compact_run.py` detects a changed source trajectory by size and mtime
  only**: a file rewritten with the same size and a preserved mtime is not noticed.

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
