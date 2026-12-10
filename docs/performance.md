# Performance & GPU utilization

This page is the prioritized plan for running Trails-MD efficiently on HPC, with
an emphasis on **maximal GPU utilization**. It marks what is already implemented,
what is a quick win, and what is larger work, and points each item at the
`hpc_tests/` benchmark that measures it.

## Where the time goes

Trails-MD alternates short MD **bursts** with a thin **orchestration** step
(feature extraction → CV projection → spawn scoring → optional MSM → checkpoint).
For large systems MD dominates and the framework overhead is negligible (the
manuscript measures 4–7 % on a WW-domain multi-GPU run). For the *small* systems
used in tests and method development the opposite is true: **per-walker startup
(process spawn, imports, topology parse, GPU context creation, kernel JIT)** and
**analysis** can rival or exceed the integration time. The two levers that matter
most on HPC therefore are:

1. **Amortize startup** — do more MD per walker per iteration, and avoid paying
   process/import/JIT costs every iteration (persistent workers).
2. **Fill the GPU** — a small system uses a fraction of a modern GPU; run several
   walkers per card.

### Per-phase timing in `output.log`

Every row of `output.log` (runs started by 1.2.0 or later) carries seven wall-clock
columns, in seconds, after `frac_image_contact`. Read them instead of reconstructing
phases from log timestamps. `runner_s`, `analysis_s` and `total_s` keep their 1.1
meaning (`total_s = runner_s + analysis_s`).

| Column | Covers (row k, iteration k) |
|---|---|
| `launch_s` | From the runner start (`run_iteration`, just before the walkers are dispatched) to the moment the first walker enters its engine's production call: worker process start, imports, seeding, engine construction and `prepare`. Each walker writes a mark `iter_k/.md_start_<i>` right before `run_production`; the core reads the earliest and removes the marks. `NA` when no walker wrote one (a custom `run_iteration_parallel`), or when every mark predates the runner start (a scheduler backend on nodes whose clocks run behind the head node's). |
| `md_s` | From that moment to the end of the runner (all walkers returned; head-node probe stopped). Includes everything inside the engine call: `grompp` for GROMACS, later waves when there are more walkers than workers, and the queue wait of the scheduler backends. With `launch_s` = `NA` it is the whole runner span. `launch_s + md_s == runner_s`. |
| `extract_s` | Start of the analysis to the start of the refit decision: trajectory checks, frame-count checks, feature extraction (with the structure monitor reading the same frames), `features.npz`, the feature memory update. Also, after projection: the physical CVs of `system.project_file`, `cvs.npz` and the monitor summary. In a physical (fixed) space, the CV extraction itself (there is no `project_s`). |
| `fit_s` | The refit decision (with `retrain_policy: vamp_adaptive`, scoring the current map), and when a refit happens the fit, the re-projection of the history into the new map, and the refit diagnostics (`refit_log.tsv`, saliency). Near zero on iterations without a refit. |
| `project_s` | Projecting this iteration's features into the map. |
| `spawn_s` | Frame records, the history-file checks, the spawner (scoring, `spawner.sample`), the start-structure extraction from the chosen frames (`extract_positions_by_indices`, which reads the history trajectories), velocity inheritance and the history entry. Ends where `analysis_s` ends. |
| `checkpoint_s` | From the end of iteration k-1's analysis to the start of iteration k's runner: iteration k-1's occupancy/convergence/MSM bookkeeping, its `output.log` row, **its checkpoint save and prune**, the banner, and iteration k's pre-MD checks. The checkpoint usually dominates. It lags one row because row k-1 is written before its checkpoint (so a kill between the two re-runs the iteration instead of losing its row). `NA` on the first row a process writes (iteration 0, or the first row after a resume). |

In row k, `launch_s + md_s + extract_s + project_s + fit_s + spawn_s == total_s`
(by construction; the six are differences of the same clock readings). `checkpoint_s`
is outside `total_s`, as the checkpoint always was. Over a run, the sum of all seven
columns of all rows equals the wall clock from the first runner start to the last
analysis end, except iteration 0's pre-MD checks and the few statements between the
runner end and the analysis start (walker-success checks), which no column covers;
the test bounds that remainder by 1 s. The last iteration's checkpoint appears in no
row (the manager logs its time: `Checkpoint iter_N saved in ... s`).

## 1. Maximal GPU utilization

### 1a. Pack multiple walkers per GPU (biggest single win for small systems)
A tiny protein occupies well under half of an A100/H100. Running one walker per
GPU wastes most of the card. Options, cheapest first:

- **CUDA MPS (Multi-Process Service).** Start the MPS control daemon on each GPU
  node and let several walker processes share one GPU concurrently, with the
  scheduler still handing each a `CUDA_VISIBLE_DEVICES`. Pack factor 2–8× for
  small systems. This needs no code change — it is a launch-time wrapper. Provide
  it via `execution.module_loads` / the SITE SETUP block (start `nvidia-cuda-mps-control -d`).
- **MIG (A100/H100).** Partition each physical GPU into MIG slices and expose one
  slice per walker for hard isolation *and* density. Configure at the site/queue
  level; each walker then sees a single MIG device.
- **Local backend, GPU slots.** On one big allocation (also the Torque fallback),
  set `spawning.max_workers` to `packing × n_gpus` and let the local backend's GPU
  slot assignment spread walkers; combine with MPS for concurrency on a slot.

*Benchmark:* run `hpc_tests/slurm/run_gpu.sbatch` with and without MPS at fixed
walker count and compare `Runner` time in `output.log`; confirm isolation with the
`GPU_BINDING` check (`<traj>.gpu.json` markers).

### 1b. Longer walkers per iteration
Increase `spawning.step` (and reduce iteration count for the same budget) so
integration dominates startup. This is the simplest knob and often the largest
gain for method-development workloads. Watch the adaptive trade-off: longer bursts
decorrelate more but adapt less frequently.

### 1c. Persistent, resident workers (implemented for the local backend)
By default each walker is a fresh process (scheduler array element or local
subprocess) that re-imports, re-parses topology, and re-creates the OpenMM context
every iteration. A **persistent worker pool** — long-lived processes that hold a warm
OpenMM `Context`/`System` and receive tasks across iterations — eliminates that
per-iteration startup and JIT.

This is **implemented on the local backend**: set `execution.persistent_workers: true`
and the process pool and warm OpenMM `Context`s are reused across iterations (OpenMM
only). It is the single largest win for the short-segment, small-system regime adaptive
sampling favours (per-walker startup can otherwise dominate wall time). The remaining
work is to extend the same model to the **scheduler/multi-node** backends (the WESTPA-style
streaming pool) — see [HPC scaling](hpc_scaling.md).

### 1d. Engine GPU-resident settings
- **OpenMM:** `precision: single` is materially faster than `mixed`/`double` for
  small systems where accuracy allows; keep PME on the GPU (do not set
  `UseCpuPme`). Device isolation (CUDA/OpenCL/HIP) and CPU thread caps are
  **implemented** (`engines/openmm.py::_platform_properties`).
- **GROMACS:** run GPU-resident — `-nb gpu -pme gpu -bonded gpu -update gpu`
  with `-ntmpi 1 -pin on` and a per-walker `-pinoffset`. These are already
  configurable (`engine.gromacs_mdrun_{nb,pme,bonded,update,pin}`,
  `gromacs_mdrun_ntomp`); `-ntomp` is derived from the scheduler CPU allocation
  (`engines/gromacs.py::_resolve_ntomp`). A future quick win is auto-deriving
  `-pinoffset` per local GPU/CPU slot.
- **Amber:** use `pmemd.cuda`, one walker per GPU (or per MIG slice); NetCDF output.

## 2. Scheduler & throughput

- **Array chunking + concurrency cap** — `execution.max_array_size` (split large
  batches into sub-arrays) and `execution.max_in_flight` (SLURM `%N`) are
  **implemented**; use them to stay under `MaxArraySize` and site rate limits.
- **GPU binding validation** — **implemented** (`GPU_BINDING` check) so a silent
  CUDA→CPU fallback or all-walkers-on-device-0 is caught automatically.
- **Job packing (larger effort)** — for very many tiny walkers, run several
  walkers per array element to cut scheduler transaction overhead (complements
  MPS). Pairs naturally with the persistent-worker model.

## 3. Filesystem / inode pressure

Per walker per iteration Trails-MD writes a trajectory, and per iteration a
`cvs.npz`, checkpoint delta, and (optionally) `msm.npz`. Over a long campaign on a
shared Lustre/GPFS filesystem this is heavy metadata traffic.

- **Consolidate (larger effort):** bundle an iteration's per-walker trajectories +
  metadata into a single HDF5/Zarr archive or per-iteration tar, cutting inode/stat
  load by the walker count.
- **Stage through node-local scratch:** write walker outputs to node-local
  `$TMPDIR` and copy the consolidated result back once per iteration.
- **Reduce per-iteration stat load (quick win, implemented-adjacent):** the history
  usability prune re-stats the whole cumulative trajectory set each iteration
  (`core.py::_prune_unusable_history_trajectories`), which is O(iterations × walkers)
  metadata calls per iteration. Restrict it to the current iteration's new files
  plus an on-resume full sweep.

## 4. Analysis pipeline

- **Overlap analysis with MD (larger effort):** project CVs / estimate the MSM for
  iteration *k* while iteration *k+1*'s MD runs, hiding orchestration behind the GPU.
- **Incremental estimators (medium effort):** update TICA covariances and the MSM
  count matrix incrementally instead of refitting from the full history each retrain
  / cadence; reuse clustering across iterations (`msm.stable_clustering` already
  supports comparable microstates).
- **Bounded feature memory (implemented):** `max_adaptive_memory_frames` caps the
  fit pool, so the fit itself does not grow with the run (the cap is counted in
  history entries: `max(5, cap // frames of the oldest kept entry)` entries). The
  history re-projection after each refit, and MaxEnt's state probabilities, still
  cover every frame (section 6).
- **Parallelize the implied-timescale sweep (quick win):** the `lagtimes` diagnostic
  sweep is embarrassingly parallel.

## 5. Reproducibility vs. speed

Deterministic per-walker seeds are threaded to all engines, and GROMACS `ld-seed`
is pinned. Bitwise GPU reproducibility (OpenMM `DeterministicForces`, CUDA
non-determinism) costs performance and is off by default; enable only when exact
reproduction is required.

## 6. Refit-side cost (1.2.0, items 1.6-1.8)

Measured on Xeon Gold 6240R nodes (48 cores, exclusive), real AdK distance features
(5,671 per frame, from the stage-2 smoke checkpoint, tiled), arm settings (hidden
`[256, 128]`, 50 epochs, full batch, lag 20). Fit pool 48,480 frames = what the
50k cap keeps at 1,616 frames per iteration; history 200,000 frames. The 1.1 and
1.2 columns ran on the same node in one job (1.1 = `BATCHED_PAIR_LOADER = False`),
with identical final losses and projections.

| One refit (seconds) | TVAE 1.1 | TVAE 1.2 | MaxEnt 1.1 | MaxEnt 1.2 |
| --- | --- | --- | --- | --- |
| fit (48,480 frames) | 96.9 | 39.9 | 141.2 | 29.2 |
| of which state network | | | 69.9 | 14.2 |
| re-project history (200k) | 7.4 | 7.4 | 7.4 | 7.4 |
| state probabilities of the history (200k) | | | 7.3 | 7.3 |
| fit diagnostics, saliency, current frames | 1.0 | 1.0 | 0.9 | 0.9 |

- **The fit dominates and is bounded by the cap.** Half of the TVAE fit and two
  thirds of the MaxEnt fit was DataLoader collation (one numpy row per sample,
  `as_tensor`, `torch.stack`). Batches are now fetched with one `index_select`
  from the same sampler: same RNG draws, same batches, bit-identical networks.
- **History re-projection is O(history) and stays float64 by default.** With MKL
  (numpy) and torch, a frame's projected bits depend on how many frames share the
  call (all six model types; at one thread and at 48), so entries are neither
  stacked nor split: one call per entry, memory bounded by one iteration's frames.
  `projection_dtype: float32` (a behaviour change) projects in 4 MiB chunks within
  each entry: 200k frames, tica 14.6 to 5.0 s, pca 9.1 to 2.9 s, tvae 7.6 to 3.5 s,
  vampnet 7.0 to 3.3 s; numpy peak 283 to 19 MiB (tica). Larger chunks are slower
  for tica (16 MiB 8.1 s, whole entries 8.2 s), smaller ones too (1 MiB 6.2 s).
- **SPIB k-means** (`adaptive_model.spib_kmeans_threads`): 39 s single-threaded at
  48,480 x 5,671; scikit-learn's seeded k-means 12.4 s at 4 threads, 10.5-11.0 s at
  12-48. Its labels were the same at every thread count and in two processes; its
  centres differed in the last bits between calls, so it is not guaranteed
  bit-reproducible. deeptime's threaded Lloyd iterations (same seeded k-means++
  start) gave different labels from call to call in one process.
- **Held-out diagnostic** (`refit_heldout_every`): about one more fit per pca/tica
  refit; thin it for long runs.

## Priority summary

| Item | Effort | Status | Benchmark |
| --- | --- | --- | --- |
| Longer walkers per iteration (1b) | trivial | knob | any GPU run: `Runner` time vs `step` |
| Multiple walkers per GPU via MPS (1a) | low (site) | site config | `run_gpu.sbatch` ± MPS + `GPU_BINDING` |
| MIG per-walker slices (1a) | low (site) | site config | `GPU_BINDING` device spread |
| GROMACS GPU-resident flags (1d) | low | configurable | `gromacs_*` runs: `Runner` time |
| OpenMM `single` precision (1d) | trivial | configurable | latent-CV runs: `Runner` time |
| Parallel implied-timescale sweep (4) | low | todo | `openmm_tica_msm` wall time |
| Reduce per-iteration stat load (3) | low | todo | long campaign iteration `Other` time |
| Incremental TICA/MSM (4) | medium | todo | `openmm_msm_convergence` `Other` time |
| Consolidate trajectories to HDF5/Zarr (3) | medium | todo | inode count / campaign |
| Persistent resident worker pool (1c) | high | implemented (local); scheduler backends roadmap | high-walker-count scaling |
| Overlapped analysis pipeline (4) | high | todo | `Other`/`Runner` overlap |

See [HPC scaling](hpc_scaling.md) for the dispatch model and the persistent-worker
roadmap, and `hpc_tests/RUNBOOK.md` for how to run the benchmarks above.
