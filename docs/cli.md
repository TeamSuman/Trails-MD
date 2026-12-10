# CLI reference

Trails-MD installs six console commands (see `pyproject.toml [project.scripts]`).

## `trails-md` (alias `trails-md-run`)

Run the adaptive sampling loop from a config file.

```bash
trails-md --config CONFIG.yaml [--iterations N] [--resume latest|N]
          [--ignore-missing-history] [--check] [--log-level LEVEL]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--config` | `config.yaml` | Path to the YAML input file (uses `config.yaml` in the current directory if omitted). |
| `--iterations` | `1` | Number of iterations to run (`>= 0`). |
| `--resume` | — | Resume from the latest checkpoint (`--resume`, i.e. `latest`) or a specific iteration (`--resume N`). `--resume N` with N older than the newest checkpoint moves the newer checkpoints to `checkpoints/abandoned_<UTC time>/` (see below). |
| `--ignore-missing-history` | off | On resume, tolerate missing/unreadable history deltas instead of failing (reconstructs a partial history), and an unreadable `history_chain.json` (merges every archived delta up to the checkpoint; ERROR logged). |
| `--check` | off | Preflight only: validate inputs/engine/settings, then exit without running MD. |
| `--log-level` | `WARNING` | Python logging level (`CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG`). |

### Fresh runs, resumes and the output directory

- **A fresh run refuses a used outdir**: one holding a checkpoint under
  `checkpoints/`, a data row in `output.log`, or an `iter_*` directory other than
  `iter_0`. Use a new outdir or `--resume`. A header-only `output.log`,
  `provenance.json` and an empty `checkpoints/` (a run that stopped in preflight,
  including the multi-node node preflight) do not count (the header is kept, as in
  1.1, and the next start appends its record to `provenance.json`).
- **A first attempt that completed no iteration** (e.g. a walker on a bad node, or
  a kill, in iteration 0) leaves no logged row and no checkpoint. If the outdir then
  holds only `iter_0/` and the attempt's own files, running the same command again
  moves all of them under the run lock to `<outdir>/incomplete_<UTC time>/` (one
  WARNING naming the backup and each item; nothing is deleted) and starts. The files
  moved are `trails_md.core.FIRST_ATTEMPT_ARTEFACTS`: `iter_0/`, the header-only
  `output.log`, `refit_log.tsv`, `refit_<k>_saliency.npz`,
  `recycling_basis_state.npz`, `convergence.json`, `provenance.json` and their
  `.tmp` files. Lock files
  (`*.lock`, the run lock), an empty `checkpoints/` and earlier `incomplete_*`
  backups stay where they are. Anything else next to the leftovers (another
  `iter_*`, or files TRAILS-MD does not write, such as a campaign script's
  `mdlogs/`) keeps the refusal, naming what was found: move those yourself.
- **Iteration 0 is always checkpointed**, whatever `checkpoint_freq` (also `0`).
- **Run header and `provenance.json`.** Every start (fresh or `--resume`) logs, as
  its first INFO lines, the TRAILS-MD version and the real import path
  (`trails_md.__file__`), a sha1 over the package's `trails_md/**/*.py` (equal to
  `find trails_md -name '*.py' | LC_ALL=C sort | xargs sha1sum | sha1sum` in the
  package's parent directory), the git commit and dirty flag when `git` is available
  and the package is a work tree's top level (else null: compute nodes have no git),
  the thread environment variables and, for GROMACS, the `-ntomp` resolved and where
  it came from (a WARNING when `gromacs_mdrun_ntomp` is unset and the value comes
  from `OMP_NUM_THREADS` or `SLURM_CPUS_PER_TASK`: the run's only such WARNING). The same record is appended to `<outdir>/provenance.json` (a JSON
  list, one record per start, written atomically; earlier records are never
  rewritten, and an unreadable file is left as it is, the record then going to
  `provenance_<UTC>.json`).
- **Resume is equivalent to the uninterrupted run**: the checkpoint holds the
  pruned feature memory (which history iterations it keeps, their frame counts),
  the failure count and the global and instance RNG states. A checkpoint written
  before 1.2.0 lacks the memory: it is rebuilt from the history with the WARNING
  `resume from pre-1.2 checkpoint: feature memory rebuilt; not bit-equivalent`.
- **Settings changed since the checkpoint** are listed in one WARNING
  (`N setting(s) differ from checkpoint iter_K: key: old -> new; ...`), nested keys
  by dotted path; the run continues with the new values. With `strict_resume: true`
  the resume is refused instead. Not compared (they may legitimately change at a
  resume): `outdir`, `strict_resume`, `checkpoint_freq`, `checkpoint_keep`,
  `execution.*`, and the stop criteria `spawning.convergence_patience`,
  `msm.convergence_criteria`, `msm.convergence_mode`, `msm.convergence_patience`.
  `--iterations` and `--log-level` are command-line flags, never compared.
- **`--resume N` with N older than the newest complete checkpoint**: after restoring
  N, the newer checkpoints of the abandoned run (every `checkpoints/iter_M` with
  M > N, complete or not) are moved, unchanged, into
  `checkpoints/abandoned_<UTC time>/` under the run lock, before anything is saved,
  with one WARNING naming them. A later `--resume latest` then continues the resumed
  run, and pruning never sees them. Nothing is deleted: to go back to the abandoned
  run, move its directories back by hand. `--resume latest` never moves anything.
- **An unreadable `history_chain.json`** (e.g. empty after a node crash) stops the
  resume with an error naming the file: with pruning, it alone says which archived
  history deltas the checkpoint needs. Resume from the other kept checkpoint, or add
  `--ignore-missing-history` to merge every archived delta up to the checkpoint (an
  ERROR is logged).
- **A torn last `output.log` row** (cut short by a kill) is dropped on resume.
- **`--check` writes nothing**: no outdir, no `output.log` header, no
  `checkpoints/`.

## `trails-md-init`

Write a fully-annotated starter input file.

```bash
trails-md-init [-o OUTPUT] [--force]
```

| Flag | Default | Description |
| --- | --- | --- |
| `-o`, `--output` | `config.yaml` | Where to write the template. |
| `--force` | off | Overwrite an existing file. |

## `trails-md-analyze`

Report whichever analysis the run supports: the **weighted-ensemble MFPT** (a
[kinetics-mode](modes.md) `recycle_target` run) and/or the **MSM convergence report**
(an `msm.enabled` run). The MFPT report prints the rate + a convergence diagnostic and
writes `analysis/flux_convergence.png`; the MSM report writes the multi-panel figure.

```bash
trails-md-analyze --run-dir RUN_DIR [--outfile FILE] [--temperature K] \
                  [--config CONFIG] [--tau-ps PS] [--discard-fraction F]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--run-dir` | *(required)* | Run output directory. |
| `--outfile` | `<run-dir>/analysis/convergence_report.png` | Output path for the **MSM** report. |
| `--temperature` | `300.0` | Temperature (K) for free-energy conversion (MSM report). |
| `--config` | `None` | Run config, used to recover τ = `step * dt` for the MFPT if the run log is unavailable. |
| `--tau-ps` | `None` | Walker segment length in ps (= `step * dt`); overrides auto-detection. |
| `--discard-fraction` | `0.5` | Leading fraction of the flux series dropped as pre-steady-state transient. |

## `trails-md-log`

Write/extend an exploration log (per-iteration CV-bin occupancy) for a run.

```bash
trails-md-log --run-dir RUN_DIR [--config CONFIG] [--output FILE] \
    [--n-bins ...] [--min-values ...] [--max-values ...] [--append]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--run-dir` | *(required)* | Run output directory. |
| `--config` | — | Config to read binning bounds from. |
| `--output` | — | Output log path. |
| `--n-bins` / `--min-values` / `--max-values` | — | Override the CV grid (comma-separated lists). |
| `--append` | off | Append to an existing log. |

## `trails-md-path`

Reconstruct a connected trajectory between two CV points from a run's frame
lineage.

Single pair:

```bash
trails-md-path --run-dir RUN_DIR --topology TOP --start "x,y" --end "x,y" [--output OUT]
```

Batch (many endpoint pairs from a file):

```bash
trails-md-path --run-dir RUN_DIR --topology TOP --pairs-file PAIRS.json --output-dir DIR
```

| Flag | Default | Description |
| --- | --- | --- |
| `--run-dir` | *(required)* | Run output directory. |
| `--topology` | *(required)* | Topology for writing the connected trajectory. |
| `--start` / `--end` | — | CV coordinates (comma-separated) of the path endpoints (single-pair mode). |
| `--output` | — | Output trajectory path (single-pair mode). |
| `--pairs-file` | — | JSON or CSV file of endpoint pairs for batch extraction (requires `--output-dir`). |
| `--output-dir` | — | Directory for batch outputs when `--pairs-file` is used. |
| `--metadata` | `<output>.json` | Output path for the JSON lineage metadata (defaults to the `--output` path with `.json` appended, e.g. `path.xtc` → `path.xtc.json`). |
| `--checkpoint` | latest | Checkpoint iteration to reconstruct history from. |
| `--ignore-missing-history` | off | Tolerate missing/unreadable history deltas during reconstruction. |
