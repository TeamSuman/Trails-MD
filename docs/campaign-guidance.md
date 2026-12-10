# Campaign guidance (GROMACS on CPU nodes)

Settings for a long multi-node campaign with the `local` backend, the head process on
the first node and each walker's `gmx mdrun` started on a compute node through
`engine.gromacs_mdrun_launcher`. The numbers come from the adenylate kinase (AdK)
benchmark that 1.2.0 was developed against: 40k atoms (rectangular box) and 96k
atoms (dodecahedron) in explicit solvent, 48-core CPU nodes, 16 walkers on 8 nodes,
TICA or PCA on 5,671 C-alpha distances. They are working settings from one system,
not measured optima. Check them on your own system before a long run.

## Layout: two walkers per node

On 48-core nodes, two walkers of 24 threads each gave 21-29 % more aggregate ns/day
than one walker of 48 threads (+29 % for the 40k-atom system, +21 % for the
96k-atom one). Benchmark one and two walkers per node for your system before a long
run: the gain was smaller for the larger system.

Each walker must stay on its own contiguous half of the node. With `srun`, use
`--cpus-per-task=24 --exact --distribution=block:block --cpu-bind=cores` in
`gromacs_mdrun_launcher`. **Pinning needs care.** TRAILS-MD starts every walker's
`mdrun` with the same command line and has no per-walker `-pinoffset` setting
(`gromacs_mdrun_extra_args` is the same for all walkers). GROMACS numbers cores from
0 for the whole node, so with `gromacs_mdrun_pin: "on"` two walkers on one node pin
onto the same cores. Either leave `gromacs_mdrun_pin` unset (or `"off"`) and rely on
the step's CPU binding from `srun`, or add the offset on the node, with a wrapper as
the last element of the launcher (next section). The AdK numbers above were measured
with `-pin on` and such a wrapper; pinning off was not benchmarked.

## Threads: `gromacs_mdrun_ntomp` and `OMP_NUM_THREADS`

Set `gromacs_mdrun_ntomp` explicitly (24 in the layout above). Without it, `-ntomp`
falls back to `OMP_NUM_THREADS`, then `SLURM_CPUS_PER_TASK`, of the environment the
walker inherits (1.2.0 logs the fallback as a WARNING in the run header and records
the value in `provenance.json`).

Setting it is not enough when the batch script exports `OMP_NUM_THREADS` for the
head process' analysis (e.g. 48): the engine passes the whole environment to
`mdrun`, and GROMACS stops with a fatal error when `OMP_NUM_THREADS` and `-ntomp`
differ. Do one of the following:

- do not export `OMP_NUM_THREADS` in the batch script (the head's numerical
  libraries then choose their own thread counts), or export it equal to
  `gromacs_mdrun_ntomp`, which also limits the head's analysis to that many threads;
- or set it per walker on the node, in a wrapper that ends the launcher.

A minimal node-side wrapper (the AdK campaign used a longer version of this):

```bash
#!/bin/bash
# mdrun_node.sh -- last element of engine.gromacs_mdrun_launcher, e.g.
#   [srun, --nodes=1, --ntasks=1, --cpus-per-task=24, --exact,
#    --distribution=block:block, --cpu-bind=cores, /abs/path/mdrun_node.sh]
# Runs the "gmx mdrun ..." command it is given on the node srun chose.
args=("$@")
for ((j = 0; j < ${#args[@]}; j++)); do       # OMP_NUM_THREADS must equal -ntomp
    [[ ${args[j]} == -ntomp ]] && export OMP_NUM_THREADS=${args[j + 1]}
done
allowed=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)   # e.g. 24-47
if [[ " $* " == *" -pin on "* && " $* " != *" -pinoffset "* ]]; then
    [[ $allowed =~ ^([0-9]+)-([0-9]+)$ ]] || { echo "non-contiguous cores $allowed" >&2; exit 3; }
    args+=(-pinoffset "${BASH_REMATCH[1]}" -pinstride 1)   # pin inside this step's cores
fi
exec "${args[@]}"
```

The node preflight of a multi-node run checks that this path resolves on every node
before any MD.

## Refit interval: about 20 ns of new data

With `retrain_policy: fixed`, choose `retrain_freq` so that each refit sees about
20 ns of new aggregate data, e.g. 16 walkers x 100 ps segments = 1.6 ns per
iteration, so `retrain_freq: 12` (19.2 ns). Each refit costs a fit on the fit pool
(up to `max_adaptive_memory_frames` frames), the re-projection of the whole history
and, for pca/tica, the held-out diagnostic fit (`refit_heldout_every`); refitting
every iteration on short segments pays that cost for little new data per fit.
The value is a campaign setting, not a measured optimum.

## Segment length

In the AdK pilot (TICA and PCA, 1 µs of aggregate MD each, segments of 100 ps,
500 ps, 1 ns and 2 ns, label-free exploration scores), 500 ps to 2 ns were best and
could not be told apart (summed occupied cells within 2.9 % of each other; the two
methods ranked them differently); 100 ps was lowest in both methods (8.5 % fewer
occupied cells than 500 ps). This rests on one seed per setting: it supports
"avoid 100 ps for a protein of this size", not an ordering among 500 ps-2 ns. Keep
the lag time of a time-lagged method well inside a segment (the pilot used
lag = segment / 5); pairs never cross segment boundaries, and segments shorter than
`lagtime + 1` frames are dropped from a fit.

## The cost of short segments

Every iteration pays a fixed cost outside MD: starting the walkers (the launch,
`grompp`), feature extraction, projection, spawning (which reads the chosen frames
from the history), occasional refits and the checkpoint. With short segments this
cost is paid more often per nanosecond. In the AdK pilot with TRAILS-MD 1.1, half
of the 100 ps run's wall clock was outside MD (33.7-33.9 h per µs, against
13.5-13.7 h at 500 ps, 12.2-12.6 h at 1 ns and 11.6-11.8 h at 2 ns), mainly because each iteration re-read the length of every history
trajectory, a cost that grew with the history. 1.2.0 removes that sweep and other
per-iteration costs (see the CHANGELOG). Over the first 60 iterations of the same
100 ps setup (16 walkers, 8 nodes, about 66 s of mdrun per iteration), the time
outside mdrun was 3.9 s per iteration without a refit with 1.2.0 against 13.6 s
with 1.1 (medians; flat with 1.2.0, rising with 1.1); an iteration with a refit
took about 26-28 s outside mdrun in both versions. The per-phase columns of
`output.log`
(`launch_s`, `md_s`, `extract_s`, `project_s`, `fit_s`, `spawn_s`, `checkpoint_s`,
see [Performance](performance.md#per-phase-timing-in-outputlog)) show where the
time goes in your run. Short segments also mean more walker starts, more files
(one trajectory per walker and iteration) and more refits per nanosecond at a fixed
`retrain_freq`.

## Checkpoint interval

`checkpoint_freq: 1` is affordable in 1.2.0. A checkpoint without a refit writes
the history delta since the previous checkpoint plus the sampler state; the model,
unchanged since the last refit, is a hard link to the previous checkpoint's file.
On the AdK pilot such a checkpoint wrote 31 MB (a 4-iteration delta at 5,671
features, about 7.7 MB per 16-walker iteration of 100 ps segments) in about 0.6 s
on Lustre, instead of 724 MB; a checkpoint after a refit
also writes the new model (693 MB for the AdK TICA model). Use `checkpoint_keep` to
bound the number of complete checkpoints; pruned deltas move to
`checkpoints/history_archive/`, so the whole history stays on disk once.

- The head process keeps the previous model's pickle in memory for the byte
  comparison (about 0.7 GB for the AdK TICA model).
- Back up or copy `checkpoints/` with hard links preserved (`cp -a`, `rsync -aH`);
  a plain `cp -r` or `rsync -a` stores the model once per checkpoint again.
- After a 1.2 run has pruned a checkpoint (format 3, `history_archive/`), TRAILS-MD
  1.1 cannot resume that directory.
- Resume with `--resume latest`. `--resume N` from an older checkpoint moves the
  newer ones to `checkpoints/abandoned_<UTC time>/` (see [CLI](cli.md)).

## Box: isotropic, sized for the largest span

Use a near-isotropic cell (rhombic dodecahedron or truncated octahedron) whose
minimum image distance exceeds the largest span the molecule is expected to reach
plus the non-bonded cut-off, with a margin for conformations wider than the start
structure (e.g. an open state of a domain motion, or partial unfolding). A
rectangular box sized for the start structure can let an extended conformation
reach its own periodic image. The AdK pilot's rectangular box had a minimum image
distance of 64.0 A against a 62.9 A start span plus a 10 A cut-off; plain-MD
controls in it came within the cut-off of their own image in 9.3 % (open) and 5.5 %
(closed) of frames. The adaptive runs reached image contact too: in six of the eight
~1 µs pilot runs some frames came closer than the cut-off, down to 2.5 A, in up to
12.7 % of a run's frames (only two runs stayed above 10 A). The systems were rebuilt
in a rhombic dodecahedron.

TRAILS-MD checks this twice. At start-up it warns when the box's minimum image
distance is smaller than the start structure's heavy-atom span plus the cut-off
(the numbers are logged at INFO either way). During the run, the structure monitor
writes `min_image_A_min` (the smallest heavy-atom distance to the molecule's own
periodic images over the iteration's frames, in Angstrom) and `frac_image_contact`
(the fraction of frames closer than the cut-off) to `output.log`, and warns on
contact. A `min_image_A_min` below the cut-off means that the molecule interacted
with its own image in that iteration. `exclude_image_contact_from_spawning: true`
keeps such frames out of the spawn targets (off by default; it does not make the
already-sampled frames valid).
