#!/bin/bash
# Slurm array-job TEMPLATE for the dimension-scan benchmark on Baryon (NOT submitted from the build container).
# Read docs/work_report/preregistration_dimscan.md first. Fill in the three CHANGEME lines.
#
#   One array task = one node (32 cores) running a round-robin shard of the fixed task order with 32 worker processes.
#   --array=0-63%2 keeps at most 2 nodes busy (cluster rule: <= 2 nodes). Re-submitting the same array is safe: every run
#   writes <landscape>__<method>__s<seed>.json atomically and finished JSONs are skipped, so an interrupted/timed-out
#   shard resumes where it stopped.
#
#   Stage A:  sbatch --export=ALL,STAGE=A benchmarks/toy/hpc/baryon_dimscan.sbatch
#   Stage B:  sbatch --export=ALL,STAGE=B benchmarks/toy/hpc/baryon_dimscan.sbatch
#   Pilot first (single task, one seed): sbatch --array=0-0 --export=ALL,STAGE=pilot,NSHARD=1 ...
#
#SBATCH --job-name=dimscan
#SBATCH --partition=snb72_1
#SBATCH --qos=snb72_1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --array=0-63%2
#SBATCH --output=/home/suman1/Suman/Swarm_Sampling/dimscan/logs/%x_%A_%a.out
#SBATCH --error=/home/suman1/Suman/Swarm_Sampling/dimscan/logs/%x_%A_%a.err

set -euo pipefail

STAGE=${STAGE:?set STAGE=A|B|pilot via --export}
NSHARD=${NSHARD:-64}                       # must equal the array size
OUT=/home/suman1/Suman/Swarm_Sampling/dimscan
REPO=${REPO:-/home/suman1/Suman/Swarm_Sampling/Trails-MD}   # CHANGEME: checkout of branch claude/project-thread-96qjl2
ENV_TARBALL=${ENV_TARBALL:-/home/suman1/Suman/Swarm_Sampling/envs/trails_toy_env.tar.gz}  # CHANGEME: conda-pack tarball (see below)
export PLUMED_KERNEL=${PLUMED_KERNEL:-/home/suman1/Suman/Swarm_Sampling/plumed/lib/libplumedKernel.so}  # CHANGEME: PLUMED >= 2.9 (PBMETAD, OPES_METAD_EXPLORE)

mkdir -p "$OUT/logs"

# --- conda-packed environment, unpacked to node-local scratch (once per task) --------------------------------------
# Build once on a machine with internet:  conda create -n trails_toy python=3.11 numpy scipy matplotlib pytest
#   && pip install plumed && conda-pack -n trails_toy -o trails_toy_env.tar.gz   (the python `plumed` wrapper must match PLUMED_KERNEL)
ENVDIR=${TMPDIR:-/tmp}/trails_toy_env_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$ENVDIR"
tar -xzf "$ENV_TARBALL" -C "$ENVDIR"
source "$ENVDIR/bin/activate"
conda-unpack 2>/dev/null || true
trap 'rm -rf "$ENVDIR"' EXIT

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$(dirname "$PLUMED_KERNEL"):${LD_LIBRARY_PATH:-}"
cd "$REPO"

SHARD=${SLURM_ARRAY_TASK_ID:-0}
echo "stage=$STAGE shard=$SHARD/$NSHARD host=$(hostname) $(date -Is)"
python -c "import plumed; print('plumed python OK')" || echo "WARNING: no plumed wrapper: PLUMED arms will be skipped (rerun this shard later)"

# 32 worker processes, a fresh process per run (maxtasksperchild=1 inside the driver; required for the PLUMED arms)
python benchmarks/toy/dimscan_run.py --stage "$STAGE" --shard "$SHARD/$NSHARD" --workers 32 --out "$OUT"

echo "finished $(date -Is)"
# After all shards: python benchmarks/toy/dimscan_summary.py --res "$OUT/$STAGE"
