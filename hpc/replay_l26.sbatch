#!/bin/bash
#SBATCH --job-name=e5-replay
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/scratch/pycsamt_r2/logs/e5-%j.out
#SBATCH --error=/path/to/scratch/pycsamt_r2/logs/e5-%j.err
# E5: replay the archived L26 agent run (Windows reference) on RHEL 7 / conda / gfortran 16.
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -euo pipefail
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
R2=${SCRATCH_DIR}/pycsamt_r2
cd $R2/src
python PAPERS/CAGEO/R2/scripts/replay_field_run.py --record $R2/records/agent_deep_mesh \
    --binary $R2/bin/Occam2D --out $R2/runs/e5_replay_hpc_$SLURM_JOB_ID
