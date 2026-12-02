#!/bin/bash
#SBATCH --job-name=bh-fwd-check
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=28
#SBATCH --exclusive
#SBATCH --time=1-00:00:00
#SBATCH --output=/path/to/scratch/pycsamt_r2/logs/bh-fwd-%j.out
#SBATCH --error=/path/to/scratch/pycsamt_r2/logs/bh-fwd-%j.err
# Validation of the Linux MPI Mod3DMT build: recompute the published Broken
# Hill response (same check as the Windows serial run) with 49 ranks.
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -euo pipefail
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Slurm 15.08 is too old for OpenMPI 5's Slurm launcher; launch locally on the one node.
export PRTE_MCA_plm=^slurm
R2=${SCRATCH_DIR}/pycsamt_r2
cd "$R2/src"
python PAPERS/CAGEO/R2/scripts/field_brokenhill_forward.py --out "$R2/runs/bh_forward_mpi" --run --np 28 --binary "$R2/bin/Mod3DMT"
