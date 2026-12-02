#!/bin/bash
#SBATCH --job-name=bh-modem3d
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=28
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --time=10-00:00:00
#SBATCH --output=/path/to/scratch/pycsamt_r2/logs/bh-%j.out
#SBATCH --error=/path/to/scratch/pycsamt_r2/logs/bh-%j.err
# Broken Hill full 3-D ModEM inversion through pyCSAMT (ModEmRunner, MPI).
# 24 periods x 2 polarisations = 48 forward problems; 28 ranks on one node (1 master + 27 workers).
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
OUT=$R2/runs/brokenhill_inv
cd "$R2/src"
echo "nodes=$SLURM_JOB_NODELIST start=$(date -Is)"
[ -f "$OUT/prep_record.json" ] || python PAPERS/CAGEO/R2/scripts/brokenhill_inversion.py prep --out "$OUT"
python PAPERS/CAGEO/R2/scripts/brokenhill_inversion.py run --out "$OUT" --np 28 --binary "$R2/bin/Mod3DMT"
echo "end=$(date -Is)"
