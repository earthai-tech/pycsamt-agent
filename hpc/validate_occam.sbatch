#!/bin/bash
#SBATCH --job-name=occam-check
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/scratch/pycsamt_r2/logs/occam-check-%j.out
#SBATCH --error=/path/to/scratch/pycsamt_r2/logs/occam-check-%j.err
# Validation of the Linux Occam2D build: L26 S3 settings, 5 iterations, to be
# compared with the Windows run (it1..it5 misfits).
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -euo pipefail
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R2=${SCRATCH_DIR}/pycsamt_r2
cd "$R2/src"
python PAPERS/CAGEO/R2/scripts/field_baohuashan_manual.py --line L26PLT --strike 52.5 --max-depth 15000 --max-iter 5 \
    --binary "$R2/bin/Occam2D" --out "$R2/runs/occam_check_L26"
