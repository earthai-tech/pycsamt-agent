#!/bin/bash
#SBATCH --job-name=occam-r2
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=4-00:00:00
#SBATCH --array=1-10
#SBATCH --output=/path/to/scratch/pycsamt_r2/logs/occam-%A_%a.out
#SBATCH --error=/path/to/scratch/pycsamt_r2/logs/occam-%A_%a.err
# One Occam2D field run per array task; task N = N-th non-comment line of
# hpc/occam_runs.txt ("name | arguments").
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -euo pipefail
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R2=${SCRATCH_DIR}/pycsamt_r2
SRC=$R2/src
LINE=$(grep -v '^#' "$SRC/PAPERS/CAGEO/R2/hpc/occam_runs.txt" | grep -v '^\s*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
NAME=$(echo "${LINE%%|*}" | xargs)
ARGS=${LINE#*|}
OUT=$R2/runs/occam/$NAME
echo "task=$SLURM_ARRAY_TASK_ID name=$NAME node=$(hostname) start=$(date -Is)"
echo "args=$ARGS"
cd "$SRC"
# shellcheck disable=SC2086
python PAPERS/CAGEO/R2/scripts/field_baohuashan_manual.py $ARGS \
    --binary "$R2/bin/Occam2D" --timeout-h 90 --out "$OUT"
echo "end=$(date -Is)"
