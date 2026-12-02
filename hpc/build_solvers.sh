#!/bin/bash
# Build Occam2D (serial) and Mod3DMT (MPI) on the wombele cluster from the
# vendored sources, with pyCSAMT's own build scripts and the conda-forge
# toolchain of the pycsamt-r2 env (gfortran + OpenMPI + OpenBLAS/LAPACK).
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -euo pipefail
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
R2=${SCRATCH_DIR}/pycsamt_r2
SRC=$R2/src
BIN=$R2/bin
mkdir -p "$BIN"
export LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib ${LDFLAGS:-}"
cd "$SRC"
bash pycsamt/models/_solver_build/occam2d.sh --clean --prefix "$BIN"
bash pycsamt/models/_solver_build/modem3d.sh --clean --mpi --prefix "$BIN"
ls -la "$BIN"
sha256sum "$BIN"/* > "$BIN/SHA256SUMS"
gfortran --version | head -1 > "$BIN/TOOLCHAIN"
mpirun --version | head -1 >> "$BIN/TOOLCHAIN"
echo BUILD_OK
