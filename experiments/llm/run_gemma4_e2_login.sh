#!/bin/bash
# gemma-4-31b-it E2 held-out run (Gemini API) on the login node (compute
# nodes have no internet). Pure network I/O. GEMINI_API_KEY must come from
# this process's environment only (passed over SSH stdin at launch); it is
# never stored in a file. Resumes after provider 429/503 stops (10-min backoff).
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -uo pipefail
[ -n "${GEMINI_API_KEY:-}" ] || { echo "GEMINI_API_KEY not set"; exit 1; }
L=${SCRATCH_DIR}/pycsamt_r2/src/PAPERS/CAGEO/R2/experiments/llm
cd "$L"
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
export E1_ROOT_ALIAS='D:\projects\pycsamt'
OUT=runs_e2_cloud
N=2400  # 120 requests x B0/B5 x plan/code x 5 repeats
count() { find "$OUT/gemma-4-31b-it" -name '*.json' 2>/dev/null | wc -l; }
for i in $(seq 1 60); do
  n=$(count); [ "$n" -ge "$N" ] && break
  echo "== attempt $i, $n files, $(date -Is)"
  for s in 1 2 3 4; do
    python e1_harness.py run --tasks data/e2_shard$s.jsonl \
        --model gemma-4-31b-it --conditions B0 B5 --kinds plan code \
        --repeats 5 --pace 2 --allow-cloud --out "$OUT" || break
  done
  [ "$(count)" -ge "$N" ] && break
  sleep 600
done
echo "== done $(count) files $(date -Is)"
