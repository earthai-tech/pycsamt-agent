#!/bin/bash
#SBATCH --job-name=e1-llm
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=2-00:00:00
#SBATCH --array=1-12
#SBATCH --output=/path/to/scratch/pycsamt_r2/logs/e1-%A_%a.out
#SBATCH --error=/path/to/scratch/pycsamt_r2/logs/e1-%A_%a.err
# E1 on CPU nodes: 3 models x 4 task shards (10 tasks each) of the 40-task
# stratified subset; B0/B1/B5 x plan/code x 5 repeats, same seeds as the
# laptop run. One private Ollama server per task (conda-forge ollama 0.32.15,
# CPU build; the official binary needs glibc >= 2.28, the cluster has 2.17).
# E1_ROOT_ALIAS makes the retrieved context byte-identical to the laptop's
# (checked: 80/80 context sha256 match, e1_context_check.py).
# Cluster paths are site-specific: set SCRATCH_DIR to your scratch
# directory and edit the #SBATCH --output/--error paths.
SCRATCH_DIR=${SCRATCH_DIR:?set SCRATCH_DIR to your scratch directory}
set -euo pipefail
MODELS=(qwen2.5-coder:7b llama3.1:8b gemma3:12b)
i=$((SLURM_ARRAY_TASK_ID - 1))
MODEL=${MODELS[$((i / 4))]}
SHARD=$((i % 4 + 1))
source ${SCRATCH_DIR}/miniforge3/etc/profile.d/conda.sh
conda activate ${SCRATCH_DIR}/envs/pycsamt-r2
export OLLAMA_MODELS=${SCRATCH_DIR}/ollama/models
export OLLAMA_HOST=127.0.0.1:$((11500 + SLURM_ARRAY_TASK_ID))
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export E1_ROOT_ALIAS='D:\projects\pycsamt'
O=${SCRATCH_DIR}/envs/ollama/bin/ollama
LLM=${SCRATCH_DIR}/pycsamt_r2/src/PAPERS/CAGEO/R2/experiments/llm
OUT=$LLM/runs_hpc
mkdir -p "$OUT"
$O serve > ${SCRATCH_DIR}/pycsamt_r2/logs/e1-ollama-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null' EXIT
for _ in $(seq 60); do curl -sf http://$OLLAMA_HOST/api/version > /dev/null && break; sleep 2; done
echo "model=$MODEL shard=$SHARD node=$(hostname) ollama=$($O --version 2>&1 | tail -1) start=$(date -Is)"
curl -s http://$OLLAMA_HOST/api/tags > "$OUT/tags_${SLURM_ARRAY_TASK_ID}.json"
cd "$LLM"
# Preflight: one real generation through the server, abort the task if it fails.
curl -sf http://$OLLAMA_HOST/api/generate -d "{\"model\":\"$MODEL\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_predict\":4}}" \
    | grep -q '"response"' || { echo "preflight generation failed"; exit 1; }
python e1_harness.py run --tasks data/e1_subset_shard${SHARD}.jsonl --model "$MODEL" \
    --conditions B0 B1 B5 --kinds plan code --repeats 5 \
    --temperature 0.2 --max-tokens 2048 --out "$OUT"
echo "end=$(date -Is)"
