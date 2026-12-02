#!/usr/bin/env bash
# E1 local-only run: 40 stratified tasks x B0/B1/B5 x plan/code x 5 repeats
# = 1,200 calls per model, three open-weight models served by Ollama from
# E:/_DATA (OLLAMA_MODELS=E:\_DATA\ollama-models). Resumable: the harness
# skips calls whose cached record already exists.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PYTHON:-python}
OUT="$HERE/runs_local"
mkdir -p "$OUT"
cd "$HERE"
{
  echo "started $(date -Is)"
  /e/_DATA/ollama/ollama.exe --version
  curl -s http://127.0.0.1:11434/api/tags
  echo
} > "$OUT/environment.txt" 2>&1
for M in qwen2.5-coder:7b llama3.1:8b gemma3:12b; do
  echo "=== $M $(date -Is)"
  KMP_DUPLICATE_LIB_OK=TRUE "$PY" e1_harness.py run \
    --tasks data/e1_subset_tasks.jsonl --model "$M" \
    --conditions B0 B1 B5 --kinds plan code --repeats 5 \
    --temperature 0.2 --max-tokens 2048 --out "$OUT"
  echo "=== done $M $(date -Is)"
done
echo "finished $(date -Is)" >> "$OUT/environment.txt"
