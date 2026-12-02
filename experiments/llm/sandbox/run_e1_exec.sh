#!/usr/bin/env bash
# Build the E1 execution image and run every E1 code response in it (WSL2).
#   bash sandbox/run_e1_exec.sh [pilot]
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
docker build -q -t pycsamt-e1-exec:87675587 sandbox >/dev/null
docker image inspect --format '{{.Id}}' pycsamt-e1-exec:87675587 > sandbox/IMAGE_ID
if [ "${1:-}" = "pilot" ]; then
    rm -rf /tmp/e1t; mkdir -p /tmp/e1t/qwen2.5-coder_7b/B5/code /tmp/e1t/qwen2.5-coder_7b/B0/code
    for c in B5 B0; do ls runs_hpc/qwen2.5-coder_7b/$c/code/*.json | head -3 | xargs -I{} cp {} /tmp/e1t/qwen2.5-coder_7b/$c/code/; done
    python3 e1_execute.py --runs /tmp/e1t --image pycsamt-e1-exec:87675587 --out /tmp/e1t/exec.jsonl --workers 3
    cut -c1-500 /tmp/e1t/exec.jsonl
    exit 0
fi
python3 e1_execute.py --runs runs_hpc --image pycsamt-e1-exec:87675587 --out exec_hpc.jsonl --workers 4
