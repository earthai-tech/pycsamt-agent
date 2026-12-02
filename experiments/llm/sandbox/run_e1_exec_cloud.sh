#!/usr/bin/env bash
# Sandbox execution of the cloud-model E1 code responses (gemma-4-31b-it, gemini-3.5-flash), WSL2.
set -euo pipefail
cd "$(dirname "$0")/.."
docker image inspect pycsamt-e1-exec:87675587 --format '{{.Id}}'
cat sandbox/IMAGE_ID
python3 e1_execute.py --runs runs_cloud --image pycsamt-e1-exec:87675587 --out exec_cloud.jsonl --workers 4
