#!/usr/bin/env bash
# Run the L26 replay in the E5 Docker image (no network, inputs read-only).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
img=$(bash "$here/build.sh")
out="$here/runs"; mkdir -p "$out"; chmod 777 "$out"
name="e5_replay_docker_$(date +%Y%m%dT%H%M%S)"
docker run --rm --network none --cpus 2 --memory 8g \
  -v "$repo/data/AMT/WILLY_DATA:/data/WILLY_DATA:ro" \
  -v "$repo/PAPERS/CAGEO/R2/experiments/field/baohuashan_L26/agent_deep_mesh:/record:ro" \
  -v "$repo/PAPERS/CAGEO/R2/scripts/replay_field_run.py:/opt/replay_field_run.py:ro" \
  -v "$out:/out" -e HOME=/tmp --tmpfs /tmp:size=2g "$img" \
  python /opt/replay_field_run.py --record /record --binary /usr/local/bin/Occam2D \
     --data-root /data/WILLY_DATA --out "/out/$name"
