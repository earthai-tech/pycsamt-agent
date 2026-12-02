#!/usr/bin/env bash
# Build the E5 replay image from git-tracked files at HEAD (no credentials, no local data).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -c safe.directory='*' -C "$here" rev-parse --show-toplevel)
rev=$(git -c safe.directory='*' -C "$here" rev-parse --short HEAD)
ctx=$(mktemp -d); trap 'rm -rf "$ctx"' EXIT
cp "$here/Dockerfile" "$ctx/"; mkdir "$ctx/src"
git -c safe.directory='*' -C "$repo" archive HEAD pycsamt pyproject.toml README.md LICENSE.md MANIFEST.in | tar -x -C "$ctx/src"
docker build -q -t "pycsamt-e5-replay:$rev" "$ctx" >&2
echo "pycsamt-e5-replay:$rev"
