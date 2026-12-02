#!/usr/bin/env bash
# E3: rebuild the index at the frozen commit, embed, evaluate.
set -euo pipefail
cd "${PYCSAMT_REPO:?set PYCSAMT_REPO to a pyCSAMT source checkout}"
R=PAPERS/CAGEO/R2/experiments/retrieval
export KMP_DUPLICATE_LIB_OK=TRUE
git rev-parse HEAD > $R/frozen_commit.txt
${PYTHON:-python} -m pycsamt.assistant.rag build
cp .pycsamt_rag/manifest.json $R/index_manifest_frozen.json
${PYTHON:-python} $R/e3_retrieval.py embed
${PYTHON:-python} $R/e3_retrieval.py evaluate
