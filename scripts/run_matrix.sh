#!/usr/bin/env bash
# Frozen zero-shot matrix: every dataset x every model. Finished pairs are skipped,
# so rerunning after an interruption only computes what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
ALL=(BAAI/bge-base-en-v1.5 BAAI/bge-small-en-v1.5 intfloat/e5-small-v2
     sentence-transformers/multi-qa-MiniLM-L6-cos-v1)
if [ $# -gt 0 ]; then DATASETS=("$@"); else DATASETS=(litsearch scifact scidocs); fi
for dataset in "${DATASETS[@]}"; do
  for model in "${ALL[@]}"; do
    uv run python -u scripts/run_benchmark.py "$dataset" --models "$model"
  done
done
