#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/hf_modules /tmp/ev28/agy/data

date -Iseconds > /tmp/ev28/agy/A2_trace.started
flock /tmp/ev28/gpu.lock \
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/d1_trace.py \
    --adapter /tmp/ev28/agy/adapters/A1 \
    --name d1_A1_trace \
    --seeds 1-70 \
    --streams 0-3 \
    --workers 4 \
    --out-csv /tmp/ev28/agy/data/A2_trace.csv \
    --trace-out /tmp/ev28/agy/data/A2_trace.jsonl.gz
rc=$?
echo "$rc" > /tmp/ev28/agy/A2_trace.done
echo "rc=$rc"
exit $rc
