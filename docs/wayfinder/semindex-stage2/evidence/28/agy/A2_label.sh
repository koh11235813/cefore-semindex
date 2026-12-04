#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/data

date -Iseconds > /tmp/ev28/agy/A2_label.started
/tmp/ev28/.venv/bin/python -B /tmp/ev28/common/la_labels.py \
  --trajectory trace \
  --trace-in /tmp/ev28/agy/data/A2_trace.jsonl.gz \
  --seeds 1-70 \
  --streams 0-3 \
  --passes 4 \
  --workers 32 \
  --out /tmp/ev28/agy/data/A2_la_labels.jsonl.gz \
  --out-csv /tmp/ev28/agy/data/A2_la_eval.csv
rc=$?
echo "$rc" > /tmp/ev28/agy/A2_label.done
echo "rc=$rc"
exit $rc
