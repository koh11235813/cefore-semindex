#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

date -Iseconds > /tmp/ev28/agy/A2_pick.started
for ep in ep1 ep2; do
  if [ ! -f "/tmp/ev28/agy/runs/A2/$ep/adapter_config.json" ]; then
    echo "Skipping $ep (not found)"
    continue
  fi
  echo "=== Dev quick check (seeds 71-80, streams 0-3): $ep ==="
  flock /tmp/ev28/gpu.lock \
    /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/eval_d1lora.py \
      --adapter "/tmp/ev28/agy/runs/A2/$ep" \
      --name "d1_A2_${ep}" \
      --seeds 71-80 \
      --streams 0-3 \
      --workers 4 \
      --out-csv "/tmp/ev28/agy/A2_${ep}_dev4.csv"
done
echo "0" > /tmp/ev28/agy/A2_pick.done
