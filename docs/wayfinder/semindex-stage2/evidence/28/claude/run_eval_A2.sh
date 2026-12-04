#!/bin/bash
# Dev-seed (71-80, streams 0-39) eval of agy's A2 adapter under eval_d1lora.py.
# Run detached under flock; does NOT use set -e around the flocked command so a crash still
# reaches the rc file instead of hanging a poller forever.
#
# adapter_model.safetensors sha256 (recorded before launch, per ticket 28's A2 record
# requirement): 3004e32ef3aba44ad4e63ebe586535c3f739f4de2d9b52f781b93c53eafb25b1
set -u
cd /tmp/ev28
mkdir -p claude/measure claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
PY=/tmp/ev28/.venv/bin/python

date -Is > claude/logs/eval_A2.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  date -Is > /tmp/ev28/claude/logs/eval_A2.started
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/eval_d1lora.py \
    --name d1_A2 --adapter /tmp/ev28/agy/adapters/A2 \
    --seeds 71-80 --streams 0-39 --workers 4 --device cuda \
    --out-csv /tmp/ev28/claude/measure/d1_A2.csv \
    > /tmp/ev28/claude/logs/eval_A2.out 2>&1
  echo "rc=$?" > /tmp/ev28/claude/logs/eval_A2.rc
'
date -Is > claude/logs/eval_A2.done
