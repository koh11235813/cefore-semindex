#!/bin/bash
# Dev-seed (71-80, streams 0-39) eval of claude C4p step2000 (A3 distilled toward A4a).
set -u
cd /tmp/ev28
mkdir -p claude/measure claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/eval_C4p.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  date -Is > /tmp/ev28/claude/logs/eval_C4p.started
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/eval_d1lora.py \
    --name d1_C4p --adapter /tmp/ev28/claude/adapters/C4p/step2000 \
    --seeds 71-80 --streams 0-39 --workers 4 --device cuda \
    --out-csv /tmp/ev28/claude/measure/d1_C4p.csv \
    > /tmp/ev28/claude/logs/eval_C4p.out 2>&1
  echo "rc=$?" > /tmp/ev28/claude/logs/eval_C4p.rc
'
date -Is > claude/logs/eval_C4p.done
