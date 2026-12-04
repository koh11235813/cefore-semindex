#!/bin/bash
# FINAL (seeds 81-100, streams 0-39) score of finalist 1 = claude C4p step2000; main session only.
set -u
cd /tmp/ev28
mkdir -p claude/final claude/measure claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/final_C4p.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  date -Is > /tmp/ev28/claude/logs/final_C4p.started
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/eval_d1lora.py \
    --name d1_C4p --adapter /tmp/ev28/claude/adapters/C4p/step2000 \
    --seeds 81-100 --streams 0-39 --workers 4 --device cuda \
    --out-csv /tmp/ev28/claude/final/d1_C4p_final.csv \
    > /tmp/ev28/claude/logs/final_C4p.out 2>&1
  echo "rc=$?" > /tmp/ev28/claude/logs/final_C4p.rc
'
date -Is > claude/logs/final_C4p.done
