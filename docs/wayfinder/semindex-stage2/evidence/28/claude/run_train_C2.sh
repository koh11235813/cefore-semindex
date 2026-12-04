#!/bin/bash
# C2 training (ticket 28): C1 with exactly one change, the loss -- --loss softce --tau
# 104.29595912307323 --warmup-steps 200, to fix the C1 collapse (see C1.md section 6 and
# common/train_lora.py's 2026-12-04 docstring note: expcost's gradient p_i*(c_i - E_p[c])
# vanishes once p saturates on one arm; softce's cross-entropy gradient p - q does not).
# Everything else is identical to run_train_C1_ep1.sh: r=16 (script default), same data
# (r0_m.jsonl.gz + r0_f.jsonl.gz, seeds 1-70), same --text-field/--score-field override
# (la_labels.py's row schema), same --seed, same --max-minutes 80. One epoch, one GPU job
# (~70 min expected, matching C1 ep1's wall).
set -u
cd /tmp/ev28
mkdir -p claude/adapters/C2 claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/C2.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  date -Is > /tmp/ev28/claude/logs/C2.started
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 \
    > /tmp/ev28/claude/logs/C2.mem.csv &
  SAMPLER=$!
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data /tmp/ev28/claude/data/r0_m.jsonl.gz /tmp/ev28/claude/data/r0_f.jsonl.gz \
    --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/adapters/C2 \
    --epochs 1 \
    --lora-r 16 \
    --seed 20261204 \
    --loss softce --tau 104.29595912307323 --warmup-steps 200 \
    --max-minutes 80 \
    --log /tmp/ev28/claude/logs/C2.log \
    > /tmp/ev28/claude/logs/C2.out 2>&1
  rc=$?
  kill "$SAMPLER" 2>/dev/null
  echo "rc=$rc" > /tmp/ev28/claude/logs/C2.rc
'
date -Is > claude/logs/C2.done
