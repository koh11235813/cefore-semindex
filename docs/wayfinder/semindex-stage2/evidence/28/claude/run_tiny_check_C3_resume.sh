#!/bin/bash
# Tiny GPU check (ticket 28 C3), part 2/2: the mid-epoch checkpoint/resume mechanism
# chain_C3.sh depends on, on the same 200-row/seeds<=2 subset. --max-minutes 0.14 (8.4s) is
# calibrated from part 1/2's own ecKL run (claude/logs/tiny_check_C3_eckl.log, whose 2nd and
# 3rd log lines show ~4s model load then ~0.32s/step): this should land mid-epoch-1, after
# roughly 10-13 of this run's 25 steps, not at epoch 0 (before model load finishes) and not
# at epoch 25 (the whole epoch already done).
#
#   6a. claude/train_lora.py --loss ecKL --checkpoint-mid-epoch, --max-minutes 0.14: forced
#       early stop; must save a wip checkpoint with consumed_micro_count strictly between 0
#       and 25 (proves the save path fires mid-epoch, not before the first step or after the
#       last).
#   6b. Same invocation again, --max-minutes 8 (generous): must log "resuming mid-epoch 1"
#       with the same consumed_micro_count 6a saved, finish epoch 1, and save ep1 -- proving
#       the resume path reloads the wip adapter and continues from the right micro-batch
#       instead of silently restarting or crashing.
set -u
cd /tmp/ev28
mkdir -p claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/tiny_check_C3_resume.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  set -u
  date -Is > /tmp/ev28/claude/logs/tiny_check_C3_resume.started
  rm -rf /tmp/ev28/claude/tiny_check_C3/eckl_resume
  OUT=/tmp/ev28/claude/logs/tiny_check_C3_resume.out
  DATA="/tmp/ev28/claude/data/tiny_r0_m.jsonl.gz"

  echo "=== (6a) --loss ecKL --checkpoint-mid-epoch, forced early stop (--max-minutes 0.14) ===" > "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/eckl_resume \
    --epochs 1 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss ecKL --warmup-steps 200 --checkpoint-mid-epoch \
    --max-minutes 0.14 >> "$OUT" 2>&1
  echo "rc6a=$?" >> "$OUT"
  echo "--- wip state after (6a) ---" >> "$OUT"
  cat /tmp/ev28/claude/tiny_check_C3/eckl_resume/ep1.wip/state.json >> "$OUT" 2>&1 || echo "NO WIP STATE" >> "$OUT"
  echo >> "$OUT"
  ls -la /tmp/ev28/claude/tiny_check_C3/eckl_resume >> "$OUT" 2>&1

  echo "=== (6b) same invocation, generous --max-minutes 8: must resume + finish ep1 ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/eckl_resume \
    --epochs 1 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss ecKL --warmup-steps 200 --checkpoint-mid-epoch \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc6b=$?" >> "$OUT"
  echo "--- directory after (6b) (ep1.wip must be gone, ep1 must exist) ---" >> "$OUT"
  ls -la /tmp/ev28/claude/tiny_check_C3/eckl_resume >> "$OUT" 2>&1
  echo "rc=$?" > /tmp/ev28/claude/logs/tiny_check_C3_resume.rc
'
date -Is > claude/logs/tiny_check_C3_resume.done
