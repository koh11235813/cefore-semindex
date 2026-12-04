#!/bin/bash
# Tiny GPU check (ticket 28 C3, --loss ecKL added to train_lora.py), part 1/2: the loss checks.
# Same 200-row/seeds<=2 subset run_tiny_check.sh used (claude/data/tiny_r0_m.jsonl.gz).
#
# The new, edited file is deployed as claude/train_lora.py (NOT common/train_lora.py: hpc
# writes are claude/-only per the hard rules, and common/train_lora.py stays exactly the
# pre-C3 file this check compares against). claude/train_lora.py still finds d1lora.py via
# PYTHONPATH's common/ entry below -- it does not need to live next to it.
#
#   1. common/train_lora.py (pre-C3, unmodified) --loss expcost: baseline per-step losses.
#   2. claude/train_lora.py (post-C3) --loss expcost: must match (1) step-for-step -- the
#      expcost branch's code is untouched by this change.
#   3. common/train_lora.py (pre-C3) --loss softce --tau 104.29595912307323 --warmup-steps 3:
#      baseline.
#   4. claude/train_lora.py (post-C3) --loss softce --tau 104.29595912307323 --warmup-steps 3:
#      must match (3) step-for-step -- the softce branch's code is untouched too.
#   5. claude/train_lora.py --loss ecKL --warmup-steps 200, 3 epochs: proves the new loss
#      decreases (ticket 28 C3's actual new logic), and gives per-step wall-clock timing to
#      calibrate part 2/2 (run_tiny_check_C3_resume.sh)'s --max-minutes.
#
# --val-frac 0: only 2 distinct seeds in this subset, so a whole-seed val split would hold out
# ~half the data; irrelevant to what this check proves.
set -u
cd /tmp/ev28
mkdir -p claude/tiny_check_C3 claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/tiny_check_C3.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  set -u
  date -Is > /tmp/ev28/claude/logs/tiny_check_C3.started
  rm -rf /tmp/ev28/claude/tiny_check_C3
  mkdir -p /tmp/ev28/claude/tiny_check_C3
  OUT=/tmp/ev28/claude/logs/tiny_check_C3.out
  DATA="/tmp/ev28/claude/data/tiny_r0_m.jsonl.gz"

  echo "=== (1) common/train_lora.py (pre-C3), --loss expcost ===" > "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/old_expcost \
    --epochs 2 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc1=$?" >> "$OUT"

  echo "=== (2) claude/train_lora.py (post-C3), --loss expcost (must match (1)) ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/new_expcost \
    --epochs 2 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss expcost --max-minutes 8 >> "$OUT" 2>&1
  echo "rc2=$?" >> "$OUT"

  echo "=== (3) common/train_lora.py (pre-C3), --loss softce ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/old_softce \
    --epochs 3 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss softce --tau 104.29595912307323 --warmup-steps 3 \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc3=$?" >> "$OUT"

  echo "=== (4) claude/train_lora.py (post-C3), --loss softce (must match (3)) ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/new_softce \
    --epochs 3 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss softce --tau 104.29595912307323 --warmup-steps 3 \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc4=$?" >> "$OUT"

  echo "=== (5) claude/train_lora.py, --loss ecKL, 3 epochs (loss should decrease) ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$DATA" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C3/eckl_full \
    --epochs 3 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss ecKL --warmup-steps 200 \
    --log /tmp/ev28/claude/logs/tiny_check_C3_eckl.log \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc5=$?" >> "$OUT"
  echo "rc=$?" > /tmp/ev28/claude/logs/tiny_check_C3.rc
'
date -Is > claude/logs/tiny_check_C3.done
