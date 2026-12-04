#!/bin/bash
# Tiny GPU check (ticket 28 C4 pilot, --loss distill / --init-adapter / --max-steps /
# --checkpoint-steps added to train_lora.py), same pattern run_tiny_check_C3.sh used for its own
# ecKL addition: regress the pre-existing losses against already-recorded ground truth (so this
# check never needs to re-run the frozen common/train_lora.py baseline -- C3.md's section 3
# already recorded it), then prove the new "distill" loss/machinery on a tiny smoke.
#
#   1. claude/train_lora.py --loss expcost, tiny_r0_m.jsonl.gz: step 1 loss must match C3.md's
#      recorded "loss=2.686285 lr=0.00010000" exactly -- the expcost branch's code is untouched.
#   2. claude/train_lora.py --loss softce (same data/--tau/--warmup-steps C3.md used): step 1
#      loss must match C3.md's recorded "loss=1.128351 lr=0.00003333" -- softce untouched too.
#   3. claude/train_lora.py --loss ecKL (same warmup-steps/epochs C3.md used): step 1 loss must
#      match tiny_check_C3_eckl.log's recorded "epoch 1 step 1/25 loss=3.070990" exactly -- the
#      ecKL branch's code is untouched. Epoch-level train_loss aggregates (C3.md's recorded
#      3.159526/3.000659/2.670634) are NOT expected to match step for step after step 1: C3.md's
#      own note on expcost/softce already documents ~1e-3 drift between independent GPU process
#      runs of the same unmodified branch past the first step; this file's own reruns of this
#      same ecKL command land at a different nearby value (e.g. 3.167/2.996/2.671, or
#      3.172/2.997/2.674) every time, step 1 always exact.
#   4. claude/train_lora.py --loss distill, --init-adapter agy/adapters/A3, on
#      claude/data/C4p_smoke.jsonl.gz (300 rows, seeds 1-3; C4p_smoke_data.py), --max-steps 20,
#      --checkpoint-steps 20, --batch 32 --micro-batch 8 (A3's own effective batch/micro-batch):
#      the task's own smoke bar (loss finite/falling; step-0 val agreement with the teacher near
#      A3's own offline agreement, 0.810, offline_rule.md's Result table).
set -u
cd /tmp/ev28
mkdir -p claude/tiny_check_C4 claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/tiny_check_C4.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  set -u
  date -Is > /tmp/ev28/claude/logs/tiny_check_C4.started
  rm -rf /tmp/ev28/claude/tiny_check_C4
  mkdir -p /tmp/ev28/claude/tiny_check_C4
  OUT=/tmp/ev28/claude/logs/tiny_check_C4.out
  TINY="/tmp/ev28/claude/data/tiny_r0_m.jsonl.gz"
  SMOKE="/tmp/ev28/claude/data/C4p_smoke.jsonl.gz"

  echo "=== (1) claude/train_lora.py --loss expcost (must match C3.md: loss=2.686285) ===" > "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$TINY" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C4/expcost \
    --epochs 2 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss expcost --max-minutes 8 >> "$OUT" 2>&1
  echo "rc1=$?" >> "$OUT"

  echo "=== (2) claude/train_lora.py --loss softce (must match C3.md: loss=1.128351) ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$TINY" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C4/softce \
    --epochs 3 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss softce --tau 104.29595912307323 --warmup-steps 3 \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc2=$?" >> "$OUT"

  echo "=== (3) claude/train_lora.py --loss ecKL (step 1 must match tiny_check_C3_eckl.log: loss=3.070990) ===" >> "$OUT"
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$TINY" --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check_C4/eckl \
    --epochs 3 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss ecKL --warmup-steps 200 \
    --max-minutes 8 >> "$OUT" 2>&1
  echo "rc3=$?" >> "$OUT"

  echo "=== (4) claude/train_lora.py --loss distill smoke: --init-adapter A3, 300 rows, 20 steps ===" >> "$OUT"
  rm -rf /tmp/ev28/claude/adapters/C4p_smoke
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.py \
    --data "$SMOKE" --text-field state_text --score-field costs --teacher-field teacher_p \
    --out /tmp/ev28/claude/adapters/C4p_smoke \
    --init-adapter /tmp/ev28/agy/adapters/A3 \
    --loss distill --lr 1e-4 --warmup-steps 0 \
    --batch 32 --micro-batch 8 \
    --epochs 10 --max-steps 20 --checkpoint-steps 20 \
    --seed 20261204 --max-minutes 20 \
    --log /tmp/ev28/claude/logs/C4p_smoke_train.log \
    >> "$OUT" 2>&1
  echo "rc4=$?" >> "$OUT"
  echo "rc=$?" > /tmp/ev28/claude/logs/tiny_check_C4.rc
'
date -Is > claude/logs/tiny_check_C4.done
