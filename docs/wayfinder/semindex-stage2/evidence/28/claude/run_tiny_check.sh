#!/bin/bash
# Tiny GPU check (ticket 28, --loss/--tau/--warmup-steps change to train_lora.py), run before
# launching C2. Three short invocations, all on the 200-row/seeds<=2 subset
# (claude/data/tiny_r0_m.jsonl.gz, made by claude/make_tiny_data.py):
#
#   1. claude/train_lora.c1.py (the pre-change backup) with its only loss (expcost).
#   2. common/train_lora.py (the changed file) with --loss expcost explicit: must reproduce
#      (1)'s per-step losses exactly -- the expcost branch is untouched logic, same seed/data/
#      model, so every step should match, not only the first.
#   3. common/train_lora.py with --loss softce --tau 104.29595912307323 --warmup-steps 3,
#      3 epochs: proves the new loss decreases and the warmup ramps lr as logged.
#
# --val-frac 0: only 2 distinct seeds in this subset, so a whole-seed val split would hold out
# ~half the data; irrelevant to what this check is proving (gradient flow + reproducibility +
# warmup), so keep all 200 rows in train and skip val entirely here.
set -u
cd /tmp/ev28
mkdir -p claude/tiny_check claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
PY=/tmp/ev28/.venv/bin/python

date -Is > claude/logs/tiny_check.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  set -u
  date -Is > /tmp/ev28/claude/logs/tiny_check.started
  rm -rf /tmp/ev28/claude/tiny_check
  mkdir -p /tmp/ev28/claude/tiny_check

  echo "=== (1) backup train_lora.c1.py, expcost (only loss it has) ===" \
    > /tmp/ev28/claude/logs/tiny_check.out
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/claude/train_lora.c1.py \
    --data /tmp/ev28/claude/data/tiny_r0_m.jsonl.gz \
    --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check/old_expcost \
    --epochs 2 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --max-minutes 8 \
    >> /tmp/ev28/claude/logs/tiny_check.out 2>&1
  echo "rc1=$?" >> /tmp/ev28/claude/logs/tiny_check.out

  echo "=== (2) new train_lora.py, --loss expcost explicit (must match (1) step-for-step) ===" \
    >> /tmp/ev28/claude/logs/tiny_check.out
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data /tmp/ev28/claude/data/tiny_r0_m.jsonl.gz \
    --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check/new_expcost \
    --epochs 2 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss expcost \
    --max-minutes 8 \
    >> /tmp/ev28/claude/logs/tiny_check.out 2>&1
  echo "rc2=$?" >> /tmp/ev28/claude/logs/tiny_check.out

  echo "=== (3) new train_lora.py, --loss softce --tau 104.29595912307323 --warmup-steps 3 ===" \
    >> /tmp/ev28/claude/logs/tiny_check.out
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data /tmp/ev28/claude/data/tiny_r0_m.jsonl.gz \
    --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/tiny_check/new_softce \
    --epochs 3 --batch 8 --micro-batch 8 --val-frac 0.0 --seed 20261204 \
    --loss softce --tau 104.29595912307323 --warmup-steps 3 \
    --max-minutes 8 \
    >> /tmp/ev28/claude/logs/tiny_check.out 2>&1
  echo "rc3=$?" >> /tmp/ev28/claude/logs/tiny_check.out
'
date -Is > claude/logs/tiny_check.done
