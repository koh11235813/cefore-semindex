#!/bin/bash
# C1 training, epoch 1: expected-cost LoRA training on round-0 M_v2_full + F lookahead labels
# (seeds 1-70). r=16 is the script's own default; --epochs 1 (not the script's default 3)
# because the plan is exactly two epochs, one GPU job per epoch -- see C1.md for why. Every
# other flag is train_lora.py's own default (lr=1e-4, batch=16/micro-batch=8, val-frac=0.05,
# temperature/scale read off the checkpoint, lora-alpha=2*r, lora-dropout=0, ce-weight=0).
# --seed fixed to agy's A1 seed (20261204) only so both tuners' runs use the same convention,
# not because the two jobs need to match each other.
#
# --text-field state_text --score-field costs: NOT a tuning choice. la_labels.py's own output
# schema (checked against its code and r0_m.jsonl.gz/r0_f.jsonl.gz directly before launching)
# uses `state_text`/`costs`, not train_lora.py's generic defaults `text_legend`/`scores`; the
# defaults would have asserted len(scores)==3 against a KeyError instead.
#
# --max-minutes 80, not the default 85: train_lora.py's deadline check only guards the *start*
# of a training step, not the post-epoch val pass + save, so the wall can run a few minutes
# past --max-minutes; 80 leaves a margin under the hard 90-minute-per-job rule.
#
# A background `nvidia-smi` sampler records peak GPU memory, since train_lora.py itself does
# not log it (unlike agy's A1_train.py, which has its own peak_alloc_mib).
set -u
cd /tmp/ev28
mkdir -p claude/adapters/C1 claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/C1_ep1.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  date -Is > /tmp/ev28/claude/logs/C1_ep1.started
  # Peak-memory sampler: runs only while this job holds the lock, killed in all exit paths.
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 \
    > /tmp/ev28/claude/logs/C1_ep1.mem.csv &
  SAMPLER=$!
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data /tmp/ev28/claude/data/r0_m.jsonl.gz /tmp/ev28/claude/data/r0_f.jsonl.gz \
    --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/adapters/C1 \
    --epochs 1 \
    --lora-r 16 \
    --seed 20261204 \
    --max-minutes 80 \
    --log /tmp/ev28/claude/logs/C1_ep1.log \
    > /tmp/ev28/claude/logs/C1_ep1.out 2>&1
  rc=$?
  kill "$SAMPLER" 2>/dev/null
  echo "rc=$rc" > /tmp/ev28/claude/logs/C1_ep1.rc
'
date -Is > claude/logs/C1_ep1.done
