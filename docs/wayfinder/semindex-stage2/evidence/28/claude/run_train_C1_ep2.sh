#!/bin/bash
# C1 training, epoch 2: resumes from claude/adapters/C1/ep1 (train_lora.py's own resume
# scan). --epochs 2 so the epoch loop covers only the remaining epoch. Same flags as ep1
# otherwise, since train_lora.py re-derives nothing epoch-to-epoch except lora_alpha=2*r
# (there is no LR schedule keyed on --epochs, confirmed by reading train_lora.py's main()
# before launching either job -- see C1.md "resume semantics").
#
# --text-field/--score-field: same override as ep1's job script, for the same reason
# (la_labels.py's row schema, not train_lora.py's generic defaults).
set -u
cd /tmp/ev28
mkdir -p claude/logs
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=/tmp/ev28/claude/hf_modules
export PYTHONPATH=/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src

date -Is > claude/logs/C1_ep2.lockwait_start
flock /tmp/ev28/gpu.lock bash -c '
  date -Is > /tmp/ev28/claude/logs/C1_ep2.started
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 \
    > /tmp/ev28/claude/logs/C1_ep2.mem.csv &
  SAMPLER=$!
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/train_lora.py \
    --data /tmp/ev28/claude/data/r0_m.jsonl.gz /tmp/ev28/claude/data/r0_f.jsonl.gz \
    --text-field state_text --score-field costs \
    --out /tmp/ev28/claude/adapters/C1 \
    --epochs 2 \
    --lora-r 16 \
    --seed 20261204 \
    --max-minutes 80 \
    --log /tmp/ev28/claude/logs/C1_ep2.log \
    > /tmp/ev28/claude/logs/C1_ep2.out 2>&1
  rc=$?
  kill "$SAMPLER" 2>/dev/null
  echo "rc=$rc" > /tmp/ev28/claude/logs/C1_ep2.rc
'
date -Is > claude/logs/C1_ep2.done
