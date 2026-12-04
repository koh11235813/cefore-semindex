#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/hf_modules /tmp/ev28/agy/runs/A3 /tmp/ev28/agy/adapters

date -Iseconds > /tmp/ev28/agy/A3_train.started
flock /tmp/ev28/gpu.lock \
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A3_train.py \
    --data /home/yamakawa/Development/semindex-learn/retrain_v2/l_train_v2.jsonl.gz \
    --out-dir /tmp/ev28/agy/runs/A3 \
    --epochs 2 \
    --batch-size 8 \
    --grad-accum 4 \
    --lr 1.5e-4 \
    --wd 0.01 \
    --lora-r 32 \
    --lora-alpha 64 \
    --lora-dropout 0.05 \
    --tau-kl 150.0 \
    --t-ec 0.5 \
    --w-ec 1.0 \
    --w-kl 0.5 \
    --w-margin 0.0 \
    --seed 20261204 \
    --max-minutes 82.0
rc=$?
echo "$rc" > /tmp/ev28/agy/A3_train.done
echo "rc=$rc"
exit $rc
