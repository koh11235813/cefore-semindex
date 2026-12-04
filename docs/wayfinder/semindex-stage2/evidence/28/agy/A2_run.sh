#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/hf_modules /tmp/ev28/agy/runs/A2 /tmp/ev28/agy/adapters

date -Iseconds > /tmp/ev28/agy/A2_train.started
flock /tmp/ev28/gpu.lock \
  /tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A2_train.py \
    --init-adapter /tmp/ev28/agy/adapters/A1 \
    --la-data /tmp/ev28/agy/data/A2_la_labels.jsonl.gz \
    --a1-data /home/yamakawa/Development/semindex-learn/retrain_v2/l_train_v2.jsonl.gz \
    --out-dir /tmp/ev28/agy/runs/A2 \
    --epochs 2 \
    --batch-size 8 \
    --grad-accum 4 \
    --lr 5e-5 \
    --wd 0.01 \
    --la-weight 1.0 \
    --max-ev22 7000 \
    --max-distill 7000 \
    --tau-kl 150.0 \
    --t-ec 0.5 \
    --w-ec 1.0 \
    --w-kl 0.5 \
    --seed 20261204 \
    --max-minutes 80.0
rc=$?
echo "$rc" > /tmp/ev28/agy/A2_train.done
echo "rc=$rc"
exit $rc
