#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export STORE=/tmp/ev28/store
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset SEMINDEX_REPO HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/data /tmp/ev28/agy/A5

date -Iseconds > /tmp/ev28/agy/A5_run.started

/tmp/ev28/.venv/bin/python -B /tmp/ev28/common/la_labels.py \
  --trajectory M_v2_full --mv2-npz /tmp/ev28/common/m_r1_full_128.npz \
  --seeds 1-70 --streams 4-11 --passes 4 --workers 64 \
  --out /tmp/ev28/agy/data/r1_m.jsonl.gz --out-csv /tmp/ev28/agy/data/r1_m_eval.csv

/tmp/ev28/.venv/bin/python -B /tmp/ev28/common/la_labels.py \
  --trajectory F \
  --seeds 1-70 --streams 4-11 --passes 4 --workers 64 \
  --out /tmp/ev28/agy/data/r1_f.jsonl.gz --out-csv /tmp/ev28/agy/data/r1_f_eval.csv

/tmp/ev28/.venv/bin/python -B /tmp/ev28/common/la_labels.py \
  --trajectory M_v2_full --mv2-npz /tmp/ev28/agy/A4/A4a.npz \
  --seeds 1-70 --streams 4-11 --passes 4 --workers 64 \
  --out /tmp/ev28/agy/data/r1_a4a.jsonl.gz --out-csv /tmp/ev28/agy/data/r1_a4a_eval.csv

/tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A5_prep_la_npz.py --workers 32
/tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A5_train_eval.py --eval-workers 32 --torch-threads 16

rc=$?
echo "$rc" > /tmp/ev28/agy/A5_run.done
echo "rc=$rc"
exit $rc
