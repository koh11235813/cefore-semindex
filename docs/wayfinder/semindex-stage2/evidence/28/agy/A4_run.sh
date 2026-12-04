#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export STORE=/tmp/ev28/store
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/A4

date -Iseconds > /tmp/ev28/agy/A4_run.started
/tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A4_prep_la_npz.py --workers 32
/tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A4_train_eval.py --eval-workers 32 --torch-threads 16
rc=$?
echo "$rc" > /tmp/ev28/agy/A4_run.done
echo "rc=$rc"
exit $rc
