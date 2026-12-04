#!/usr/bin/env bash
set -euo pipefail

export ROOT=/tmp/ev28
export STORE=/tmp/ev28/store
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/ev28/agy:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
export HF_MODULES_CACHE=/tmp/ev28/agy/hf_modules
export HF_HUB_OFFLINE=1
unset SEMINDEX_REPO HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

mkdir -p /tmp/ev28/agy/data /tmp/ev28/agy/A7

date -Iseconds > /tmp/ev28/agy/A7_run.started
/tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A7_gen_distill.py --workers 64 > /tmp/ev28/agy/A7_run.log 2>&1
/tmp/ev28/.venv/bin/python -B /tmp/ev28/agy/A7_verify.py --workers 32 >> /tmp/ev28/agy/A7_run.log 2>&1
rc=$?
echo "$rc" > /tmp/ev28/agy/A7_run.done
echo "rc=$rc"
exit $rc
