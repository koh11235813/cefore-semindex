#!/bin/bash
# Launcher for smoke_lora.py on hpc-debian, under the shared GPU lock. Removes any stale
# .done marker first, so a caller that waits on it never reads one left by a previous run.
set -u
cd /tmp/ev28
rm -f common/smoke_lora.done
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH=/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src
date -Is > common/smoke_lora.started
flock /tmp/ev28/gpu.lock timeout 900 /tmp/ev28/.venv/bin/python -B common/smoke_lora.py \
  > common/smoke_lora.log 2>&1
echo "rc=$?" >> common/smoke_lora.log
date -Is > common/smoke_lora.done
