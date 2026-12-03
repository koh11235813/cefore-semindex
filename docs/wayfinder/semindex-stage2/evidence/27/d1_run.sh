#!/bin/bash
# On the GPU host: a 2-run pilot (timing and repeat), then the 800-run scoring of the untuned
# d1-2B on seeds 81-100 x 40 streams. Run only when the card holds no other compute process,
# because a shared card would change the timing it reports.
set -u
cd /tmp/ev27-d1
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev27-d1 OMP_NUM_THREADS=4
export PYTHONPATH=/tmp/ev27-d1:/tmp/ev27-d1/pylib:/tmp/ev25-l/repo/src
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$n" != "0" ]; then echo "REFUSING: $n compute process(es) on the card" > d1.refused; exit 1; fi
date -Is > d1.started
# 2026-12-02: each step has a time limit and a result check, because a worker that dies at
# import makes multiprocessing.Pool respawn it forever, and the next step would start anyway.
step() {  # step <limit> <name> <args...>
  local lim=$1 name=$2; shift 2
  timeout "$lim" ./.venv/bin/python -B eval_d1.py "$@" --out-csv "$name.csv" > "$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -s "$name.csv" ]; then
    echo "$name failed rc $rc $(date -Is)" > d1.failed; exit 1
  fi
}
step 1800 pilot_a --seeds 81 --streams 0,1 --workers 2
step 1800 pilot_b --seeds 81 --streams 0,1 --workers 1
step 43200 eval_d1 --seeds 81-100 --streams 0-39 --workers 4
echo "rc 0 $(date -Is)" > d1.done
