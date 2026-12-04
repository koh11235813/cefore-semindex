#!/bin/bash
# Confirm chain_C4p.sh is actually running (training started, or correctly waiting on
# gpu.lock) ~60s after launch_C4p.sh backgrounded it. Read-only: no writes, no pgrep/pkill.
set -u
sleep 60
echo "=== ps: the launched bash + any python child ==="
ps -eo pid,ppid,etime,args | grep -E 'chain_C4p\.sh|train_lora\.py|offline_score\.py' | grep -v grep
echo "=== logs/C4p_train.started / .rc / .done ==="
ls -l /tmp/ev28/claude/logs/C4p_train.started /tmp/ev28/claude/logs/C4p_train.rc \
      /tmp/ev28/claude/logs/C4p_train.done 2>&1
echo "=== head of C4p.nohup.out (chain's top-level stdout/stderr) ==="
head -c 2000 /tmp/ev28/claude/logs/C4p.nohup.out 2>&1
echo
echo "=== head of C4p_train.out (train_lora.py's own stdout/stderr) ==="
head -c 2000 /tmp/ev28/claude/logs/C4p_train.out 2>&1
echo
echo "=== head of C4p_train.log (train_lora.py's structured log) ==="
head -c 2000 /tmp/ev28/claude/logs/C4p_train.log 2>&1
echo
echo "=== gpu.lock currently free? (0=free, 1=held by someone) ==="
flock -n /tmp/ev28/gpu.lock true; echo "held_by_other=$?"
