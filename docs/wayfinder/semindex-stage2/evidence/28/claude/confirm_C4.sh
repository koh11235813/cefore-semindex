#!/bin/bash
# Confirm chain_C4.sh is actually running (training started, or correctly waiting on
# gpu.lock behind the dev eval) after launch_C4.sh backgrounded it. Read-only: no writes,
# no pgrep/pkill.
set -u
sleep 60
echo "=== ps: the launched bash + any python child ==="
ps -eo pid,ppid,etime,args | grep -E 'chain_C4\.sh|train_lora\.py|offline_score\.py|eval_d1lora\.py' | grep -v grep
echo "=== logs/C4_train.job1.started / .rc / .done ==="
ls -l /tmp/ev28/claude/logs/C4_train.job1.started /tmp/ev28/claude/logs/C4_train.job1.rc \
      /tmp/ev28/claude/logs/C4_train.job1.done 2>&1
echo "=== C4_train.job1.started timestamp (set before the flock call, so this exists even ==="
echo "=== while still queued behind the dev eval's lock) ==="
cat /tmp/ev28/claude/logs/C4_train.job1.started 2>&1
echo "=== logs/C4_all.done (EXIT trap -- should NOT exist yet) ==="
ls -l /tmp/ev28/claude/logs/C4_all.done 2>&1
echo "=== head of C4.nohup.out (chain's top-level stdout/stderr) ==="
head -c 2000 /tmp/ev28/claude/logs/C4.nohup.out 2>&1
echo
echo "=== head of C4_train.job1.out (train_lora.py's own stdout/stderr) ==="
head -c 2000 /tmp/ev28/claude/logs/C4_train.job1.out 2>&1
echo
echo "=== head of C4_train.log (train_lora.py's structured log) ==="
head -c 2000 /tmp/ev28/claude/logs/C4_train.log 2>&1
echo
echo "=== gpu.lock currently free? (0=free, 1=held by someone else) ==="
flock -n /tmp/ev28/gpu.lock true; echo "held_by_other=$?"
