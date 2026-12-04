#!/bin/bash
# Pre-flight check before launching chain_C4.sh on hpc-debian (read-only, no writes).
# Confirms: (1) the remote chain script is the one we reviewed locally and still has its
# own internal per-step flock calls (so an extra outer flock around the whole script would
# self-deadlock against them, same reasoning as preflight_C4p.sh), (2) no stale adapter/log
# state from a previous attempt under the same --out, (3) chain_C4.sh's own preconditions
# (offline/a4a.json + a4a.rows.npz, and the C4p/step2000 init-adapter it resumes from) exist,
# (4) job 1's actual inputs -- $OUT/train_lora.py (not common/train_lora.py) and all four
# --data files the first flock'd train_lora.py call reads -- exist and the remote
# train_lora.py carries the flags this run depends on, (5) whether gpu.lock is currently free
# (expected: held by the dev eval, run_eval_C4p.sh / final_C4p).
set -u
echo "=== md5sum remote chain_C4.sh ==="
md5sum /tmp/ev28/claude/chain_C4.sh
echo "=== grep flock in chain_C4.sh ==="
grep -n flock /tmp/ev28/claude/chain_C4.sh
echo "=== adapters/C4 dir ==="
ls -A /tmp/ev28/claude/adapters/C4 2>&1
echo "=== logs/C4_* ==="
ls -l /tmp/ev28/claude/logs/C4_* 2>&1
echo "=== offline/a4a.json + a4a.rows.npz precondition ==="
ls -l /tmp/ev28/claude/offline/a4a.json /tmp/ev28/claude/offline/a4a.rows.npz 2>&1
echo "=== init-adapter precondition: C4p/step2000 ==="
ls -l /tmp/ev28/claude/adapters/C4p/step2000/adapter_config.json 2>&1
echo "=== job 1's own train_lora.py (OUT=/tmp/ev28/claude, not common/) ==="
md5sum /tmp/ev28/claude/train_lora.py
echo "=== job 1's own four --data files ==="
ls -l /tmp/ev28/claude/data/distill_A4a.jsonl.gz \
      /tmp/ev28/agy/data/A7_distill_a4a.jsonl.gz \
      /tmp/ev28/agy/data/A7_distill_a4a_eps.jsonl.gz \
      /tmp/ev28/agy/data/A7_distill_mv2.jsonl.gz 2>&1
echo "=== remote train_lora.py has the flags this run depends on ==="
grep -n -- '--forbid-streams\|--val-max-rows\|--checkpoint-steps' /tmp/ev28/claude/train_lora.py | head -20
echo "=== gpu.lock currently free? (0=free, 1=held by someone else) ==="
flock -n /tmp/ev28/gpu.lock true; echo "held_by_other=$?"
echo "=== who's holding it (dev eval expected) ==="
ps -eo pid,ppid,etime,args | grep -E 'run_eval_C4p|offline_score|eval_d1lora|train_lora' | grep -v grep
