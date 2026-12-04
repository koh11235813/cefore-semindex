#!/bin/bash
# Pre-flight check before launching chain_C4p.sh on hpc-debian (read-only, no writes).
# Confirms: (1) the remote chain script matches what we reviewed locally and still has its
# own internal per-step flock calls (so an extra outer flock around the whole script would
# self-deadlock against them), (2) no stale adapter/log state from a previous or still-running
# attempt, (3) whether gpu.lock is currently free.
set -u
echo "=== md5sum remote chain_C4p.sh ==="
md5sum /tmp/ev28/claude/chain_C4p.sh
echo "=== grep flock in chain_C4p.sh ==="
grep -n flock /tmp/ev28/claude/chain_C4p.sh
echo "=== adapters/C4p dir ==="
ls -A /tmp/ev28/claude/adapters/C4p 2>&1
echo "=== logs/C4p* ==="
ls -l /tmp/ev28/claude/logs/C4p* 2>&1
echo "=== gpu.lock currently free? (0=free/acquired-then-released, 1=held by someone else) ==="
flock -n /tmp/ev28/gpu.lock true; echo "held_by_other=$?"
