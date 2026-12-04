#!/bin/bash
# Launch chain_C4p.sh detached on hpc-debian, so it outlives this ssh session.
#
# 2026-12-04 deviation from the kickoff's literal command: dropped the outer
# `flock /tmp/ev28/gpu.lock bash chain_C4p.sh` wrapper. chain_C4p.sh already takes
# "$ROOT/gpu.lock" itself around each GPU step (train_lora.py at line 75, offline_score.py
# at line 117 -- confirmed present in the remote copy, md5sum-identical to the local one,
# via a separate read-only preflight ssh). flock(2) locks are per open-file-description, not
# per process: a fresh `flock PATH` inside the script opens its own new fd to the same path
# and is NOT the same lock holder as an ancestor `flock PATH` wrapping the whole script, so the
# outer wrap would make the first inner flock call block forever on the lock its own ancestor
# holds -- confirmed empirically with a local nested-flock test (inner call timed out while the
# outer held the lock). That self-deadlock would hold gpu.lock for good, starving every other
# GPU job, while this chain's own header already documents the no-outer-flock launch pattern
# ("setsid nohup bash chain_C3.sh &; disown, same pattern chain_C3.sh used") used below.
set -u
mkdir -p /tmp/ev28/claude/logs
setsid nohup bash /tmp/ev28/claude/chain_C4p.sh \
  > /tmp/ev28/claude/logs/C4p.nohup.out 2>&1 < /dev/null &
echo "pid=$!"
date -Is
