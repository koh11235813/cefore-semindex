#!/bin/bash
# Launch chain_C4.sh detached on hpc-debian, so it outlives this ssh session.
#
# No outer `flock /tmp/ev28/gpu.lock bash chain_C4.sh` wrapper, for the same reason
# launch_C4p.sh's own comment gives for the pilot: chain_C4.sh already takes
# "$ROOT/gpu.lock" itself around each GPU step (train_lora.py in the job loop, offline_score.py
# in the S-scoring loop, eval_d1lora.py in the frozen dev eval -- confirmed present in the
# remote copy, md5sum-identical to the local one, via preflight_C4.sh) and releases it between
# steps so agy's jobs can interleave (chain_C4.sh's own comment on this, lines 64-71). flock(2)
# locks are per open-file-description: a fresh `flock PATH` inside the script is not the same
# lock holder as an ancestor `flock PATH` wrapping the whole script, so an outer wrap would make
# the chain's own first inner flock call block forever on the lock its own ancestor holds --
# that would hold gpu.lock for good and starve every other GPU job, including agy's.
#
# preflight_C4.sh (run separately, just before this) confirmed: remote chain_C4.sh matches what
# was reviewed; adapters/C4 and logs/C4_* don't exist yet (no stale state to refuse against);
# both of chain_C4.sh's own preconditions (offline/a4a.json+a4a.rows.npz, adapters/C4p/step2000)
# exist; gpu.lock is currently held by someone else's dev eval (expected -- chain_C4.sh's first
# flock call will simply queue behind it).
set -u
mkdir -p /tmp/ev28/claude/logs
setsid nohup bash /tmp/ev28/claude/chain_C4.sh \
  > /tmp/ev28/claude/logs/C4.nohup.out 2>&1 < /dev/null &
pid=$!
disown
echo "pid=$pid"
date -Is
