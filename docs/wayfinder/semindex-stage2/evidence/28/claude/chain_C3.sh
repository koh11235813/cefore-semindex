#!/bin/bash
# C3 chain (ticket 28): train a fresh LoRA r=32/alpha=64 (A1/A3's size -- r=16 was weaker,
# C1.md) on d1-2B with --loss ecKL (agy's A4a expected-cost + soft-KL loss, +25.97 dev on
# M_v2_full's MLP, ported onto abc_logits -- see common/train_lora.py's "ecKL" docstring
# paragraph and claude/C3.md), on the same 149,426 lookahead-cost rows A4a used (r0_m.jsonl.gz
# + r0_f.jsonl.gz + agy/data/A2_la_labels.jsonl.gz, seeds 1-70), then the frozen dev eval.
#
# One epoch over 149,426 rows is ~106 min at the 98,183-row/70-min rate C1/C2 measured, which
# does not fit the repo's 90-minute-per-GPU-job rule -- so it is split across several
# --max-minutes 80 jobs chained here via --checkpoint-mid-epoch (common/train_lora.py's
# wip_dir mechanism; proved to resume correctly on tiny data by
# claude/run_tiny_check_C3_resume.sh before this script was trusted to launch for real).
# Each loop iteration's `flock` is acquired and released separately (not held across the
# whole chain), so agy gets the GPU between jobs exactly as spec.md's turn-taking requires.
#
# Launched detached (setsid nohup bash chain_C3.sh &; disown, same pattern
# claude/headroom2/launch_both.sh used) so it outlives the ssh session that started it. Every
# step writes its own .rc/.done so the launching session can poll progress without watching
# this process; the final line always writes claude/logs/C3_all.done, on every exit path
# (success, a training job failing, or no progress being made), so a caller polling for that
# file never waits forever even if something above it goes wrong.
set -u
ROOT=/tmp/ev28
OUT=$ROOT/claude
LOG=$OUT/logs
ADAPTER_OUT=$OUT/adapters/C3
MAX_JOBS=4  # 4 * 80 min = 320 min of training budget; ~106 min/epoch needs ~2 jobs, so this
            # caps the chain well above what's expected without letting a stuck resume loop
            # (job exits rc=0 but makes no progress) run forever.

export PYTHONDONTWRITEBYTECODE=1 ROOT=$ROOT HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$OUT/hf_modules
export PYTHONPATH=$OUT:$ROOT/common:$ROOT/pylib:$ROOT/repo/src

mkdir -p "$LOG" "$OUT/adapters" "$OUT/measure"

finish() {
  # Always the last thing this script does, on every exit path (advisor review point: a
  # failed chain must not leave the main session waiting on C3_all.done forever).
  date -Is > "$LOG/C3_all.done"
  exit "${1:-0}"
}

if [ -d "$ADAPTER_OUT" ] && [ -n "$(ls -A "$ADAPTER_OUT" 2>/dev/null)" ]; then
  # advisor review point: a stale ep<N>(.wip) directory from an earlier, unrelated run under
  # this same --out would be silently "resumed" by train_lora.py's own resume logic -- refuse
  # instead of guessing whether that is what this invocation wants.
  echo "refusing to start: $ADAPTER_OUT already exists and is non-empty" > "$LOG/C3_train.rc"
  finish 1
fi

train_rc=1
for i in $(seq 1 $MAX_JOBS); do
  date -Is > "$LOG/C3_train.job${i}.started"
  flock "$ROOT/gpu.lock" /tmp/ev28/.venv/bin/python -B "$OUT/train_lora.py" \
    --data "$OUT/data/r0_m.jsonl.gz" "$OUT/data/r0_f.jsonl.gz" "$ROOT/agy/data/A2_la_labels.jsonl.gz" \
    --text-field state_text --score-field costs \
    --out "$ADAPTER_OUT" \
    --epochs 1 \
    --lora-r 32 --lora-alpha 64 \
    --loss ecKL --warmup-steps 200 --lr 1e-4 \
    --checkpoint-mid-epoch \
    --seed 20261204 \
    --max-minutes 80 \
    --log "$LOG/C3_train.log" \
    > "$LOG/C3_train.job${i}.out" 2>&1
  train_rc=$?
  echo "rc=$train_rc" > "$LOG/C3_train.job${i}.rc"
  date -Is > "$LOG/C3_train.job${i}.done"

  if [ $train_rc -ne 0 ]; then
    echo "job $i exited rc=$train_rc, aborting chain" >> "$LOG/C3_train.job${i}.out"
    break
  fi
  if [ -f "$ADAPTER_OUT/ep1/adapter_config.json" ]; then
    echo "epoch 1 saved after job $i" >> "$LOG/C3_train.job${i}.out"
    break
  fi
  if [ ! -d "$ADAPTER_OUT/ep1.wip" ]; then
    # rc=0 but neither the finished epoch nor a wip checkpoint exists: this invocation made no
    # progress at all (e.g. the whole --max-minutes budget was consumed by model load before
    # the first step). Chaining more jobs would not help, so stop instead of looping to MAX_JOBS.
    echo "job $i exited rc=0 but neither ep1 nor ep1.wip exists -- no progress made" \
      >> "$LOG/C3_train.job${i}.out"
    train_rc=2
    break
  fi
done
echo "rc=$train_rc" > "$LOG/C3_train.rc"
date -Is > "$LOG/C3_train.done"

if [ $train_rc -ne 0 ] || [ ! -f "$ADAPTER_OUT/ep1/adapter_config.json" ]; then
  echo "training did not produce $ADAPTER_OUT/ep1 (last train_rc=$train_rc) -- skipping eval" \
    > "$LOG/C3_eval.rc"
  date -Is > "$LOG/C3_eval.done"
  finish 1
fi

date -Is > "$LOG/C3_eval.started"
flock "$ROOT/gpu.lock" /tmp/ev28/.venv/bin/python -B "$ROOT/common/eval_d1lora.py" \
  --name d1_C3 --adapter "$ADAPTER_OUT/ep1" \
  --seeds 71-80 --streams 0-39 --workers 4 --device cuda \
  --out-csv "$OUT/measure/d1_C3.csv" \
  > "$LOG/C3_eval.out" 2>&1
eval_rc=$?
echo "rc=$eval_rc" > "$LOG/C3_eval.rc"
date -Is > "$LOG/C3_eval.done"

finish "$eval_rc"
