#!/bin/bash
# offline_rule.md's d1 half of the offline fit check, run back to back under ONE outer GPU
# lock. The launcher is expected to run this script itself as `flock /tmp/ev28/gpu.lock bash
# offline_chain.sh` (not from inside this file) -- so, unlike claude/chain_C3.sh's per-job
# flock, this script never calls `flock` itself: a second `flock` on the same lock file from a
# process already holding it (the outer invocation) would block forever rather than error, and
# nothing would be there to notice. Each step below runs as a plain foreground command.
#
# No `set -e`: every step below is allowed to fail without killing the ones after it (a GPU OOM
# on one adapter should not silently erase the chance to see the other three), and the exit
# status of each is recorded in its own .rc file for the launching session to poll instead of
# being inferred from whether this script as a whole exited 0.
#
# Order: d1 base (no adapter), d1+A3, d1+C3 (ep1), d1+A1, then d1+C3's mid-epoch ep1.wip
# checkpoint -- but only the last one if ep1.wip still exists and loads as a PEFT adapter;
# C3 finished training some time ago (claude/adapters/C3/ep1 exists), so ep1.wip is normally
# gone and this step is expected to be skipped, not expected to run.
set -u
ROOT=/tmp/ev28
OUT=$ROOT/claude/offline
LOG=$OUT/logs
PY="/tmp/ev28/.venv/bin/python -B"
SCORE="$ROOT/claude/offline_score.py"

export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH=$ROOT/claude:$ROOT/common:$ROOT/pylib:$ROOT/repo/src
export HF_MODULES_CACHE=$ROOT/claude/hf_modules

mkdir -p "$OUT" "$LOG"

# A single EXIT trap, fired exactly once however this script ends (a step failing, a missing
# precondition via `exit`, or falling off the end) -- a caller polling for all.done must never
# wait forever. Deliberately not a "finish" function that itself calls `exit`: nesting another
# `exit` inside an EXIT-triggered handler is the kind of thing worth not relying on.
trap 'date -Is > "$OUT/all.done"' EXIT

A4A_JSON="$OUT/a4a.json"
A4A_ROWS="$OUT/a4a.rows.npz"
if [ ! -f "$A4A_JSON" ] || [ ! -f "$A4A_ROWS" ]; then
  echo "missing precondition: $A4A_JSON / $A4A_ROWS (run the a4a smoke first)" \
    > "$LOG/chain_precondition.rc"
  exit 1
fi
R_A4A=$($PY -c "import json; print(json.load(open('$A4A_JSON'))['R'])")
if [ -z "$R_A4A" ]; then
  echo "could not read R from $A4A_JSON" > "$LOG/chain_precondition.rc"
  exit 1
fi
echo "R_A4A=$R_A4A" > "$LOG/chain_precondition.rc"

run_step() {
  # name, adapter-dir-or-empty
  local name="$1" adapter="$2"
  date -Is > "$LOG/${name}.started"
  local extra=()
  if [ -n "$adapter" ]; then
    extra=(--adapter "$adapter")
  fi
  $PY "$SCORE" --decider d1 --device cuda "${extra[@]}" \
    --name "$name" --out "$OUT/${name}.json" \
    --a4a-rows "$A4A_ROWS" --r-a4a "$R_A4A" \
    > "$LOG/${name}.out" 2>&1
  local rc=$?
  echo "rc=$rc" > "$LOG/${name}.rc"
  date -Is > "$LOG/${name}.done"
  return $rc
}

run_step d1_base ""
run_step d1_A3 "$ROOT/agy/adapters/A3"
run_step d1_C3 "$ROOT/claude/adapters/C3/ep1"
run_step d1_A1 "$ROOT/agy/adapters/A1"

C3_WIP="$ROOT/claude/adapters/C3/ep1.wip"
if [ -f "$C3_WIP/adapter_config.json" ]; then
  run_step d1_C3_wip "$C3_WIP"
else
  echo "skipped: $C3_WIP/adapter_config.json does not exist" > "$LOG/d1_C3_wip.rc"
  date -Is > "$LOG/d1_C3_wip.done"
fi

exit 0
