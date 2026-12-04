#!/bin/bash
# C4 pilot chain (ticket 28): distil A4a's own ensemble-mean softmax into d1-2B, starting from
# A3's adapter (offline_rule.md "Next check: C4 pilot" -- A4a's own output, once trained, is a
# deterministic function of its fixed weights with no sampling variance of its own, unlike the
# raw lookahead costs it (and every d1 adapter) was trained from, so agreement with A4a on S
# (held-out streams 4-11) measures directly whether d1 can represent A4a's decision function
# from the prompt, rather than re-deriving it from the same noisy costs expcost/softce/ecKL all
# train on).
#
# NOT launched by this change -- the task scoped this step to writing the chain and validating
# it with a smoke (run_tiny_check_C4.sh's step 4), not spending the GPU hour this would cost.
#
# Training data: claude/data/distill_A4a.jsonl.gz (claude/distill_teacher.py's output -- the
# same 149,426 streams-0-3 rows A4a itself trained on, r0_m + r0_f + agy/data/A2_la_labels, each
# row carrying its own teacher_p alongside the original fields). --init-adapter starts from A3's
# already-saved LoRA (agy/adapters/A3) instead of a fresh one, keeping A3's own LoRA config
# (r=32, alpha=64, dropout=0.05, verified against agy/adapters/A3/adapter_config.json) rather
# than re-specifying it here. --batch/--micro-batch 32/8 is A3's own effective batch
# (A3.md: batch_size=8, grad_accum=4).
#
# --max-steps 2000, not --epochs: 2000 optimizer steps at effective batch 32 touches 64,000 of
# 140,886 train rows, under half of one epoch (confirmed by claude/check_val_split.py: this
# file's own split_by_seed reproduces C3's exact held-out seeds [15, 21, 40, 60], 8540 val
# rows), so the existing epoch-boundary checkpoint (ep<N>) would never fire inside this budget.
# --checkpoint-steps 1000,2000 saves claude/adapters/C4p/step1000 and step2000 at the exact
# steps offline_rule.md's pilot reading needs, independent of epoch boundaries, and logs val
# distill loss + val agreement with the teacher at step 0 (train_lora.py's own pre-training
# log), 1000 and 2000.
#
# --max-minutes 75 on the training job: run_tiny_check_C4.sh's own smoke (20 steps, batch 32,
# A3 base), read over full (4-micro-batch) optimizer steps only (step 7 of 7 each epoch is a
# short, 1-micro-batch remainder step and was excluded), measured ~1.4 s/step -- matching C1/C2's
# own historical rate (98,183 rows / 70 min, claude/C1.md section 3, is 1.37 s per 32 rows at
# this same effective batch). 2000 steps at 1.4 s/step is ~47 min. The three val passes (step 0:
# arm_stats + distill_val_stats, two forward passes; step 1000/2000: distill_val_stats alone,
# one pass each) are read directly off claude/logs/C3_train.log's own measured cost for the
# *same* 8540-row val set at the same --micro-batch 8 (ecKL's own eval_loss/arm_stats calls,
# 14:35:11->14:37:32 and 14:37:32->14:39:54: ~141 s per full pass over these rows, the loss
# formula on top of the forward pass being negligible either way) -- 4 passes total (step 0's
# two, step 1000's one, step 2000's one) is ~9.4 min. Training + val is ~56 min; 75 min leaves a
# real margin (not just the training's own measurement error) without eating into the two
# S-scorings below (~195 s each, d1_A3.json's own measured wall_s) inside the repo's
# 90-minute-per-GPU-job rule -- 75 min train + ~6.5 min scoring + load overhead is still ~82 min.
#
# Launched detached (setsid nohup bash chain_C4p.sh &; disown, same pattern chain_C3.sh used)
# so it outlives the ssh session that started it, when/if someone does launch it. Every step
# writes its own .rc/.done; the final line always writes claude/logs/C4p_all.done (an EXIT
# trap, not a per-return-point `finish()` call, so a caller polling for that file never waits
# forever however this script ends -- offline_chain.sh's own convention, not chain_C3.sh's
# manual finish()).
set -u
ROOT=/tmp/ev28
OUT=$ROOT/claude
LOG=$OUT/logs
ADAPTER_OUT=$OUT/adapters/C4p
PY="/tmp/ev28/.venv/bin/python -B"

export PYTHONDONTWRITEBYTECODE=1 ROOT=$ROOT HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$OUT/hf_modules
export PYTHONPATH=$OUT:$ROOT/common:$ROOT/pylib:$ROOT/repo/src

mkdir -p "$LOG" "$OUT/adapters" "$OUT/offline"

trap 'date -Is > "$LOG/C4p_all.done"' EXIT

if [ -d "$ADAPTER_OUT" ] && [ -n "$(ls -A "$ADAPTER_OUT" 2>/dev/null)" ]; then
  # A stale ep<N>/step<N> directory from an earlier, unrelated run under this same --out would
  # be silently picked up by train_lora.py's own resume logic (ep<N>) or just overwritten
  # (step<N>) -- refuse instead of guessing which this invocation wants.
  echo "refusing to start: $ADAPTER_OUT already exists and is non-empty" > "$LOG/C4p_train.rc"
  exit 1
fi

date -Is > "$LOG/C4p_train.started"
flock "$ROOT/gpu.lock" $PY "$OUT/train_lora.py" \
  --data "$OUT/data/distill_A4a.jsonl.gz" \
  --text-field state_text --score-field costs --teacher-field teacher_p \
  --out "$ADAPTER_OUT" \
  --init-adapter "$ROOT/agy/adapters/A3" \
  --loss distill --lr 1e-4 --warmup-steps 100 \
  --batch 32 --micro-batch 8 \
  --epochs 2 --max-steps 2000 --checkpoint-steps 1000,2000 \
  --seed 20261204 --max-minutes 75 \
  --log "$LOG/C4p_train.log" \
  > "$LOG/C4p_train.out" 2>&1
train_rc=$?
echo "rc=$train_rc" > "$LOG/C4p_train.rc"
date -Is > "$LOG/C4p_train.done"

if [ $train_rc -ne 0 ]; then
  echo "training exited rc=$train_rc -- skipping S scoring" > "$LOG/C4p_score.rc"
  date -Is > "$LOG/C4p_score.done"
  exit 1
fi

A4A_JSON="$OUT/offline/a4a.json"
A4A_ROWS="$OUT/offline/a4a.rows.npz"
if [ ! -f "$A4A_JSON" ] || [ ! -f "$A4A_ROWS" ]; then
  echo "missing precondition: $A4A_JSON / $A4A_ROWS (run offline_chain.sh's a4a smoke first)" \
    > "$LOG/C4p_score.rc"
  date -Is > "$LOG/C4p_score.done"
  exit 1
fi
R_A4A=$($PY -c "import json; print(json.load(open('$A4A_JSON'))['R'])")

score_rc=0
for s in 1000 2000; do
  step_dir="$ADAPTER_OUT/step${s}"
  name="d1_C4p_s${s}"
  if [ ! -f "$step_dir/adapter_config.json" ]; then
    echo "skipped: $step_dir/adapter_config.json does not exist" > "$LOG/${name}.rc"
    date -Is > "$LOG/${name}.done"
    score_rc=1
    continue
  fi
  date -Is > "$LOG/${name}.started"
  flock "$ROOT/gpu.lock" $PY "$OUT/offline_score.py" --decider d1 --device cuda \
    --adapter "$step_dir" --name "$name" --out "$OUT/offline/${name}.json" \
    --a4a-rows "$A4A_ROWS" --r-a4a "$R_A4A" \
    > "$LOG/${name}.out" 2>&1
  rc=$?
  echo "rc=$rc" > "$LOG/${name}.rc"
  date -Is > "$LOG/${name}.done"
  [ $rc -ne 0 ] && score_rc=$rc
done

# Summary (CPU only, no GPU lock needed): offline_score.py's own stdout print line omits
# p_std, and the val diagnostics the task also asked for (val distill loss / val agreement
# with the teacher at step 0, 1000, 2000) only ever reached C4p_train.log -- this prints every
# number the task's own "Return" asks for in one place, written to its own log too so a caller
# does not have to re-derive it from the two JSONs and the training log by hand.
$PY - "$OUT/offline/d1_C4p_s1000.json" "$OUT/offline/d1_C4p_s2000.json" "$LOG/C4p_train.log" \
  > "$LOG/C4p_summary.out" 2>&1 <<'PYEOF'
import json
import re
import sys

for path in sys.argv[1:3]:
    try:
        d = json.load(open(path))
    except FileNotFoundError:
        print(f"{path}: not found (scoring skipped or failed)")
        continue
    print(f"{d['name']}: R={d['R']:.4f} R_const={d['R_const']:.4f} h={d['h']} "
          f"agreement_with_a4a={d['agreement_with_a4a']} "
          f"shares(s/m/l)={[round(x, 4) for x in d['arm_shares']]} "
          f"p_std(s/m/l)={[round(x, 4) for x in d['p_std']]}")

log_path = sys.argv[3]
pat = re.compile(r"(epoch 0 \(before any step\)|step (?:1000|2000)): "
                 r"val_distill_loss=\S+ val_agreement_with_teacher=\S+")
try:
    with open(log_path, encoding="utf-8") as fh:
        for line in fh:
            if pat.search(line):
                print(line.rstrip())
except FileNotFoundError:
    print(f"{log_path}: not found")
PYEOF
echo "rc=$?" > "$LOG/C4p_summary.rc"
date -Is > "$LOG/C4p_summary.done"

exit "$score_rc"
