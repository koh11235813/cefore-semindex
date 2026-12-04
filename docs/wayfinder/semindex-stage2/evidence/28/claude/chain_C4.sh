#!/bin/bash
# C4 full run chain (ticket 28): distil A4a's own ensemble-mean softmax into d1-2B, starting
# from the C4 pilot's own step2000 adapter (offline_rule.md's "C4p pilot result": agreement
# with A4a rose from 0.810 (A3) to 0.962 at step 2000, clearing the pilot's own >=0.92 bar --
# "run the full distillation and the dev eval"), on far more states than the pilot: the pilot's
# own 149,426 streams-0-3 rows (claude/data/distill_A4a.jsonl.gz) plus agy/A7.md's three
# distillation-state-set files (1,078,097 rows, streams 0-3 and 12-39, seeds 1-70 throughout --
# claude/smoke_load_full.py's own full-scale read confirms 1,227,523 rows total).
#
# agy/A7.md's files carry no cost field at all ({seed, stream, k, node, neighbor, policy,
# state_text, teacher_p} -- no "costs"/"scores" column), unlike claude/data/distill_A4a.jsonl.gz,
# which keeps its own costs (distill_teacher.py's output, unused by --loss distill). This only
# works because common/train_lora.py's load_rows/batch_loss were changed (this same ticket) to
# tolerate a missing score field under --loss distill specifically -- every other loss still
# requires it, unchanged. Proved on the real, full 1.23M-row mix by claude/smoke_load_full.py
# (CPU, no model) and on a real model forward by claude/logs/smoke_probe.log (CPU, --loss
# distill, a 100-costed/100-costless mix, 3 clean steps, finite loss, no crash).
#
# --val-seeds 15,21,40,60 --val-max-rows 8000: the same four held-out seeds C3/C4p used, pinned
# explicitly rather than left to --val-frac's automatic pick (which would land on a *different*
# set of seeds now that A7's rows change every seed's row count -- split_by_seed's own
# docstring) -- capped to ~8000 rows (fixed rng) because those four seeds carry every one of
# A7's 32 streams each now, ~70,194 raw rows, an 8-9x larger val pass than C4p's own ~8540-row
# one if left uncapped (confirmed by claude/smoke_load_full.py's own count on the real files).
#
# --forbid-streams 4-11: asserts no loaded row (from any of the four files) sits in
# offline_rule.md's held-out sample S range -- confirmed never fires on the real data by
# claude/smoke_load_full.py.
#
# 6000 optimizer steps at effective batch 32 (--batch 32 --micro-batch 8, A3's own effective
# batch, same as the pilot) over ~1.16M train rows is well under one epoch (~36,000 steps at
# this batch size) -- --epochs 1 is already far more than this run will ever use; --max-steps
# stops it, not an epoch boundary. At ~1.4 s/step (the pilot's own measured rate,
# chain_C4p.sh's own comment; confirmed to transfer to A7's rows too -- their state_text length
# distribution is statistically indistinguishable from distill_A4a's own, streams 12-39
# included, measured directly on the real files before trusting the estimate), 6000 steps is
# ~140 min, which does not fit one <=75-minute job -- so, like C3's own multi-job split, this
# chain loops the *same* train_lora.py command under --checkpoint-mid-epoch, --max-minutes 70
# (5 min under the task's own 75-min target, leaving room for a checkpoint-steps val pass, ~2-3
# min capped-at-8000-rows, landing after the last deadline check before a job's own save) --
# --max-steps 6000 --checkpoint-steps 3000,6000 passed IDENTICALLY to every job.
#
# This only gives exact, cumulative checkpoints because common/train_lora.py's own global_step
# (what --max-steps/--checkpoint-steps count) is now persisted across a --checkpoint-mid-epoch
# resume (module docstring's "Resume" paragraph's 2026-12-04 C4 note) instead of resetting to 0
# every invocation the way it used to -- without that fix, a second job's own --checkpoint-steps
# 3000,6000 would count from its own step 1 again and could never save the *true* cumulative
# step3000/step6000 this chain's own scoring step below depends on. Proved on tiny real data by
# claude/logs/smoke_resume_jobA.log + smoke_resume_jobB.log: job A forced-stopped after 1 step
# (wip state.json gets {"global_step": 1, "accum_steps": 1}); job B resumed, logged its own
# first processed step as "epoch 1 step 2/25" (continuing the per-epoch counter, not restarting
# it), and saved "step3" -- the TRUE cumulative step 1+2=3, not job B's own local step 2 -- then
# stopped cleanly via --max-steps=3. warmup_step (a separate, deliberately NOT persisted
# counter -- same note) was proved local-per-invocation in the same run: job B's own first
# processed step, under --warmup-steps 2, logged lr=0.00005 (= --lr * 1/2, warmup_step=1 of 2),
# exactly the "re-ramp from this invocation's own step 1" the --warmup-steps flag's help text
# already documented before this change and still does.
#
# --init-adapter claude/adapters/C4p/step2000 only takes effect on this chain's first job (no
# ep<N>/wip exists yet under --out); every later job in the loop below ignores it and resumes
# via its own wip checkpoint instead (train_lora.py's own precedence, unchanged) -- so the same
# command is simply re-run, MAX_JOBS times at most, until step6000 exists.
#
# Each loop iteration's `flock` is acquired and released separately (not held across the whole
# chain, and never wrapped in an outer flock -- preflight_C4p.sh/launch_C4p.sh's own note on why
# an outer flock around a script that flocks internally self-deadlocks applies here too), so
# agy gets the GPU between jobs exactly as spec.md's turn-taking requires. Every step writes its
# own .rc/.started/.done; the final line always writes claude/logs/C4_all.done via an EXIT trap
# (chain_C4p.sh's own convention, not chain_C3.sh's manual finish() calls -- this task's own
# kickoff names chain_C4p.sh's conventions specifically), so a caller polling for that file
# never waits forever however this script ends.
#
# NOT launched by this change -- scoped to writing the chain and validating it with the smokes
# named above, not spending the GPU hours this would cost (and the GPU is held by someone
# else's dev eval right now regardless).
set -u
ROOT=/tmp/ev28
OUT=$ROOT/claude
LOG=$OUT/logs
ADAPTER_OUT=$OUT/adapters/C4
PY="/tmp/ev28/.venv/bin/python -B"
MAX_JOBS=6  # ~140 min of training at ~70 min/job needs ~2-3 jobs (job 1 also pays for the
            # pre-training "epoch 0" val pass, ~2-3 min; a checkpoint-steps val pass lands in
            # whichever job crosses step 3000 or 6000) -- 6 gives >2x margin over that, the
            # same shape chain_C3.sh's own MAX_JOBS=4 (vs its own ~2 expected jobs) does.

export PYTHONDONTWRITEBYTECODE=1 ROOT=$ROOT HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$OUT/hf_modules
export PYTHONPATH=$OUT:$ROOT/common:$ROOT/pylib:$ROOT/repo/src

mkdir -p "$LOG" "$OUT/adapters" "$OUT/offline" "$OUT/measure"

trap 'date -Is > "$LOG/C4_all.done"' EXIT

if [ -d "$ADAPTER_OUT" ] && [ -n "$(ls -A "$ADAPTER_OUT" 2>/dev/null)" ]; then
  # A stale ep<N>/step<N> directory from an earlier, unrelated run under this same --out would
  # be silently picked up by train_lora.py's own resume logic -- refuse instead of guessing.
  echo "refusing to start: $ADAPTER_OUT already exists and is non-empty" > "$LOG/C4_train.rc"
  exit 1
fi

train_rc=1
prev_global_step=-1
for i in $(seq 1 $MAX_JOBS); do
  date -Is > "$LOG/C4_train.job${i}.started"
  flock "$ROOT/gpu.lock" $PY "$OUT/train_lora.py" \
    --data "$OUT/data/distill_A4a.jsonl.gz" \
          "$ROOT/agy/data/A7_distill_a4a.jsonl.gz" \
          "$ROOT/agy/data/A7_distill_a4a_eps.jsonl.gz" \
          "$ROOT/agy/data/A7_distill_mv2.jsonl.gz" \
    --text-field state_text --score-field costs --teacher-field teacher_p \
    --out "$ADAPTER_OUT" \
    --init-adapter "$OUT/adapters/C4p/step2000" \
    --loss distill --lr 5e-5 --warmup-steps 100 \
    --batch 32 --micro-batch 8 \
    --val-seeds 15,21,40,60 --val-max-rows 8000 \
    --forbid-streams 4-11 \
    --epochs 1 --max-steps 6000 --checkpoint-steps 3000,6000 --checkpoint-mid-epoch \
    --seed 20261204 --max-minutes 70 \
    --log "$LOG/C4_train.log" \
    > "$LOG/C4_train.job${i}.out" 2>&1
  train_rc=$?
  echo "rc=$train_rc" > "$LOG/C4_train.job${i}.rc"
  date -Is > "$LOG/C4_train.job${i}.done"

  if [ $train_rc -ne 0 ]; then
    echo "job $i exited rc=$train_rc, aborting chain" >> "$LOG/C4_train.job${i}.out"
    break
  fi
  if [ -f "$ADAPTER_OUT/step6000/adapter_config.json" ]; then
    echo "step6000 saved after job $i" >> "$LOG/C4_train.job${i}.out"
    break
  fi
  # Progress check (chain_C3.sh's own "no progress" convention, adapted to a step count instead
  # of an epoch/wip existence check, since this run never expects an epoch boundary): a wip
  # checkpoint's own global_step must have advanced past where it was before this job ran, or
  # the whole --max-minutes budget was spent on model load / val passes with no training step
  # actually taken, and looping further would not help.
  cur_global_step=$($PY -c "
import json
try:
    d = json.load(open('$ADAPTER_OUT/ep1.wip/state.json'))
    print(d.get('global_step', 0))
except FileNotFoundError:
    print(-1)
" 2>/dev/null)
  if [ "$cur_global_step" = "-1" ]; then
    echo "job $i exited rc=0 but no ep1.wip/step6000 exists -- no progress made" \
      >> "$LOG/C4_train.job${i}.out"
    train_rc=2
    break
  fi
  if [ "$cur_global_step" -le "$prev_global_step" ]; then
    echo "job $i exited rc=0 but global_step did not advance ($prev_global_step -> $cur_global_step) -- no progress made" \
      >> "$LOG/C4_train.job${i}.out"
    train_rc=2
    break
  fi
  prev_global_step=$cur_global_step
done
echo "rc=$train_rc" > "$LOG/C4_train.rc"
date -Is > "$LOG/C4_train.done"

if [ $train_rc -ne 0 ] || [ ! -f "$ADAPTER_OUT/step6000/adapter_config.json" ]; then
  echo "training did not produce $ADAPTER_OUT/step6000 (last train_rc=$train_rc) -- skipping scoring/eval" \
    > "$LOG/C4_score.rc"
  date -Is > "$LOG/C4_score.done"
  exit 1
fi

# --- S-scoring: step3000 and step6000 against the offline sample, same pattern chain_C4p.sh used ---
A4A_JSON="$OUT/offline/a4a.json"
A4A_ROWS="$OUT/offline/a4a.rows.npz"
if [ ! -f "$A4A_JSON" ] || [ ! -f "$A4A_ROWS" ]; then
  echo "missing precondition: $A4A_JSON / $A4A_ROWS (run offline_chain.sh's a4a smoke first)" \
    > "$LOG/C4_score.rc"
  date -Is > "$LOG/C4_score.done"
  exit 1
fi
R_A4A=$($PY -c "import json; print(json.load(open('$A4A_JSON'))['R'])")

score_rc=0
for s in 3000 6000; do
  step_dir="$ADAPTER_OUT/step${s}"
  name="d1_C4_s${s}"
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
echo "rc=$score_rc" > "$LOG/C4_score.rc"
date -Is > "$LOG/C4_score.done"

# --- Pick step3000 vs step6000 by agreement with A4a (ties -> later step); require both
# scoring attempts to have actually succeeded (an rc=0 JSON file, not a stale one left over
# from an earlier failed attempt under the same --out) before trusting either number. ---
S3000_RC=$(cat "$LOG/d1_C4_s3000.rc" 2>/dev/null)
S6000_RC=$(cat "$LOG/d1_C4_s6000.rc" 2>/dev/null)
if [ "$S3000_RC" != "rc=0" ] || [ "$S6000_RC" != "rc=0" ]; then
  echo "cannot pick: d1_C4_s3000.rc=$S3000_RC d1_C4_s6000.rc=$S6000_RC (scoring did not succeed for both steps)" \
    > "$LOG/C4_pick.rc"
  date -Is > "$LOG/C4_pick.done"
  exit 1
fi
PICKED=$($PY - "$OUT/offline/d1_C4_s3000.json" "$OUT/offline/d1_C4_s6000.json" <<'PYEOF'
import json
import sys

s3 = json.load(open(sys.argv[1]))
s6 = json.load(open(sys.argv[2]))
a3 = s3["agreement_with_a4a"]
a6 = s6["agreement_with_a4a"]
# Task's own tie-break rule: ties pick the later step.
picked = 6000 if a6 >= a3 else 3000
print(f"step3000 agreement_with_a4a={a3}", file=sys.stderr)
print(f"step6000 agreement_with_a4a={a6}", file=sys.stderr)
print(f"picked=step{picked}", file=sys.stderr)
print(picked)
PYEOF
)
PICK_RC=$?
if [ $PICK_RC -ne 0 ] || [ "$PICKED" != "3000" -a "$PICKED" != "6000" ]; then
  echo "pick script failed (rc=$PICK_RC, stdout=$PICKED)" > "$LOG/C4_pick.rc"
  date -Is > "$LOG/C4_pick.done"
  exit 1
fi
# 2026-12-04: the dev-eval CSV/name below is always "d1_C4" regardless of which step won, so
# nothing downstream can tell step3000 from step6000 apart just by looking at d1_C4.csv --
# recorded here, the one place that knows, for whoever reads the result later.
echo "picked=step${PICKED}" > "$LOG/C4_picked_step.txt"
echo "rc=0" > "$LOG/C4_pick.rc"
date -Is > "$LOG/C4_pick.done"

# --- Frozen dev eval on the picked checkpoint, exactly like run_eval_C4p.sh ---
date -Is > "$LOG/C4_eval.started"
flock "$ROOT/gpu.lock" $PY "$ROOT/common/eval_d1lora.py" \
  --name d1_C4 --adapter "$ADAPTER_OUT/step${PICKED}" \
  --seeds 71-80 --streams 0-39 --workers 4 --device cuda \
  --out-csv "$OUT/measure/d1_C4.csv" \
  > "$LOG/C4_eval.out" 2>&1
eval_rc=$?
echo "rc=$eval_rc" > "$LOG/C4_eval.rc"
date -Is > "$LOG/C4_eval.done"

# --- Summary (CPU only, no GPU lock needed): every number the task's own "Return" asks for, in
# one place, written to its own log too so a caller does not have to re-derive it from the two
# JSONs, the picked-step file and the training log by hand. ---
$PY - "$OUT/offline/d1_C4_s3000.json" "$OUT/offline/d1_C4_s6000.json" "$LOG/C4_train.log" \
  "$PICKED" > "$LOG/C4_summary.out" 2>&1 <<'PYEOF'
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

print(f"picked: step{sys.argv[4]} (d1_C4 in claude/measure/d1_C4.csv is this checkpoint)")

log_path = sys.argv[3]
pat = re.compile(r"(epoch 0 \(before any step\)|step (?:3000|6000)): "
                 r"val_distill_loss=\S+ val_agreement_with_teacher=\S+")
try:
    with open(log_path, encoding="utf-8") as fh:
        for line in fh:
            if pat.search(line):
                print(line.rstrip())
except FileNotFoundError:
    print(f"{log_path}: not found")
PYEOF
echo "rc=$?" > "$LOG/C4_summary.rc"
date -Is > "$LOG/C4_summary.done"

exit "$eval_rc"
