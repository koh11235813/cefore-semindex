#!/usr/bin/env python3
"""TASK T: train a LoRA adapter on LiquidAI/d1-2B as the poll-interval decider.

Reads one or more `la_labels` `.jsonl.gz` files (evidence/26 `gen_dagger.py`'s own row shape:
one JSON object per line with `seed`, `text_legend`/`text_nolegend`, and a 3-entry `scores`
list in ARMS order -- short/3.695s, mid/6.0s, long/10.043s, the same order `d1lora.ORDER` and
`d1lora.abc_logits` use, so no reordering happens anywhere in this file). Every row's `seed`
is asserted <= `MAX_TRAIN_SEED` (spec.md section 1: "training data only seeds 1-70" -- this is
the one gate between a mis-ranged label file and training on dev/final/never-used seeds).

The prompt for each row is built only through `d1lora.build_prompt`/`d1lora.abc_logits`, so a
label row's text goes through exactly the tokenization, packing and attention mask
`model.system_one` itself uses (the train/serve parity `d1lora.py`'s module docstring and
`smoke_lora.py` establish) -- this file never re-renders or re-tokenizes a state text itself.

Loss (spec.md TASK T): `--loss {expcost,softce}`, default `expcost` (unchanged from before this
flag existed, so every ticket-28 `C1` command still reproduces its original first-step loss
byte for byte -- see "softce" below for why a second option was added at all).

`expcost` (the original, still the default): expected normalised cost per row,

    sum_i softmax(abc_logits / T)_i * (c_i - min_j c_j) / S

averaged over the micro-batch, where `T` is the calibration temperature (`--temperature`,
default `d1lora.calibration_temperature(model)` read off the loaded checkpoint, never the
hardcoded constant, so a revision bump shows up as a changed default instead of a silently
stale one) and `S` is a fixed scale (`--scale`, default one poll's weight,
104.29595912307323 -- `LBL.WEIGHT` in evidence/26 `eval_harness.py`, the per-poll cost unit
`score_ms = delay_ms + LBL.WEIGHT * polls` already uses, so the loss and the eval metric speak
the same units). An optional `--ce-weight` auxiliary term adds
`ce_weight * cross_entropy(abc_logits, argmin(scores))`, averaged the same way, in case the
expected-cost loss alone trains too slowly early on (smoke_lora.py's own toy loss is this same
cross-entropy-to-best-arm, used there only to prove gradients flow, never as the real loss).

2026-12-04 C1 collapse fix: `expcost`'s gradient w.r.t. a row's logits is
`p_i * (c_i - E_p[c])` (the policy-gradient form of this loss) -- once `p` saturates onto one
arm (`p_i` near 1 for that arm, near 0 for the other two), *every* term in that gradient goes
to zero regardless of how wrong the saturated arm is, because both the `p_i` factor on the
wrong arms and the `(c_i - E_p[c])` factor on the saturated arm vanish together. There is no
restoring force once this happens, and ticket 28's `C1` attempt (r=16, lr=1e-4, no warmup)
collapsed to exactly one constant arm in epoch 1 and a *different* constant arm in epoch 2
(see `claude/C1.md`) -- consistent with an early, accidental saturation the gradient could
never climb back out of.

`softce` fixes this by training toward a *soft* target distribution instead of a hard
expectation, so the gradient is a plain cross-entropy gradient `p - q` that never vanishes
except exactly at `p == q`:

    q_i = softmax(-(c_i - min_j c_j) / tau)_i          (tau: --tau, default 104.29595912307323,
                                                         the same one-poll-weight unit as --scale)
    loss = cross_entropy(q, p) = -sum_i q_i * log(softmax(abc_logits / T)_i)

`T` is the same calibration temperature `expcost` uses (`--temperature`), so `p` is read off
the model's served distribution either way -- `softce` only changes what `p` is trained toward,
not how `p` itself is computed from `abc_logits`.

`ecKL` (ticket 28 C3, 2026-12-04): agy's A4 premise test (`agy/A4.md`, `agy/A4_train_eval.py`
`train_one_variant`'s `"expcost_kl"` branch) trained `M_v2_full`'s 369-dim MLP from scratch on
149,426 lookahead-cost rows with a loss `w_ec * loss_ec + w_kl * loss_kl` and scored +25.97 dev
gain (+6.69 over `M_v2_full`, +7.08 over `L_v2` -- `agy/A4.md` section 4), confirmed
independently three times (`claude/review_A4a_stats.py`, `claude/review_A4a_rerun.py`,
`claude/review_A4a_stats.txt`). `ecKL` ports that loss onto `abc_logits` so d1-2B can be
trained the same way, on the same 149,426 rows:

    z = abc_logits / T                                 (T: --temperature, same as expcost/softce)
    loss_ec = mean_rows[ sum_i softmax(z / t_ec)_i * (c_i - min_j c_j) / 100 ]  (--t-ec, def 0.5)
    q_i     = softmax(-(c_i - min_j c_j) / tau_kl)_i                        (--tau-kl, def 150.0)
    loss_kl = mean_rows[ KL(q || softmax(z)) ]            (batchmean, PyTorch's kl_div form)
    loss    = w_ec * loss_ec + w_kl * loss_kl          (--w-ec def 1.0, --w-kl def 0.5)

A4a's MLP has no separate calibration step: its own raw `model(xb)` logits are "z" directly.
d1-2B's `abc_logits` are not -- every other loss in this file reads the served policy as
`softmax(abc_logits / T)`, `T` the checkpoint's own calibration temperature, never 1 -- so
`z = abc_logits / T` is the substitution that makes "z" mean the same thing in both settings
(the model's own served pre-softmax logits), not raw `abc_logits` (which would feed an
uncalibrated distribution through `t_ec`/`tau_kl`, numbers A4a chose for a differently-scaled
MLP output). This is not a guess: `agy/A3_train.py`'s own `compute_batch_loss` -- the loss A1
and A3 actually trained with on this same checkpoint -- makes the identical substitution
(`cal_logits = raw_logits / cal_temp`, then `t_ec`/`tau_kl`/`w_ec`/`w_kl` applied to
`cal_logits`), so `ecKL` with `T = calibration_temperature(model)` is the loss A1/A3 already
ran, not a new one. One difference from `A3_train.py`'s own per-row Python loop: that code
calls `kl_div(..., reduction="sum")` once per row then averages the rows, which is
arithmetically identical to this file's single `reduction="batchmean"` call over the whole
micro-batch (both equal `sum_over_rows_and_classes(q * (log q - log_p)) / n_rows`) -- checked
on random tensors by `claude/review_eckl_equiv.py` before this flag was trusted on real data.
The `/ 100` is A4a's own fixed unit constant, unrelated to `--scale`'s 104.29595912307323
(`eval_harness.LBL.WEIGHT`, a different unit used only by `expcost`/`softce`) -- kept as a bare
literal here, the same way `agy/A3_train.py` keeps it bare, rather than promoted to a flag
nothing was asked to tune.

`distill` (ticket 28 C4 pilot, 2026-12-04): `offline_rule.md`'s "Next check: C4 pilot" --
four of five non-collapsed d1 adapters, trained the same way `agy/A4.md`'s `A4a` MLP was
(against each row's own lookahead `costs`, which carry real sampling noise -- every row's
`pass_std` field), sit at +16.5..+18.1 dev gain while `A4a`, trained on the identical rows and
costs, reaches +25.97. `distill` tests a different question than "a better loss on the same
noisy costs": whether d1 can directly represent the decision function `A4a`'s own training
already converged to. `A4a`'s output on a row, once trained, is a deterministic function of
its fixed weights (no sampling variance of its own, unlike the raw costs it was trained from),
so this loss trains toward that output instead of the raw lookahead costs:

    teacher_p_i  (a per-row field this file reads, never computes -- see `--teacher-field`)
    loss = -sum_i teacher_p_i * log_softmax(abc_logits / T)_i

`T` is the same calibration temperature `expcost`/`softce`/`ecKL` all divide `abc_logits` by
(never 1), for the same reason `ecKL`'s paragraph above gives: `teacher_p` has to be compared
against the model's own *served* distribution, not its raw logits. `teacher_p` is precomputed
per row by `claude/distill_teacher.py` (A4a's ensemble-mean logits, softmaxed at T=1, the same
convention `offline_rule.md`'s Result table reports A4a's own p_std under) and read from
`--teacher-field` (default `teacher_p`) the same way `--text-field`/`--score-field` read the
prompt text and the lookahead costs -- `load_rows` only extracts it when `--loss distill` is
selected, so every other loss's row shape is unchanged.

2026-12-04 C4 (ticket 28, full run): `distill`'s own loss formula above never reads a row's
`costs` at all, so it is the one loss that can train on a row with no cost field whatsoever --
`agy/A7.md`'s three distillation-state-set files (`{seed, stream, k, node, neighbor, policy,
state_text, teacher_p}`) carry none. `load_rows`'s `require_scores=False` (only ever passed
when `--loss distill` is selected -- see its own docstring) lets such a row through without a
`"scores"` key, and `batch_loss`'s `costs`/`min_cost` tensors are now built inside the
`expcost`/`softce`/`ecKL` branches that actually use them, not once unconditionally at the top
of the function, for exactly this reason: a row missing `"scores"` would otherwise `KeyError`
on `--loss distill` the moment any of C4's A7 rows reached this function. `--ce-weight`'s own
auxiliary term (added after every branch) still reads whichever branch's `costs`/`min_cost` ran
-- combining `--ce-weight` with `--loss distill` on a row missing `"scores"` is not supported
(an `UnboundLocalError` naming `costs` there is the honest failure; `main()` also refuses this
combination up front, before any GPU work, once it has seen whether any loaded row lacks a
score field).

`--init-adapter DIR`: start training from an already-saved PEFT adapter (`d1lora.load_d1`'s
`adapter_dir=`, which loads it `is_trainable=True` and keeps its own saved `LoraConfig` --
`--lora-r`/`--lora-alpha`/`--lora-dropout` are then ignored, logged as such, not silently
overridden) instead of a fresh `lora_config(...)`. Only takes effect when `--out` holds no
checkpoint yet (`last_saved_epoch`/`load_wip_state` both None) -- a resumed run always resumes
its own `--out`, same precedence `elif resume_epoch is not None` already had, `--init-adapter`
never overrides it.

`--max-steps`/`--checkpoint-steps`: the C4 pilot trains 2000 optimizer steps, under half
(~45%) of one epoch over 149,426 rows (~4403 steps/epoch at effective batch 32), so the existing
epoch-boundary (`ep<N>`) and mid-epoch-on-timeout (`ep<N>.wip`) checkpoints would never fire
inside that budget. `--max-steps N` stops training the moment `global_step` reaches `N`
(checked right after `opt.step()`, like the existing `--max-minutes` deadline check, and taking
the same `stopped_early = True; break` path so a max-steps stop can never fall through to the
end-of-epoch code and save a partial epoch as `ep<N>`). `--checkpoint-steps "1000,2000"` saves
an adapter to `OUT/step<N>` (a name `EPOCH_DIR_RE` does not match, so these checkpoints are
invisible to `last_saved_epoch`/resume -- they are read-only artifacts for `offline_score.py`
to score, never a point this file itself resumes from) and logs val loss (plus, for `--loss
distill`, val agreement with the teacher) at that exact step, in addition to the pre-training
"epoch 0" log every run already has. `N` in both flags counts `global_step`, the persisted,
cross-job counter the "Resume" paragraph's 2026-12-04 C4 note below describes -- not
`warmup_step`, which stays local to one invocation.

LoRA: `--lora-r/--lora-alpha/--lora-dropout`, targets fixed at exactly what `smoke_lora.py`'s
`_lora_config`/`check_3_lora_on_path` already proved sits on `system_one`'s serving path and
survives `fuse_projections` (q/k/v/o_proj, conv.in_proj/out_proj, feed_forward.w1/w2/w3 on the
text tower only; `gate_proj` excluded -- its output is 16-wide, narrower than any sane `r`).
`torch.manual_seed(--seed)` runs immediately before `d1lora.load_d1`, every time, fresh adapter
or resumed one: the task's own requirement ("LoRA must be seeded with torch.manual_seed before
load_d1(lora_config=...)"), kept unconditional here so a resumed run's RNG state the same way a
fresh run's is, rather than only on the branch that happens to need it for weight init.

Resume: `--out` is scanned for `ep<N>` directories; the highest `N` is reloaded with
`d1lora.load_d1(adapter_dir=...)` and training continues at epoch `N + 1`. A restart after a
mid-epoch interruption (the GPU lock timing the job out, `--max-minutes` firing) redoes the
interrupted epoch from the last saved one -- this file does not checkpoint inside an epoch, so
"resume from the last saved epoch" is exact: there is never a half-epoch adapter on disk.

2026-12-04 C4 (ticket 28, full run): `--max-steps`/`--checkpoint-steps` used to count and name
checkpoints off `global_step`, a plain local variable reset to 0 at the top of every invocation
-- fine for C4p's pilot (2000 steps fit one 75-minute job) but wrong the moment a step-based
target has to span several `--checkpoint-mid-epoch`-resumed jobs, the shape C4's own ~1.23M-row
dataset needs (one epoch is ~38,400 steps at this effective batch, so waiting for an epoch
boundary the way C3 did is not an option; `--max-steps 6000` has to mean 6000 steps *total*,
not 6000 more every time a job restarts). `global_step` is now split into two counters: a
`warmup_step` that keeps the *old* `global_step`'s exact per-invocation-local meaning (reset to
0 every invocation, the only thing `--warmup-steps`' ramp reads -- unchanged, so a resumed run's
warmup still re-ramps from this invocation's own step 1, the "Adam's state is already re-created
fresh on every resume" convention above and the `--warmup-steps` flag's own help text both
already document, and this change does not touch); and `global_step` itself, now persisted in
the `--checkpoint-mid-epoch` wip state (`save_wip_checkpoint`'s own state dict gets a
`global_step`/`accum_steps` key) and restored from it on a wip resume, so `--max-steps`/
`--checkpoint-steps` read a count of optimizer steps *since this --out was first created*,
across however many jobs it took, not since the last resume. `accum_steps` is asserted to match
the wip checkpoint's saved value the same way `--seed`/`--micro-batch` already are -- a changed
`--batch`/`--micro-batch` between jobs would otherwise desync which fraction of a step the saved
`global_step` actually represents. A wip checkpoint saved before this change has no
`global_step`/`accum_steps` keys; both are read with `.get(..., 0)`/`.get(..., accum_steps)` so
an old checkpoint still loads, falling back to "nothing counted yet" rather than refusing to
resume. An `ep<N>` whole-epoch-boundary resume does *not* carry `global_step` forward (no run
this file has driven ever crosses an epoch boundary under `--max-steps`, so nothing exercises
that path yet) -- a future run that needs both would have to add the same bookkeeping there.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import shutil
import sys
import time

# Must run before transformers (via d1lora) is imported by anything: see d1lora.py's own
# header comment on HF_MODULES_CACHE needing to land before transformers.utils.hub's
# module-level constant is set, and the repo's hard rule against ever reading an HF token.
ROOT = os.environ.get("ROOT", "/tmp/ev28")
os.environ["ROOT"] = ROOT
_HF_MODULES = os.path.join(ROOT, "common", "hf_modules")
os.makedirs(_HF_MODULES, exist_ok=True)
os.environ.setdefault("HF_MODULES_CACHE", _HF_MODULES)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1lora as DL  # noqa: E402

MAX_TRAIN_SEED = 70  # spec.md section 1: training data (labels, DAgger rows, teacher rows) is
                     # seeds 1-70 only; 71-80 is dev, 81-100 is final, 121-160 is never used.
DEFAULT_SCALE = 104.29595912307323  # one poll's weight (evidence/26 eval_harness.LBL.WEIGHT).
EPOCH_DIR_RE = re.compile(r"^ep(\d+)$")


# --------------------------------------------------------------------------------------------- #
# Loading la_labels rows.
# --------------------------------------------------------------------------------------------- #
def load_rows(paths, text_field, score_field, teacher_field=None, require_scores=True,
              forbid_stream_range=None):
    """Every row of every path in `paths`, as `{"seed", "text", "src"}` (plus `"scores"` when
    the row has one, and `"teacher_p"` when `teacher_field` is given).

    `text_field`/`score_field` name the la_labels columns to read (defaults match evidence/26
    `gen_dagger.py`'s own row shape: `text_legend` is what `prefill.rendered(row)`'s default
    `legend=True` produces, which is exactly what `decider.text_of` -- the function L's own
    `__call__` and the la_labels generator both call -- renders as the model's input; `scores`
    is the 3-entry `[short, mid, long]` cost list in `d1lora.ORDER`/ARMS order already).

    `teacher_field` (2026-12-04, C4 pilot): `None` for every pre-existing call (`expcost`/
    `softce`/`ecKL` never read it, so their row shape is unchanged) -- `main()` only passes it
    when `--loss distill` is selected, since that is the only loss that needs a per-row teacher
    distribution at all. When given, each row's `obj[teacher_field]` (`claude/distill_teacher.py`'s
    `teacher_p`, by default) is read and length-checked the same way `scores` already is.

    `require_scores` (2026-12-04, C4 full run): `True` for every pre-existing call -- a row
    missing `score_field` still fails with a bare `KeyError` on `obj[score_field]` below,
    unchanged. `main()` only passes `False` when `--loss distill` is selected: `agy/A7.md`'s
    three distillation-state-set files carry no cost field at all (`{seed, stream, k, node,
    neighbor, policy, state_text, teacher_p}`), and `distill`'s own loss (module docstring's
    "distill" paragraph) never reads a row's costs, only its precomputed `teacher_p` -- so a
    row with no `score_field` key is let through with no `"scores"` entry, rather than refused,
    only in that one case. A row that *does* have `score_field` still gets it read and
    length-checked regardless of `require_scores` (e.g. `claude/distill_teacher.py`'s own
    output keeps its original `costs`, unused by `distill` but not stripped either).

    `forbid_stream_range` (2026-12-04, C4 full run): `None` (off) for every pre-existing call.
    `main()` passes an inclusive `(lo, hi)` pair (from `--forbid-streams`) to assert every row
    carrying a `"stream"` field (`agy/A7.md`'s files always do; so does every file this
    function has loaded so far, via `distill_teacher.py`'s own pass-through of each row's
    `stream`) does not fall in that range -- `offline_rule.md`'s sample S is built from streams
    4-11, held out of every decider's training on purpose (A4a/A3/C3 never trained on them
    either), so training C4 on an A7 row that leaked into that range would contaminate the one
    check this effort trusts to compare a trained d1 against A4a's own fit. Opt-in, not
    unconditional, because a future caller's files carrying a `"stream"` field for an unrelated
    reason should not be assumed to want this particular range forbidden just because this one
    does.

    Every row's `seed` is checked against `MAX_TRAIN_SEED` here, not later: a label file with
    one bad row fails the whole load immediately, with the file and line number that caused it,
    rather than silently training on a handful of dev/final-range rows mixed into a large batch
    of legitimate ones.
    """
    rows = []
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                seed = int(obj["seed"])
                assert seed <= MAX_TRAIN_SEED, (
                    f"{path}:{lineno}: seed {seed} > {MAX_TRAIN_SEED} -- spec.md section 1 "
                    "restricts training data to seeds 1-70")
                row = {
                    "seed": seed,
                    "text": obj[text_field],
                    "src": f"{path}:{lineno}",
                }
                if require_scores or score_field in obj:
                    scores = obj[score_field]
                    assert len(scores) == 3, (
                        f"{path}:{lineno}: {score_field!r} must have 3 entries (short, mid, "
                        f"long), got {len(scores)}")
                    row["scores"] = [float(x) for x in scores]
                if forbid_stream_range is not None and "stream" in obj:
                    lo, hi = forbid_stream_range
                    stream = int(obj["stream"])
                    assert not (lo <= stream <= hi), (
                        f"{path}:{lineno}: stream {stream} is in the forbidden range "
                        f"{lo}..{hi} (offline_rule.md's held-out sample S) -- training on it "
                        "would contaminate that check")
                if teacher_field is not None:
                    teacher_p = obj[teacher_field]
                    assert len(teacher_p) == 3, (
                        f"{path}:{lineno}: {teacher_field!r} must have 3 entries (short, mid, "
                        f"long), got {len(teacher_p)}")
                    row["teacher_p"] = [float(x) for x in teacher_p]
                rows.append(row)
    if not rows:
        raise ValueError(f"no rows loaded from {paths!r}")
    return rows


def split_by_seed(rows, val_frac, split_seed, val_seeds=None, val_max_rows=None):
    """~`val_frac` of `rows`, held out whole seed at a time, never row at a time.

    A row-level random split would let the same seed's rows land in both halves, so a
    validation loss computed that way would partly be measuring memorisation of a seed's
    specific trajectories rather than generalisation to an unseen one. Seeds are shuffled under
    `split_seed` -- a *different* knob from `--seed` (the LoRA init/training RNG) -- so which
    seeds are held out stays fixed across reruns that only change the training seed, and the
    dev-style "same split every time" property this needs holds without extra bookkeeping.

    `val_seeds` (2026-12-04, C4 full run): `None` for every pre-existing call, which keeps the
    automatic selection above exactly as it was. When given (`main()`'s `--val-seeds`), it
    overrides that selection entirely with this fixed set of seeds. C3/C4p's own held-out split
    (seeds 15, 21, 40, 60) only ever came out of the automatic `val_frac`/`split_seed`
    accumulation above because both trained on the one 149,426-row file this split was first
    derived against; C4 adds `agy/A7.md`'s three much larger files, which changes every seed's
    row count and would shift that same accumulation onto a *different* set of seeds for the
    same `split_seed` -- so comparing C4's dev numbers against C3/C4p on the same held-out
    states needs the seeds pinned explicitly, not left to a coincidence that no longer holds
    once the row counts change.

    `val_max_rows` (2026-12-04, C4 full run): `None` for every pre-existing call (every held-out
    row is scored, as before). When given, the *scored* val set returned is capped to this many
    rows, a fixed-rng (`random.Random(split_seed)`, not a new knob) sample of the full held-out-
    seed set -- the *train* exclusion below is unaffected either way: every row whose seed is
    in `val_seeds` leaves `train_rows` whole-seed, capped or not; only how many of those excluded
    rows a val pass actually scores is capped. Needed because C4's four held-out seeds carry
    every one of A7's 32 streams each (not just C3/C4p's four streams), ~70,200 rows total for
    seeds 15/21/40/60 across all four C4 training files -- an 8-9x larger val pass than C4p's
    own ~8540-row one (whose measured cost, offline_rule.md's own timing notes, is the few-
    minutes-per-pass budget `--checkpoint-steps` needs to stay inside).
    """
    if val_seeds is None:
        by_seed = {}
        for r in rows:
            by_seed.setdefault(r["seed"], []).append(r)
        seeds = sorted(by_seed)
        rng = random.Random(split_seed)
        rng.shuffle(seeds)

        target = len(rows) * val_frac
        picked, val_count = [], 0
        for s in seeds:
            if val_count >= target:
                break
            picked.append(s)
            val_count += len(by_seed[s])
        held_out = set(picked)
    else:
        held_out = set(val_seeds)

    train_rows = [r for r in rows if r["seed"] not in held_out]
    val_rows = [r for r in rows if r["seed"] in held_out]
    if val_max_rows is not None and len(val_rows) > val_max_rows:
        val_rows = random.Random(split_seed).sample(val_rows, val_max_rows)
    return train_rows, val_rows, sorted(held_out)


# --------------------------------------------------------------------------------------------- #
# LoRA config and loss.
# --------------------------------------------------------------------------------------------- #
def lora_config(r, alpha, dropout):
    """The exact target-module regex `smoke_lora.py`'s `_lora_config` used and
    `check_3_lora_on_path`/`check_3_each_kind_on_path` proved: anchored on
    `model.language_model.layers.<N>.` so it can never reach `model.vision_tower` (which shares
    every one of these leaf names), and excludes `gate_proj` (16-wide output, narrower than any
    sane `r`). Kept byte-identical to the proven regex rather than re-derived, so a LoRA this
    file attaches is the same shape the smoke test already confirmed survives
    `fuse_projections` and sits on `system_one`'s serving path."""
    from peft import LoraConfig

    target = (r"^model\.language_model\.layers\.\d+\."
              r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
              r"feed_forward\.(w1|w2|w3)|conv\.(in_proj|out_proj))$")
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target,
                      bias="none", init_lora_weights=True)  # B zero, A Kaiming (PEFT default)


def batch_loss(model, rows, temperature, scale, ce_weight, loss_kind="expcost", tau=None,
               tau_kl=None, t_ec=None, w_ec=None, w_kl=None):
    """Mean, over `rows`, of the main loss (`--loss`: `expcost`, `softce`, `ecKL` or `distill`)
    plus the optional CE-to-best-arm term.

    `abc_logits` is called once on the whole micro-batch (not row by row): this is the padded,
    grad-on path `smoke_lora.py` check (2b) measured against the unpadded path and found a
    small, real, *expected* probability gap on (~1e-2 on the checkpoint smoke_lora.py ran
    against) -- training on this padded path and serving one row at a time is exactly the
    documented mismatch `d1lora.abc_logits`'s own docstring calls out, not a bug introduced
    here.
    """
    texts = [r["text"] for r in rows]
    logits = DL.abc_logits(model, texts).float()

    # 2026-12-04 C4 (ticket 28, full run): `costs`/`min_cost` used to be built once, here,
    # unconditionally -- harmless while every caller's rows all carried a `"scores"` key, but a
    # `KeyError` the moment one doesn't (`agy/A7.md`'s files, loaded with `--loss distill`,
    # never have one -- module docstring's "distill" paragraph). Only `distill` below never
    # reads `costs`/`min_cost` at all, so each of the other three branches now builds its own
    # (duplicated three times rather than factored out, matching `distill_val_stats`'s own
    # "duplicated, not called" convention below) -- `--ce-weight`'s tail reuses whichever of
    # them ran; see the module docstring's "distill" paragraph for why that combination with a
    # costless row is not supported.
    if loss_kind == "expcost":
        costs = torch.tensor([r["scores"] for r in rows], dtype=torch.float32,
                             device=next(model.parameters()).device)
        min_cost = costs.min(dim=-1, keepdim=True).values
        probs = torch.softmax(logits / temperature, dim=-1)
        expected_cost = (probs * (costs - min_cost)).sum(dim=-1) / scale
        loss = expected_cost.mean()
    elif loss_kind == "softce":
        # 2026-12-04 C1 collapse fix (see module docstring "softce fixes this"): cross-entropy
        # toward a soft target `q`, computed from log_softmax directly (never `log(probs)`) so
        # a saturated `p` (the exact failure mode C1 hit) never divides by/logs a near-zero
        # float; `nll` below is `-sum_i q_i * log_softmax(logits/T)_i`, algebraically identical
        # to `cross_entropy(q, p)` but numerically safe at saturation.
        costs = torch.tensor([r["scores"] for r in rows], dtype=torch.float32,
                             device=next(model.parameters()).device)
        min_cost = costs.min(dim=-1, keepdim=True).values
        q = torch.softmax(-(costs - min_cost) / tau, dim=-1)
        log_p = torch.log_softmax(logits / temperature, dim=-1)
        loss = -(q * log_p).sum(dim=-1).mean()
    elif loss_kind == "ecKL":
        # 2026-12-04 C3 (ticket 28): port of agy's A4a loss -- see this module's docstring's
        # "ecKL" paragraph for the full derivation and why `logits / temperature` (not raw
        # `logits`) is the right substitution for A4a's raw MLP logits.
        costs = torch.tensor([r["scores"] for r in rows], dtype=torch.float32,
                             device=next(model.parameters()).device)
        min_cost = costs.min(dim=-1, keepdim=True).values
        z = logits / temperature
        adv = costs - min_cost
        probs_ec = torch.softmax(z / t_ec, dim=-1)
        loss_ec = (probs_ec * (adv / 100.0)).sum(dim=-1).mean()
        target_p = torch.softmax(-adv / tau_kl, dim=-1)
        log_p = torch.log_softmax(z, dim=-1)
        loss_kl = torch.nn.functional.kl_div(log_p, target_p, reduction="batchmean")
        loss = w_ec * loss_ec + w_kl * loss_kl
    elif loss_kind == "distill":
        # 2026-12-04 C4 pilot (ticket 28): soft cross-entropy against A4a's own ensemble-mean
        # softmax, a deterministic function of A4a's fixed weights once trained (see module
        # docstring's "distill" paragraph for why -- A4a reaches +25.97 dev from these same
        # rows' lookahead costs, d1 adapters trained directly on the costs stall at +16.5..+21).
        # `rows` here must each carry a `"teacher_p"` key (`load_rows`'s `teacher_field`, set
        # only when `--loss distill` is selected).
        teacher_p = torch.tensor([r["teacher_p"] for r in rows], dtype=torch.float32,
                                 device=next(model.parameters()).device)
        log_p = torch.log_softmax(logits / temperature, dim=-1)
        loss = -(teacher_p * log_p).sum(dim=-1).mean()
    else:
        raise ValueError(f"unknown --loss {loss_kind!r}")

    if ce_weight:
        best_arm = costs.argmin(dim=-1)
        loss = loss + ce_weight * torch.nn.functional.cross_entropy(logits, best_arm)
    return loss


def chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def set_lora_dropout_training(model, training):
    """Switch only the LoRA dropout submodules between train and eval, never the whole model.

    `d1lora.load_d1` ends every path with `model.eval()`, which `smoke_lora.py` relies on to
    keep its own forward passes mode-free (its check (3)/(5) explicitly avoid `model.train()`
    so the gradient check runs in the same mode serving does). `nn.Dropout.forward` reads
    `self.training`, which an enclosing `model.eval()` would force off for every dropout
    everywhere in d1, including this LoRA's own `lora_dropout` (a `ModuleDict`, one `Dropout`
    per adapter name) -- so with `--lora-dropout` > 0 and no fix, every dropout call during
    training would silently be a no-op, and `--lora-dropout` would do nothing. Toggling just
    `lora_dropout` leaves every other submodule (attention, conv, the base linears) in
    `model`'s own eval mode throughout, exactly as `load_d1` left it."""
    for module in model.modules():
        if hasattr(module, "lora_dropout"):
            module.lora_dropout.train(training)


# --------------------------------------------------------------------------------------------- #
# Checkpointing.
# --------------------------------------------------------------------------------------------- #
def last_saved_epoch(out_dir):
    """The highest `N` such that `out_dir/epN` exists, or None if `out_dir` holds no epoch yet."""
    if not os.path.isdir(out_dir):
        return None
    found = [int(m.group(1)) for name in os.listdir(out_dir)
             if (m := EPOCH_DIR_RE.match(name)) and os.path.isdir(os.path.join(out_dir, name))]
    return max(found) if found else None


def epoch_dir(out_dir, epoch):
    return os.path.join(out_dir, f"ep{epoch}")


def wip_dir(out_dir, epoch):
    """2026-12-04 C3 (ticket 28): a mid-epoch checkpoint for `epoch`, only ever written/read
    when `--checkpoint-mid-epoch` is passed. Named `ep<N>.wip`, which `EPOCH_DIR_RE`
    (`^ep(\\d+)$`, anchored with `$` right after the digits) does NOT match, so
    `last_saved_epoch` -- which decides whether an epoch is "done" -- can never mistake a
    half-trained adapter for a finished one. Without `--checkpoint-mid-epoch` this file's
    original behaviour is unchanged byte-for-byte: a `--max-minutes` stop mid-epoch discards
    that epoch's progress and a restart redoes it from the last saved `ep<N>`, exactly as the
    module docstring's "Resume" paragraph already documents. `--checkpoint-mid-epoch` exists
    because C3's one epoch (~105 min on 149,426 rows) does not fit under the repo's 90-minute-
    per-GPU-job rule, so a single epoch has to be resumable across several `--max-minutes 80`
    jobs, which a whole-epoch checkpoint cannot do."""
    return os.path.join(out_dir, f"ep{epoch}.wip")


def wip_state_path(out_dir, epoch):
    return os.path.join(wip_dir(out_dir, epoch), "state.json")


def load_wip_state(out_dir, epoch):
    """The saved state dict for `epoch`'s in-progress checkpoint, or None if there isn't one."""
    path = wip_state_path(out_dir, epoch)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_wip_checkpoint(model, out_dir, epoch, state):
    """Save the adapter plus `state` (epoch, seed, micro_batch, data signature, and how many
    micro-batches of this epoch are already done) to `wip_dir(out_dir, epoch)`.

    State is written *after* `save_pretrained` returns, not before: if this process is killed
    between the two writes, `load_wip_state` finds no state.json, `last_saved_epoch` still finds
    no finished `ep<N>` either, and the next invocation falls back to redoing the whole epoch
    from scratch -- safe, if wasteful, rather than resuming from a state.json whose adapter
    weights were never actually flushed to disk."""
    d = wip_dir(out_dir, epoch)
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d)
    with open(wip_state_path(out_dir, epoch), "w", encoding="utf-8") as fh:
        json.dump(state, fh)


# --------------------------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True,
                    help="one or more la_labels .jsonl.gz paths")
    ap.add_argument("--text-field", default="text_legend")
    ap.add_argument("--score-field", default="scores")
    ap.add_argument("--out", required=True, help="adapters are saved to OUT/ep<N>")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0, help="torch.manual_seed before load_d1, and "
                    "the training-epoch row shuffle")
    ap.add_argument("--split-seed", type=int, default=20261204,
                    help="RNG for the train/val seed split (independent of --seed)")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--val-seeds", default=None, help="2026-12-04 C4: comma-separated explicit "
                    "held-out seeds, overriding --val-frac's automatic selection -- pins the "
                    "split to C3/C4p's own seeds regardless of how a merged dataset's per-seed "
                    "row counts would otherwise shift the automatic pick (split_by_seed's own "
                    "docstring). Default None: --val-frac picks the seeds, unchanged")
    ap.add_argument("--val-max-rows", type=int, default=None, help="2026-12-04 C4: cap the "
                    "held-out val set actually scored to this many rows, fixed-rng sampled "
                    "(--split-seed) from the full held-out-seed set -- the train exclusion is "
                    "unaffected, only how many of the excluded rows a val pass scores "
                    "(split_by_seed's own docstring). Default None: every held-out row is "
                    "scored, unchanged")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16, help="effective batch size (accumulated "
                    "over --micro-batch-sized forward/backward passes)")
    ap.add_argument("--micro-batch", type=int, default=8, help="rows per forward/backward pass; "
                    "batch 16 at ~450 tokens used ~28.6 GiB on this checkpoint (smoke_lora.py "
                    "check (5)), so a --batch above a few tens needs --micro-batch kept small")
    ap.add_argument("--temperature", type=float, default=None, help="default: "
                    "d1lora.calibration_temperature(model), read off the loaded checkpoint")
    ap.add_argument("--scale", type=float, default=DEFAULT_SCALE, help="S in the loss (default: "
                    "one poll's weight, evidence/26 eval_harness.LBL.WEIGHT)")
    ap.add_argument("--ce-weight", type=float, default=0.0, help="weight of an auxiliary "
                    "cross_entropy(abc_logits, argmin(scores)) term added to the loss")
    ap.add_argument("--loss", choices=("expcost", "softce", "ecKL", "distill"), default="expcost",
                    help="expcost: the original expected-normalised-cost loss (default, so "
                    "every pre-existing command reproduces its first-step loss unchanged). "
                    "softce: cross-entropy toward a soft target over the arms -- see module "
                    "docstring's 2026-12-04 note for why (expcost's gradient vanishes once the "
                    "policy saturates on one arm; softce's does not). ecKL: agy's A4a "
                    "expected-cost + soft-KL loss (+25.97 dev on M_v2_full's MLP, agy/A4.md), "
                    "ported onto abc_logits -- see module docstring's 'ecKL' note. distill: "
                    "soft cross-entropy against a precomputed per-row teacher_p (see module "
                    "docstring's 'distill' note and --teacher-field)")
    ap.add_argument("--tau", type=float, default=DEFAULT_SCALE, help="softce only: temperature "
                    "of the soft target q = softmax(-(cost - min_cost) / tau); default is the "
                    "same one-poll-weight unit --scale uses")
    ap.add_argument("--tau-kl", type=float, default=150.0, help="ecKL only: temperature of the "
                    "soft-KL target q = softmax(-(cost - min_cost) / tau_kl); default is A4a's "
                    "own value (agy/A4_train_eval.py), unrelated to --tau/--scale's unit")
    ap.add_argument("--t-ec", type=float, default=0.5, help="ecKL only: temperature dividing "
                    "abc_logits/T before the expected-cost softmax; default is A4a's own value")
    ap.add_argument("--w-ec", type=float, default=1.0, help="ecKL only: weight of the "
                    "expected-cost term; default is A4a's own value")
    ap.add_argument("--w-kl", type=float, default=0.5, help="ecKL only: weight of the soft-KL "
                    "term; default is A4a's own value")
    ap.add_argument("--teacher-field", default="teacher_p", help="distill only: the row column "
                    "holding the 3-entry teacher softmax (short, mid, long) to train toward "
                    "(claude/distill_teacher.py's own output column name)")
    ap.add_argument("--forbid-streams", default=None, help="2026-12-04 C4: inclusive "
                    "'LO-HI' stream range to forbid on every row that carries a \"stream\" "
                    "field (load_rows's own docstring) -- e.g. '4-11' refuses any row from "
                    "offline_rule.md's held-out sample S. Default None: no stream check, "
                    "unchanged")
    ap.add_argument("--warmup-steps", type=int, default=0, help="linear LR warmup over this "
                    "many optimizer steps from the start of this invocation (0: no warmup, lr "
                    "is --lr from step 1, the original behaviour). A resumed job's warmup "
                    "counts from its own step 1, not from the original job's step count, "
                    "since Adam's state is already re-created fresh on every resume (see "
                    "module docstring's resume-semantics note)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default: 2 * --lora-r")
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--init-adapter", default=None, help="2026-12-04 C4 pilot: start from this "
                    "already-saved PEFT adapter directory (loaded is_trainable=True, keeping "
                    "its own saved LoraConfig -- --lora-r/--lora-alpha/--lora-dropout are then "
                    "ignored) instead of a fresh lora_config(...). Only takes effect when --out "
                    "holds no checkpoint yet; a resumed --out always resumes, same as before "
                    "this flag existed")
    ap.add_argument("--max-minutes", type=float, default=85.0, help="stop before starting a "
                    "new epoch, or mid-epoch, once this many minutes have elapsed; the already-"
                    "saved epochs let a restart resume where this one stopped")
    ap.add_argument("--max-steps", type=int, default=None, help="2026-12-04 C4 pilot: stop the "
                    "moment global_step reaches this many, checked right after opt.step() like "
                    "the --max-minutes deadline check -- default None: no step limit, the "
                    "original behaviour. global_step is cumulative across --checkpoint-mid-"
                    "epoch-resumed jobs under the same --out (2026-12-04 C4 full run; module "
                    "docstring's 'Resume' paragraph), not reset per invocation")
    ap.add_argument("--checkpoint-steps", default=None, help="2026-12-04 C4 pilot: comma-"
                    "separated global_step numbers (e.g. '1000,2000', cumulative across "
                    "--checkpoint-mid-epoch-resumed jobs the same way --max-steps is -- see its "
                    "own help) at which to save an adapter to OUT/step<N> and log val loss "
                    "(plus, for --loss distill, val agreement with the teacher) -- independent "
                    "of --checkpoint-mid-epoch/ep<N>, and invisible to this file's own resume "
                    "logic (EPOCH_DIR_RE does not match 'step<N>'). Default None: no step "
                    "checkpoints, the original behaviour")
    ap.add_argument("--checkpoint-mid-epoch", action="store_true", help="2026-12-04 C3: on a "
                    "--max-minutes stop mid-epoch, save a resumable wip checkpoint (see "
                    "wip_dir's docstring) instead of discarding the epoch's progress so far. "
                    "Off by default: every pre-existing command keeps the original "
                    "discard-and-redo-the-whole-epoch behaviour unchanged")
    ap.add_argument("--log", default=None, help="path to append per-step/per-epoch loss lines "
                    "to, in addition to stdout")
    args = ap.parse_args()

    checkpoint_steps = set()
    if args.checkpoint_steps:
        checkpoint_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()}

    log_fh = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if log_fh:
            log_fh.write(line + "\n")
            log_fh.flush()

    t_start = time.time()
    deadline = t_start + args.max_minutes * 60

    teacher_field = args.teacher_field if args.loss == "distill" else None
    # 2026-12-04 C4: only --loss distill can train on a row with no cost field at all (module
    # docstring's "distill" paragraph) -- every other loss keeps load_rows's original,
    # unconditional require_scores=True (load_rows's own docstring).
    require_scores = args.loss != "distill"
    forbid_stream_range = None
    if args.forbid_streams:
        lo_s, hi_s = args.forbid_streams.split("-", 1)
        forbid_stream_range = (int(lo_s), int(hi_s))
    rows = load_rows(args.data, args.text_field, args.score_field, teacher_field=teacher_field,
                     require_scores=require_scores, forbid_stream_range=forbid_stream_range)
    if args.loss == "distill" and args.ce_weight and any("scores" not in r for r in rows):
        # 2026-12-04 C4: fail before any GPU work, not with an UnboundLocalError deep inside
        # batch_loss the first time a costless row lands in a micro-batch (module docstring's
        # "distill" paragraph) -- --ce-weight's auxiliary term needs costs on every row, which
        # this invocation's own data cannot give it.
        raise ValueError("--ce-weight is not supported with --loss distill when any loaded row "
                         "has no --score-field -- combine --ce-weight only with rows that all "
                         "carry costs")
    val_seeds_arg = None
    if args.val_seeds:
        val_seeds_arg = [int(x) for x in args.val_seeds.split(",") if x.strip()]
    train_rows, val_rows, val_seeds = split_by_seed(rows, args.val_frac, args.split_seed,
                                                     val_seeds=val_seeds_arg,
                                                     val_max_rows=args.val_max_rows)
    log(f"loaded {len(rows)} rows from {args.data}: {len(train_rows)} train, "
        f"{len(val_rows)} val (held-out seeds {val_seeds})")

    micro_batch = args.micro_batch
    accum_steps = max(1, math.ceil(args.batch / micro_batch))
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r

    resume_epoch = last_saved_epoch(args.out)
    # 2026-12-04 C3: a mid-epoch wip checkpoint for the epoch right after the last *finished*
    # one takes priority over both branches below -- it is strictly more progress than either
    # "nothing yet" or "the previous epoch finished", and `--checkpoint-mid-epoch`'s own
    # save_wip_checkpoint call guarantees state.json only exists once the adapter weights
    # under the same directory were actually flushed (see save_wip_checkpoint's docstring).
    next_epoch = (resume_epoch or 0) + 1
    wip_state = load_wip_state(args.out, next_epoch)
    # The seed is set immediately before load_d1 on every path, resumed or fresh, per the
    # task's own requirement -- not only on the fresh-adapter branch, so a resumed run's RNG
    # state is reproducible the identical way a from-scratch run's is.
    torch.manual_seed(args.seed)
    resume_skip_count = 0
    if wip_state is not None:
        # Sanity checks: a wip checkpoint only resumes correctly under the exact seed and
        # micro-batch size it was saved with -- row order (`random.Random(args.seed + epoch)`)
        # and chunking depend on both, and a silent mismatch would desync the skip count from
        # what was actually trained, training some rows twice and skipping others.
        assert wip_state["seed"] == args.seed, (
            f"wip checkpoint at {wip_dir(args.out, next_epoch)} was saved with --seed "
            f"{wip_state['seed']}, this invocation passed --seed {args.seed}")
        assert wip_state["micro_batch"] == micro_batch, (
            f"wip checkpoint at {wip_dir(args.out, next_epoch)} was saved with --micro-batch "
            f"{wip_state['micro_batch']}, this invocation passed --micro-batch {micro_batch}")
        # 2026-12-04 C4: a changed --batch between jobs (micro_batch matching above is not
        # enough) would silently desync which fraction of a step the saved global_step actually
        # represents -- accum_steps = ceil(--batch / --micro-batch) is the thing that actually
        # divides steps from micro-batches. .get(..., accum_steps): a wip checkpoint saved
        # before this key existed is assumed consistent rather than refused.
        assert wip_state.get("accum_steps", accum_steps) == accum_steps, (
            f"wip checkpoint at {wip_dir(args.out, next_epoch)} was saved with accum_steps "
            f"{wip_state.get('accum_steps')}, this invocation's --batch/--micro-batch give "
            f"{accum_steps}")
        start_epoch = next_epoch
        resume_skip_count = wip_state["consumed_micro_count"]
        log(f"resuming mid-epoch {start_epoch} from {wip_dir(args.out, start_epoch)}: "
            f"{resume_skip_count} micro-batches already done this epoch")
        model = DL.load_d1(args.device, adapter_dir=wip_dir(args.out, start_epoch))
    elif resume_epoch is not None:
        start_epoch = resume_epoch + 1
        log(f"resuming from {epoch_dir(args.out, resume_epoch)} at epoch {start_epoch}")
        model = DL.load_d1(args.device, adapter_dir=epoch_dir(args.out, resume_epoch))
    elif args.init_adapter:
        # 2026-12-04 C4 pilot: --out holds no checkpoint yet (both branches above fell
        # through), so this is the one case --init-adapter takes effect -- a resumed --out
        # always resumes its own last checkpoint, never this flag, same precedence the
        # "elif resume_epoch is not None" branch already had over a fresh lora_config(...).
        start_epoch = 1
        log(f"init from existing adapter {args.init_adapter} (is_trainable=True, keeping its "
            "own saved LoraConfig -- --lora-r/--lora-alpha/--lora-dropout are ignored)")
        model = DL.load_d1(args.device, adapter_dir=args.init_adapter)
    else:
        start_epoch = 1
        log(f"fresh LoRA: r={args.lora_r} alpha={lora_alpha} dropout={args.lora_dropout}")
        model = DL.load_d1(args.device, lora_config=lora_config(
            args.lora_r, lora_alpha, args.lora_dropout))

    temperature = args.temperature if args.temperature is not None else DL.calibration_temperature(model)
    log(f"temperature={temperature} scale={args.scale} ce_weight={args.ce_weight} "
        f"loss={args.loss} tau={args.tau} warmup_steps={args.warmup_steps} "
        f"micro_batch={micro_batch} accum_steps={accum_steps} (effective batch "
        f"{micro_batch * accum_steps})")

    lora_params = [p for p in model.parameters() if p.requires_grad]
    assert lora_params, "no trainable parameters: lora_config's target_modules matched nothing"
    opt = torch.optim.Adam(lora_params, lr=args.lr)

    def eval_loss(rows_, micro_batch_):
        """Mean batch_loss over `rows_`, micro-batch at a time, no gradient tracking, LoRA
        dropout forced off (dropout belongs to the training step, not to a loss report)."""
        if not rows_:
            return None
        set_lora_dropout_training(model, False)
        total, n = 0.0, 0
        with torch.no_grad():
            for chunk in chunks(rows_, micro_batch_):
                total += batch_loss(model, chunk, temperature, args.scale, args.ce_weight,
                                    loss_kind=args.loss, tau=args.tau, tau_kl=args.tau_kl,
                                    t_ec=args.t_ec, w_ec=args.w_ec, w_kl=args.w_kl).item() * len(chunk)
                n += len(chunk)
        return total / n

    def arm_stats(rows_, micro_batch_):
        """Mean served probability per arm, and the picked-arm (argmax p) share per arm, over
        `rows_`. 2026-12-04 C1-collapse diagnostic: C1's collapse showed up in the *picked* arm
        (every row argmaxing to the same one), not necessarily in a flattened mean -- a mean
        can still look spread while every row's argmax is constant -- so both are logged,
        not mean alone."""
        if not rows_:
            return None
        set_lora_dropout_training(model, False)
        prob_sum = torch.zeros(3)
        argmax_count = torch.zeros(3, dtype=torch.long)
        n = 0
        with torch.no_grad():
            for chunk in chunks(rows_, micro_batch_):
                texts = [r["text"] for r in chunk]
                logits = DL.abc_logits(model, texts).float()
                probs = torch.softmax(logits / temperature, dim=-1).cpu()
                prob_sum += probs.sum(dim=0)
                argmax_count += torch.bincount(probs.argmax(dim=-1), minlength=3)
                n += len(chunk)
        mean_p = (prob_sum / n).tolist()
        argmax_share = (argmax_count.float() / n).tolist()
        return mean_p, argmax_share

    def log_arm_stats(tag, rows_, micro_batch_):
        stats = arm_stats(rows_, micro_batch_)
        if stats is None:
            log(f"{tag}: n/a (no held-out rows)")
            return
        mean_p, argmax_share = stats
        log(f"{tag}: mean_p(short,mid,long)=[{mean_p[0]:.4f}, {mean_p[1]:.4f}, {mean_p[2]:.4f}] "
            f"argmax_share(short,mid,long)=[{argmax_share[0]:.4f}, {argmax_share[1]:.4f}, "
            f"{argmax_share[2]:.4f}]")

    def distill_val_stats(rows_, micro_batch_):
        """(mean distill loss, agreement-with-teacher share) over `rows_`, --loss distill only.

        2026-12-04 C4 pilot: the task's own ask ("log val distill loss and val agreement with
        the teacher at step 0, 1000, 2000") needs both numbers from the same held-out rows, so
        this computes them in one forward pass per micro-batch -- `abc_logits` called once,
        not once inside `eval_loss` (via `batch_loss`'s own "distill" branch) and again inside
        a separate agreement pass. The loss formula here must stay identical to `batch_loss`'s
        "distill" branch (duplicated, not called, since that branch has no way to also return
        the per-row argmax without a second forward)."""
        if not rows_:
            return None, None
        set_lora_dropout_training(model, False)
        total_loss, n_agree, n = 0.0, 0, 0
        with torch.no_grad():
            for chunk in chunks(rows_, micro_batch_):
                teacher_p = torch.tensor([r["teacher_p"] for r in chunk], dtype=torch.float32,
                                         device=next(model.parameters()).device)
                texts = [r["text"] for r in chunk]
                logits = DL.abc_logits(model, texts).float()
                log_p = torch.log_softmax(logits / temperature, dim=-1)
                loss = -(teacher_p * log_p).sum(dim=-1).mean()
                total_loss += loss.item() * len(chunk)
                # argmax(logits) == argmax(logits / temperature) for any temperature > 0 (a
                # positive monotonic rescaling never changes which entry is largest), so the
                # division is skipped here -- this is a diagnostic read, not the trained loss.
                # Ties do happen on this checkpoint (d1_A3.json's own tie_rate is 0.002, not
                # zero): torch.argmax already keeps the first maximum on a tie, the same
                # left-to-right rule decider.py's own pick() applies, so this does not need
                # pick() itself to agree with it.
                pred = logits.argmax(dim=-1).cpu()
                teacher_pred = teacher_p.argmax(dim=-1).cpu()
                n_agree += int((pred == teacher_pred).sum().item())
                n += len(chunk)
        return total_loss / n, n_agree / n

    def log_distill_val_stats(tag, rows_, micro_batch_):
        if args.loss != "distill":
            return
        loss_val, agree = distill_val_stats(rows_, micro_batch_)
        loss_str = f"{loss_val:.6f}" if loss_val is not None else "n/a (no held-out rows)"
        agree_str = f"{agree:.4f}" if agree is not None else "n/a (no held-out rows)"
        log(f"{tag}: val_distill_loss={loss_str} val_agreement_with_teacher={agree_str}")

    if start_epoch == 1 and resume_skip_count == 0:
        # Logged once, before any optimizer step, only on a fresh run (a resumed run already
        # has this number from its first invocation's log): without it, "loss decreases" can
        # only be read off adjacent epochs, never off the very first one against where the
        # (possibly non-zero, e.g. --lora-dropout or a reloaded adapter) model started.
        # `resume_skip_count == 0` excludes a mid-epoch-1 wip resume, whose model is already
        # partially trained -- re-logging "before any step" against it would mislabel progress
        # already made as the starting point.
        # 2026-12-04 C4 pilot: for --loss distill, eval_loss() and distill_val_stats() would
        # compute the identical number (both read batch_loss's/the inlined "distill" formula
        # over the same val_rows) -- skip the plain eval_loss() call and let
        # log_distill_val_stats's own "val_distill_loss=" line carry it, rather than paying for
        # the same forward pass twice under two log labels. Every other loss is unaffected:
        # eval_loss() still runs exactly as before.
        if args.loss == "distill":
            log_distill_val_stats("epoch 0 (before any step)", val_rows, micro_batch)
        else:
            pre_val = eval_loss(val_rows, micro_batch)
            pre_str = f"{pre_val:.6f}" if pre_val is not None else "n/a (no held-out rows)"
            log(f"epoch 0 (before any step): val_loss={pre_str}")
        log_arm_stats("epoch 0 (before any step)", val_rows, micro_batch)

    # 2026-12-04 C4: global_step is now the persisted, cross-job optimizer-step counter
    # --max-steps/--checkpoint-steps read (module docstring's "Resume" paragraph's 2026-12-04
    # C4 note) -- restored from the wip checkpoint's own state when resuming mid-epoch,
    # otherwise 0 (a fresh/--init-adapter/epoch-boundary-resumed start has done zero steps
    # under this --out so far). warmup_step stays local to this invocation, unconditionally 0
    # here, the same thing global_step used to mean before this split -- --warmup-steps' ramp
    # below reads warmup_step, never global_step, so a resumed run's warmup still re-ramps from
    # this invocation's own step 1, unchanged.
    global_step = wip_state.get("global_step", 0) if wip_state is not None else 0
    warmup_step = 0
    stopped_early = False
    for epoch in range(start_epoch, args.epochs + 1):
        if time.time() >= deadline:
            log(f"stopping before epoch {epoch}: --max-minutes={args.max_minutes} elapsed "
                f"({(time.time() - t_start) / 60:.1f} min)")
            stopped_early = True
            break

        # Reshuffled every epoch, under a seed derived from --seed so repeated runs with the
        # same --seed reproduce the same per-epoch order (training-time determinism, distinct
        # from the LoRA init seeding above).
        order = train_rows[:]
        random.Random(args.seed + epoch).shuffle(order)

        micro_batches = list(chunks(order, micro_batch))
        # 2026-12-04 C3: only the epoch this invocation actually resumed into (start_epoch)
        # can have a nonzero skip -- every later epoch in the same invocation starts at 0, the
        # same as before this flag existed. `micro_batches[:skip_count]` is a prefix of the
        # *same* deterministic shuffle (`random.Random(args.seed + epoch)` above), since seed
        # and micro_batch were asserted to match the wip checkpoint's above.
        skip_count = resume_skip_count if epoch == start_epoch else 0
        epoch_loss_total, epoch_n = 0.0, 0
        step = skip_count // accum_steps
        set_lora_dropout_training(model, True)
        for i in range(skip_count, len(micro_batches), accum_steps):
            if time.time() >= deadline:
                if args.checkpoint_mid_epoch:
                    save_wip_checkpoint(model, args.out, epoch, {
                        "epoch": epoch, "seed": args.seed, "micro_batch": micro_batch,
                        "consumed_micro_count": i,
                        # 2026-12-04 C4: global_step/accum_steps, so the next invocation's
                        # --max-steps/--checkpoint-steps keep counting from here instead of
                        # resetting to 0 (module docstring's "Resume" paragraph's 2026-12-04 C4
                        # note) -- warmup_step is deliberately NOT saved here, since it is
                        # meant to reset every invocation.
                        "global_step": global_step, "accum_steps": accum_steps,
                    })
                    log(f"stopping mid-epoch {epoch}: --max-minutes={args.max_minutes} "
                        f"elapsed; saved wip checkpoint at {wip_dir(args.out, epoch)} "
                        f"({i}/{len(micro_batches)} micro-batches done)")
                else:
                    log(f"stopping mid-epoch {epoch}: --max-minutes={args.max_minutes} "
                        "elapsed; this epoch is NOT saved, so a restart redoes it from the "
                        "last saved one")
                stopped_early = True
                break

            opt.zero_grad(set_to_none=True)
            group = micro_batches[i:i + accum_steps]
            group_loss, group_n = 0.0, 0
            for mb in group:
                loss = batch_loss(model, mb, temperature, args.scale, args.ce_weight,
                                  loss_kind=args.loss, tau=args.tau, tau_kl=args.tau_kl,
                                  t_ec=args.t_ec, w_ec=args.w_ec, w_kl=args.w_kl)
                # Scaled by this micro-batch's share of the accumulation group (not 1/len(group)
                # flat) so a shorter final group -- the last, partial accumulation step of an
                # epoch -- still averages correctly over rows rather than over micro-batches.
                (loss * len(mb) / sum(len(m) for m in group)).backward()
                group_loss += loss.item() * len(mb)
                group_n += len(mb)

            global_step += 1
            # 2026-12-04 C4: warmup_step, not global_step -- see this file's module docstring's
            # "Resume" paragraph's 2026-12-04 C4 note. global_step is now the persisted,
            # cross-job counter --max-steps/--checkpoint-steps read; warmup_step keeps doing
            # exactly what global_step used to do for this calculation only.
            warmup_step += 1
            # 2026-12-04 C1 collapse fix, --warmup-steps: linear warmup from 0 to --lr over the
            # first --warmup-steps optimizer steps of *this invocation* (not carried across a
            # resume -- Adam's own state is already re-created fresh on every resume, so a
            # warmup tied to "this invocation's step 1" matches that same reset). With
            # --warmup-steps 0 (the default) param_groups['lr'] is never touched, so this is a
            # no-op for every pre-existing command.
            if args.warmup_steps > 0:
                warmup_lr = args.lr * min(1.0, warmup_step / args.warmup_steps)
                for group_ in opt.param_groups:
                    group_["lr"] = warmup_lr
            opt.step()

            step += 1
            epoch_loss_total += group_loss
            epoch_n += group_n
            lr_now = opt.param_groups[0]["lr"]
            log(f"epoch {epoch} step {step}/{math.ceil(len(micro_batches) / accum_steps)} "
                f"loss={group_loss / group_n:.6f} lr={lr_now:.8f}")

            # 2026-12-04 C4 pilot: --checkpoint-steps, independent of epoch boundaries (see
            # module docstring's "--max-steps/--checkpoint-steps" paragraph) -- a directory name
            # EPOCH_DIR_RE does not match, so last_saved_epoch/resume never sees these.
            if global_step in checkpoint_steps:
                step_dir = os.path.join(args.out, f"step{global_step}")
                os.makedirs(args.out, exist_ok=True)
                model.save_pretrained(step_dir)
                log(f"saved {step_dir} (checkpoint at step {global_step})")
                # Same "skip the duplicate forward" note as the epoch-0 block above: for --loss
                # distill, log_distill_val_stats's own "val_distill_loss=" line already is this
                # loss, computed over the same val_rows -- eval_loss() only runs for every other
                # loss, which never had this redundancy to begin with.
                if args.loss == "distill":
                    log_distill_val_stats(f"step {global_step}", val_rows, micro_batch)
                else:
                    step_val = eval_loss(val_rows, micro_batch)
                    step_val_str = f"{step_val:.6f}" if step_val is not None else "n/a (no held-out rows)"
                    log(f"step {global_step}: val_loss={step_val_str}")
                # eval_loss/log_distill_val_stats both force LoRA dropout off for the eval
                # forward (set_lora_dropout_training(model, False)) and never turn it back on
                # themselves -- without this, every step after the first checkpoint would train
                # with dropout silently disabled, the same footgun set_lora_dropout_training's
                # own docstring already documents for model.eval() vs. the training loop.
                set_lora_dropout_training(model, True)

            if args.max_steps is not None and global_step >= args.max_steps:
                log(f"stopping: --max-steps={args.max_steps} reached at step {global_step}")
                stopped_early = True
                break

        if stopped_early:
            break

        epoch_loss = epoch_loss_total / epoch_n if epoch_n else float("nan")
        # If this epoch was resumed mid-way (skip_count > 0), epoch_loss only averages the
        # rows this invocation actually stepped on (from skip_count to the end), not the whole
        # epoch -- the skipped prefix's losses were logged by the earlier invocation(s) that
        # trained them. Flagged in the log line itself so a reader comparing train_loss across
        # epochs knows this one is partial, not a silently wrong full-epoch average.
        partial_note = f" (partial: rows {skip_count}..{len(order)} only)" if skip_count else ""
        val = eval_loss(val_rows, micro_batch)
        val_str = f"{val:.6f}" if val is not None else "n/a (no held-out rows)"
        log(f"epoch {epoch} done: train_loss={epoch_loss:.6f}{partial_note} val_loss={val_str}")
        log_arm_stats(f"epoch {epoch} done", val_rows, micro_batch)

        save_dir = epoch_dir(args.out, epoch)
        os.makedirs(args.out, exist_ok=True)
        model.save_pretrained(save_dir)
        # The epoch is now fully saved under epoch_dir; any wip checkpoint for this same epoch
        # is stale (and would otherwise sit on disk unused -- last_saved_epoch now reports this
        # epoch as done, so no later invocation's resume logic would ever read it again).
        if os.path.isdir(wip_dir(args.out, epoch)):
            shutil.rmtree(wip_dir(args.out, epoch))
        log(f"saved {save_dir}")

    if log_fh:
        log_fh.close()


if __name__ == "__main__":
    main()
