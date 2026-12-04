"""Train/serve parity for LiquidAI/d1-2B as the poll-interval decider, with or without a LoRA adapter.

Everything in this module reaches d1 through the checkpoint's own `trust_remote_code` classes --
the ones `model.system_one(...)` itself runs (evidence/27 `eval_d1.py` uses the identical load and
the identical question) -- so a tuned adapter is scored on exactly the prompt, tokens and attention
mask the untuned baseline in evidence/27 was scored on (spec.md section 2: "must reproduce
evidence/27's untuned rows byte for byte before it is used").

`load_d1` loads the model the way evidence/27's `eval_d1.load_d1` does (`AutoModel.from_pretrained`,
`trust_remote_code=True`, fp32 on CPU / bf16 on GPU, `local_files_only=True`) and, when asked,
attaches a LoRA adapter to the text backbone *before* `model.engine` is built for the first time.
That ordering is required, not cosmetic: `SystemOne.__init__` calls `self.model.fuse_projections()`
the first time `system_one`/`engine` runs (runner.py:281-282), and `fuse_projections` only replaces
a module's q/k/v/gate_proj or w1/w3 with a fused `Part` when every one of them is still a plain
`type(lin) is torch.nn.Linear` (lfm3.py:124-141). A PEFT `lora.Linear` is not that type, so a group
LoRA has already reached stays unfused and the adapter sits on the live forward path; a LoRA attached
*after* `fuse_projections` has already replaced those linears would be invisible to inference. The
file that recorded this (evidence/27 README, "LoRA で調整するときに要る事" > "fuse_projections の順番")
marked it **(推測)** -- not run -- which is exactly what `smoke_lora.py` check (3) exists to confirm
or refute on this checkpoint.

`build_prompt` and `abc_logits` read the three option probabilities the same way `eval_d1.read_three`
does, but through the engine's own undecorated building blocks (`SystemOne._sequences`,
`SystemOne._slot_logits`) instead of `SystemOne.run`, because only `run` carries
`@torch.inference_mode()` (runner.py:315). Calling the undecorated pieces directly keeps a gradient
graph alive from the state text all the way to any LoRA weight on the path, with nothing hand-built:
the prompt text, the packed token ids, the attention mask (`attention.Sees`, via `state_attention`)
and the raw logits at the answer slot all come from the engine itself.
"""

from __future__ import annotations

import os
import sys

# ----------------------------------------------------------------------------------------------- #
# Environment, before transformers is ever imported.
# ----------------------------------------------------------------------------------------------- #
# ROOT mirrors evidence/27 eval_d1.py's own default and env override.
ROOT = os.environ.get("ROOT", "/tmp/ev28")
D1_REVISION = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
D1_DIR = os.environ.get("D1_DIR") or os.path.join(ROOT, "hf-home/hub/models--LiquidAI--d1-2B/snapshots",
                                                  D1_REVISION)
# /tmp/ev28/hf-home is a symlink into /tmp/ev27-d1, which this effort's hard rules hold read-only.
# transformers' `trust_remote_code` caches the checkpoint's own *.py under
# $HF_MODULES_CACHE (default: $HF_HOME/modules) the first time it is imported, and writes a lock
# file there even when the cached copy already exists. Point that cache at our own writable tree
# instead of letting it default into the read-only hf-home.
_HF_MODULES = os.path.join(ROOT, "common", "hf_modules")
os.makedirs(_HF_MODULES, exist_ok=True)
os.environ.setdefault("HF_MODULES_CACHE", _HF_MODULES)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

import torch  # noqa: E402

# The question evidence/27 eval_d1.py asks (QUESTION["arm"]): byte-identical, so a tuned adapter is
# trained and scored on the same three-option prompt the untuned baseline was scored on.
ARM_QUESTION = {
    "type": "choice",
    "instructions": ("A node decides how long to wait before polling this peer for "
                     "state again. Which wait should it choose?"),
    "criteria": {
        "short": "3.695 s",
        "mid": "6.0 s",
        "long": "10.043 s",
    },
}
ORDER = ("short", "mid", "long")

# calibration.json on this revision: {"default": 1.337398453966105, "temperatures": {}}. A 3-option
# choice buckets as "choice:small" (calibration.py `bucket`), which has no override, so the served
# temperature is the default. Verify this against the loaded checkpoint with `calibration_temperature`
# rather than trusting the constant to stay right forever.
CALIBRATION_TEMPERATURE = 1.337398453966105


def load_d1(device, adapter_dir=None, lora_config=None):
    """d1-2B loaded as `eval_d1.load_d1` loads it, with an optional LoRA adapter attached to the text
    backbone before `model.engine` is built for the first time (see module docstring).

    `adapter_dir`: a saved PEFT adapter directory (`PeftModel.from_pretrained`).
    `lora_config`: a fresh `peft.LoraConfig` to attach (`peft.get_peft_model`); mutually exclusive
    with `adapter_dir`. With neither, the plain checkpoint is returned, exactly as `eval_d1.load_d1`.
    """
    if adapter_dir is not None and lora_config is not None:
        raise ValueError("load_d1 takes adapter_dir or lora_config, not both")
    from transformers import AutoModel

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModel.from_pretrained(D1_DIR, trust_remote_code=True, dtype=dtype, local_files_only=True)
    model = model.to(device)

    if adapter_dir is not None:
        from peft import PeftModel

        # `is_trainable=True`: PEFT's own default is False (an adapter loaded for pure inference),
        # which would freeze every LoRA weight (`requires_grad=False`) and make `abc_logits`'s output
        # carry no gradient at all -- silently, since nothing here is meant only for inference. This
        # module's whole purpose is tuning, so a reloaded adapter stays as trainable as a fresh one.
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    elif lora_config is not None:
        from peft import get_peft_model

        model = get_peft_model(model, lora_config)

    if adapter_dir is not None or lora_config is not None:
        _refuse_vision_lora(model)
        # Force `model.engine` into existence now, under this ordering, rather than leaving the
        # first build to whichever caller happens to touch `.engine`/`.system_one` first.
        _ = model.engine

    model.eval()
    return model


def _refuse_vision_lora(model) -> None:
    """Raise if any LoRA layer landed under `model.vision_tower`: README "名前の末尾だけで target を決めると、
    vision 側にも LoRA が当たる" -- the text and vision towers share linear names (q_proj, w1, ...), so a
    `target_modules` regex that only matches a suffix reaches both. Checked by module type (`lora_A` is
    peft's own marker), not by name, because a caller's `lora_config` names are the caller's choice."""
    hit = [name for name, module in model.named_modules()
          if hasattr(module, "lora_A") and "vision_tower" in name]
    if hit:
        raise ValueError(f"LoRA reached model.vision_tower on {len(hit)} module(s), e.g. {hit[0]!r}")


def _runner_module(engine):
    """The already-loaded module that defines `type(engine)` (runner.py's `SystemOne`), fetched from
    `sys.modules` rather than imported again -- a second import of the checkpoint's `trust_remote_code`
    files makes a second, distinct `Choice`/`Question` class, and the engine's own `isinstance` checks
    (`_sequences`, `question_slots`, ...) would then refuse objects built from it."""
    return sys.modules[type(engine).__module__]


def _prompt_module(engine):
    """The runner module's own `prompt` module (it imports `readout` from there), again via
    `sys.modules`, never a fresh import."""
    rm = _runner_module(engine)
    return sys.modules[rm.readout.__module__]


def _question(engine):
    """`ARM_QUESTION` as the engine's own `as_question` builds it -- the same conversion
    `SystemOneApi.ask` applies to every caller's dict, never a hand-built `Choice`."""
    return _prompt_module(engine).as_question(ARM_QUESTION)


def build_prompt(model, state_text):
    """The exact prompt text `model.system_one(state_text, {"arm": ARM_QUESTION})` feeds the
    tokenizer, built from the engine's own `runner._prefix`/`runner._suffixes` (never hand-built):
    `prefix + suffix`, which is literally `SystemOne._sequences`'s own `text = prefix + suffixes[k]`
    for a single question. `_sequences` goes on to tokenize and, under `set` attention, pack this same
    text through `attention.pack_set`; for one question `pack_set` reduces to the plain encoding of
    this string (its own `first_ids=` branch), so this text is also what a single-question `pack_set`
    call tokenizes."""
    engine = model.engine
    q = _question(engine)
    prefix, _parts = engine._prefix(state_text, ())
    suffixes, _offsets, _voices = engine._suffixes([q])
    return prefix + suffixes[0]


def abc_logits(model, batch_of_state_texts):
    """A differentiable `[B, 3]` tensor of the per-option max raw logit over the A/B/C (and, where a
    code is one token, " A"/" B"/" C") token groups `system_one` reads for `ARM_QUESTION`, in the
    order `ORDER` (short, mid, long -> A, B, C).

    Built from `SystemOne._sequences` (prompt text, token ids, the packed state/question layout
    `attention.pack_set` makes) and `SystemOne._slot_logits` (the batched forward at the answer slot,
    under the same `attention.Sees` mask `SystemOne.run` uses) -- the same two undecorated pieces
    `SystemOne._padded` calls, called directly instead of through `SystemOne.run`, which is the one
    method `@torch.inference_mode()`-decorated (runner.py:315). No `.cpu()` and no `.detach()` sit
    between the state text and this tensor, so a loss on it backpropagates into any LoRA weight that
    `fuse_projections` left on the forward path.

    `_slot_logits` returns `log_softmax`, not the raw logit (`codes - logsumexp(codes, -1)`); the
    subtracted term is one scalar per row, the same for all three options, so it cancels inside the
    group-max-then-softmax-over-3-options read every option answer gets (`prompt.probabilities`): the
    log_softmax values this function groups and maxes give the same three probabilities, after
    `probs()`, as the raw logits would (README "LoRA で調整するときに要る事", marked **(推測)** there;
    `smoke_lora.py` check (2) is what turns that guess into a checked fact on this checkpoint).

    A batch with more than one row pads every row to the longest and is read with a padded
    `attention.Sees` mask; `smoke_lora.py` check (2) measured this (not the gradient) as the one
    source of a small, real numeric gap (~1e-2 in probability on this checkpoint) against a lone
    row's unpadded forward -- `probs()`'s argmax did not move in that measurement, but a caller
    training on padded batches and serving one row at a time should expect this gap, not treat it
    as a bug to chase."""
    engine = model.engine
    prompt_mod = _prompt_module(engine)
    q = _question(engine)
    requests = [(text, [q], ()) for text in batch_of_state_texts]
    seqs = engine._sequences(requests)
    if len(seqs) != len(requests):
        # Only true for a lone `choice` question under `set` attention (one question -> one packed
        # sequence a request, `step = set_size if set else 1` with `len(qs) == 1`); any checkpoint or
        # question shape that broke this would silently misalign `batch`/`slots` below.
        raise RuntimeError(f"expected one packed sequence per request, got {len(seqs)} for {len(requests)}")
    batch = list(range(len(seqs)))
    # `slots[r]` = (row in the batch, (request index, question index), the question to read, the
    # answer token's position): the same four-tuple `SystemOne._padded` builds before calling
    # `_slot_logits`, specialised to one non-multiple `Choice` a request (so `seqs[r][5]`, the
    # `pack_set` `ends`, holds exactly one question's exactly one slot position: `seqs[r][5][0][0]`).
    slots = [(r, (r, 0), q, seqs[r][5][0][0]) for r in batch]
    logz, _positions = engine._slot_logits(seqs, batch, slots, None)
    groups = [list(group) for group in prompt_mod.readout_ids(engine.tokenizer, q)]
    return torch.stack([logz[:, group].max(dim=-1).values for group in groups], dim=-1)


def probs(logits, temperature=CALIBRATION_TEMPERATURE):
    """softmax(logits / temperature): the calibrated three-option distribution `abc_logits` and the
    checkpoint's served temperature (`CALIBRATION_TEMPERATURE`, or an explicit one from
    `calibration_temperature`) give together."""
    return torch.softmax(logits / temperature, dim=-1)


def calibration_temperature(model):
    """The temperature `model.system_one` itself serves `ARM_QUESTION` with -- read off the loaded
    checkpoint's `calibration.json` rather than trusted from the `CALIBRATION_TEMPERATURE` constant,
    so a stale constant shows up as a mismatch instead of silently going unnoticed."""
    engine = model.engine
    return engine.calibration.temperature(_question(engine))
