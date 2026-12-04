#!/usr/bin/env python3
"""GPU smoke test for `d1lora.py`: five PASS/FAIL checks, run once before any adapter is tuned.

Mirrors evidence/27 `smoke_d1.py`'s header (same `ROOT`, `REPO`, `prefill`/`decider` import dance,
the same realpath fix for a spawned pool worker evidence/27 `eval_d1.py` carries -- unused here since
this script never forks, kept only so this header stays line-for-line comparable) so the real state
texts this script reads out are built exactly the way evidence/27 scored the untuned baseline.

Run on hpc-debian, GPU, under `flock /tmp/ev28/gpu.lock`:
  ROOT=/tmp/ev28 PYTHONPATH=/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src \\
    flock /tmp/ev28/gpu.lock /tmp/ev28/.venv/bin/python -B /tmp/ev28/common/smoke_lora.py
"""
import os

# Must happen before `transformers` is imported by ANYTHING, `d1lora` included: transformers reads
# HF_MODULES_CACHE into a module-level constant the first time `transformers.utils.hub` loads, so a
# `setdefault` after that first import has no effect even though nothing here raises. None of
# `prefill`/`decider`/`eval_harness` import transformers (checked by grep), but setting this first
# removes the need to keep re-checking that as those files change.
_ROOT_FOR_HF = os.environ.get("ROOT", "/tmp/ev28")
_HF_MODULES = os.path.join(_ROOT_FOR_HF, "common", "hf_modules")
os.makedirs(_HF_MODULES, exist_ok=True)
os.environ.setdefault("HF_MODULES_CACHE", _HF_MODULES)

import sys
import time

ROOT = os.environ.get("ROOT", "/tmp/ev28")
os.environ["ROOT"] = ROOT
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ.setdefault("SEMINDEX_REPO", REPO)
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
for _p in (os.path.join(EVD, "23"), os.path.join(EVD, "26")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prefill as P  # noqa: E402  (sets HF offline, drops any HF token, HF_HOME under ROOT)

sys.path[:] = [os.path.realpath(p) if p.startswith(os.path.join(ROOT, "repo")) else p
              for p in sys.path]
import decider as D  # noqa: E402
import torch  # noqa: E402

from eval_harness import LBL, R, PORT  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1lora as DL  # noqa: E402

LAG_PREFIX = "pairlag:%s" % LBL.PR.STREAM_LABEL
SMOKE_SEEDS = (1, 2)          # training range (spec.md section 1): never 71-100, never 121-160
MIN_TEXTS = 20
BATCH = 16                    # the batch size the spec's check (3)/(5) ask for
RESULTS = []                  # (name, passed: bool, detail: str)


def record(name, passed, detail=""):
    RESULTS.append((name, bool(passed), detail))
    print(f"{'PASS' if passed else 'FAIL'} {name}{': ' + detail if detail else ''}")


def collect_texts(target=MIN_TEXTS, stride=7):
    """~`target` of D.L's own rendered resolution-time texts, spread evenly across seed 1 and seed
    2's first stream: a decider whose read-out callback stores the text, returns a fixed triple
    (no model needed), and raises once its seed's share is collected, the way evidence/27
    `smoke_d1.py` stops a simulation early with `SystemExit`. One full stream runs ~185-210
    decisions (evidence/27 README, `proof1.csv`), far more than `target` -- without the early
    `SystemExit`, `texts` would hold a whole stream's worth instead of `target`, and every later
    batch built from it would be hundreds wide instead of the handful this script means to pad.

    `stride`: only every `stride`-th decision is kept, so the sample spans most of a stream rather
    than just its first dozen resolutions. The rendered state's history grows with the decision, so
    a sample confined to the first dozen would barely vary in length, and the padding this script
    means to exercise (2b, 5) would never actually pad anything."""
    texts = []
    per_seed = -(-target // len(SMOKE_SEEDS))  # ceil

    for seed in SMOKE_SEEDS:
        start = len(texts)
        calls = [0]

        def grab(prompt):
            calls[0] += 1
            if calls[0] % stride == 0:
                texts.append(prompt)
                if len(texts) - start >= per_seed:
                    raise SystemExit(0)
            return [0.345, 0.655, 0.0]

        run = LBL.run_dict(0.2, seed)
        dec = D.L(grab, tok=None)
        dec.assert_empty(f"smoke_lora s={seed}")
        base = R.rep_seed(LAG_PREFIX, 0.2, seed, 0)
        try:
            PORT.sim(dict(run, decider=dec), None, base, base)
        except SystemExit:
            pass
    return texts[:target]


def system_one_probs(model, text):
    """`model.system_one`'s own three probabilities for ARM_QUESTION, in `d1lora.ORDER`."""
    out = model.system_one(text, {"arm": DL.ARM_QUESTION})
    p = out["answers"]["arm"]["probabilities"]
    return [float(p[k]) for k in DL.ORDER]


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def argmax(xs):
    return max(range(len(xs)), key=lambda i: xs[i])


def check_1_token_ids(model):
    """(1) A, B, C and their space-prefixed forms (" A", " B", " C"): each form's token ids,
    encoded directly against the loaded tokenizer, and whether it is one token. Also cross-checked
    against `prompt.readout_ids` (the groups `abc_logits` actually reads), which must equal, for
    each option, the bare code's id plus the space-prefixed id when that is a second, distinct
    single token."""
    engine = model.engine
    tok = engine.tokenizer
    forms = {}
    for code in ("A", "B", "C"):
        for text in (code, f" {code}"):
            ids = tok.encode(text, add_special_tokens=False)
            forms[text] = ids
            record(f"(1) {text!r} token ids", True, f"ids={ids}, one token={len(ids) == 1}")

    q = DL._question(engine)
    prompt_mod = DL._prompt_module(engine)
    groups = prompt_mod.readout_ids(tok, q)
    expect = []
    for code in ("A", "B", "C"):
        bare, spaced = forms[code], forms[f" {code}"]
        group = list(bare) if len(bare) == 1 else []
        if len(spaced) == 1 and spaced != bare:
            group = group + spaced
        expect.append(group)
    record("(1) prompt.readout_ids groups match the directly-encoded forms", list(groups) == expect,
          f"readout_ids={list(groups)}, expected={expect}")
    return q, groups


def _parity_pass(model, texts, temp, batched, grad):
    """One parity pass over `texts`: `batched`=False reads each text alone (B=1), True pads them
    into one batch of `len(texts)`; `grad`=False wraps the read in `torch.no_grad()`, True leaves
    grad tracking on. Returns (worst |dp|, argmax mismatches, n)."""
    ctx = torch.enable_grad() if grad else torch.no_grad()
    worst, bad = 0.0, 0
    with ctx:
        if batched:
            probs = DL.probs(DL.abc_logits(model, texts), temperature=temp)
            rows = [probs[i].tolist() for i in range(len(texts))]
        else:
            rows = [DL.probs(DL.abc_logits(model, [t]), temperature=temp)[0].tolist() for t in texts]
    for text, p in zip(texts, rows):
        sp = system_one_probs(model, text)
        worst = max(worst, max_abs_diff(p, sp))
        if argmax(p) != argmax(sp):
            bad += 1
    return worst, bad, len(texts)


def check_2_parity(model, texts, label=""):
    """(2) abc_logits -> probs equals system_one's probabilities, crossed on two axes so a gap can
    be attributed to padding or to the grad-on kernel path rather than guessed at:
    2a B=1, no_grad (system_one's own batch-of-1 path); 2b B=`BATCH` padded, grad on (the path
    training uses); 2c B=1, grad on (isolates the grad-on kernel path alone, no padding);
    2d B=`BATCH` padded, no_grad (isolates padding alone, no grad-on kernel path)."""
    tag = f" [{label}]" if label else ""
    temp = DL.calibration_temperature(model)
    record(f"(2) calibration_temperature matches CALIBRATION_TEMPERATURE constant{tag}",
          abs(temp - DL.CALIBRATION_TEMPERATURE) < 1e-9, f"engine temperature={temp!r}")

    batch = texts[:BATCH]
    requests = [(t, [DL._question(model.engine)], ()) for t in batch]
    lens = [len(s[2]) for s in model.engine._sequences(requests)]
    record(f"(2) packed token lengths of the batch{tag}", len(set(lens)) > 1,
          f"lens={lens} (padding is exercised only if these vary)")

    cells = {"2a (B=1, no_grad)": (texts, False, False),
            "2c (B=1, grad on)": (texts, False, True),
            "2d (B=%d padded, no_grad)" % len(batch): (batch, True, False),
            "2b (B=%d padded, grad on)" % len(batch): (batch, True, True)}
    requires_grad = None
    for name, (rows, batched, grad) in cells.items():
        worst, bad, n = _parity_pass(model, rows, temp, batched, grad)
        # Reported, not loosened. Measured on this checkpoint (smoke_lora.log, all three model
        # states): 2c (grad on, B=1) is exact, same as 2a; 2b and 2d (padded, B=BATCH) carry the
        # SAME gap whether grad is on or off. So the gap is padding alone -- a padded batch's
        # `Sees._plan` takes a different attention path (varlen flash segments) than an unpadded
        # batch of 1 (plain SDPA, attention.py `_plan`'s `return None` branch) -- not the grad-on
        # kernel path README's "学習と推論で計算の道が変わる所が3つある" guessed at. 2a/2c must be
        # exact; a gap confined to 2b/2d is this measured, expected padding effect.
        record(f"({name}) abc_logits/probs matches system_one within 1e-3{tag}",
              worst < 1e-3 and bad == 0, f"max|dp|={worst:.6f}, argmax mismatches={bad}/{n}")
        if batched and grad:
            requires_grad = DL.abc_logits(model, batch).requires_grad
    return requires_grad


# The checkpoint's own `fuse_projections` only ever touches these two groups (lfm3.py
# `SHARED_INPUT`); every other target (`o_proj`, `w2`, `conv.*`) can never be fused regardless of
# what LoRA is attached, so the README's **(推測)** is specifically a claim about q/k/v/o and w1/w3.
TARGET_KINDS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
               "conv.in_proj", "conv.out_proj")


def _lora_config(r=16):
    from peft import LoraConfig

    # Anchored on "model.language_model.layers.<N>." (confirmed by listing named_modules on this
    # checkpoint): model.vision_tower shares every one of these leaf names, so an unanchored
    # target_modules list (e.g. ["q_proj", "w1"]) would reach it too (README "名前の末尾だけで target
    # を決めると、vision側にも LoRA が当たる"). `gate_proj` is excluded: its output is 16-wide
    # (attention.py `Lfm3Attention`), narrower than r=16 or r=32 (README "出力が16次元の gate_proj").
    target = (r"^model\.language_model\.layers\.\d+\."
             r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
             r"feed_forward\.(w1|w2|w3)|conv\.(in_proj|out_proj))$")
    return LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=target, bias="none",
                      init_lora_weights=True)  # init_lora_weights=True: B zero, A Kaiming (PEFT default)


def check_3_each_kind_on_path(model, text):
    """(3)-fuse-proof: each `TARGET_KINDS` LoRA, in isolation, moves `system_one`'s output.

    "system_one changes after one optimizer step" alone would pass even if `fuse_projections`
    silently bypassed q/k/v/o/w1/w3's LoRA and only o_proj or w2 or conv (never fusible, so always
    trivially live) carried the gradient. This sets one kind's `lora_B` to a small non-zero
    constant at a time (under `no_grad`: a direct weight edit, not a trained step), confirms
    `system_one` moves, then resets it to zero before the next kind -- so every `SHARED_INPUT`
    member the README's **(推測)** is about is checked on its own, not averaged away by the others.

    Also reports how many text-tower `Lfm3Attention`/`Lfm3MLP` modules carry a `.fused` attribute
    (`lfm3.py fuse_projections`'s own marker on a group it fused): with a LoRA attached first, this
    config expects 0. A "didn't move" result below is only evidence against the README's ordering
    claim if this count is non-zero; at 0 it means the perturbation itself was too weak or too
    narrow (bf16 rounding, or a kind whose change cancels in this one state), not that the adapter
    was bypassed by fusion."""
    fused = [n for n, m in model.named_modules()
            if "language_model" in n and type(m).__name__ in ("Lfm3Attention", "Lfm3MLP")
            and hasattr(m, "fused")]
    record("(3) text-tower modules fused despite LoRA (expect 0)", len(fused) == 0,
          f"{len(fused)} fused module(s){': ' + repr(fused[:3]) if fused else ''}")

    before = system_one_probs(model, text)
    by_kind = {}
    for name, module in model.named_modules():
        if not hasattr(module, "lora_B"):
            continue
        for kind in TARGET_KINDS:
            if f".{kind}" in name:
                by_kind.setdefault(kind, []).append(module)
                break

    for kind in TARGET_KINDS:
        modules = by_kind.get(kind, [])
        if not modules:
            record(f"(3) {kind} LoRA sits on the serving path", False, "no LoRA module matched this kind")
            continue
        with torch.no_grad():
            for m in modules:
                for b in m.lora_B.values():
                    # A random fill, not a constant: a constant makes every row of the weight
                    # update identical, which is the perturbation least likely to move q/k (every
                    # row of Q or K shifting alike barely changes which key a query attends to),
                    # and bf16 can round a small enough constant to exactly zero.
                    torch.manual_seed(0)
                    b.weight.normal_(mean=0.0, std=0.05)
        moved = system_one_probs(model, text)
        with torch.no_grad():
            for m in modules:
                for b in m.lora_B.values():
                    b.weight.fill_(0.0)
        record(f"(3) {kind} LoRA sits on the serving path (system_one moves when only it is non-zero)",
              max_abs_diff(before, moved) > 1e-4,
              f"max|dp|={max_abs_diff(before, moved):.6f}, {len(modules)} module(s)")
    restored = system_one_probs(model, text)
    record("(3) every kind reset to zero restores the B=0 output", max_abs_diff(before, restored) < 1e-6,
          f"max|dp|={max_abs_diff(before, restored):.2e}")


def check_3_lora_on_path(model_plain, texts, device):
    """(3) a fresh LoRA (r=16, B init to zero) leaves (2) unchanged; each target kind, on its own,
    moves `system_one`'s output (`check_3_each_kind_on_path`); after one optimizer step on a toy
    loss, LoRA params alone carry non-zero gradient (lora_B; lora_A is exactly zero on the first
    step, because B=0 makes the adapter's own output -- and so the chain rule term through A --
    zero, which is the point of zero-initialising B, not a bug); (2) still holds with the adapter
    now non-zero; and system_one's own output changes after the step."""
    model = DL.load_d1(device, lora_config=_lora_config())
    match_count = sum(1 for n, m in model.named_modules() if hasattr(m, "lora_A"))
    # 11 full/sliding-attention layers x 4 (q,k,v,o) + 13 conv layers x 2 (in,out) + 24 layers x 3
    # MLP (w1,w2,w3) = 44 + 26 + 72 = 142; +11 gate_proj (excluded here) would be the README's 153.
    record("(3) LoRA attached exactly on the expected 142 text-backbone modules", match_count == 142,
          f"{match_count} LoRA'd module(s), expected 142 (gate_proj excluded; README's r=32-incl.-"
          f"gate_proj count was 153)")

    text = texts[0]
    before_lora = system_one_probs(model, text)
    # Across all of `texts`, not just one: a fresh LoRA's B=0 should contribute exactly nothing,
    # but attaching it changes whether `fuse_projections` fuses q/k/v/gate_proj and w1/w3 (module
    # docstring) into the untouched model's single matmul, so some numeric drift here is expected
    # from that alone, not from a bug -- this is what tells "a real gap" apart from "one unlucky
    # text".
    worst_plain_lora, bad_plain_lora = 0.0, 0
    for t in texts:
        bp, bl = system_one_probs(model_plain, t), system_one_probs(model, t)
        worst_plain_lora = max(worst_plain_lora, max_abs_diff(bp, bl))
        if argmax(bp) != argmax(bl):
            bad_plain_lora += 1
    record("(3) B=0 fresh LoRA: system_one vs the untouched model, over all texts",
          worst_plain_lora < 1e-3 and bad_plain_lora == 0,
          f"max|dp|={worst_plain_lora:.6f}, argmax mismatches={bad_plain_lora}/{len(texts)} "
          f"(a non-zero gap here is attach-time fused-vs-unfused drift, not abc_logits/probs: "
          f"both sides read through system_one)")
    check_2_parity(model, texts, label="B=0 LoRA")

    check_3_each_kind_on_path(model, text)

    lora_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert lora_params, "get_peft_model froze every parameter: target_modules matched nothing"
    for p in lora_params.values():
        p.grad = None
    batch = texts[:BATCH]
    # No `model.train()`: grad tracking needs no mode switch (only dropout, at lora_dropout=0.0
    # here, would differ), and switching modes would run this gradient check in a different mode
    # from both serving and the padded-batch forward (2b) measured above.
    logits = DL.abc_logits(model, batch)
    toy_target = torch.zeros(len(batch), dtype=torch.long, device=logits.device)  # toy: always "A"
    loss = torch.nn.functional.cross_entropy(logits.float(), toy_target)
    loss.backward()
    record("(3) toy loss before the optimizer step", True, f"loss={loss.item():.6f}")

    nonzero_b = [n for n, p in lora_params.items() if "lora_B" in n and p.grad is not None
                and p.grad.abs().max().item() > 0]
    nonzero_a = [n for n, p in lora_params.items() if "lora_A" in n and p.grad is not None
                and p.grad.abs().max().item() > 0]
    n_b = sum(1 for n in lora_params if "lora_B" in n)
    only_lora = all("lora_" in n for n in lora_params)  # get_peft_model freezes every non-LoRA
    # param (requires_grad=False), so a frozen param never even accumulates a `.grad`; the real
    # claim this script can check is the *name* of every trainable param, not a `.grad` that a
    # frozen param structurally cannot have.
    record("(3) the only trainable params are the 142 modules' lora_A and lora_B (284 total)",
          only_lora and len(lora_params) == 284,
          f"trainable param count={len(lora_params)} (expected 284 = 142 modules x A and B), "
          f"all named lora_*={only_lora}")
    record("(3) first backward: every lora_B has non-zero grad, no lora_A does (B=0 zero-init)",
          len(nonzero_b) == n_b and len(nonzero_a) == 0,
          f"nonzero lora_B={len(nonzero_b)}/{n_b}, nonzero lora_A={len(nonzero_a)}")
    dtypes = sorted({str(p.dtype) for p in lora_params.values()})
    record("(3) LoRA param dtype (reported, not asserted against the bf16 base)", True, f"dtypes={dtypes}")

    lr = 1e-3
    b_before = {n: p.detach().clone() for n, p in lora_params.items() if "lora_B" in n}
    opt = torch.optim.Adam(lora_params.values(), lr=lr)
    opt.step()
    b_delta_norm = sum((p - b_before[n]).float().norm().item() ** 2 for n, p in lora_params.items()
                      if "lora_B" in n) ** 0.5
    after_lora = system_one_probs(model, text)
    nan = any(x != x for x in after_lora)  # x != x is True only for NaN
    record("(3) after one Adam step, system_one's own output changes (adapter is on the serving path)",
          not nan and max_abs_diff(before_lora, after_lora) > 1e-4,
          f"max|dp| before->after={max_abs_diff(before_lora, after_lora):.6f}, lr={lr}, "
          f"||delta lora_B||={b_delta_norm:.6f}, nan={nan}")
    check_2_parity(model, texts, label="post-step, non-zero LoRA")
    return model


def check_4_save_reload(model, texts, device):
    """(4) save the adapter, reload with load_d1(adapter_dir=...), and system_one output equals the
    in-memory model's."""
    adapter_dir = os.path.join(ROOT, "common", "smoke_adapter")
    model.save_pretrained(adapter_dir)
    reloaded = DL.load_d1(device, adapter_dir=adapter_dir)
    worst, bad = 0.0, 0
    for t in texts:
        before, after = system_one_probs(model, t), system_one_probs(reloaded, t)
        worst = max(worst, max_abs_diff(before, after))
        if argmax(before) != argmax(after):
            bad += 1
    record("(4) reloaded adapter matches the in-memory model's system_one output, over all texts",
          worst < 1e-6 and bad == 0,
          f"max|dp|={worst:.2e}, argmax mismatches={bad}/{len(texts)}, adapter_dir={adapter_dir}")
    return reloaded


def check_5_memory_time(model, texts, device):
    """(5) peak GPU memory and seconds per forward+backward for a batch of 16 prompts."""
    if device != "cuda":
        record("(5) peak memory / time for batch of 16", False, "skipped: not running on cuda")
        return
    batch = texts[:BATCH]
    while len(batch) < BATCH:
        batch.append(batch[-1])
    lora_params = [p for p in model.parameters() if p.requires_grad]

    def step():
        for p in lora_params:
            p.grad = None
        logits = DL.abc_logits(model, batch)
        target = torch.zeros(len(batch), dtype=torch.long, device=logits.device)
        torch.nn.functional.cross_entropy(logits.float(), target).backward()

    step()  # untimed warm-up: the allocator's first call on this shape is not what (5) reports
    torch.cuda.synchronize()
    # This process has every model `main()` loaded so far still resident (model_plain, the LoRA
    # model, the reloaded one): `max_memory_allocated` from here would be their fixed cost plus
    # this forward+backward's, not this forward+backward's alone. `baseline` isolates the latter.
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_incremental = (torch.cuda.max_memory_allocated(device) - baseline) / 2 ** 20
    record("(5) peak memory / time for batch of 16", True,
          f"{peak_incremental:.1f} MiB incremental over baseline, {dt:.3f} s forward+backward, "
          f"B={len(batch)}, baseline (other models already resident in this process)="
          f"{baseline / 2 ** 20:.1f} MiB")
    for p in lora_params:
        p.grad = None


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    print(f"HF_MODULES_CACHE={os.environ.get('HF_MODULES_CACHE')}")

    texts = collect_texts(MIN_TEXTS)
    record("collected ~%d real state texts (seeds %s)" % (MIN_TEXTS, SMOKE_SEEDS), len(texts) >= MIN_TEXTS,
          f"{len(texts)} texts, lengths {sorted({len(t) for t in texts})}")

    t0 = time.time()
    model_plain = DL.load_d1(device)
    record("load_d1(device) with no adapter", True, f"{time.time() - t0:.1f} s")

    check_1_token_ids(model_plain)
    requires_grad = check_2_parity(model_plain, texts, label="untuned")
    record("(2) abc_logits carries a gradient graph (no inference_mode, no .cpu())", requires_grad)

    model_lora = check_3_lora_on_path(model_plain, texts, device)
    model_reloaded = check_4_save_reload(model_lora, texts, device)
    check_5_memory_time(model_reloaded, texts, device)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} PASS, {n_fail} FAIL")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
