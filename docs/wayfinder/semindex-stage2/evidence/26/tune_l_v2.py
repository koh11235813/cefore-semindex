#!/usr/bin/env python3
"""Fine-tune gemma-4-E2B-it (L-v2) with Cost-Sensitive + Soft-KL Loss on hpc-debian GPU.

100% compatible with evidence/23/decider.py & evidence/25/lserver.py prompt/readout contract.
"""
import argparse
import gzip
import json
import math
import os
import sys
import time

ROOT = os.environ.get("ROOT", "/home/yamakawa/Development/semindex-learn")
os.environ["ROOT"] = ROOT

EV23 = os.path.join(ROOT, "repo/docs/wayfinder/semindex-stage2/evidence/23")
if EV23 not in sys.path:
    sys.path.insert(0, EV23)

import prefill as P  # noqa: E402  sets thread caps, HF_HUB_OFFLINE, sys.path
import decider as D  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_EXCLUDE = r"model\.(vision_tower|audio_tower)\..*"


def check_gpu_free():
    import subprocess
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if out:
        raise RuntimeError(f"GPU is busy with compute process(es): {out}")


def load_training_rows(path, tok):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = int(r["seed"])
            if s > 70 or (121 <= s <= 160):
                raise RuntimeError(f"FORBIDDEN seed {s} in training file {path}")
            D.check_no_node_name(r["text"], f"train s={s}")
            prompt = P.chat_text(tok, r["text"])
            ids = P.ids_of(tok, prompt)
            item = {
                "ids": ids,
                "source": r["source"],
                "weight": float(r.get("weight", 1.0)),
            }
            if r["source"] in ("ev22", "dagger"):
                sc = np.array(r["scores"], dtype=np.float32)
                adv = sc - sc.min()
                item["adv"] = adv
                item["is_cf"] = True
            else:
                tl = np.array(r["teacher_logits"], dtype=np.float32)
                item["t_logits"] = tl
                item["is_cf"] = False
            rows.append(item)
    return rows


def collate_left_pad(batch, pad_id, device):
    max_len = max(len(x["ids"]) for x in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((bs, max_len), dtype=torch.long)
    for i, x in enumerate(batch):
        seq = x["ids"]
        L = len(seq)
        input_ids[i, max_len - L:] = torch.tensor(seq, dtype=torch.long)
        attn[i, max_len - L:] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    return input_ids.to(device), attn.to(device), pos.to(device)


def compute_batch_loss(logits_3, batch, device, tau_kl=150.0, t_ec=0.5, w_ec=1.0, w_kl=0.5, w_margin=0.0):
    losses = []
    for i, item in enumerate(batch):
        lg = logits_3[i]
        w = item["weight"]
        if item["is_cf"]:
            adv = torch.tensor(item["adv"], dtype=torch.float32, device=device)
            probs_ec = F.softmax(lg / t_ec, dim=-1)
            l_ec = (probs_ec * (adv / 100.0)).sum()
            tgt = F.softmax(-adv / tau_kl, dim=-1)
            l_kl = F.kl_div(F.log_softmax(lg, dim=-1), tgt, reduction="sum")
            loss_i = w_ec * l_ec + w_kl * l_kl
            best_idx = int(torch.argmin(adv).item())
        else:
            tl = torch.tensor(item["t_logits"], dtype=torch.float32, device=device)
            tgt = F.softmax(tl, dim=-1)
            l_kl = F.kl_div(F.log_softmax(lg, dim=-1), tgt, reduction="sum")
            loss_i = l_kl
            best_idx = int(torch.argmax(tl).item())
        if w_margin > 0.0:
            others = torch.cat([lg[:best_idx], lg[best_idx + 1:]])
            gap = lg[best_idx] - others.max()
            loss_i = loss_i + w_margin * F.relu(0.35 - gap)
        losses.append(w * loss_i)
    return torch.stack(losses).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume-adapter", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--tau-kl", type=float, default=150.0)
    ap.add_argument("--w-margin", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    check_gpu_free()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tok = D.load_tokenizer()
    P.prepare_padding(tok)
    pad_id = tok.pad_token_id

    t0 = time.time()
    rows = load_training_rows(args.data, tok)
    max_toks = max(len(r["ids"]) for r in rows)
    print(f"Loaded & tokenized {len(rows)} rows in {time.time()-t0:.1f}s (max_tokens={max_toks})")

    sample_prompt = P.chat_text(tok, "test")
    cand_ids_list = D.candidate_ids(tok, sample_prompt)
    cand_ids = torch.tensor(cand_ids_list, device=D.DEV)
    print(f"Candidate token IDs: {cand_ids_list} for {P.CANDIDATES}")

    base = D.load_base()
    if args.resume_adapter:
        model = PeftModel.from_pretrained(base, args.resume_adapter, is_trainable=True)
        print(f"Resumed LoRA adapter from {args.resume_adapter}")
    else:
        cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=LORA_TARGETS,
            exclude_modules=LORA_EXCLUDE,
        )
        model = get_peft_model(base, cfg)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    model.to(D.DEV)
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)

    steps_per_ep = math.ceil(len(rows) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)

    global_step = 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        perm = rng.permutation(len(rows))
        model.train()
        opt.zero_grad()
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, len(rows), args.batch_size):
            b_idx = perm[start:start + args.batch_size]
            batch = [rows[int(i)] for i in b_idx]
            ii, attn, pos = collate_left_pad(batch, pad_id, D.DEV)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ii, attention_mask=attn, position_ids=pos,
                            use_cache=False, logits_to_keep=1)
                logits_3 = out.logits[:, -1, :][:, cand_ids].float()
                loss = compute_batch_loss(logits_3, batch, D.DEV, tau_kl=args.tau_kl, w_margin=args.w_margin)
                loss_scaled = loss / float(args.grad_accum)
            loss_scaled.backward()
            ep_loss += float(loss.item())
            n_batches += 1

            is_last = (start + args.batch_size >= len(rows))
            if (n_batches % args.grad_accum == 0) or is_last:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1

                if global_step % 50 == 0 or is_last:
                    cur_lr = sched.get_last_lr()[0]
                    print(f"  ep {ep}/{args.epochs} step {global_step}/{total_steps} "
                          f"loss={ep_loss/n_batches:.4f} lr={cur_lr:.2e} ({time.time()-t_ep:.1f}s)",
                          flush=True)

        save_dir = os.path.join(args.out_dir, f"ep{ep}")
        model.save_pretrained(save_dir)
        print(f"Saved adapter checkpoint: {save_dir} (epoch_time={time.time()-t_ep:.1f}s)")


if __name__ == "__main__":
    main()
