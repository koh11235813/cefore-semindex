#!/usr/bin/env python3
"""Hypothesis A1: Port the L_v2 LoRA training recipe to LiquidAI/d1-2B.

Uses:
  - Same training rows as L_v2 Round 1 (l_train_v2.jsonl.gz: ev22 counterfactual labels,
    DAgger r1 counterfactual rows, M_v2_full teacher distill rows; strictly seeds 1..70).
  - d1lora.load_d1 / d1lora.build_prompt / d1lora.abc_logits for exact train/serve parity.
  - Same loss as evidence/26/tune_l_v2.py compute_batch_loss (expected cost + KL for CF rows,
    KL for teacher rows), applied to calibrated logits (abc_logits / calibration_temperature).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import sys
import time

# Set HF offline & writable modules cache BEFORE importing transformers/d1lora.
ROOT = os.environ.get("ROOT", "/tmp/ev28")
os.environ["ROOT"] = ROOT
_HF_MODULES = os.environ.get("HF_MODULES_CACHE") or os.path.join(ROOT, "agy", "hf_modules")
os.makedirs(_HF_MODULES, exist_ok=True)
os.environ["HF_MODULES_CACHE"] = _HF_MODULES
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig  # noqa: E402

import d1lora as DL  # noqa: E402

NODE_NAMES = ("h0", "h1", "h2", "h3", "h4")

# All 142 text-backbone Linear layers: 11 attn*(q,k,v,o) + 24 mlp*(w1,w2,w3) + 13 conv*(in,out).
# Excludes model.vision_tower.* and 16-dim attention gate_proj.
TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"feed_forward\.(w1|w2|w3)|conv\.(in_proj|out_proj))$"
)


def check_no_node_names(text: str, where: str) -> None:
    for n in NODE_NAMES:
        if n in text:
            raise RuntimeError(f"{where}: node name {n!r} leaked into state text")


def load_training_rows(path: str):
    """Load training rows, strictly enforcing seeds 1..70 (dropping any >70 and asserting)."""
    rows = []
    dropped_gt70 = 0
    by_source = collections.Counter()
    seeds_by_source = collections.defaultdict(set)

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = int(r["seed"])
            if 121 <= s <= 160:
                raise RuntimeError(f"FORBIDDEN held-out seed {s} encountered in {path}")
            if s > 70 or s < 1:
                dropped_gt70 += 1
                continue
            text = r["text"]
            check_no_node_names(text, f"train s={s}")
            src = r["source"]
            item = {
                "seed": s,
                "text": text,
                "source": src,
                "weight": float(r.get("weight", 1.0)),
                "char_len": len(text),
            }
            if src in ("ev22", "dagger"):
                sc = np.array(r["scores"], dtype=np.float32)
                item["adv"] = sc - sc.min()
                item["is_cf"] = True
            elif src == "distill":
                item["t_logits"] = np.array(r["teacher_logits"], dtype=np.float32)
                item["is_cf"] = False
            else:
                raise ValueError(f"Unknown row source: {src!r}")
            rows.append(item)
            by_source[src] += 1
            seeds_by_source[src].add(s)

    assert len(rows) > 0, f"No valid training rows loaded from {path}"
    assert all(1 <= r["seed"] <= 70 for r in rows), "Seed > 70 or < 1 survived loader!"

    stats = {
        "total_rows": len(rows),
        "dropped_seed_gt70": dropped_gt70,
        "by_source": {
            src: {
                "count": by_source[src],
                "min_seed": min(seeds_by_source[src]),
                "max_seed": max(seeds_by_source[src]),
                "n_seeds": len(seeds_by_source[src]),
            }
            for src in sorted(by_source)
        },
    }
    return rows, stats


def make_length_bucketed_batches(rows, batch_size: int, rng: np.random.Generator, mega_size: int = 512):
    """Shuffle rows, sort within mega-batches by text length to minimize padding, then shuffle batches."""
    perm = rng.permutation(len(rows))
    batches = []
    for start in range(0, len(perm), mega_size):
        chunk = perm[start:start + mega_size]
        chunk_sorted = sorted(chunk.tolist(), key=lambda idx: rows[idx]["char_len"])
        for b_start in range(0, len(chunk_sorted), batch_size):
            batches.append(chunk_sorted[b_start:b_start + batch_size])
    batch_order = rng.permutation(len(batches))
    return [batches[int(i)] for i in batch_order]


def compute_batch_loss(
    logits_3: torch.Tensor,
    batch,
    device: str,
    tau_kl: float = 150.0,
    t_ec: float = 0.5,
    w_ec: float = 1.0,
    w_kl: float = 0.5,
    w_margin: float = 0.0,
) -> torch.Tensor:
    """Exact port of evidence/26/tune_l_v2.py compute_batch_loss."""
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
    ap.add_argument("--data", default="/home/yamakawa/Development/semindex-learn/retrain_v2/l_train_v2.jsonl.gz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--tau-kl", type=float, default=150.0)
    ap.add_argument("--t-ec", type=float, default=0.5)
    ap.add_argument("--w-ec", type=float, default=1.0)
    ap.add_argument("--w-kl", type=float, default=0.5)
    ap.add_argument("--w-margin", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--max-minutes", type=float, default=82.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Expected CUDA GPU on hpc-debian"

    t_start = time.time()
    rows, data_stats = load_training_rows(args.data)
    print(f"Loaded {data_stats['total_rows']} rows in {time.time() - t_start:.1f}s: "
          f"{json.dumps(data_stats['by_source'])}", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_REGEX,
        bias="none",
        init_lora_weights=True,
    )
    t_load = time.time()
    model = DL.load_d1(device, lora_config=lora_cfg)
    match_count = sum(1 for _, m in model.named_modules() if hasattr(m, "lora_A"))
    assert match_count == 142, f"Expected 142 LoRA modules, got {match_count}"
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    model.print_trainable_parameters()

    cal_temp = float(DL.calibration_temperature(model))
    assert abs(cal_temp - DL.CALIBRATION_TEMPERATURE) < 1e-6, (
        f"Calibration temp mismatch: {cal_temp} vs {DL.CALIBRATION_TEMPERATURE}"
    )
    sample_prompt = DL.build_prompt(model, rows[0]["text"])
    print(f"Model loaded in {time.time() - t_load:.1f}s; LoRA modules={match_count}; "
          f"cal_temp={cal_temp:.6f}; sample_prompt_chars={len(sample_prompt)}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)

    n_micro_per_ep = math.ceil(len(rows) / args.batch_size)
    steps_per_ep = math.ceil(n_micro_per_ep / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)

    torch.cuda.reset_peak_memory_stats(device)
    global_step = 0
    history = []

    for ep in range(1, args.epochs + 1):
        elapsed_min = (time.time() - t_start) / 60.0
        if ep > 1 and elapsed_min > args.max_minutes * 0.60:
            print(f"Stopping before ep {ep}: elapsed {elapsed_min:.1f}m exceeds safe budget", flush=True)
            break

        t_ep = time.time()
        batches = make_length_bucketed_batches(rows, args.batch_size, rng)
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        n_micro = 0
        micro_since_step = 0

        for b_i, b_idx in enumerate(batches):
            batch = [rows[idx] for idx in b_idx]
            texts = [item["text"] for item in batch]

            raw_logits = DL.abc_logits(model, texts).float()
            cal_logits = raw_logits / cal_temp
            loss = compute_batch_loss(
                cal_logits,
                batch,
                device,
                tau_kl=args.tau_kl,
                t_ec=args.t_ec,
                w_ec=args.w_ec,
                w_kl=args.w_kl,
                w_margin=args.w_margin,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} micro={b_i}: {loss.item()}")

            is_last = (b_i == len(batches) - 1)
            accum_denom = args.grad_accum if not is_last else (micro_since_step + 1)
            (loss / float(accum_denom)).backward()

            ep_loss_sum += float(loss.item())
            n_micro += 1
            micro_since_step += 1

            if micro_since_step == args.grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                micro_since_step = 0

                if global_step % 100 == 0 or is_last:
                    cur_lr = sched.get_last_lr()[0]
                    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    print(
                        f"  ep {ep}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={ep_loss_sum / n_micro:.4f} lr={cur_lr:.2e} "
                        f"peak_gpu={peak_mib:.0f}MiB ({time.time() - t_ep:.1f}s)",
                        flush=True,
                    )

        ep_time = time.time() - t_ep
        ep_avg_loss = ep_loss_sum / max(1, n_micro)
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        model.eval()
        save_dir = os.path.join(args.out_dir, f"ep{ep}")
        model.save_pretrained(save_dir)
        ep_rec = {
            "epoch": ep,
            "avg_loss": ep_avg_loss,
            "wall_s": ep_time,
            "global_step": global_step,
            "peak_alloc_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
            "save_dir": save_dir,
        }
        history.append(ep_rec)
        print(
            f"Saved {save_dir}: avg_loss={ep_avg_loss:.4f}, wall={ep_time:.1f}s, "
            f"peak_alloc={peak_alloc_mib:.1f}MiB, peak_reserved={peak_res_mib:.1f}MiB",
            flush=True,
        )

        summary = {
            "args": vars(args),
            "data_stats": data_stats,
            "cal_temp": cal_temp,
            "lora_modules": match_count,
            "total_wall_s": time.time() - t_start,
            "history": history,
        }
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    print(f"Training finished in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
