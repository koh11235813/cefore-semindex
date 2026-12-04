#!/usr/bin/env python3
"""Hypothesis A2: DAgger on d1's own trajectory with lookahead costs.

Continues training from the A1 adapter on:
  - d1_la rows (`la_labels.py --trajectory trace` on seeds 1-70, streams 0-3),
    trained with expected normalised cost loss:
      sum_i softmax(cal_logits)_i * (c_i - min c) / 104.29595912307323
  - A1 rows (`l_train_v2.jsonl.gz` on seeds 1-70, subsampled),
    trained with A1's original counterfactual / teacher KL losses.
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

import d1lora as DL  # noqa: E402

NODE_NAMES = ("h0", "h1", "h2", "h3", "h4")
DEFAULT_SCALE = 104.29595912307323


def check_no_node_names(text: str, where: str) -> None:
    for n in NODE_NAMES:
        if n in text:
            raise RuntimeError(f"{where}: node name {n!r} leaked into state text")


def set_lora_dropout_training(model, training: bool) -> None:
    """Switch only LoRA dropout submodules between train and eval, keeping base in eval."""
    for module in model.modules():
        if hasattr(module, "lora_dropout"):
            module.lora_dropout.train(training)


def load_la_rows(path: str, weight: float = 1.0):
    """Load d1_la lookahead rows, strictly enforcing seeds 1..70."""
    rows = []
    seeds = set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            s = int(r["seed"])
            if 121 <= s <= 160 or s > 70 or s < 1:
                raise RuntimeError(f"{path}:{lineno}: forbidden seed {s} (allowed: 1-70)")
            text = r["state_text"]
            check_no_node_names(text, f"d1_la s={s}:{lineno}")
            costs = np.array(r["costs"], dtype=np.float32)
            if costs.shape != (3,):
                raise RuntimeError(f"{path}:{lineno}: expected 3 costs, got {costs.shape}")
            rows.append({
                "seed": s,
                "text": text,
                "source": "d1_la",
                "weight": float(weight),
                "char_len": len(text),
                "adv": costs - costs.min(),
            })
            seeds.add(s)

    assert len(rows) > 0, f"No rows loaded from {path}"
    assert all(1 <= r["seed"] <= 70 for r in rows), "Invalid seed survived load_la_rows"
    stats = {
        "count": len(rows),
        "min_seed": min(seeds),
        "max_seed": max(seeds),
        "n_seeds": len(seeds),
    }
    return rows, stats


def load_a1_rows(path: str, rng: np.random.Generator, max_ev22: int, max_distill: int):
    """Load A1 rows (seeds 1..70 only) and deterministically subsample ev22/distill."""
    grouped = {"dagger": [], "ev22": [], "distill": []}
    dropped_gt70 = 0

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
            check_no_node_names(text, f"a1 s={s}")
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
            elif src == "distill":
                item["t_logits"] = np.array(r["teacher_logits"], dtype=np.float32)
            else:
                raise ValueError(f"Unknown row source: {src!r}")
            grouped[src].append(item)

    caps = {"dagger": None, "ev22": max_ev22, "distill": max_distill}
    selected = []
    by_source = {}
    for src in ("dagger", "ev22", "distill"):
        pool = grouped[src]
        cap = caps[src]
        if cap is not None and cap >= 0 and len(pool) > cap:
            idx = rng.choice(len(pool), size=cap, replace=False)
            chosen = [pool[int(i)] for i in sorted(idx.tolist())]
        else:
            chosen = pool
        selected.extend(chosen)
        seeds = {r["seed"] for r in chosen}
        by_source[src] = {
            "count": len(chosen),
            "available": len(pool),
            "min_seed": min(seeds) if seeds else None,
            "max_seed": max(seeds) if seeds else None,
            "n_seeds": len(seeds),
        }

    assert all(1 <= r["seed"] <= 70 for r in selected), "Invalid seed survived load_a1_rows"
    return selected, by_source, dropped_gt70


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
    cal_logits: torch.Tensor,
    batch,
    device: str,
    scale: float = DEFAULT_SCALE,
    tau_kl: float = 150.0,
    t_ec: float = 0.5,
    w_ec: float = 1.0,
    w_kl: float = 0.5,
):
    """Compute per-source loss and return (mean_loss, la_losses, a1_losses)."""
    losses = []
    la_vals = []
    a1_vals = []
    for i, item in enumerate(batch):
        lg = cal_logits[i]
        w = item["weight"]
        src = item["source"]
        if src == "d1_la":
            adv = torch.tensor(item["adv"], dtype=torch.float32, device=device)
            probs = F.softmax(lg, dim=-1)
            loss_i = (probs * (adv / scale)).sum()
            weighted = w * loss_i
            la_vals.append(float(weighted.item()))
        elif src in ("ev22", "dagger"):
            adv = torch.tensor(item["adv"], dtype=torch.float32, device=device)
            probs_ec = F.softmax(lg / t_ec, dim=-1)
            l_ec = (probs_ec * (adv / 100.0)).sum()
            tgt = F.softmax(-adv / tau_kl, dim=-1)
            l_kl = F.kl_div(F.log_softmax(lg, dim=-1), tgt, reduction="sum")
            loss_i = w_ec * l_ec + w_kl * l_kl
            weighted = w * loss_i
            a1_vals.append(float(weighted.item()))
        elif src == "distill":
            tl = torch.tensor(item["t_logits"], dtype=torch.float32, device=device)
            tgt = F.softmax(tl, dim=-1)
            loss_i = F.kl_div(F.log_softmax(lg, dim=-1), tgt, reduction="sum")
            weighted = w * loss_i
            a1_vals.append(float(weighted.item()))
        else:
            raise ValueError(f"Unexpected source {src!r}")
        losses.append(weighted)
    return torch.stack(losses).mean(), la_vals, a1_vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-adapter", default="/tmp/ev28/agy/adapters/A1")
    ap.add_argument("--la-data", default="/tmp/ev28/agy/data/A2_la_labels.jsonl.gz")
    ap.add_argument("--a1-data", default="/home/yamakawa/Development/semindex-learn/retrain_v2/l_train_v2.jsonl.gz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--la-weight", type=float, default=1.0)
    ap.add_argument("--max-ev22", type=int, default=7000)
    ap.add_argument("--max-distill", type=int, default=7000)
    ap.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    ap.add_argument("--tau-kl", type=float, default=150.0)
    ap.add_argument("--t-ec", type=float, default=0.5)
    ap.add_argument("--w-ec", type=float, default=1.0)
    ap.add_argument("--w-kl", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--max-minutes", type=float, default=80.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Expected CUDA GPU on hpc-debian"

    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    la_rows, la_stats = load_la_rows(args.la_data, weight=args.la_weight)
    a1_rows, a1_stats, dropped_gt70 = load_a1_rows(args.a1_data, rng, args.max_ev22, args.max_distill)
    rows = la_rows + a1_rows
    assert all(1 <= r["seed"] <= 70 for r in rows), "Forbidden seed in combined dataset"

    data_stats = {
        "total_rows": len(rows),
        "dropped_a1_seed_gt70": dropped_gt70,
        "by_source": {"d1_la": la_stats, **a1_stats},
    }
    print(f"Loaded {len(rows)} rows in {time.time() - t_start:.1f}s: "
          f"{json.dumps(data_stats['by_source'])}", flush=True)

    t_load = time.time()
    model = DL.load_d1(device, adapter_dir=args.init_adapter)
    match_count = sum(1 for _, m in model.named_modules() if hasattr(m, "lora_A"))
    assert match_count == 142, f"Expected 142 LoRA modules, got {match_count}"
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad = True
    model.print_trainable_parameters()

    cal_temp = float(DL.calibration_temperature(model))
    assert abs(cal_temp - DL.CALIBRATION_TEMPERATURE) < 1e-6, (
        f"Calibration temp mismatch: {cal_temp} vs {DL.CALIBRATION_TEMPERATURE}"
    )
    sample_prompt = DL.build_prompt(model, rows[0]["text"])
    print(f"Loaded A1 adapter from {args.init_adapter} in {time.time() - t_load:.1f}s; "
          f"LoRA modules={match_count}; cal_temp={cal_temp:.6f}; sample_prompt_chars={len(sample_prompt)}",
          flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0, "No trainable parameters found"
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

    torch.cuda.reset_peak_memory_stats(device)
    global_step = 0
    history = []

    for ep in range(1, args.epochs + 1):
        elapsed_min = (time.time() - t_start) / 60.0
        if ep > 1 and elapsed_min > args.max_minutes * 0.55:
            print(f"Stopping before ep {ep}: elapsed {elapsed_min:.1f}m exceeds safe budget", flush=True)
            break

        t_ep = time.time()
        batches = make_length_bucketed_batches(rows, args.batch_size, rng)
        set_lora_dropout_training(model, True)
        opt.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        n_micro = 0
        micro_since_step = 0
        la_loss_sum = 0.0
        la_count = 0
        a1_loss_sum = 0.0
        a1_count = 0

        for b_i, b_idx in enumerate(batches):
            batch = [rows[idx] for idx in b_idx]
            texts = [item["text"] for item in batch]

            raw_logits = DL.abc_logits(model, texts).float()
            cal_logits = raw_logits / cal_temp
            loss, la_vals, a1_vals = compute_batch_loss(
                cal_logits,
                batch,
                device,
                scale=args.scale,
                tau_kl=args.tau_kl,
                t_ec=args.t_ec,
                w_ec=args.w_ec,
                w_kl=args.w_kl,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} micro={b_i}: {loss.item()}")

            is_last = (b_i == len(batches) - 1)
            accum_denom = args.grad_accum if not is_last else (micro_since_step + 1)
            (loss / float(accum_denom)).backward()

            ep_loss_sum += float(loss.item())
            n_micro += 1
            micro_since_step += 1
            la_loss_sum += sum(la_vals)
            la_count += len(la_vals)
            a1_loss_sum += sum(a1_vals)
            a1_count += len(a1_vals)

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
                    la_avg = la_loss_sum / max(1, la_count)
                    a1_avg = a1_loss_sum / max(1, a1_count)
                    print(
                        f"  ep {ep}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={ep_loss_sum / n_micro:.4f} (la={la_avg:.4f} a1={a1_avg:.4f}) "
                        f"lr={cur_lr:.2e} peak_gpu={peak_mib:.0f}MiB ({time.time() - t_ep:.1f}s)",
                        flush=True,
                    )

        ep_time = time.time() - t_ep
        ep_avg_loss = ep_loss_sum / max(1, n_micro)
        ep_la_loss = la_loss_sum / max(1, la_count)
        ep_a1_loss = a1_loss_sum / max(1, a1_count)
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        set_lora_dropout_training(model, False)
        save_dir = os.path.join(args.out_dir, f"ep{ep}")
        model.save_pretrained(save_dir)
        ep_rec = {
            "epoch": ep,
            "avg_loss": ep_avg_loss,
            "d1_la_loss": ep_la_loss,
            "a1_loss": ep_a1_loss,
            "wall_s": ep_time,
            "global_step": global_step,
            "peak_alloc_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
            "save_dir": save_dir,
        }
        history.append(ep_rec)
        print(
            f"Saved {save_dir}: avg_loss={ep_avg_loss:.4f} (d1_la={ep_la_loss:.4f}, a1={ep_a1_loss:.4f}), "
            f"wall={ep_time:.1f}s, peak_alloc={peak_alloc_mib:.1f}MiB, peak_reserved={peak_res_mib:.1f}MiB",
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
