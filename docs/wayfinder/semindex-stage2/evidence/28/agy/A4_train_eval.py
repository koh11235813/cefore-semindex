#!/usr/bin/env python3
"""Train and dev-evaluate 3 A4 premise-test variants (A4a, A4b, A4c) on CPU using M_v2_full's 369-dim MLP ensemble."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ["SEMINDEX_REPO"] = REPO
EV26 = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence/26")
for _p in (EV26, os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence/22")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
from m_v2_decider import make_mv2_factory  # noqa: E402
from train_m_v2 import MLP, export_mlp_to_dict  # noqa: E402

MAX_TRAIN_SEED = 70
SCALE = 104.29595912307323


def train_one_variant(
    X_tr, adv_tr, X_va, adv_va, loss_mode,
    hidden=(128, 64), dropout=0.1, lr=1e-3, wd=1e-2, epochs=40, batch_size=256,
    w_ec=1.0, w_kl=0.5, tau_kl=150.0, t_ec=0.5, n_ensemble=5, seed=20261204,
):
    """Train 5-seed MLP ensemble on CPU (internal 1-60 train / 61-70 val split)."""
    mu = X_tr.mean(axis=0).astype(np.float32)
    sigma = X_tr.std(axis=0).astype(np.float32)
    sigma[sigma < 1e-6] = 1.0

    xt = torch.from_numpy(((X_tr - mu) / sigma).astype(np.float32))
    at = torch.from_numpy(adv_tr.astype(np.float32))
    xv = torch.from_numpy(((X_va - mu) / sigma).astype(np.float32))
    av = torch.from_numpy(adv_va.astype(np.float32))

    out_dict = {
        "mode": np.array("full"),
        "mu": mu,
        "sigma": sigma,
        "n_models": np.array(n_ensemble, dtype=np.int32),
    }

    ens_logits = np.zeros((len(xv), 3), dtype=np.float32)
    per_model = []
    n = len(xt)

    for m in range(n_ensemble):
        torch.manual_seed(seed + m * 17)
        np.random.seed(seed + m * 17)
        model = MLP(X_tr.shape[1], hidden=hidden, dropout=dropout, use_ln=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        best_regret = float("inf")
        best_state = None
        best_ep = 0

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                xb, ab = xt[idx], at[idx]
                logits = model(xb)
                if loss_mode == "expcost_kl":
                    probs_ec = F.softmax(logits / t_ec, dim=-1)
                    loss_ec = (probs_ec * (ab / 100.0)).sum(dim=-1).mean()
                    target_p = F.softmax(-ab / tau_kl, dim=-1)
                    log_p = F.log_softmax(logits, dim=-1)
                    loss_kl = F.kl_div(log_p, target_p, reduction="batchmean")
                    loss = w_ec * loss_ec + w_kl * loss_kl
                elif loss_mode == "softce":
                    target_p = F.softmax(-ab / SCALE, dim=-1)
                    log_p = F.log_softmax(logits, dim=-1)
                    loss = -(target_p * log_p).sum(dim=-1).mean()
                else:
                    raise ValueError(loss_mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vl = model(xv)
                pred = vl.argmax(dim=-1)
                val_regret = float(av[torch.arange(len(av)), pred].mean().item())
                if val_regret < best_regret:
                    best_regret = val_regret
                    best_ep = ep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            ens_logits += model(xv).numpy()
        out_dict.update(export_mlp_to_dict(model, prefix=f"m{m}_"))
        per_model.append({"model": m, "best_ep": best_ep, "val_regret": best_regret})

    ens_logits /= float(n_ensemble)
    ens_pred = ens_logits.argmax(axis=1)
    ens_regret = float(av[np.arange(len(av)), ens_pred].mean())
    arm_counts = [int((ens_pred == i).sum()) for i in range(3)]
    return out_dict, {
        "n_train": len(X_tr),
        "n_val": len(X_va),
        "ens_val_regret": ens_regret,
        "val_arm_counts": arm_counts,
        "per_model": per_model,
    }


def load_orig_rows(retrain_dir):
    """Load original M_v2_full training rows (seeds 1..70 only) with original 3x/2x DAgger weights."""
    specs = [
        ("ev22_cache.npz", 1),
        ("dagger_r1_p02.npz", 3),
        ("dagger_r1_p04.npz", 2),
    ]
    Xs, Ss, Seeds = [], [], []
    counts = {}
    for fname, rep in specs:
        d = np.load(os.path.join(retrain_dir, fname), allow_pickle=False)
        seeds = d["seeds"].astype(np.int32)
        EH.check_allowed_seeds(np.unique(seeds).tolist(), f"load_orig_rows({fname})")
        mask = (seeds >= 1) & (seeds <= MAX_TRAIN_SEED)
        X = d["X"][mask, :369].astype(np.float32)
        sc = d["scores"][mask].astype(np.float32)
        sd = seeds[mask]
        counts[fname] = {"unique": int(mask.sum()), "repeats": rep, "weighted": int(mask.sum()) * rep}
        for _ in range(rep):
            Xs.append(X)
            Ss.append(sc)
            Seeds.append(sd)
    return np.concatenate(Xs, axis=0), np.concatenate(Ss, axis=0), np.concatenate(Seeds, axis=0), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--la-npz", default="/tmp/ev28/agy/A4/la_features.npz")
    ap.add_argument("--retrain-dir", default="/home/yamakawa/Development/semindex-learn/retrain_v2")
    ap.add_argument("--out-dir", default="/tmp/ev28/agy/A4")
    ap.add_argument("--eval-workers", type=int, default=32)
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    os.makedirs(args.out_dir, exist_ok=True)

    la = np.load(args.la_npz, allow_pickle=False)
    X_la = la["X"].astype(np.float32)
    sc_la = la["scores"].astype(np.float32)
    seeds_la = la["seeds"].astype(np.int32)
    assert np.all((seeds_la >= 1) & (seeds_la <= MAX_TRAIN_SEED)), "Forbidden seed in la_features.npz"

    X_orig, sc_orig, seeds_orig, orig_counts = load_orig_rows(args.retrain_dir)
    assert np.all((seeds_orig >= 1) & (seeds_orig <= MAX_TRAIN_SEED)), "Forbidden seed in orig rows"

    # Internal split: seeds 1-60 train, seeds 61-70 internal val (never touch dev 71-80 during training)
    tr_la = (seeds_la >= 1) & (seeds_la <= 60)
    va_la = (seeds_la >= 61) & (seeds_la <= 70)

    tr_orig = (seeds_orig >= 1) & (seeds_orig <= 60)
    va_orig = (seeds_orig >= 61) & (seeds_orig <= 70)

    X_comb_tr = np.concatenate([X_orig[tr_orig], X_la[tr_la]], axis=0)
    sc_comb_tr = np.concatenate([sc_orig[tr_orig], sc_la[tr_la]], axis=0)
    X_comb_va = np.concatenate([X_orig[va_orig], X_la[va_la]], axis=0)
    sc_comb_va = np.concatenate([sc_orig[va_orig], sc_la[va_la]], axis=0)

    variants = [
        ("A4a", "expcost_kl", X_la[tr_la], sc_la[tr_la], X_la[va_la], sc_la[va_la]),
        ("A4b", "softce", X_la[tr_la], sc_la[tr_la], X_la[va_la], sc_la[va_la]),
        ("A4c", "expcost_kl", X_comb_tr, sc_comb_tr, X_comb_va, sc_comb_va),
    ]

    dev_seeds = list(range(71, 81))
    dev_streams = list(range(40))
    EH.check_allowed_seeds(dev_seeds, "A4 dev eval")

    summary = {"orig_counts": orig_counts, "la_total": int(len(X_la)), "variants": {}}

    for name, loss_mode, Xtr, sctr, Xva, scva in variants:
        t0 = time.time()
        adv_tr = sctr - sctr.min(axis=1, keepdims=True)
        adv_va = scva - scva.min(axis=1, keepdims=True)
        out_dict, train_info = train_one_variant(
            Xtr, adv_tr, Xva, adv_va, loss_mode=loss_mode, seed=args.seed,
        )
        train_s = time.time() - t0
        npz_path = os.path.join(args.out_dir, f"{name}.npz")
        np.savez(npz_path, **out_dict)

        t_ev = time.time()
        rows = EH.evaluate_decider(name, make_mv2_factory(npz_path), dev_seeds, dev_streams, n_workers=args.eval_workers)
        csv_path = os.path.join(args.out_dir, f"{name}.csv")
        EH.write_eval_csv(csv_path, rows)
        ev_s = time.time() - t_ev
        s = EH.summarize_rows(rows)

        summary["variants"][name] = {
            "loss_mode": loss_mode,
            "train_wall_s": train_s,
            "eval_wall_s": ev_s,
            "train_info": train_info,
            "dev_summary": s,
            "npz_path": npz_path,
            "csv_path": csv_path,
        }
        print(
            f"[{name}] train={train_s:.1f}s (val_regret={train_info['ens_val_regret']:.3f} ms); "
            f"dev400={ev_s:.1f}s score={s['mean_score_ms']:.3f} polls={s['mean_polls']:.3f} "
            f"delay={s['mean_delay_ms']:.3f} arms={s['arm_shares']}",
            flush=True,
        )

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("Saved metrics.json", flush=True)


if __name__ == "__main__":
    main()
