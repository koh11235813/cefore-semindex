#!/usr/bin/env python3
"""Train and dev-evaluate A5a (old+new lookahead rows) and A5b (old rows, second ensemble seed) on CPU."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ["SEMINDEX_REPO"] = REPO
EV26 = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence/26")
AGY = os.path.dirname(os.path.abspath(__file__))
for _p in (AGY, EV26, os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence/22")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
from m_v2_decider import make_mv2_factory  # noqa: E402
from A4_train_eval import MAX_TRAIN_SEED, train_one_variant  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-la-npz", default="/tmp/ev28/agy/A4/la_features.npz")
    ap.add_argument("--new-la-npz", default="/tmp/ev28/agy/A5/r1_la_features.npz")
    ap.add_argument("--out-dir", default="/tmp/ev28/agy/A5")
    ap.add_argument("--eval-workers", type=int, default=32)
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--seed-a", type=int, default=20261204)
    ap.add_argument("--seed-b", type=int, default=20261299)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    os.makedirs(args.out_dir, exist_ok=True)

    old = np.load(args.old_la_npz, allow_pickle=False)
    X_old = old["X"].astype(np.float32)
    sc_old = old["scores"].astype(np.float32)
    seeds_old = old["seeds"].astype(np.int32)
    assert np.all((seeds_old >= 1) & (seeds_old <= MAX_TRAIN_SEED)), "Forbidden seed in old la_features.npz"

    new = np.load(args.new_la_npz, allow_pickle=False)
    X_new = new["X"].astype(np.float32)
    sc_new = new["scores"].astype(np.float32)
    seeds_new = new["seeds"].astype(np.int32)
    streams_new = new["streams"].astype(np.int32)
    assert np.all((seeds_new >= 1) & (seeds_new <= MAX_TRAIN_SEED)), "Forbidden seed in r1_la_features.npz"
    assert np.all((streams_new >= 4) & (streams_new <= 11)), "Forbidden stream in r1_la_features.npz"

    # Internal split: seeds 1-60 train, seeds 61-70 internal val (never touch dev 71-80 during training)
    tr_old = (seeds_old >= 1) & (seeds_old <= 60)
    va_old = (seeds_old >= 61) & (seeds_old <= 70)
    tr_new = (seeds_new >= 1) & (seeds_new <= 60)
    va_new = (seeds_new >= 61) & (seeds_new <= 70)

    X_all_tr = np.concatenate([X_old[tr_old], X_new[tr_new]], axis=0)
    sc_all_tr = np.concatenate([sc_old[tr_old], sc_new[tr_new]], axis=0)
    X_all_va = np.concatenate([X_old[va_old], X_new[va_new]], axis=0)
    sc_all_va = np.concatenate([sc_old[va_old], sc_new[va_new]], axis=0)

    variants = [
        ("A5a", args.seed_a, X_all_tr, sc_all_tr, X_all_va, sc_all_va, "old+new_expcost_kl"),
        ("A5b", args.seed_b, X_old[tr_old], sc_old[tr_old], X_old[va_old], sc_old[va_old], "old_expcost_kl_seed2"),
    ]

    dev_seeds = list(range(71, 81))
    dev_streams = list(range(40))
    EH.check_allowed_seeds(dev_seeds, "A5 dev eval")

    summary = {
        "old_total": int(len(X_old)),
        "new_total": int(len(X_new)),
        "combined_total": int(len(X_old) + len(X_new)),
        "variants": {},
    }

    for name, base_seed, Xtr, sctr, Xva, scva, desc in variants:
        t0 = time.time()
        adv_tr = sctr - sctr.min(axis=1, keepdims=True)
        adv_va = scva - scva.min(axis=1, keepdims=True)
        out_dict, train_info = train_one_variant(
            Xtr, adv_tr, Xva, adv_va, loss_mode="expcost_kl", seed=base_seed,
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
            "desc": desc,
            "base_seed": base_seed,
            "train_wall_s": train_s,
            "eval_wall_s": ev_s,
            "train_info": train_info,
            "dev_summary": s,
            "npz_path": npz_path,
            "csv_path": csv_path,
        }
        print(
            f"[{name}] seed={base_seed} train={train_s:.1f}s (val_regret={train_info['ens_val_regret']:.3f} ms); "
            f"dev400={ev_s:.1f}s score={s['mean_score_ms']:.3f} polls={s['mean_polls']:.3f} "
            f"delay={s['mean_delay_ms']:.3f} arms={s['arm_shares']}",
            flush=True,
        )

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("Saved metrics.json", flush=True)


if __name__ == "__main__":
    main()
