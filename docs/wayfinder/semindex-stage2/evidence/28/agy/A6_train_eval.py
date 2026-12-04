#!/usr/bin/env python3
"""Train A6 (A4a MLP ensemble recipe on pure 261-dim parsed state_text features) and score on dev 71-80 (CPU only)."""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ["SEMINDEX_REPO"] = REPO
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

AGY = os.path.dirname(os.path.abspath(__file__))
EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
for _p in (AGY, os.path.join(EVD, "26"), os.path.join(EVD, "23"), os.path.join(EVD, "22")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
import decider as D  # noqa: E402
from m_v2_decider import forward_mlp_single  # noqa: E402
from A4_train_eval import MAX_TRAIN_SEED, train_one_variant  # noqa: E402
from A6_parser import FEATURE_DIM, parse_state_text, verify_roundtrip  # noqa: E402

ARMS = EH.ARMS


class A6TextDecider:
    """Port-compatible decider that builds `state_text` and parses ONLY `state_text`."""

    def __init__(self, weights_dict):
        self.weights = weights_dict
        self.mu = weights_dict["mu"].astype(np.float32)
        self.sigma = weights_dict["sigma"].astype(np.float32)
        self.n_models = int(weights_dict["n_models"].item()) if "n_models" in weights_dict else 1
        self.mem = {}
        self.reads = 0
        self.sends = 0
        self.ties = 0
        self.arms = {a: 0 for a in ARMS}

    def predict_logits(self, x_raw):
        x = (x_raw - self.mu) / self.sigma
        logits = np.zeros(3, dtype=np.float32)
        for m in range(self.n_models):
            logits += forward_mlp_single(x, self.weights, prefix=f"m{m}_")
        return logits / float(self.n_models)

    def __call__(self, obs):
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            self.sends += 1
            return self.mem.get(pair, ARMS[1])
        self.reads += 1
        state_text = D.text_of(
            obs["state"], obs["resolved"], obs["history"], w["ts_ms"],
            w["neighbor"], "A6TextDecider",
        )
        x_raw = parse_state_text(state_text)
        logits = self.predict_logits(x_raw)
        mx = float(np.max(logits))
        best_idx = 0
        max_cnt = 0
        for i in range(3):
            if float(logits[i]) == mx:
                max_cnt += 1
        for i in range(3):
            if float(logits[i]) == mx:
                best_idx = i
                break
        if max_cnt > 1:
            self.ties += 1
        arm = ARMS[best_idx]
        self.arms[arm] += 1
        self.mem[pair] = arm
        return arm


class _A6Factory:
    def __init__(self, weights):
        self.weights = weights

    def __call__(self):
        return A6TextDecider(self.weights)


def make_a6_factory(npz_path):
    data = np.load(npz_path, allow_pickle=False)
    w = {k: data[k] for k in data.files}
    return _A6Factory(w)


def _parse_chunk(items):
    xs = np.empty((len(items), FEATURE_DIM), dtype=np.float32)
    cs = np.empty((len(items), 3), dtype=np.float32)
    ss = np.empty(len(items), dtype=np.int32)
    for i, (seed, text, costs) in enumerate(items):
        xs[i] = verify_roundtrip(text)
        cs[i] = costs
        ss[i] = seed
    return xs, cs, ss


def load_and_parse(paths, n_workers):
    items = []
    counts = {}
    for name, path in paths:
        cnt = 0
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                s = int(r["seed"])
                if s < 1 or s > MAX_TRAIN_SEED or (121 <= s <= 160):
                    raise RuntimeError(f"{path}:{lineno}: forbidden seed {s}")
                items.append((s, r["state_text"], [float(x) for x in r["costs"]]))
                cnt += 1
        counts[name] = cnt
        print(f"Loaded {name}: {cnt} rows", flush=True)

    chunk_size = max(1, (len(items) + n_workers - 1) // n_workers)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    with mp.Pool(processes=n_workers) as pool:
        res = pool.map(_parse_chunk, chunks)

    X = np.concatenate([r[0] for r in res], axis=0)
    scores = np.concatenate([r[1] for r in res], axis=0)
    seeds = np.concatenate([r[2] for r in res], axis=0)
    assert X.shape == (len(items), FEATURE_DIM)
    assert np.all((seeds >= 1) & (seeds <= MAX_TRAIN_SEED))
    return X, scores, seeds, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0-m", default="/tmp/ev28/claude/data/r0_m.jsonl.gz")
    ap.add_argument("--r0-f", default="/tmp/ev28/claude/data/r0_f.jsonl.gz")
    ap.add_argument("--d1-la", default="/tmp/ev28/agy/data/A2_la_labels.jsonl.gz")
    ap.add_argument("--out-dir", default="/tmp/ev28/agy/A6")
    ap.add_argument("--parse-workers", type=int, default=32)
    ap.add_argument("--eval-workers", type=int, default=32)
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    X, scores, seeds, counts = load_and_parse(
        [("r0_m", args.r0_m), ("r0_f", args.r0_f), ("d1_a1", args.d1_la)],
        n_workers=args.parse_workers,
    )
    parse_s = time.time() - t0
    print(f"Parsed & verified round-trip on N={len(X)} rows (dim={FEATURE_DIM}) in {parse_s:.1f}s", flush=True)

    tr_mask = (seeds >= 1) & (seeds <= 60)
    va_mask = (seeds >= 61) & (seeds <= 70)
    X_tr, sc_tr = X[tr_mask], scores[tr_mask]
    X_va, sc_va = X[va_mask], scores[va_mask]
    adv_tr = sc_tr - sc_tr.min(axis=1, keepdims=True)
    adv_va = sc_va - sc_va.min(axis=1, keepdims=True)

    t_tr = time.time()
    out_dict, train_info = train_one_variant(
        X_tr, adv_tr, X_va, adv_va, loss_mode="expcost_kl", seed=args.seed,
    )
    out_dict["mode"] = np.array("text_261")
    train_s = time.time() - t_tr

    npz_path = os.path.join(args.out_dir, "A6.npz")
    np.savez(npz_path, **out_dict)

    dev_seeds = list(range(71, 81))
    dev_streams = list(range(40))
    EH.check_allowed_seeds(dev_seeds, "A6 dev eval")

    t_ev = time.time()
    rows = EH.evaluate_decider("A6", make_a6_factory(npz_path), dev_seeds, dev_streams, n_workers=args.eval_workers)
    csv_path = os.path.join(args.out_dir, "A6.csv")
    EH.write_eval_csv(csv_path, rows)
    ev_s = time.time() - t_ev
    s = EH.summarize_rows(rows)

    summary = {
        "feature_dim": FEATURE_DIM,
        "counts": counts,
        "total_rows": int(len(X)),
        "parse_wall_s": parse_s,
        "train_wall_s": train_s,
        "eval_wall_s": ev_s,
        "seed": args.seed,
        "train_info": train_info,
        "dev_summary": s,
        "npz_path": npz_path,
        "csv_path": csv_path,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"[A6] parse={parse_s:.1f}s train={train_s:.1f}s (val_regret={train_info['ens_val_regret']:.3f} ms); "
        f"dev400={ev_s:.1f}s score={s['mean_score_ms']:.3f} polls={s['mean_polls']:.3f} "
        f"delay={s['mean_delay_ms']:.3f} arms={s['arm_shares']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
