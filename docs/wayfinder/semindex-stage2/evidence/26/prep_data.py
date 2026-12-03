#!/usr/bin/env python3
"""Prepare cached feature/advantage datasets from ev22 labels (seeds 1..80 ONLY)."""
import gzip
import json
import os
import sys
import time
import numpy as np

from eval_harness import ARMS, check_allowed_seeds
from feat_v2 import extract_full

HERE = os.path.dirname(os.path.abspath(__file__))
EV22_DATA = os.environ.get("EV22_DATA", os.path.normpath(os.path.join(HERE, "..", "ev22")))
import observe as OBS  # noqa: E402


def load_label_rows(cells=("0.2", "0.4"), max_seed=80):
    X_list = []
    scores_list = []
    seeds_list = []
    ps_list = []
    t0 = time.time()
    for p_str in cells:
        path = os.path.join(EV22_DATA, f"labels_p{p_str}.jsonl.gz")
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = int(r["seed"])
                if s > max_seed:
                    continue
                check_allowed_seeds([s], "prep_data")
                obs = OBS.observation(r["state"], r["resolved"], r["history"], r["ts_ms"], r["neighbor"])
                x = extract_full(obs)
                ms = r["mean_score"]
                sc = np.array([float(ms[str(ARMS[0])]), float(ms[str(ARMS[1])]), float(ms[str(ARMS[2])])], dtype=np.float32)
                X_list.append(x)
                scores_list.append(sc)
                seeds_list.append(s)
                ps_list.append(0.2 if p_str == "0.2" else 0.4)
    X = np.stack(X_list).astype(np.float32)
    scores = np.stack(scores_list).astype(np.float32)
    seeds = np.array(seeds_list, dtype=np.int32)
    ps = np.array(ps_list, dtype=np.float32)
    print(f"Loaded {len(X)} rows (max_seed={max_seed}) in {time.time()-t0:.1f}s: X={X.shape}")
    return X, scores, seeds, ps


if __name__ == "__main__":
    out_path = os.path.join(HERE, "ev22_cache.npz")
    X, scores, seeds, ps = load_label_rows(("0.2", "0.4"), max_seed=80)
    np.savez_compressed(out_path, X=X, scores=scores, seeds=seeds, ps=ps)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")
