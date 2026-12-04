#!/usr/bin/env python3
"""Generate A7 distillation state datasets (a4a, a4a_eps, mv2) on seeds 1-70, streams 0-3 and 12-39 (CPU only)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ["SEMINDEX_REPO"] = REPO
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
for _p in (os.path.join(EVD, "26"), os.path.join(EVD, "23"), os.path.join(EVD, "22")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
import decider as D  # noqa: E402
import feat_v2 as FV2  # noqa: E402
import observe as OBS  # noqa: E402
from m_v2_decider import Mv2Decider  # noqa: E402

PORT, LBL, R = EH.PORT, EH.LBL, EH.R
ARMS = EH.ARMS
MAX_TRAIN_SEED = 70
EXCLUDED_STREAMS = set(range(4, 12))
ALLOWED_STREAMS = [0, 1, 2, 3] + list(range(12, 40))

_W_A4A_WEIGHTS = None
_W_MV2_WEIGHTS = None


def _softmax(logits: np.ndarray) -> list[float]:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    p = e / np.sum(e)
    return [float(v) for v in p]


def _argmax_arm(logits: np.ndarray) -> float:
    mx = float(np.max(logits))
    for i in range(3):
        if float(logits[i]) == mx:
            return ARMS[i]
    return ARMS[0]


def _worker_init(a4a_npz: str, mv2_npz: str):
    global _W_A4A_WEIGHTS, _W_MV2_WEIGHTS
    d_a4a = np.load(a4a_npz, allow_pickle=False)
    _W_A4A_WEIGHTS = {k: d_a4a[k] for k in d_a4a.files}
    d_mv2 = np.load(mv2_npz, allow_pickle=False)
    _W_MV2_WEIGHTS = {k: d_mv2[k] for k in d_mv2.files}


class DistillRolloutDecider:
    """Rolls out behaviour policy while recording state_text and A4a teacher_p at every resolution."""

    def __init__(self, policy: str, seed: int, stream: int, a4a_weights: dict, mv2_weights: dict):
        self.policy = policy
        self.seed = seed
        self.stream = stream
        self.teacher = Mv2Decider(a4a_weights)
        self.behaviour_mv2 = Mv2Decider(mv2_weights) if policy == "mv2" else None
        h = hashlib.sha256(f"A7:{policy}:{seed}:{stream}".encode()).hexdigest()
        self.rng = random.Random(int(h[:16], 16))
        self.mem = {}
        self.k = 0
        self.rows = []

    def __call__(self, obs):
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            return self.mem.get(pair, ARMS[1])

        k = self.k
        self.k += 1

        state_text = D.text_of(
            obs["state"], obs["resolved"], obs["history"], w["ts_ms"],
            w["neighbor"], "A7_gen_distill",
        )
        rec = OBS.observation(obs["state"], obs["resolved"], obs["history"], w["ts_ms"], w["neighbor"])
        x_a4a = FV2.extract(rec, mode=self.teacher.mode)
        logits_a4a = self.teacher.predict_logits(x_a4a)
        teacher_p = _softmax(logits_a4a)

        if self.policy == "a4a":
            arm = _argmax_arm(logits_a4a)
        elif self.policy == "a4a_eps":
            if self.rng.random() < 0.2:
                arm = self.rng.choice(ARMS)
            else:
                arm = _argmax_arm(logits_a4a)
        elif self.policy == "mv2":
            x_mv2 = x_a4a if self.behaviour_mv2.mode == self.teacher.mode else FV2.extract(rec, mode=self.behaviour_mv2.mode)
            logits_mv2 = self.behaviour_mv2.predict_logits(x_mv2)
            arm = _argmax_arm(logits_mv2)
        else:
            raise ValueError(self.policy)

        self.mem[pair] = arm
        self.rows.append({
            "seed": self.seed,
            "stream": self.stream,
            "k": k,
            "node": pair[0],
            "neighbor": pair[1],
            "policy": self.policy,
            "state_text": state_text,
            "teacher_p": teacher_p,
        })
        return arm


def _run_one(task):
    policy, seed, stream = task
    assert 1 <= seed <= MAX_TRAIN_SEED, f"Forbidden seed {seed}"
    assert stream not in EXCLUDED_STREAMS, f"Forbidden stream {stream} (4-11 excluded)"
    run_base = LBL.run_dict(EH.MAIN_P, seed)
    dec = DistillRolloutDecider(policy, seed, stream, _W_A4A_WEIGHTS, _W_MV2_WEIGHTS)
    run = dict(run_base, decider=dec)
    base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, stream)
    engine = PORT.Engine(run, "B", None, None, None, base, base)
    engine.go()
    return dec.rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4a-npz", default="/tmp/ev28/agy/A4/A4a.npz")
    ap.add_argument("--mv2-npz", default="/tmp/ev28/common/m_r1_full_128.npz")
    ap.add_argument("--out-dir", default="/tmp/ev28/agy/data")
    ap.add_argument("--summary-out", default="/tmp/ev28/agy/A7/gen_summary.json")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    seeds = list(range(1, MAX_TRAIN_SEED + 1))
    EH.check_allowed_seeds(seeds, "A7_gen_distill")
    assert all(1 <= s <= MAX_TRAIN_SEED for s in seeds)
    assert all(r not in EXCLUDED_STREAMS for r in ALLOWED_STREAMS)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.summary_out), exist_ok=True)

    summary = {"seeds": "1-70", "streams": "0-3,12-39", "policies": {}}

    with mp.Pool(processes=args.workers, initializer=_worker_init, initargs=(args.a4a_npz, args.mv2_npz)) as pool:
        for policy in ("a4a", "a4a_eps", "mv2"):
            t0 = time.time()
            tasks = [(policy, s, r) for s in seeds for r in ALLOWED_STREAMS]
            results = pool.map(_run_one, tasks)

            out_path = os.path.join(args.out_dir, f"A7_distill_{policy}.jsonl.gz")
            n_rows = 0
            arm_cnt = [0, 0, 0]
            p_sum = np.zeros(3, dtype=np.float64)
            p_sq_sum = np.zeros(3, dtype=np.float64)

            with gzip.open(out_path, "wt", encoding="utf-8") as fh:
                for run_rows in results:
                    for row in run_rows:
                        assert 1 <= row["seed"] <= MAX_TRAIN_SEED
                        assert row["stream"] not in EXCLUDED_STREAMS
                        tp = row["teacher_p"]
                        arm_cnt[int(np.argmax(tp))] += 1
                        p_arr = np.asarray(tp, dtype=np.float64)
                        p_sum += p_arr
                        p_sq_sum += p_arr * p_arr
                        fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                        n_rows += 1

            wall_s = time.time() - t0
            p_mean = (p_sum / n_rows).tolist()
            p_std = np.sqrt(np.maximum(0.0, p_sq_sum / n_rows - (p_sum / n_rows) ** 2)).tolist()
            shares = [c / n_rows for c in arm_cnt]
            summary["policies"][policy] = {
                "path": out_path,
                "runs": len(tasks),
                "rows": n_rows,
                "wall_s": wall_s,
                "teacher_argmax_counts": arm_cnt,
                "teacher_argmax_shares": shares,
                "teacher_p_mean": p_mean,
                "teacher_p_std": p_std,
            }
            print(
                f"[{policy}] runs={len(tasks)} rows={n_rows} wall={wall_s:.1f}s "
                f"shares={[round(x, 4) for x in shares]} p_std={[round(x, 4) for x in p_std]}",
                flush=True,
            )

    with open(args.summary_out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved {args.summary_out}", flush=True)


if __name__ == "__main__":
    main()
