#!/usr/bin/env python3
"""Prepare L-v2 training dataset (seeds 1..70 ONLY) combining:
  1. ev22 counterfactual labels (p0.2 + p0.4, seeds 1..70)
  2. on-policy DAgger counterfactual rows (dagger_r1_p02 / p04, seeds 1..70)
  3. on-policy trajectories rolled out by best M-v2 teacher (distill soft logits, seeds 1..70)

All texts are rendered via observe.render(record, legend=True) and checked for node-name leakage.
"""
import argparse
import gzip
import json
import os
import sys
import time
import numpy as np

from eval_harness import ARMS, check_allowed_seeds, LBL, PORT, R
from feat_v2 import extract
from m_v2_decider import Mv2Decider
import observe as OBS

NODE_NAMES = ("h0", "h1", "h2", "h3", "h4")


def check_no_names(text, where):
    for n in NODE_NAMES:
        if n in text:
            raise RuntimeError(f"{where}: node name {n} leaked into text")


def collect_teacher_rollouts(teacher_npz, seeds, streams=(0, 1), p=0.2):
    """Roll out teacher M-v2 on seeds 1..70 and record (text_legend, teacher_logits)."""
    check_allowed_seeds(seeds, "collect_teacher_rollouts")
    data = np.load(teacher_npz, allow_pickle=False)
    w_dict = {k: data[k] for k in data.files}
    rows = []

    class TeacherRecorder(Mv2Decider):
        def __init__(self, weights_dict, seed_val):
            super().__init__(weights_dict)
            self.seed_val = seed_val
            self.k_ord = 0

        def __call__(self, obs):
            w = obs["where"]
            pair = (w["node"], w["neighbor"])
            if w["kind"] != "state_poll_reschedule":
                self.sends += 1
                return self.mem.get(pair, ARMS[1])
            self.reads += 1
            record = OBS.observation(obs["state"], obs["resolved"], obs["history"],
                                     w["ts_ms"], w["neighbor"])
            x_raw = extract(record, mode=self.mode)
            logits = self.predict_logits(x_raw)
            txt = OBS.render(record, legend=True)
            check_no_names(txt, f"teacher_rollout s={self.seed_val}")
            rows.append({
                "seed": self.seed_val,
                "p": p,
                "k": self.k_ord,
                "source": "distill",
                "weight": 1.0,
                "teacher_logits": [float(logits[0]), float(logits[1]), float(logits[2])],
                "text": txt,
            })
            self.k_ord += 1
            best_idx = int(np.argmax(logits))
            arm = ARMS[best_idx]
            self.arms[arm] += 1
            self.mem[pair] = arm
            return arm

    for s in seeds:
        run_base = LBL.run_dict(p, s)
        for rep in streams:
            dec = TeacherRecorder(w_dict, s)
            run = dict(run_base, decider=dec)
            base = R.rep_seed("pairlag:s6b10p043", p, s, rep)
            PORT.sim(run, None, base, base)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev22-dir", default="/home/yamakawa/Development/semindex-learn/ev22")
    ap.add_argument("--dagger", nargs="*", default=[])
    ap.add_argument("--teacher-npz", required=True)
    ap.add_argument("--teacher-streams", type=int, default=1, help="Streams per seed for teacher rollout (1..70)")
    ap.add_argument("--dagger-weight", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_rows = []

    # 1. ev22 labels (seeds 1..70)
    n_ev22 = 0
    for p_str in ("0.2", "0.4"):
        path = os.path.join(args.ev22_dir, f"labels_p{p_str}.jsonl.gz")
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = int(r["seed"])
                if s > 70:
                    continue
                check_allowed_seeds([s], "prep_l_data_ev22")
                obs = OBS.observation(r["state"], r["resolved"], r["history"], r["ts_ms"], r["neighbor"])
                txt = OBS.render(obs, legend=True)
                check_no_names(txt, f"ev22 p{p_str} s{s}")
                ms = r["mean_score"]
                scores = [float(ms[str(ARMS[0])]), float(ms[str(ARMS[1])]), float(ms[str(ARMS[2])])]
                out_rows.append({
                    "seed": s,
                    "p": float(p_str),
                    "k": int(r["k"]),
                    "source": "ev22",
                    "weight": 1.0,
                    "scores": scores,
                    "text": txt,
                })
                n_ev22 += 1
    print(f"ev22 (seeds 1..70): {n_ev22} rows ({time.time()-t0:.1f}s)")

    # 2. DAgger counterfactual rows
    n_dag = 0
    for dpath in args.dagger:
        if not os.path.isfile(dpath):
            continue
        with gzip.open(dpath, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = int(r["seed"])
                check_allowed_seeds([s], f"prep_l_data_dagger({dpath})")
                if s > 70:
                    continue
                txt = r["text_legend"]
                check_no_names(txt, f"dagger s{s}")
                out_rows.append({
                    "seed": s,
                    "p": float(r["p"]),
                    "k": int(r["k"]),
                    "source": "dagger",
                    "weight": args.dagger_weight,
                    "scores": r["scores"],
                    "text": txt,
                })
                n_dag += 1
    print(f"DAgger (seeds 1..70): {n_dag} rows (weight={args.dagger_weight})")

    # 3. Teacher M-v2 on-policy distillation rollouts
    t1 = time.time()
    t_rows = collect_teacher_rollouts(
        args.teacher_npz,
        seeds=list(range(1, 71)),
        streams=tuple(range(args.teacher_streams)),
        p=0.2,
    )
    out_rows.extend(t_rows)
    print(f"Teacher rollouts (seeds 1..70, {args.teacher_streams} stream/seed): {len(t_rows)} rows ({time.time()-t1:.1f}s)")

    with gzip.open(args.out, "wt", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(out_rows)} total rows to {args.out}")


if __name__ == "__main__":
    main()
