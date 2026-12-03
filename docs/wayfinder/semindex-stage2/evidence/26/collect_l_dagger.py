#!/usr/bin/env python3
"""Collect on-policy L-v2 trajectories on seeds 1..35 and label with best M-v2 teacher logits."""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
import numpy as np

ROOT = os.environ.get("ROOT", "/home/yamakawa/Development/semindex-learn")
os.environ["ROOT"] = ROOT
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EV23 = os.path.join(ROOT, "repo/docs/wayfinder/semindex-stage2/evidence/23")
if EV23 not in sys.path:
    sys.path.insert(0, EV23)

import prefill as P  # noqa: E402
import decider as D  # noqa: E402
import torch  # noqa: E402

from eval_harness import ARMS, check_allowed_seeds, LBL, PORT, R  # noqa: E402
from feat_v2 import extract  # noqa: E402
from m_v2_decider import Mv2Decider  # noqa: E402
import observe as OBS  # noqa: E402

LAG_PREFIX = "pairlag:%s" % LBL.PR.STREAM_LABEL

_W_MODEL = None
_W_TOK = None
_W_CAND_IDS = None
_W_TEACHER = None


def _init(adapter_dir, teacher_npz):
    global _W_MODEL, _W_TOK, _W_CAND_IDS, _W_TEACHER
    _W_TOK = D.load_tokenizer()
    base = D.load_base()
    _W_MODEL = D.attach_adapter(base, adapter_dir, "collect_l_dagger")
    sample_prompt = P.chat_text(_W_TOK, "test")
    _W_CAND_IDS = torch.tensor(D.candidate_ids(_W_TOK, sample_prompt), device=D.DEV)
    _W_TEACHER = Mv2Decider.from_npz(teacher_npz)


def _read_three(prompt):
    return D.readout(_W_MODEL, _W_TOK, _W_CAND_IDS, prompt)


def _collect_seed(seed):
    check_allowed_seeds([seed], "collect_l_dagger")
    run_base = LBL.run_dict(0.2, seed)
    inner = D.L(_read_three, tok=_W_TOK)
    inner.assert_empty(f"collect_l_dagger s={seed}")
    captured = []

    class Wrapper:
        def __call__(self, obs):
            w = obs["where"]
            arm = inner(obs)
            if w["kind"] == "state_poll_reschedule":
                record = OBS.observation(obs["state"], obs["resolved"], obs["history"],
                                         w["ts_ms"], w["neighbor"])
                txt = OBS.render(record, legend=True)
                D.check_no_node_name(txt, f"collect_l_dagger s={seed}")
                x_raw = extract(record, mode=_W_TEACHER.mode)
                t_logits = _W_TEACHER.predict_logits(x_raw)
                captured.append({
                    "seed": seed,
                    "p": 0.2,
                    "k": len(captured),
                    "source": "distill",
                    "weight": 2.0,
                    "teacher_logits": [float(t_logits[0]), float(t_logits[1]), float(t_logits[2])],
                    "text": txt,
                })
            return arm

    run = dict(run_base, decider=Wrapper())
    base = R.rep_seed(LAG_PREFIX, 0.2, seed, 0)
    PORT.sim(run, None, base, base)
    return captured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--teacher-npz", required=True)
    ap.add_argument("--seeds", default="1-35")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    a, b = args.seeds.split("-", 1)
    seeds = check_allowed_seeds(list(range(int(a), int(b) + 1)), "collect_l_dagger")

    t0 = time.time()
    ctx = mp.get_context("spawn")
    rows = []
    with ctx.Pool(processes=args.workers, initializer=_init, initargs=(args.adapter, args.teacher_npz)) as pool:
        for res in pool.map(_collect_seed, seeds):
            rows.extend(res)

    with gzip.open(args.out, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Collected {len(rows)} L-v2 on-policy rows in {time.time()-t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
