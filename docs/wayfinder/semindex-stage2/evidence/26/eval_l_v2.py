#!/usr/bin/env python3
"""Parallel GPU evaluation of L-v2 adapter using exact decider.py batch-1 readout."""
import argparse
import multiprocessing as mp
import os
import sys
import time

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

from eval_harness import (  # noqa: E402
    ARMS,
    check_allowed_seeds,
    LBL,
    PORT,
    R,
    SCORE,
    summarize_rows,
    write_eval_csv,
)

LAG_PREFIX = "pairlag:%s" % LBL.PR.STREAM_LABEL

_W_MODEL = None
_W_TOK = None
_W_CAND_IDS = None
_W_RUN_CACHE = {}


def _gpu_worker_init(adapter_dir):
    global _W_MODEL, _W_TOK, _W_CAND_IDS, _W_RUN_CACHE
    _W_TOK = D.load_tokenizer()
    base = D.load_base()
    _W_MODEL = D.attach_adapter(base, adapter_dir, "eval_l_v2")
    sample_prompt = P.chat_text(_W_TOK, "test")
    _W_CAND_IDS = torch.tensor(D.candidate_ids(_W_TOK, sample_prompt), device=D.DEV)
    _W_RUN_CACHE = {}


def _read_three(prompt):
    return D.readout(_W_MODEL, _W_TOK, _W_CAND_IDS, prompt)


def _gpu_run_one(task):
    name, seed, rep = task
    if seed not in _W_RUN_CACHE:
        _W_RUN_CACHE[seed] = LBL.run_dict(0.2, seed)
    run_base = _W_RUN_CACHE[seed]
    dec = D.L(_read_three, tok=_W_TOK)
    dec.assert_empty(f"{name} s={seed} r={rep}")
    run = dict(run_base, decider=dec)
    base = R.rep_seed(LAG_PREFIX, 0.2, seed, rep)
    events, engine = PORT.sim(run, None, base, base)

    t = SCORE.terms(events, run["t0"])
    n4, c4, lat, censored, polls = t
    delay_ms = SCORE.delay(t)
    score_ms = delay_ms + LBL.WEIGHT * polls
    score_dropped_ms = SCORE.delay_dropped(t) + LBL.WEIGHT * polls

    return {
        "decider": name,
        "seed": seed,
        "stream": rep,
        "n4": n4,
        "c4": c4,
        "lat_ms": lat,
        "censored_ms": censored,
        "polls": polls,
        "delay_ms": delay_ms,
        "score_ms": score_ms,
        "score_dropped_ms": score_dropped_ms,
        "reads": dec.reads,
        "sends": dec.sends,
        "ties": dec.ties,
        "n_short": dec.arms[ARMS[0]],
        "n_mid": dec.arms[ARMS[1]],
        "n_long": dec.arms[ARMS[2]],
    }


def parse_range(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", default="L_v2")
    ap.add_argument("--seeds", default="71-80")
    ap.add_argument("--streams", default="0-9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    seeds = check_allowed_seeds(parse_range(args.seeds), "eval_l_v2")
    streams = parse_range(args.streams)
    tasks = [(args.name, s, r) for s in seeds for r in streams]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_gpu_worker_init, initargs=(args.adapter,)) as pool:
        rows = pool.map(_gpu_run_one, tasks)

    rows.sort(key=lambda r: (r["seed"], r["stream"]))
    s = summarize_rows(rows)
    dt = time.time() - t0
    print(f"[{args.name}] {len(rows)} runs in {dt:.1f}s (workers={args.workers}): "
          f"score={s['mean_score_ms']:.3f} polls={s['mean_polls']:.3f} "
          f"delay={s['mean_delay_ms']:.3f} cens={s['censored_share']:.4f} "
          f"ties={s['tie_rate']:.4f} arms={[round(x,3) for x in s['arm_shares']]}")
    if args.out_csv:
        write_eval_csv(args.out_csv, rows)
        print(f"Saved {args.out_csv}")


if __name__ == "__main__":
    main()
