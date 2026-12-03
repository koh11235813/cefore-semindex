#!/usr/bin/env python3
"""Score the untuned decision model LiquidAI/d1-2B as a poll-interval decider on the replay.

A copy of evidence/26/eval_l_v2.py with only the model half replaced, so that its rows are
directly comparable to L_v2's and M_v2_full's on the same seeds and streams: the same run
dicts, the same per-stream lag draws, the same engine, the same score terms and the same CSV
columns. The decider is evidence/23's D.L, which renders each reschedule decision to the same
text L sees, calls a read-out for three values in the order short, mid, long, and keeps the
first maximum (a tie goes to the shortest arm). Here the read-out is d1's "choice" answer:
its three option probabilities.

Zero-shot on purpose: nothing here is fitted, and no seed above 100 can be asked for
(check_allowed_seeds refuses 121 to 160, and port.check_seeds refuses anything above 100).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

ROOT = os.environ.get("ROOT", "/tmp/ev27-d1")
os.environ["ROOT"] = ROOT
# The checkout is resolved through any symlink: evidence/20's predict.py asserts that the
# modules it loads sit under the very path it was handed, and a symlinked ROOT/repo would
# hand it one path while the import system reports the other.
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ.setdefault("SEMINDEX_REPO", REPO)
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
for _p in (os.path.join(EVD, "23"), os.path.join(EVD, "26")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prefill as P  # noqa: E402  (sets HF offline, drops any HF token, HF_HOME under ROOT)

# 2026-12-02 pilot crash fix: a spawned pool worker re-runs this file on top of the parent's
# sys.path, so prefill's entries under the symlinked ROOT/repo land in front of the resolved
# evidence/22 that decider.py would insert (it skips the insert when the path is already
# there). port.py then loads replay.py through the symlink and its realpath assertion stops
# every worker, which the pool answers by spawning new ones without end.
sys.path[:] = [os.path.realpath(p) if p.startswith(os.path.join(ROOT, "repo")) else p
               for p in sys.path]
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
D1_REVISION = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
D1_DIR = os.path.join(ROOT, "hf-home/hub/models--LiquidAI--d1-2B/snapshots", D1_REVISION)

# The question carries the instruction L's prompt puts before the rendered text, because the
# state handed to d1 is the rendered text alone (D.L with tok=None does no chat wrapping).
QUESTION = {
    "arm": {
        "type": "choice",
        "instructions": ("A node decides how long to wait before polling this peer for "
                         "state again. Which wait should it choose?"),
        "criteria": {
            "short": "3.695 s",
            "mid": "6.0 s",
            "long": "10.043 s",
        },
    }
}
ORDER = ("short", "mid", "long")

_W_MODEL = None
_W_RUN_CACHE = {}


def load_d1(device):
    from transformers import AutoModel
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModel.from_pretrained(D1_DIR, trust_remote_code=True, dtype=dtype,
                                      local_files_only=True)
    return model.to(device).eval()


def _gpu_worker_init(device):
    global _W_MODEL, _W_RUN_CACHE
    _W_MODEL = load_d1(device)
    _W_RUN_CACHE = {}


def read_three(model, text):
    """d1's probabilities for short, mid, long, in that fixed order."""
    with torch.no_grad():
        out = model.system_one(text, QUESTION)
    probs = out["answers"]["arm"]["probabilities"]
    return [float(probs[k]) for k in ORDER]


def _read_three(prompt):
    return read_three(_W_MODEL, prompt)


def _gpu_run_one(task):
    name, seed, rep = task
    if seed not in _W_RUN_CACHE:
        _W_RUN_CACHE[seed] = LBL.run_dict(0.2, seed)
    run_base = _W_RUN_CACHE[seed]
    dec = D.L(_read_three, tok=None)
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
    ap.add_argument("--name", default="d1_2B")
    ap.add_argument("--seeds", default="81-100")
    ap.add_argument("--streams", default="0-39")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    seeds = check_allowed_seeds(parse_range(args.seeds), "eval_d1")
    streams = parse_range(args.streams)
    tasks = [(args.name, s, r) for s in seeds for r in streams]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_gpu_worker_init,
                  initargs=(args.device,)) as pool:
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
