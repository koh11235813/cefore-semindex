#!/usr/bin/env python3
"""Replay r0_m, r0_f, and A2_la_labels trajectories on CPU to extract M_v2_full's 369-dim feat_v2 features.

Verifies 100% verbatim state_text parity with each lookahead label row and strictly enforces seeds 1..70.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ["SEMINDEX_REPO"] = REPO
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
for _p in (os.path.join(EVD, "22"), os.path.join(EVD, "23"), os.path.join(EVD, "26"), os.path.join(ROOT, "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
import decider as D  # noqa: E402
import feat_v2 as FV2  # noqa: E402
import observe as OBS  # noqa: E402
from m_v2_decider import make_mv2_factory  # noqa: E402
from la_labels import TraceReplay, load_trace_rows  # noqa: E402

PORT, LBL, R = EH.PORT, EH.LBL, EH.R
MAX_TRAIN_SEED = 70

_W_MV2_FACTORY = None
_W_TRACE_IN = None


class FeatureExtractorWrapper:
    """Wraps a trajectory decider to capture 369-dim feat_v2 and state_text at every resolution."""

    def __init__(self, inner, expected_by_k):
        self.inner = inner
        self.expected_by_k = expected_by_k
        self.k = 0
        self.captured = []

    def __call__(self, obs):
        w = obs["where"]
        if w["kind"] != "state_poll_reschedule":
            return self.inner(obs)
        k = self.k
        self.k += 1
        pair = (w["node"], w["neighbor"])
        if k in self.expected_by_k:
            exp = self.expected_by_k[k]
            assert (exp["node"], exp["neighbor"]) == pair, (
                f"pair mismatch at k={k}: expected {(exp['node'], exp['neighbor'])}, got {pair}"
            )
            text = D.text_of(
                obs["state"], obs["resolved"], obs["history"], w["ts_ms"],
                w["neighbor"], "A4_prep_la_npz",
            )
            assert text == exp["state_text"], f"state_text mismatch at k={k} pair={pair}"
            rec = OBS.observation(obs["state"], obs["resolved"], obs["history"], w["ts_ms"], w["neighbor"])
            vec = FV2.extract(rec, mode="full").astype(np.float32)
            self.captured.append((k, vec, exp["costs"], exp["seed"]))
        return self.inner(obs)


def _worker_init(mv2_npz, trace_in):
    global _W_MV2_FACTORY, _W_TRACE_IN
    _W_MV2_FACTORY = make_mv2_factory(mv2_npz)
    _W_TRACE_IN = trace_in


def _run_one(task):
    src_name, seed, stream, expected_by_k = task
    assert 1 <= seed <= MAX_TRAIN_SEED, f"Forbidden seed {seed}"
    run_base = LBL.run_dict(EH.MAIN_P, seed)
    if src_name == "r0_m":
        traj = _W_MV2_FACTORY()
    elif src_name == "r0_f":
        traj = LBL.F()
    elif src_name == "d1_a1":
        t_rows = load_trace_rows(_W_TRACE_IN, seed, stream)
        traj = TraceReplay(t_rows)
    else:
        raise ValueError(src_name)

    wrapper = FeatureExtractorWrapper(traj, expected_by_k)
    run = dict(run_base, decider=wrapper)
    base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, stream)
    engine = PORT.Engine(run, "B", None, None, None, base, base)
    engine.go()

    assert len(wrapper.captured) == len(expected_by_k), (
        f"{src_name} s={seed} r={stream}: captured {len(wrapper.captured)} != expected {len(expected_by_k)}"
    )
    wrapper.captured.sort(key=lambda t: t[0])
    Xs = np.stack([t[1] for t in wrapper.captured], axis=0)
    Ss = np.array([t[2] for t in wrapper.captured], dtype=np.float32)
    Seeds = np.array([t[3] for t in wrapper.captured], dtype=np.int32)
    return src_name, Xs, Ss, Seeds


def load_grouped_labels(path, src_name):
    by_run = {}
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            s = int(r["seed"])
            if 121 <= s <= 160 or s > MAX_TRAIN_SEED or s < 1:
                raise RuntimeError(f"{path}:{lineno}: forbidden seed {s}")
            rep = int(r["stream"])
            k = int(r["k"])
            by_run.setdefault((s, rep), {})[k] = {
                "seed": s,
                "node": r["node"],
                "neighbor": r["neighbor"],
                "state_text": r["state_text"],
                "costs": [float(x) for x in r["costs"]],
            }
            count += 1
    tasks = [(src_name, s, rep, exp) for (s, rep), exp in sorted(by_run.items())]
    return tasks, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0-m", default="/tmp/ev28/claude/data/r0_m.jsonl.gz")
    ap.add_argument("--r0-f", default="/tmp/ev28/claude/data/r0_f.jsonl.gz")
    ap.add_argument("--d1-la", default="/tmp/ev28/agy/data/A2_la_labels.jsonl.gz")
    ap.add_argument("--trace-in", default="/tmp/ev28/agy/data/A2_trace.jsonl.gz")
    ap.add_argument("--mv2-npz", default="/tmp/ev28/common/m_r1_full_128.npz")
    ap.add_argument("--out", default="/tmp/ev28/agy/A4/la_features.npz")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    tasks = []
    counts = {}
    for src_name, path in (("r0_m", args.r0_m), ("r0_f", args.r0_f), ("d1_a1", args.d1_la)):
        t_list, cnt = load_grouped_labels(path, src_name)
        tasks.extend(t_list)
        counts[src_name] = cnt
        print(f"Loaded {src_name}: {cnt} rows across {len(t_list)} (seed, stream) runs", flush=True)

    with mp.Pool(processes=args.workers, initializer=_worker_init, initargs=(args.mv2_npz, args.trace_in)) as pool:
        results = pool.map(_run_one, tasks)

    Xs = np.concatenate([r[1] for r in results], axis=0).astype(np.float32)
    Ss = np.concatenate([r[2] for r in results], axis=0).astype(np.float32)
    Seeds = np.concatenate([r[3] for r in results], axis=0).astype(np.int32)
    Sources = np.concatenate([np.array([r[0]] * len(r[3])) for r in results], axis=0)

    assert Xs.shape[1] == 369, f"Expected 369 features, got {Xs.shape}"
    assert Ss.shape[1] == 3, f"Expected 3 costs, got {Ss.shape}"
    assert np.all((Seeds >= 1) & (Seeds <= MAX_TRAIN_SEED)), "Seed out of 1..70 range!"
    assert len(Xs) == sum(counts.values()), f"Row count mismatch: {len(Xs)} vs {sum(counts.values())}"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, X=Xs, scores=Ss, seeds=Seeds, sources=Sources)
    print(f"Saved {args.out}: N={len(Xs)} in {time.time()-t0:.1f}s; counts={counts}", flush=True)


if __name__ == "__main__":
    main()
