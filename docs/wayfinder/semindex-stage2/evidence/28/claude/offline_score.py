#!/usr/bin/env python3
"""Score one decider (A4a's MLP ensemble, or d1-2B base/+adapter) on the fixed sample S built
by offline_sample.py, and report the numbers offline_rule.md reads: R, R_const, oracle, arm
shares, agreement with A4a's argmax, and the std over rows of p(short)/p(mid)/p(long).

This file owns no GPU lock of its own. The GPU is a shared resource across this effort's
tuners (spec.md's turn-taking rule), and `flock` is not reentrant across process generations:
whichever shell invocation already holds `/tmp/ev28/gpu.lock` when this script starts (the
foreground smoke's own `flock ... python offline_score.py ...`, or chain.sh running inside the
outer `flock ... bash chain.sh` the launcher used) is the only lock that may exist for this
run. A second `flock` acquired here, inside that process tree, would try to lock an
already-locked file and block forever -- not fail, not warn, just hang until whoever is
watching for `.rc`/`.done` markers gives up.

--decider a4a (CPU): scores agy's A4a MLP ensemble (`/tmp/ev28/agy/A4/A4a.npz`) on the 369-dim
feat_v2 vectors agy already extracted into `/tmp/ev28/agy/A5/r1_la_features.npz`. That npz
carries no (k, state_text) columns, only (X, scores, seeds, streams, sources), so each sampled
row is relocated by *rebuilding the npz's own construction order* from the source jsonl file
(group by (seed, stream), sort each group by k, concatenate groups in ascending (seed, stream)
order -- exactly `A5_prep_la_npz.py`'s `load_grouped_labels` + `_run_one`/`main`), then checked:
the npz's `scores` at the row this lands on must equal the jsonl row's own `costs`, byte for
byte after both are cast to float32. A mismatch there means the relocation is wrong (or the
files are not the pair they claim to be), and this script raises rather than scoring the wrong
feature vector against the right label -- offline_rule.md's reading only means what it says if
A4a's probabilities really came from the state the row describes.

--decider d1 (GPU): scores d1-2B, base or with one LoRA adapter, replicating the frozen eval's
own read-out exactly: `common/eval_d1lora.py`'s `read_three` (lines 112-117) calls
`model.system_one(text, QUESTION)` ONE TEXT AT A TIME under `torch.no_grad()` and reads
`out["answers"]["arm"]["probabilities"]` in `ORDER` (short, mid, long); `decider.py`'s `L`
(evidence/23, called at eval_d1lora.py:129) turns those three numbers into an arm with `pick()`
(decider.py:669-680), called from `L.__call__` at decider.py:770-772 -- a left-to-right scan
that keeps the FIRST maximum, so a tie is broken toward the shorter interval. This script never
calls `d1lora.abc_logits` with more than one text in the batch: `d1lora.py`'s own docstring
(lines 185-190) documents a real, ~1e-2-in-probability padding gap from batching more than one
row through the packed attention mask, which is exactly what reading one text at a time here is
for -- a different code path from training's batched forward is fine to batch, but this script
IS the frozen eval's own code path, so it is held to the frozen eval's own batch size: one.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

MIN_SEED, MAX_SEED = 1, 70
MIN_STREAM, MAX_STREAM = 4, 11
ORDER = ("short", "mid", "long")   # ARMS order everywhere in this effort: short, mid, long


# ------------------------------------------------------------------------------------------- #
# The one tie-break rule every decider in this check is read through: decider.py:669-680
# `pick()` (the rule eval_d1lora.py's own `D.L` decider applies, called at decider.py:770-772),
# re-applied here to both d1's calibrated probabilities and A4a's raw ensemble logits -- argmax
# with ties is scale-invariant, so the same scan is correct on either input.
# ------------------------------------------------------------------------------------------- #
def pick(three):
    """(index of the winning arm 0/1/2, whether the max was tied)."""
    best = 0
    for i in (1, 2):
        if three[i] > three[best]:
            best = i
    tied = sum(1 for v in three if v == three[best]) > 1
    return best, tied


# ------------------------------------------------------------------------------------------- #
# A4a's MLP ensemble, re-derived from evidence/26 train_m_v2.py's export_mlp_to_dict (lines
# 34-48: W{idx}/b{idx}[/ln_g{idx}/ln_b{idx}] per layer) and m_v2_decider.py's forward_mlp_single
# / Mv2Decider.predict_logits (lines 15-39, 62-69), not imported from there: m_v2_decider.py
# module-level imports eval_harness/feat_v2/observe (evidence/26), which are off this script's
# PYTHONPATH (/tmp/ev28/claude:/tmp/ev28/common:/tmp/ev28/pylib:/tmp/ev28/repo/src) on purpose
# -- this check only ever reads A4a's already-extracted feature vectors, never recomputes
# feat_v2 from a replay. Batched over all rows at once (m_v2_decider.py's own version is
# single-row, `np.zeros(3)`), since that is strictly more work for the same answer.
# ------------------------------------------------------------------------------------------- #
def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layernorm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _forward_mlp_batch(x, weights, prefix=""):
    """x: [N, in_dim]. Linear -> (LayerNorm -> SiLU) per hidden layer, plain Linear on the
    last (train_m_v2.py MLP: hidden layers get LayerNorm+SiLU, the final 3-way head does not)."""
    h = x
    idx = 0
    while f"{prefix}W{idx}" in weights:
        W = weights[f"{prefix}W{idx}"]
        b = weights[f"{prefix}b{idx}"]
        h = h @ W.T + b
        if f"{prefix}ln_g{idx}" in weights:
            h = _layernorm(h, weights[f"{prefix}ln_g{idx}"], weights[f"{prefix}ln_b{idx}"])
            h = _silu(h)
        elif f"{prefix}W{idx + 1}" in weights:
            h = _silu(h)
        idx += 1
    return h


def a4a_batch_logits(X, weights, mu, sigma, n_models):
    """[N, 3] ensemble-averaged logits for the whole sample at once."""
    x = (X - mu) / sigma
    if n_models == 1 and "W0" in weights:
        return _forward_mlp_batch(x, weights, prefix="")
    logits = np.zeros((X.shape[0], 3), dtype=np.float32)
    for m in range(n_models):
        logits += _forward_mlp_batch(x, weights, prefix=f"m{m}_")
    return logits / float(n_models)


# ------------------------------------------------------------------------------------------- #
# Relocating a sampled r1_m/r1_f row inside agy's r1_la_features.npz.
# ------------------------------------------------------------------------------------------- #
def build_index_map(jsonl_path, source_name, npz_sources, npz_seeds, npz_streams, npz_scores,
                     block_start):
    """{(seed, stream, k): absolute row index in r1_la_features.npz} for every row of
    `jsonl_path`, by rebuilding A5_prep_la_npz.py's own construction order (group by (seed,
    stream), sort each group by k, concatenate groups in ascending (seed, stream) order --
    `load_grouped_labels` + `_run_one`/`main`, A5_prep_la_npz.py) -- then verified against the
    npz itself: `scores` at every reconstructed position must equal that row's own `costs`
    (float32-for-float32), and `seeds`/`streams`/`sources` must match too. Raises on the first
    mismatch rather than returning a map that might be scoring the wrong feature vector.
    """
    groups = {}  # (seed, stream) -> list of (k, costs)
    n_lines = 0
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            seed = int(r["seed"])
            stream = int(r["stream"])
            k = int(r["k"])
            assert MIN_SEED <= seed <= MAX_SEED, f"{jsonl_path}: seed {seed} out of range"
            assert MIN_STREAM <= stream <= MAX_STREAM, f"{jsonl_path}: stream {stream} out of range"
            groups.setdefault((seed, stream), []).append((k, [float(c) for c in r["costs"]]))
            n_lines += 1

    idx_map = {}
    recon_costs = np.empty((n_lines, 3), dtype=np.float32)
    recon_seeds = np.empty(n_lines, dtype=np.int32)
    recon_streams = np.empty(n_lines, dtype=np.int32)
    pos = 0
    for (seed, stream) in sorted(groups.keys()):
        for (k, costs) in sorted(groups[(seed, stream)], key=lambda t: t[0]):
            idx_map[(seed, stream, k)] = block_start + pos
            recon_costs[pos] = costs
            recon_seeds[pos] = seed
            recon_streams[pos] = stream
            pos += 1
    assert pos == n_lines, f"{jsonl_path}: internal count mismatch {pos} != {n_lines}"

    sl = slice(block_start, block_start + n_lines)
    if not np.all(npz_sources[sl] == source_name):
        raise RuntimeError(
            f"{jsonl_path}: npz rows {sl} are not all source={source_name!r} -- "
            f"block_start is wrong or the npz does not match this jsonl file"
        )
    if not np.array_equal(npz_seeds[sl], recon_seeds):
        raise RuntimeError(f"{jsonl_path}: npz seeds at {sl} do not match this jsonl's own order")
    if not np.array_equal(npz_streams[sl], recon_streams):
        raise RuntimeError(f"{jsonl_path}: npz streams at {sl} do not match this jsonl's own order")
    if not np.allclose(npz_scores[sl], recon_costs, atol=1e-5, rtol=0):
        raise RuntimeError(
            f"{jsonl_path}: npz scores at {sl} do not match this jsonl's own costs -- "
            f"alignment is wrong, refusing to score misaligned features"
        )
    return idx_map, n_lines


def score_a4a(rows, args):
    import numpy as np

    la = np.load(args.la_npz, allow_pickle=False)
    npz_sources, npz_seeds, npz_streams, npz_scores = (
        la["sources"], la["seeds"], la["streams"], la["scores"]
    )

    t0 = time.time()
    m_map, n_m = build_index_map(
        args.r1_m, "r1_m", npz_sources, npz_seeds, npz_streams, npz_scores, block_start=0)
    f_map, n_f = build_index_map(
        args.r1_f, "r1_f", npz_sources, npz_seeds, npz_streams, npz_scores, block_start=n_m)
    align_s = time.time() - t0
    print(f"[a4a] alignment verified: r1_m {n_m} rows, r1_f {n_f} rows, in {align_s:.1f}s",
          flush=True)

    idxs = []
    for r in rows:
        m = m_map if r["source"] == "r1_m" else f_map
        key = (r["seed"], r["stream"], r["k"])
        if key not in m:
            raise RuntimeError(f"row {r} not found in {r['source']}'s index map")
        idxs.append(m[key])
    X = la["X"][idxs].astype(np.float32)

    npz_a4a = np.load(args.a4a_npz, allow_pickle=False)
    weights = {k: npz_a4a[k] for k in npz_a4a.files}
    mu, sigma = weights["mu"].astype(np.float32), weights["sigma"].astype(np.float32)
    n_models = int(weights["n_models"]) if "n_models" in weights else 1

    t1 = time.time()
    logits = a4a_batch_logits(X, weights, mu, sigma, n_models)
    score_s = time.time() - t1

    chosen = np.empty(len(rows), dtype=np.int64)
    tied = np.zeros(len(rows), dtype=bool)
    for i in range(len(rows)):
        chosen[i], tied[i] = pick(logits[i].tolist())
    probs = _softmax_rows(logits)
    return chosen, probs, tied, {"align_s": align_s, "score_s": score_s, "load_s": 0.0}


def _softmax_rows(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def score_d1(rows, args):
    # Imported here, not at module level: the CPU-only --decider a4a path must keep working
    # even where torch/transformers/peft are unavailable or a CUDA device is not wanted.
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.environ.get("ROOT", "/tmp/ev28") + "/common")
    import d1lora  # noqa: E402

    QUESTION = {"arm": d1lora.ARM_QUESTION}   # byte-identical to eval_d1lora.py's QUESTION

    t0 = time.time()
    model = d1lora.load_d1(args.device, adapter_dir=args.adapter)
    load_s = time.time() - t0

    chosen = np.empty(len(rows), dtype=np.int64)
    tied = np.zeros(len(rows), dtype=bool)
    probs = np.empty((len(rows), 3), dtype=np.float64)
    row_times = []
    for i, r in enumerate(rows):
        rt0 = time.time()
        with torch.no_grad():
            out = model.system_one(r["state_text"], QUESTION)
        p = out["answers"]["arm"]["probabilities"]
        three = [float(p[k]) for k in d1lora.ORDER]
        probs[i] = three
        chosen[i], tied[i] = pick(three)
        row_times.append(time.time() - rt0)
        if (i + 1) % 200 == 0:
            print(f"[d1] {i + 1}/{len(rows)} rows, last sec/row={row_times[-1]:.3f}", flush=True)

    score_s = sum(row_times)
    # Drop row 0 from the per-row rate: the first forward pays for anything the engine still
    # had to warm up (e.g. its first `fuse_projections`/cudnn autotune), which is a one-time
    # cost this check should not blend into "seconds per row" for estimating the chain's length.
    sec_per_row = (sum(row_times[1:]) / len(row_times[1:])) if len(row_times) > 1 else row_times[0]
    return chosen, probs, tied, {
        "load_s": load_s, "score_s": score_s, "sec_per_row_excl_first": sec_per_row,
        "sec_per_row_first": row_times[0] if row_times else None,
    }


def summarize(rows, chosen, probs, tied, a4a_chosen):
    costs = np.array([r["costs"] for r in rows], dtype=np.float64)
    chosen = np.asarray(chosen)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(rows)
    row_min = costs.min(axis=1)
    chosen_cost = costs[np.arange(n), chosen]
    regret = chosen_cost - row_min
    # 2026-12-04 bug fix (flagged by the check agent reviewing this script against
    # offline_rule.md's own reading rule): R_const must be the *regret* of the best single
    # fixed arm, min_j mean_rows(costs[:, j] - row_min) -- not min_j mean_rows(costs[:, j]),
    # the mean *cost* per arm. The two agree only
    # if every row's min cost were the same constant; they are not (row_min varies row to row
    # with the lookahead state), so the old formula returned a number tens of thousands of ms
    # too large (it never subtracted row_min at all) and silently inflated every `h` in the
    # chain's JSON output. offline_rule.md's own Result table (recomputed by hand once this bug
    # was found) is the fixed point this line is checked against: R_const must come out to
    # 288.2 and h(d1_A3) to 0.73 on the existing sample.json + a4a.json/d1_A3.json outputs.
    arm_regret = costs - row_min[:, None]
    R_const = float(arm_regret.mean(axis=0).min())
    out = {
        "n_rows": n,
        "R": float(regret.mean()),
        "R_const": R_const,
        "oracle": 0.0,
        "arm_shares": [float((chosen == j).mean()) for j in range(3)],
        "p_std": [float(probs[:, j].std()) for j in range(3)],
        "tie_rate": float(np.mean(tied)) if len(tied) else 0.0,
    }
    if a4a_chosen is not None:
        a4a_chosen = np.asarray(a4a_chosen)[:n]
        out["agreement_with_a4a"] = float((chosen == a4a_chosen).mean())
    else:
        out["agreement_with_a4a"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decider", required=True, choices=("a4a", "d1"))
    ap.add_argument("--adapter", default=None, help="d1 only: LoRA adapter dir; omit for base d1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows-out", default=None, help="default: <out without .json>.rows.npz")
    ap.add_argument("--sample", default="/tmp/ev28/claude/offline/sample.json")
    ap.add_argument("--r1-m", default=None, help="a4a only; default: sample.json's own path")
    ap.add_argument("--r1-f", default=None, help="a4a only; default: sample.json's own path")
    ap.add_argument("--la-npz", default="/tmp/ev28/agy/A5/r1_la_features.npz")
    ap.add_argument("--a4a-npz", default="/tmp/ev28/agy/A4/A4a.npz")
    ap.add_argument("--a4a-rows", default=None,
                     help="d1 only: a4a's own --rows-out npz, to compute agreement_with_a4a")
    ap.add_argument("--r-a4a", type=float, default=None,
                     help="A4a's own R (from its --out JSON), to compute h in this run's JSON")
    ap.add_argument("--device", default="cuda", help="d1 only")
    ap.add_argument("--limit", type=int, default=None,
                     help="score only the first N sample rows (smoke runs)")
    args = ap.parse_args()

    with open(args.sample, encoding="utf-8") as fh:
        sample = json.load(fh)
    rows = sample["rows"]
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.r1_m is None:
        args.r1_m = sample["files"]["r1_m"]["path"]
    if args.r1_f is None:
        args.r1_f = sample["files"]["r1_f"]["path"]

    t_start = time.time()
    if args.decider == "a4a":
        chosen, probs, tied, timing = score_a4a(rows, args)
    else:
        chosen, probs, tied, timing = score_d1(rows, args)
    wall_s = time.time() - t_start

    a4a_chosen = None
    if args.decider == "d1" and args.a4a_rows and os.path.exists(args.a4a_rows):
        a4a_chosen = np.load(args.a4a_rows)["chosen"]
    elif args.decider == "a4a":
        a4a_chosen = chosen  # agreement with itself is 1.0 by construction

    summary = summarize(rows, chosen, probs, tied, a4a_chosen)
    summary["h"] = None
    if args.r_a4a is not None:
        denom = summary["R_const"] - args.r_a4a
        summary["h"] = (summary["R_const"] - summary["R"]) / denom if denom != 0 else None

    result = {
        "name": args.name,
        "decider": args.decider,
        "adapter": args.adapter,
        "wall_s": wall_s,
        "timing": timing,
        **summary,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    rows_out = args.rows_out or (os.path.splitext(args.out)[0] + ".rows.npz")
    np.savez(rows_out, chosen=chosen, probs=probs, tied=tied)

    print(f"[{args.name}] decider={args.decider} n={summary['n_rows']} R={summary['R']:.3f} "
          f"R_const={summary['R_const']:.3f} h={summary['h']} "
          f"shares={[round(x, 3) for x in summary['arm_shares']]} "
          f"agree_a4a={summary['agreement_with_a4a']} wall={wall_s:.1f}s -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
