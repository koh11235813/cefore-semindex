#!/usr/bin/env python3
"""Attach A4a's ensemble-mean teacher softmax (`teacher_p`) to every row of the training-seed
lookahead label files (r0_m, r0_f, A2_la_labels -- the exact same 149,426 rows A4a's own MLP
ensemble was trained on, `agy/A4.md` section 2 "A4a") for hypothesis C4's distillation pilot
(`offline_rule.md` "Next check: C4 pilot"). A4a was trained the same way the d1 adapters are --
against each row's own lookahead `costs`, which carry real sampling noise (every row's
`pass_std` field: la_labels.py's population stdev of the per-arm score over however many
playouts that row's `k` was polled on; `offline_rule.md`'s own Result table calls out
"pass_std near 1000ms" against a "median best-vs-second gap [of] 130ms", i.e. noise comparable
to or larger than the signal). Once trained, though, A4a's own *output* on a row is a
deterministic function of that row's fixed, already-learned weights -- no further sampling
variance of its own, unlike re-using the row's raw costs again. `teacher_p` (this script's own
output) is exactly that output, so training d1 toward it tests directly whether d1 can
represent A4a's decision function from the prompt, rather than re-deriving it from the same
noisy one-step costs `expcost`/`softce`/`ecKL` train on.

Why this reuses A4's own `la_features.npz` instead of recomputing feat_v2 from a replay:
`agy/A4_prep_la_npz.py` already extracted and verified (A4.md section 1, "100% verbatim
state_text parity") the 369-dim feat_v2 vector for every one of these 149,426 rows, with its own
default arguments pointing at exactly these three files (`--r0-m`, `--r0-f`, `--d1-la`
defaulting to `claude/data/r0_m.jsonl.gz`, `claude/data/r0_f.jsonl.gz`,
`agy/data/A2_la_labels.jsonl.gz` -- the paths this script also reads by default), in exactly
this file order (r0_m, then r0_f, then d1_a1 == A2_la_labels; `A4_prep_la_npz.py`'s own `main()`
iterates `(("r0_m", ...), ("r0_f", ...), ("d1_a1", ...))` and `np.concatenate`s the three
blocks in that order). Recomputing those features here would duplicate that whole replay for no
new information; this script only re-derives the *same* grouping order within each block (group
by (seed, stream), sort each group by k, concatenate ascending (seed, stream) -- the construction
`A4_prep_la_npz.py`'s own `load_grouped_labels` + `_run_one`/`main` built) to relocate each label
row inside the npz, then checks the npz's own `scores`/`seeds`/`sources` at that position against
the row's own `costs`/`seed`/source name before trusting the match.

Not a straight re-import of `offline_score.py`'s `build_index_map`: that function also checks a
`streams` array `la_features.npz` never saved (`A4_prep_la_npz.py`'s own `np.savez` call only
ever wrote `X`/`scores`/`seeds`/`sources`), and the three source blocks here are built one map
per source (never merged into one dict keyed only by (seed, stream, k)) because r0_m and
A2_la_labels can and do share that key -- their very first rows are both seed=1/stream=0/k=0
with identical costs, an early DAgger/lookahead row both files happen to start from. A merged
map would let one source's lookup silently resolve to the other's npz row whenever their keys
collide. `a4a_batch_logits`, `_softmax_rows` and `pick` (the ensemble forward, the softmax, and
the same left-to-right tie-break `decider.py`'s own `pick()`/`eval_d1lora.py`'s decider use) are
imported from the deployed `offline_score.py` in this same directory, not copied, so a future fix
to either lands here automatically instead of needing to be made twice.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_score as OS  # noqa: E402  -- a4a_batch_logits, _softmax_rows, pick

MIN_SEED, MAX_SEED = 1, 70
MIN_STREAM, MAX_STREAM = 0, 3   # r0_m/r0_f/A2_la_labels are the streams-0-3 training rows
                                # (offline_rule.md's sample S, streams 4-11, is a disjoint check)


def load_grouped(path):
    """Every row of `path`, grouped by (seed, stream) and sorted by k within each group (the
    order `A4_prep_la_npz.py`'s own `load_grouped_labels` + `_run_one` built `la_features.npz`
    in), plus the raw rows themselves in the file's own line order (what this script writes
    back out, teacher_p attached, so the output file's row order matches its input's).

    Returns (groups, raw_rows): `groups` is {(seed, stream): [(k, row_dict), ...]} with each
    inner list already sorted by k; `raw_rows` is the plain list of parsed row dicts, file order.
    """
    groups = {}
    raw_rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            seed = int(r["seed"])
            stream = int(r["stream"])
            k = int(r["k"])
            assert MIN_SEED <= seed <= MAX_SEED, f"{path}:{lineno}: seed {seed} out of range"
            assert MIN_STREAM <= stream <= MAX_STREAM, (
                f"{path}:{lineno}: stream {stream} out of range")
            groups.setdefault((seed, stream), []).append((k, r))
            raw_rows.append(r)
    for key in groups:
        groups[key].sort(key=lambda t: t[0])
    return groups, raw_rows


def build_index_map(path, source_name, npz_sources, npz_seeds, npz_scores, block_start):
    """{(seed, stream, k): absolute row index in la_features.npz} for every row of `path`,
    verified against the npz's own `sources`/`seeds`/`scores` at the reconstructed block --
    the same check `offline_score.py`'s `build_index_map` runs against a different npz (see
    module docstring for why this file does not just call that one: no `streams` column here,
    and three separate maps rather than one merged dict so a colliding (seed, stream, k) key
    across sources can never resolve to the wrong source's npz row)."""
    groups, raw_rows = load_grouped(path)
    n_lines = len(raw_rows)

    idx_map = {}
    recon_costs = np.empty((n_lines, 3), dtype=np.float32)
    recon_seeds = np.empty(n_lines, dtype=np.int32)
    pos = 0
    for (seed, stream) in sorted(groups.keys()):
        for (k, row) in groups[(seed, stream)]:
            idx_map[(seed, stream, k)] = block_start + pos
            recon_costs[pos] = [float(c) for c in row["costs"]]
            recon_seeds[pos] = seed
            pos += 1
    assert pos == n_lines, f"{path}: internal count mismatch {pos} != {n_lines}"

    sl = slice(block_start, block_start + n_lines)
    if not np.all(npz_sources[sl] == source_name):
        raise RuntimeError(
            f"{path}: npz rows {sl} are not all source={source_name!r} -- block_start is "
            f"wrong or la_features.npz does not match this file")
    if not np.array_equal(npz_seeds[sl], recon_seeds):
        raise RuntimeError(f"{path}: npz seeds at {sl} do not match this file's own order")
    if not np.allclose(npz_scores[sl], recon_costs, atol=1e-5, rtol=0):
        raise RuntimeError(
            f"{path}: npz scores at {sl} do not match this file's own costs -- alignment is "
            f"wrong, refusing to attach a teacher_p from a misaligned feature row")
    return idx_map, raw_rows, n_lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r0-m", default="/tmp/ev28/claude/data/r0_m.jsonl.gz")
    ap.add_argument("--r0-f", default="/tmp/ev28/claude/data/r0_f.jsonl.gz")
    ap.add_argument("--d1-la", default="/tmp/ev28/agy/data/A2_la_labels.jsonl.gz")
    ap.add_argument("--la-npz", default="/tmp/ev28/agy/A4/la_features.npz")
    ap.add_argument("--a4a-npz", default="/tmp/ev28/agy/A4/A4a.npz")
    ap.add_argument("--out", default="/tmp/ev28/claude/data/distill_A4a.jsonl.gz")
    args = ap.parse_args()

    t0 = time.time()
    la = np.load(args.la_npz, allow_pickle=False)
    npz_sources, npz_seeds, npz_scores = la["sources"], la["seeds"], la["scores"]
    n_npz = len(npz_sources)

    sources = [(args.r0_m, "r0_m"), (args.r0_f, "r0_f"), (args.d1_la, "d1_a1")]
    block_start = 0
    blocks = []  # (idx_map, raw_rows, source_name)
    for path, name in sources:
        idx_map, raw_rows, n_lines = build_index_map(
            path, name, npz_sources, npz_seeds, npz_scores, block_start)
        print(f"[{name}] {path}: {n_lines} rows aligned to la_features.npz[{block_start}:"
              f"{block_start + n_lines}]", flush=True)
        blocks.append((idx_map, raw_rows, name))
        block_start += n_lines
    assert block_start == n_npz, (
        f"consumed {block_start} rows but la_features.npz has {n_npz} -- a source file is "
        f"missing or extra rows exist that no (path, name) above accounts for")
    align_s = time.time() - t0

    # A4a's ensemble-mean logits for every row of la_features.npz at once (vectorised, not
    # gathered per output row), since the softmax this script needs is exactly the one
    # offline_score.py's --decider a4a path already computes for its own agreement check.
    npz_a4a = np.load(args.a4a_npz, allow_pickle=False)
    weights = {k: npz_a4a[k] for k in npz_a4a.files}
    mu, sigma = weights["mu"].astype(np.float32), weights["sigma"].astype(np.float32)
    n_models = int(weights["n_models"]) if "n_models" in weights else 1

    t1 = time.time()
    X = la["X"].astype(np.float32)
    logits = OS.a4a_batch_logits(X, weights, mu, sigma, n_models)
    teacher_p = OS._softmax_rows(logits)   # T=1, same as A4a's own row in offline_rule.md's table
    score_s = time.time() - t1

    argmax_counts = np.zeros(3, dtype=np.int64)
    n_written = 0
    t2 = time.time()
    with gzip.open(args.out, "wt", encoding="utf-8") as out_fh:
        for idx_map, raw_rows, name in blocks:
            for row in raw_rows:
                key = (int(row["seed"]), int(row["stream"]), int(row["k"]))
                npz_idx = idx_map[key]
                p = teacher_p[npz_idx]
                arm, _tied = OS.pick(p.tolist())
                argmax_counts[arm] += 1
                out_row = dict(row)
                out_row["teacher_p"] = [float(p[0]), float(p[1]), float(p[2])]
                out_fh.write(json.dumps(out_row) + "\n")
                n_written += 1
    write_s = time.time() - t2

    assert n_written == n_npz, f"wrote {n_written} rows, expected {n_npz}"
    shares = (argmax_counts / n_written).tolist()
    print(f"wrote {n_written} rows -> {args.out} "
          f"(align={align_s:.1f}s score={score_s:.1f}s write={write_s:.1f}s)", flush=True)
    print(f"teacher argmax shares (short, mid, long) = "
          f"[{shares[0]:.4f}, {shares[1]:.4f}, {shares[2]:.4f}]", flush=True)


if __name__ == "__main__":
    main()
