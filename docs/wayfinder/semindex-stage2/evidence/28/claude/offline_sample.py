#!/usr/bin/env python3
"""Build the fixed sample S of offline_rule.md: 2000 rows each from r1_m.jsonl.gz and
r1_f.jsonl.gz, drawn with rng seed 20261204.

Why this script is decider-agnostic: both offline_score.py --decider a4a and --decider d1
score the exact same S, so S has to be built once, saved, and read back identically by both --
not resampled per decider (a second `random.Random(20261204).sample(...)` call would still be
deterministic, but keeping S in one file makes "the exact same rows" a file-identity fact
instead of an argument about whether two independent samples happened to agree).

Each output row keeps `line_idx`: the row's 0-based line number in its own source file. That
is the only handle offline_score.py's --decider a4a alignment needs -- the (seed, stream, k)
triple it looks up is read back out of the row itself, not out of line_idx, but line_idx is
kept anyway so a reviewer can `zcat | sed -n '<line_idx+1>p'` any sampled row straight out of
the source file.

seed 1-70, stream 4-11 are asserted on every row (not just trusted from the file's own
provenance) because offline_rule.md's whole point is to score only rows r1_m/r1_f never fed to
A4a/A3/C3's training (seeds 1-70, streams 4-11); a label row that leaked in from the forbidden
121-160 range or from some other stream would silently inflate or deflate R for reasons that
have nothing to do with the question this check asks.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import time

SAMPLE_SEED = 20261204       # offline_rule.md "Sample S": "Fixed random sample, seed 20261204"
N_PER_FILE = 2000            # offline_rule.md: "2000 rows from each file"
MIN_SEED, MAX_SEED = 1, 70
MIN_STREAM, MAX_STREAM = 4, 11


def load_rows(path):
    """Every row of one r1_*.jsonl.gz file, as (line_idx, row_dict), in file order.

    Reads the whole file (not just a sample) because sampling needs the true row count, and
    `seed <= 70` has to be checked against every row, not just the ones later drawn into S.
    """
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            seed = int(r["seed"])
            stream = int(r["stream"])
            # Fail loudly rather than silently drop: a forbidden row in this file is evidence
            # the file itself is wrong, not something this script should quietly route around.
            assert MIN_SEED <= seed <= MAX_SEED, (
                f"{path}:{line_idx}: seed {seed} outside allowed {MIN_SEED}..{MAX_SEED}"
            )
            assert MIN_STREAM <= stream <= MAX_STREAM, (
                f"{path}:{line_idx}: stream {stream} outside allowed {MIN_STREAM}..{MAX_STREAM}"
            )
            rows.append((line_idx, r))
    return rows


def sample_file(path, source_name, rng):
    """N_PER_FILE rows drawn from `path` without replacement, keeping each row's line_idx.

    `rng.sample` draws indices into the in-memory row list, not byte offsets -- fine here
    because `load_rows` already walked the whole file once to build that list.
    """
    all_rows = load_rows(path)
    n_total = len(all_rows)
    assert n_total >= N_PER_FILE, f"{path}: only {n_total} rows, need {N_PER_FILE}"
    chosen_positions = sorted(rng.sample(range(n_total), N_PER_FILE))
    out = []
    for pos in chosen_positions:
        line_idx, r = all_rows[pos]
        out.append({
            "source": source_name,
            "line_idx": line_idx,
            "seed": int(r["seed"]),
            "stream": int(r["stream"]),
            "k": int(r["k"]),
            "node": r["node"],
            "neighbor": r["neighbor"],
            "state_text": r["state_text"],
            "costs": [float(c) for c in r["costs"]],
        })
    return out, n_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-m", default="/tmp/ev28/agy/data/r1_m.jsonl.gz")
    ap.add_argument("--r1-f", default="/tmp/ev28/agy/data/r1_f.jsonl.gz")
    ap.add_argument("--out", default="/tmp/ev28/claude/offline/sample.json")
    ap.add_argument("--seed", type=int, default=SAMPLE_SEED)
    ap.add_argument("--n-per-file", type=int, default=N_PER_FILE)
    args = ap.parse_args()

    # One rng, drawn from in file order (r1_m then r1_f): a single shared stream keyed off the
    # one documented seed, rather than two independently-seeded rngs that would need their own
    # justification for why reusing the same seed twice is still "a fixed sample".
    rng = random.Random(args.seed)

    t0 = time.time()
    rows_m, n_total_m = sample_file(args.r1_m, "r1_m", rng)
    rows_f, n_total_f = sample_file(args.r1_f, "r1_f", rng)
    rows = rows_m + rows_f

    out = {
        "rng_seed": args.seed,
        "n_per_file": args.n_per_file,
        "files": {
            "r1_m": {"path": args.r1_m, "n_total": n_total_m, "n_sampled": len(rows_m)},
            "r1_f": {"path": args.r1_f, "n_total": n_total_f, "n_sampled": len(rows_f)},
        },
        "n_rows": len(rows),
        "rows": rows,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    dt = time.time() - t0
    print(f"Sampled {len(rows)} rows ({len(rows_m)} r1_m / {n_total_m} total, "
          f"{len(rows_f)} r1_f / {n_total_f} total) in {dt:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
