#!/usr/bin/env python3
"""Confirm the C4 pilot's training data (claude/data/distill_A4a.jsonl.gz) reproduces C3's own
held-out val seeds [15, 21, 40, 60] under train_lora.py's split_by_seed (--split-seed 20261204,
the default): distill_A4a.jsonl.gz is the exact same 149,426 rows (same per-seed row counts) as
C3's own --data (r0_m + r0_f + A2_la_labels), and split_by_seed's shuffle+greedy-accumulate only
depends on the sorted list of distinct seeds and each seed's row count, not on row content -- so
this is a direct re-derivation of train_lora.py's own `split_by_seed` (copied, not imported: it
is a private function of a file this script does not otherwise need to load torch/d1lora for).
"""
import gzip
import json
import random


def split_by_seed(seeds_per_row, val_frac, split_seed):
    by_seed = {}
    for s in seeds_per_row:
        by_seed.setdefault(s, []).append(s)
    seeds = sorted(by_seed)
    rng = random.Random(split_seed)
    rng.shuffle(seeds)
    target = sum(len(v) for v in by_seed.values()) * val_frac
    val_seeds, val_count = [], 0
    for s in seeds:
        if val_count >= target:
            break
        val_seeds.append(s)
        val_count += len(by_seed[s])
    return sorted(val_seeds), val_count


def main():
    path = "/tmp/ev28/claude/data/distill_A4a.jsonl.gz"
    seeds_per_row = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            seeds_per_row.append(int(r["seed"]))

    val_seeds, val_count = split_by_seed(seeds_per_row, 0.05, 20261204)
    print(f"n_rows={len(seeds_per_row)} val_seeds={val_seeds} val_count={val_count} "
          f"train_count={len(seeds_per_row) - val_count}")
    assert val_seeds == [15, 21, 40, 60], val_seeds
    print("OK: matches C3's held-out seeds [15, 21, 40, 60]")


if __name__ == "__main__":
    main()
