#!/usr/bin/env python3
"""Build the C4 pilot smoke's training subset: up to `--per-seed` rows from each of `--seeds`,
streamed out of `claude/data/distill_A4a.jsonl.gz` (the teacher-labeled rows `distill_teacher.py`
wrote). The task's own smoke scope ("20 optimizer steps ... on a few hundred rows") needs at
least two distinct seeds present -- `train_lora.py`'s `split_by_seed` holds out whole seeds, not
rows, so a one-seed subset would hold out either all of it or none of it and leave the other half
of the split empty -- so this script picks a handful of specific seeds and caps each one's row
count, rather than taking a prefix of the file (which would, for this file's own row order,
mostly land inside a single early seed's trajectory; see module docstring of distill_teacher.py
for that file's own block/row ordering).
"""
from __future__ import annotations

import argparse
import gzip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/tmp/ev28/claude/data/distill_A4a.jsonl.gz")
    ap.add_argument("--out", default="/tmp/ev28/claude/data/C4p_smoke.jsonl.gz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--per-seed", type=int, default=100)
    args = ap.parse_args()

    remaining = {s: args.per_seed for s in args.seeds}
    counts = {s: 0 for s in args.seeds}
    with gzip.open(args.inp, "rt", encoding="utf-8") as in_fh, \
         gzip.open(args.out, "wt", encoding="utf-8") as out_fh:
        for line in in_fh:
            if not any(remaining.values()):
                break
            # Cheap pre-parse: pull just the seed field out of the raw line before paying for a
            # full json.loads on rows this script is going to skip anyway -- the file is 21 MiB
            # and most lines belong to seeds this script does not want.
            seed_marker = f'"seed": '
            idx = line.find(seed_marker)
            if idx < 0:
                continue
            start = idx + len(seed_marker)
            end = line.find(",", start)
            seed = int(line[start:end])
            if remaining.get(seed, 0) <= 0:
                continue
            out_fh.write(line)
            remaining[seed] -= 1
            counts[seed] += 1

    total = sum(counts.values())
    short = {s: n for s, n in remaining.items() if n > 0}
    if short:
        raise RuntimeError(f"ran out of input before filling every seed's quota: "
                           f"still need {short} more rows per seed -- {args.inp} does not have "
                           f"--per-seed {args.per_seed} rows for every seed in {args.seeds}")
    print(f"wrote {total} rows -> {args.out} (per-seed counts: {counts})")


if __name__ == "__main__":
    main()
