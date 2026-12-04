#!/usr/bin/env python3
"""Build a <=200-row, seeds<=2 subset of r0_m.jsonl.gz for the softce/warmup tiny check
(ticket 28 train_lora.py change). No GPU, no flock needed -- this only filters JSON lines."""
import gzip
import json
import sys

SRC = "/tmp/ev28/claude/data/r0_m.jsonl.gz"
DST = "/tmp/ev28/claude/data/tiny_r0_m.jsonl.gz"
MAX_ROWS = 200
MAX_SEED = 2

n = 0
with gzip.open(SRC, "rt", encoding="utf-8") as fin, gzip.open(DST, "wt", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if int(obj["seed"]) > MAX_SEED:
            continue
        fout.write(line + "\n")
        n += 1
        if n >= MAX_ROWS:
            break

print(f"wrote {n} rows (seeds<={MAX_SEED}) to {DST}", file=sys.stderr)
