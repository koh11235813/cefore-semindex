#!/usr/bin/env python3
"""Independent check of distill_teacher.py's alignment and A4a-logit computation: A4a's own
internal validation split (agy/A4_train_eval.py: seeds 61-70 of la_features.npz, held out from
A4a's own training) reported an ensemble regret of 245.638 ms over 21,434 rows (agy/A4.md
section 4, the A4a row's "Internal Val Regret" column). `teacher_p`'s argmax on the identical
seeds-61-70 slice of claude/data/distill_A4a.jsonl.gz is, by construction, the same decision
A4a's own `ens_pred = ens_logits.argmax(axis=1)` made (softmax is monotonic, so argmax(teacher_p)
== argmax(ens_logits) always) -- so this script's regret on that slice should reproduce
245.638 ms exactly, without touching A4a.npz or la_features.npz at all. A mismatch here would
mean distill_teacher.py's alignment (row -> npz index -> A4a logit) is wrong somewhere upstream
of what claude/recheck_bugfix.py and the inline alignment asserts in distill_teacher.py itself
already check.
"""
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, "/tmp/ev28/claude")
import offline_score as OS

rows = []
with gzip.open("/tmp/ev28/claude/data/distill_A4a.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        if 61 <= int(r["seed"]) <= 70:
            rows.append(r)

print(f"n_rows (seeds 61-70) = {len(rows)}  (A4.md A4a row: 21,434)")

costs = np.array([r["costs"] for r in rows], dtype=np.float64)
teacher_p = np.array([r["teacher_p"] for r in rows], dtype=np.float64)

chosen = np.empty(len(rows), dtype=np.int64)
for i, p in enumerate(teacher_p):
    chosen[i], _tied = OS.pick(p.tolist())

row_min = costs.min(axis=1)
regret = costs[np.arange(len(rows)), chosen] - row_min
print(f"teacher-argmax regret (seeds 61-70) = {regret.mean():.3f} ms "
      f"(A4.md A4a row: Internal Val Regret 245.638 ms)")
assert abs(regret.mean() - 245.638) < 1.0, regret.mean()
print("OK: within 1 ms of A4a's own reported internal val regret.")
