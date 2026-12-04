#!/usr/bin/env python3
"""Recheck for offline_score.py's 2026-12-04 R_const bug fix: calls the *deployed* (fixed)
`summarize()` directly (not a reimplementation of the formula) against the already-saved
sample.json + a4a.rows.npz/d1_A3.rows.npz from the original (buggy) chain run, and asserts the
result matches offline_rule.md's own Result table (R_const=288.2, h(d1_A3)=0.73) -- CPU only,
no GPU, no re-scoring of any model.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/tmp/ev28/claude")
import offline_score as OS  # the deployed, fixed file -- not a reimplementation

sample = json.load(open("/tmp/ev28/claude/offline/sample.json"))
rows = sample["rows"]
assert len(rows) == 4000

a4a_json = json.load(open("/tmp/ev28/claude/offline/a4a.json"))
a3_json = json.load(open("/tmp/ev28/claude/offline/d1_A3.json"))
a4a_rows = np.load("/tmp/ev28/claude/offline/a4a.rows.npz")
a3_rows = np.load("/tmp/ev28/claude/offline/d1_A3.rows.npz")

a4a_summary = OS.summarize(rows, a4a_rows["chosen"], a4a_rows["probs"], a4a_rows["tied"],
                           a4a_rows["chosen"])
a3_summary = OS.summarize(rows, a3_rows["chosen"], a3_rows["probs"], a3_rows["tied"],
                          a4a_rows["chosen"])

print("a4a: R=%.4f R_const=%.4f (old JSON R_const=%.4f)" %
      (a4a_summary["R"], a4a_summary["R_const"], a4a_json["R_const"]))
print("d1_A3: R=%.4f R_const=%.4f agreement_with_a4a=%.4f (old JSON R_const=%.4f, "
      "agreement=%.4f)" %
      (a3_summary["R"], a3_summary["R_const"], a3_summary["agreement_with_a4a"],
       a3_json["R_const"], a3_json["agreement_with_a4a"]))

R_const = a3_summary["R_const"]
h_a3 = (R_const - a3_summary["R"]) / (R_const - a4a_summary["R"])
print("h(d1_A3) = %.4f  (offline_rule.md Result table: R_const=288.2, h=0.73)" % h_a3)

assert abs(R_const - 288.21274912949747) < 1e-6, R_const
assert abs(h_a3 - 0.7324210270998791) < 1e-6, h_a3
print("OK: matches offline_rule.md's Result table exactly.")
