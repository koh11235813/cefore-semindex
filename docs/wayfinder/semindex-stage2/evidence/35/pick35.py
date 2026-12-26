"""Name the chunk window the sweep must use, by spec.md's rule: the one whose pilot runs brought the
most bodies in within 20 s, over both arms, both sizes and both seeds; a tie goes to the smaller.

    python3 -B pick35.py <dir>/records.csv      (../29/query_ana.py's, over the 12 window stages)
"""

import csv
import re
import sys
from collections import Counter

DEADLINE_S = 20

ok, cells = Counter(), set()
for r in csv.DictReader(open(sys.argv[1])):
    arm, window, size = re.match(r"s35(..)w(\d)b(\d{6})$", r["stage"]).groups()
    cells.add((arm, window, size, r["seed"]))
    if r["match"].lower() != "true" or float(r["created_s"]) > 130 - DEADLINE_S:
        continue
    ok[window] += bool(r["fetched_latency_s"]) and float(r["fetched_latency_s"]) <= DEADLINE_S
if len(cells) != 24:
    sys.exit(f"pick35: {len(cells)} runs, not the pilot's 24")
print("bodies within 20 s by window:", {w: ok[w] for w in "148"})
print("WINDOW=" + max("148", key=lambda w: (ok[w], -int(w))))
