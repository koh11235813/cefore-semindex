"""evidence/38: the per-seed counts behind evidence/34's rates, as CSV on stdout.

    python3 -B seedcounts38.py --store <evidence/34's merged store> \\
        --records <its p 0.2 records.csv> <its p 0 records.csv> > results/seedcounts.csv

--seeds FIRST-LAST counts another range of seeds the same way.

The counting is evidence/34's own (ana34.count), so every record is scored exactly as it was
there. Only the store holds the runs, so the counts are written out once, and every difference
between outage conditions can then be recomputed from this CSV alone, on any machine.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "34"))
import ana34  # noqa: E402  evidence/34's counting, unchanged

# The counts ana34.count keeps per seed: n is the targets, left5 and got5 make its got5 rate.
COUNTS = ("n", "found", "ok", "unreached", "path_up", "no_path", "left5", "got5")


def main():
    """Write one row per cell and seed, for every cell the records reach."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--seeds", default="241-260", help="FIRST-LAST, the seeds to count")
    a = ap.parse_args()
    first, last = map(int, a.seeds.split("-"))
    # ana34.count keeps one per-seed array over its module-level SEEDS, read when it is called.
    ana34.SEEDS = list(range(first, last + 1))
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["family", "arm", "kbit", "deadline_s", "seed", *COUNTS])
    for (fam, arm, kbit, D), c in sorted(ana34.count(a.store, a.records).items()):
        for i, seed in enumerate(ana34.SEEDS):
            w.writerow([fam, arm, kbit, D, seed, *(int(c[k][i]) for k in COUNTS)])


if __name__ == "__main__":
    main()
