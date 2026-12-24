"""List the runs during which the machine stood still, from share_watch.sh's sample times.

    python3 -B stalls34.py SHARE_DIR [...]        prints "<file> <gap s>" per stalled run; exit 1 if any

2026-12-25: a virtual machine froze for up to 27 s while its disk hung. evalvalid catches a late link
event, but one run with an 8.7 s hole still counted as valid. The limit is one chunk Interest
lifetime: a longer hole can expire a fetch that the network would have delivered.
"""

import os
import sys

MAX_GAP_S = 2.0


def longest_gap(path):
    """Longest time between two counter samples; inf when there are fewer than two."""
    with open(path) as f:
        ts = sorted(
            float(c[0]) for c in (line.split("\t") for line in f) if c[1] == "tc"
        )
    return max((b - a for a, b in zip(ts, ts[1:])), default=float("inf"))


def stalled(share_dir):
    """{file name: longest gap} of the runs over MAX_GAP_S."""
    gaps = {
        f: longest_gap(f"{share_dir}/{f}")
        for f in sorted(os.listdir(share_dir))
        if f.endswith(".tsv")
    }
    return {f: g for f, g in gaps.items() if g > MAX_GAP_S}


if __name__ == "__main__":
    bad = {f"{d}/{f}": g for d in sys.argv[1:] for f, g in stalled(d).items()}
    for f, g in bad.items():
        print(f, f"{g:.1f}")
    sys.exit(bool(bad))
