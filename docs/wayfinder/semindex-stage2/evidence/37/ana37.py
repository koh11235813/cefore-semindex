"""evidence/37: the diff-sync arms against their untouched run, beside evidence/34's arms on the same
machine and seeds, and spec.md's verdicts X1 and X2.

    python3 -B ana37.py --src e37 /home/lab_shared/ev37-runs <dir>/e37/records.csv \\
        --src prio /home/lab_shared/ev34-prio <dir>/prio/records.csv \\
        --src main <evidence/34's merged store> <its p 0.2 records.csv> \\
        --share-dir /home/lab_shared/ev37-runs/_share --out results

Each --src is a label, the store its runs are in, and query_ana.py's records.csv over that store.
Only the 100 kbps u10 cells are read. Intervals are seed bootstraps with evidence/34's draws
(two-sided 95 %), so every difference is paired by seed.
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "34"))
import ana34  # noqa: E402  evidence/34's counting, so a record is scored here exactly as it was there
from stalls34 import stalled  # noqa: E402

KEYS = ana34.KEYS
MARGIN = ana34.DISC_MARGIN
SEEDS = list(range(241, 261))
# evidence/34's main dn ran on this machine for these seeds only; the other ten ran on hpc-debian.
REPEAT_SEEDS = list(range(241, 251))
# (pair label, x, y, seeds): x - y. The first two are the verdicts; the rest are spec.md's descriptions.
PAIRS = (
    ("ds-dn", ("e37", "ds"), ("e37", "dn"), SEEDS),
    ("de-dn", ("e37", "de"), ("e37", "dn"), SEEDS),
    ("ds-de", ("e37", "ds"), ("e37", "de"), SEEDS),
    ("ds-fs", ("e37", "ds"), ("prio", "fs"), SEEDS),
    ("de-fe", ("e37", "de"), ("prio", "fe"), SEEDS),
    ("dn-fn", ("e37", "dn"), ("prio", "fn"), SEEDS),
    ("dn-dn34", ("e37", "dn"), ("main", "dn"), REPEAT_SEEDS),
)


def draws(n):
    """evidence/34's seed resamples for n seeds: the same generator and seed as its ana34.py."""
    return np.random.default_rng(20261225).integers(0, n, size=(2000, n))


def cells(sources):
    """{(label, arm, D): per-seed counts over SEEDS} for every source's 100 kbps u10 cells."""
    out = {}
    for label, store, records in sources:
        for (fam, arm, kbit, D), c in ana34.count(store, [records]).items():
            if fam == "u10" and kbit == 100:
                out[label, arm, D] = c
    return out


def rates(c, seeds):
    """{quantity: (point, resamples)} of one cell over `seeds`, a run of consecutive SEEDS."""
    sl = slice(SEEDS.index(seeds[0]), SEEDS.index(seeds[-1]) + 1)
    idx = draws(len(seeds))

    def r(a, b):
        a, b = a[sl], b[sl]
        return a.sum() / max(b.sum(), 1), a[idx].sum(1) / np.maximum(b[idx].sum(1), 1)

    return {k: r(c[k], c["n"]) for k in KEYS}


def diff(C, x, y, q, D, seeds):
    """x - y of quantity q at deadline D: point and 95 % interval, paired by seed."""
    (px, bx), (py, by) = rates(C[(*x, D)], seeds)[q], rates(C[(*y, D)], seeds)[q]
    return (px - py, *ana34.interval(bx - by))


def verdicts(C):
    """spec.md's X1 and X2 for ds and de against dn, at D = 20 s."""
    out = []
    for arm in ("ds", "de"):
        ok, unr, found = (
            diff(C, ("e37", arm), ("e37", "dn"), q, 20, SEEDS)
            for q in ("ok", "unreached", "found")
        )
        x1 = "up" if ok[1] > 0 and unr[2] < 0 else "down" if ok[2] < 0 else "not shown"
        x2 = (
            "kept"
            if found[1] > -MARGIN
            else "lost"
            if found[2] < -MARGIN
            else "undecided"
        )
        out += [
            f"X1 {arm}-dn in-deadline retrieval: {x1} (ok {ok[0]:+.3f} [{ok[1]:+.3f}, {ok[2]:+.3f}],"
            f" unreached {unr[0]:+.3f} [{unr[1]:+.3f}, {unr[2]:+.3f}])",
            f"X2 {arm}-dn discovery: {x2} ({found[0]:+.3f} [{found[1]:+.3f}, {found[2]:+.3f}], margin {MARGIN})",
        ]
    return out


def coverage(C):
    """One line per cell whose runs do not cover every seed it should: a missing or refused run."""
    out = []
    for (label, arm, D), c in sorted(C.items()):
        seeds = REPEAT_SEEDS if label == "main" and arm == "dn" else SEEDS
        missing = [s for s in seeds if c["n"][SEEDS.index(s)] == 0]
        if missing and D == 20:
            out.append(f"WARNING {label} {arm}: no targets for seeds {missing}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "STORE", "RECORDS"),
    )
    ap.add_argument("--share-dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.share_dir and (bad := stalled(a.share_dir)):
        # spec.md: such a run is moved away and redone, whatever it scored.
        ap.error(f"runs with a stall must be redone first: {bad}")
    C = cells(a.src)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "source",
                "arm",
                "seeds",
                "deadline_s",
                "n_targets",
                "quantity",
                "rate",
                "lo",
                "hi",
            ]
        )
        for (label, arm, D), c in sorted(C.items()):
            seeds = REPEAT_SEEDS if label == "main" and arm == "dn" else SEEDS
            n = int(c["n"][SEEDS.index(seeds[0]) : SEEDS.index(seeds[-1]) + 1].sum())
            for q, (pt, b) in rates(c, seeds).items():
                span = f"{seeds[0]}-{seeds[-1]}"
                w.writerow(
                    [
                        label,
                        arm,
                        span,
                        D,
                        n,
                        q,
                        *(f"{v:.4f}" for v in (pt, *ana34.interval(b))),
                    ]
                )
            if label == "main" and arm == "dn":
                # The reference row of the table uses evidence/34's dn on all 20 seeds, two machines.
                for q, (pt, b) in rates(c, SEEDS).items():
                    w.writerow(
                        [
                            label,
                            arm,
                            "241-260",
                            D,
                            int(c["n"].sum()),
                            q,
                            *(f"{v:.4f}" for v in (pt, *ana34.interval(b))),
                        ]
                    )
    with open(f"{a.out}/pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "seeds", "deadline_s", "quantity", "diff", "lo", "hi"])
        for name, x, y, seeds in PAIRS:
            for D in (20, 30):
                if (*x, D) in C and (*y, D) in C:
                    for q in KEYS:
                        w.writerow(
                            [
                                name,
                                f"{seeds[0]}-{seeds[-1]}",
                                D,
                                q,
                                *(f"{v:+.4f}" for v in diff(C, x, y, q, D, seeds)),
                            ]
                        )
    for line in (
        coverage(C)
        + verdicts(C)
        + (ana34.share_check(a.share_dir) if a.share_dir else [])
    ):
        print(line)


if __name__ == "__main__":
    main()
