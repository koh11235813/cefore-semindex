"""evidence/31: seed-paired bootstrap of ok differences between fixed periods, from wire31.py's wire_by_run.csv.

    python3 paired31.py results/wire_by_run.csv > results/paired31.out
    python3 paired31.py results/wire_by_run.csv --ev30-runs ../30/results/runs.csv --anchors > results/anchors31.out

Default mode: for each bandwidth, deadline and period pair (a, b), d_ok is the ratio of sums
sum(n_ok)/sum(n_targets) of a minus that of b over seeds 161-180, and its interval is the 2.5/97.5
percentile of 2000 resamples of the 20 seeds (the same resampled seeds for a and b),
default_rng(20261208), one generator drawn in the printed order. d_wire is the pooled wire tx bytes
per h0 record of a minus b, without an interval.

--anchors mode: the same statistic for the rerun anchors against evidence/30's runs.csv
(s31b2p0 - s30b2p0, s31b3p695 - s29b3p695), with a fresh default_rng(20261208).
"""

import argparse
import csv

import numpy as np

SEEDS = list(range(161, 181))
PAIRS = [("s31b1p5", "s31b2p0"), ("s31b1p0", "s31b1p5"), ("s31b0p5", "s31b1p0"), ("s31b0p5", "s31b2p0"), ("s31b1p0", "s31b2p0")]
ANCHORS = [("s31b2p0", "s30b2p0"), ("s31b3p695", "s29b3p695")]
BWS = ["nobw", "bw0p1"]
DS = ["D20", "D30"]
N_BOOT = 2000


def boot(rng, oa, ta, ob, tb):
    """Point difference of pooled ok rates and its seed-resampled 95 % percentile interval."""
    d = oa.sum() / ta.sum() - ob.sum() / tb.sum()
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(SEEDS), len(SEEDS))
        bs.append(oa[i].sum() / ta[i].sum() - ob[i].sum() / tb[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d, lo, hi


def periods(R):
    """Print d_ok with its interval and d_wire for every period pair, bandwidth and deadline."""
    rng = np.random.default_rng(20261208)

    def arr(st, k):
        """One column of one stage over SEEDS, as floats."""
        return np.array([float(R[(st, s)][k]) for s in SEEDS])

    for bw in BWS:
        for D in DS:
            for a, b in PAIRS:
                A, B = f"{a}_{bw}", f"{b}_{bw}"
                d, lo, hi = boot(rng, arr(A, f"n_ok_{D}"), arr(A, f"n_targets_{D}"), arr(B, f"n_ok_{D}"), arr(B, f"n_targets_{D}"))
                wd = arr(A, "wire_tx_bytes").sum() / arr(A, "n_h0_created_window").sum() - arr(B, "wire_tx_bytes").sum() / arr(B, "n_h0_created_window").sum()
                print(f"{bw:5s} {D} {a}-{b}: d_ok={d:+.3f} [{lo:+.3f},{hi:+.3f}]  d_wire={wd:+.0f} B/h0")


def anchors(R, ev30_runs):
    """Print d_ok of the rerun anchors against the same stages in evidence/30's runs.csv."""
    E = {}
    for r in csv.DictReader(open(ev30_runs, newline="")):
        E[(r["stage"], int(r["seed"]), f"D{float(r['deadline_s']):g}")] = (int(r["n_ok"]), int(r["n_targets"]))
    rng = np.random.default_rng(20261208)
    for new, old in ANCHORS:
        for bw in BWS:
            for D in DS:
                A, B = f"{new}_{bw}", f"{old}_{bw}"
                oa = np.array([int(R[(A, s)][f"n_ok_{D}"]) for s in SEEDS])
                ta = np.array([int(R[(A, s)][f"n_targets_{D}"]) for s in SEEDS])
                ob = np.array([E[(B, s, D)][0] for s in SEEDS])
                tb = np.array([E[(B, s, D)][1] for s in SEEDS])
                d, lo, hi = boot(rng, oa, ta, ob, tb)
                same = int(((oa == ob) & (ta == tb)).sum())
                print(f"{bw:5s} {D} {new}-{old}: d_ok={d:+.3f} [{lo:+.3f},{hi:+.3f}]  "
                      f"ok {oa.sum() / ta.sum():.3f} vs {ob.sum() / tb.sum():.3f}  seeds with equal n_ok/n_targets {same}/20")


def main():
    """Entry point: read wire_by_run.csv and print one of the two comparisons."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wire_by_run")
    ap.add_argument("--anchors", action="store_true", help="compare the rerun anchors with evidence/30's runs.csv instead")
    ap.add_argument("--ev30-runs", help="evidence/30/results/runs.csv (needed with --anchors)")
    args = ap.parse_args()
    R = {(r["stage"], int(r["seed"])): r for r in csv.DictReader(open(args.wire_by_run, newline=""))}
    if args.anchors:
        if not args.ev30_runs:
            ap.error("--anchors needs --ev30-runs")
        anchors(R, args.ev30_runs)
    else:
        periods(R)


if __name__ == "__main__":
    main()
