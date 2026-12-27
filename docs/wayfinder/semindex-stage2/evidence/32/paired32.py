"""evidence/32: the pre-declared knee test P1-P4, then seed-paired ok differences, from wire32.py's wire_by_run.csv.

    python3 paired32.py results/wire_by_run.csv > results/paired32.out

(Not for the preview: it has no 100 kbps cells, so P1-P4 cannot be judged and the script stops.
The preview is read from wire32.py's wire_by_stage.csv.)

Statistic (paired31.py's): d_ok of cells a and b is the pooled ok rate sum(n_ok)/sum(n_targets)
over the seeds of a minus that of b; its interval is the 2.5 and 97.5 percentiles of 2000
resamples of the seeds, the same resampled seeds for a and b. One default_rng(20261208) is drawn
in the printed order, P1 to P4 first, so the verdict's draws do not depend on which descriptive
comparisons exist (stage 2 and 3 may not have run).

Pre-declared (spec.md, fixed before any run on seeds 181-200), at 100 kbps and D = 20 s:
  P1  u10: d_ok(1.5 - 2.0), passes when the interval's lower end (2.5 %) is above 0
  P2  u10: d_ok(1.0 - 1.5), passes when the interval's upper end (97.5 %) is below 0.04
  P3  e10: as P1;  P4  e10: as P2
"1.5 s remains the knee" only when all four pass. P1-P4 need every seed in all six cells; the
script stops instead of judging on fewer. Everything after them is descriptive.
"""

import argparse
import csv
import sys

import numpy as np

N_BOOT = 2000
DELTA = 0.04
KNEE = [
    ("P1", "s32u10t1p5k100", "s32u10t2p0k100", "lo>0"),
    ("P2", "s32u10t1p0k100", "s32u10t1p5k100", f"hi<{DELTA:g}"),
    ("P3", "s32e10t1p5k100", "s32e10t2p0k100", "lo>0"),
    ("P4", "s32e10t1p0k100", "s32e10t1p5k100", f"hi<{DELTA:g}"),
]
PERIOD_PAIRS = [("1p5", "2p0"), ("1p0", "1p5"), ("2p0", "3p0"), ("1p0", "2p0")]
CELLS = [(fam, bw) for fam in ("u10", "e10", "g10") for bw in ("k010", "k030", "k100")] + [("e20", "k100")]
FAMILY_PAIRS = [("e10", "u10"), ("g10", "u10"), ("g10", "e10")]
DS = ["D20", "D30"]


def parse_seeds(text: str) -> list[int]:
    """Seeds as "a-b" or "a,b,c-d"."""
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def boot(rng, oa, ta, ob, tb):
    """Point difference of pooled ok rates and its seed-resampled 2.5 / 97.5 percentile interval."""
    d = oa.sum() / ta.sum() - ob.sum() / tb.sum()
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(oa), len(oa))
        bs.append(oa[i].sum() / ta[i].sum() - ob[i].sum() / tb[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d, lo, hi


def columns(R, seeds, stage, d):
    """(n_ok, n_targets) arrays of one stage over seeds, or None when a seed has no scored row."""
    rows = [R.get((stage, s)) for s in seeds]
    if any(r is None or r.get(f"n_ok_{d}") in (None, "") for r in rows):
        return None
    return np.array([int(r[f"n_ok_{d}"]) for r in rows]), np.array([int(r[f"n_targets_{d}"]) for r in rows])


def wire_per_h0(R, seeds, stage):
    """Pooled wire tx bytes per h0 record of one stage, or None when a seed lacks wire bytes."""
    rows = [R.get((stage, s)) for s in seeds]
    if any(r is None or r.get("wire_tx_bytes") in (None, "") for r in rows):
        return None
    return sum(float(r["wire_tx_bytes"]) for r in rows) / sum(float(r["n_h0_created_window"]) for r in rows)


def compare(rng, R, seeds, a, b, d):
    """One comparison line's numbers, or None when either cell misses a seed (no rng draw then)."""
    ca, cb = columns(R, seeds, a, d), columns(R, seeds, b, d)
    if ca is None or cb is None:
        return None
    return boot(rng, ca[0], ca[1], cb[0], cb[1])


def knee(rng, R, seeds) -> bool:
    """Print P1-P4 and the verdict; stop the script when any of the six cells misses a seed."""
    passed = []
    for name, a, b, rule in KNEE:
        res = compare(rng, R, seeds, a, b, "D20")
        if res is None:
            sys.exit(f"paired32: {name} needs every seed of {a} and {b}; not judging")
        d, lo, hi = res
        ok = lo > 0 if rule == "lo>0" else hi < DELTA
        passed.append(ok)
        print(f"{name} k100 D20 {a}-{b}: d_ok={d:+.4f} [{lo:+.4f},{hi:+.4f}]  rule {rule}: {'pass' if ok else 'FAIL'}")
    print(f"verdict: 1.5 s {'remains' if all(passed) else 'is not shown to remain'} the knee (P1-P4 {sum(passed)}/4 pass)")
    return all(passed)


def descriptive(rng, R, seeds):
    """Print every period pair within each (family, bandwidth) cell and every family pair, with d_wire."""
    print("\n# descriptive: period pairs within (family, bandwidth)")
    for fam, bw in CELLS:
        for D in DS:
            for pa, pb in PERIOD_PAIRS:
                a, b = f"s32{fam}t{pa}{bw}", f"s32{fam}t{pb}{bw}"
                line(rng, R, seeds, a, b, D)
    print("\n# descriptive: family pairs at the same (bandwidth, period); e20 against e10 at 100 kbps")
    periods = ("1p0", "1p5", "2p0", "3p0")
    pairs = [(f"s32{fa}t{p}{bw}", f"s32{fb}t{p}{bw}") for fa, fb in FAMILY_PAIRS for bw in ("k010", "k030", "k100") for p in periods]
    pairs += [(f"s32e20t{p}k100", f"s32e10t{p}k100") for p in periods]
    for a, b in pairs:
        for D in DS:
            line(rng, R, seeds, a, b, D)


def line(rng, R, seeds, a, b, D):
    """Print one comparison, or that it is missing."""
    res = compare(rng, R, seeds, a, b, D)
    if res is None:
        print(f"{D} {a}-{b}: missing seeds")
        return
    d, lo, hi = res
    wa, wb = wire_per_h0(R, seeds, a), wire_per_h0(R, seeds, b)
    wd = "n/a" if wa is None or wb is None else f"{wa - wb:+.0f} B/h0"
    print(f"{D} {a}-{b}: d_ok={d:+.3f} [{lo:+.3f},{hi:+.3f}]  d_wire={wd}")


def main():
    """Entry point: read wire_by_run.csv and print P1-P4, the verdict, then the descriptive comparisons."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wire_by_run")
    ap.add_argument("--seeds", default="181-200", help='seeds paired over (default "181-200")')
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    with open(args.wire_by_run, newline="") as f:
        R = {(r["stage"], int(r["seed"])): r for r in csv.DictReader(f)}
    rng = np.random.default_rng(20261208)
    knee(rng, R, seeds)
    descriptive(rng, R, seeds)


if __name__ == "__main__":
    main()
