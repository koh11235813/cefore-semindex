"""evidence/33 pilot: run-to-run noise at a zero gap and at a 0.1 s gap, from wire33.py --pilot output.

    python3 -B pilot33.py <pilot wire_by_run.csv> > results/pilot33.out

Cells (u10, 100 kbps, dev seeds 71-80): s33u10t1p0k100 (1.0 s), s33u10r1p0k100 (the same 1.0 s
cell again; the scenario and jitter are identical, only runtime timing differs) and
s33u10t1p1k100 (1.1 s). For the replicate pair and for the 0.1 s pair it prints the SD over seeds
of the per-seed ok difference, the share of seeds whose n_ok is identical in both cells, and the
half-width of the seed-paired 95 % interval of the pooled difference. It never prints a mean
difference: the pilot measures noise only, and its result does not change the ev33 design or rule.
"""

import csv
import sys

import numpy as np

SEEDS = list(range(71, 81))
CELLS = {"t1p0": "s33u10t1p0k100", "r1p0": "s33u10r1p0k100", "t1p1": "s33u10t1p1k100"}
N_BOOT = 2000
# ev32 reference, u10 at 100 kbps, seeds 181-200: per-seed SD of the 1.0 - 1.5 s difference.
EV32_SD_0P5_GAP = {"D20": 0.118, "D30": 0.129}


def main(path: str) -> int:
    """Print the noise of the replicate pair and the 0.1 s pair for D20 and D30."""
    rows = {(r["stage"], int(r["seed"])): r for r in csv.DictReader(open(path, newline=""))}
    bad = [f"{s}/{sd}" for s in CELLS.values() for sd in SEEDS
           if (s, sd) not in rows or rows[(s, sd)].get("skip_reason")]
    if bad:
        sys.exit(f"pilot33: {len(bad)} pilot runs missing or skipped: {', '.join(bad)}")
    rng = np.random.default_rng(20261221)
    for dl in ("D20", "D30"):
        ok = {k: np.array([float(rows[(s, sd)][f"n_ok_{dl}"]) for sd in SEEDS]) for k, s in CELLS.items()}
        tg = {k: np.array([float(rows[(s, sd)][f"n_targets_{dl}"]) for sd in SEEDS]) for k, s in CELLS.items()}
        print(f"== {dl} (10 dev seeds; ev32 per-seed SD at a 0.5 s gap, u10 1.0 - 1.5 s: {EV32_SD_0P5_GAP[dl]})")
        for label, a, b in (("replicate (gap 0)", "r1p0", "t1p0"), ("0.1 s gap", "t1p1", "t1p0")):
            per_seed = ok[a] / tg[a] - ok[b] / tg[b]
            ties = float(np.mean(ok[a] == ok[b]))
            bs = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(SEEDS), len(SEEDS))
                bs.append(ok[a][i].sum() / tg[a][i].sum() - ok[b][i].sum() / tg[b][i].sum())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  {label}: per-seed SD {np.std(per_seed, ddof=1):.3f}, identical n_ok {ties:.2f},"
                  f" 95 % half-width {(hi - lo) / 2:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
