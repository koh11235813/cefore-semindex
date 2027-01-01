"""evidence/38: whether the squeeze of the body and the share's effect differ between outage conditions.

    python3 -B contrast38.py results/seedcounts.csv --check ../34/results --out results

Reads seedcounts38.py's per-seed counts of evidence/34's cells. It first recomputes evidence/34's
rates and arm differences and stops unless every one equals the value written in ../34/results
(both machines, then each machine alone) to the 4 decimals there. Then it writes contrasts.csv
and prints spec.md's readings. Every interval is a seed bootstrap with evidence/34's draws,
shared by every cell, so a difference between two conditions is paired by seed as well.
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

SEEDS = list(range(241, 261))
# evidence/34 ran seeds 241-250 on mininet-debian and 251-260 on hpc-debian, each seed on one machine.
SPANS = {"241-260": SEEDS, "241-250": SEEDS[:10], "251-260": SEEDS[10:]}
# Where evidence/34 wrote each span's results, under its results directory.
WRITTEN = {"241-260": "", "241-250": "mininet/", "251-260": "hpc/"}
KBIT = 100
CONDS = ("p00", "u10", "e10", "g10")
# spec.md's six pairs: each outage shape against no outage, then the shapes against each other.
PAIRS = (
    ("u10", "p00"),
    ("e10", "p00"),
    ("g10", "p00"),
    ("e10", "u10"),
    ("g10", "u10"),
    ("g10", "e10"),
)
ARMS = (("fn", "dn"), ("fs", "fn"), ("fs", "dn"))
# spec.md's two contrasts that get a reading: the squeeze and the share's effect.
PRIMARY = (("squeeze", ("fn", "dn"), "unreached"), ("share effect", ("fs", "fn"), "ok"))
# Each quantity as (numerator, denominator) among the counts. miss_of_found is spec.md's share
# of the names found whose body still missed the deadline; the rest are evidence/34's.
RATIO = {
    "ok": ("ok", "n"),
    "found": ("found", "n"),
    "unreached": ("unreached", "n"),
    "path_up": ("path_up", "n"),
    "no_path": ("no_path", "n"),
    "got5": ("got5", "left5"),
    "miss_of_found": ("unreached", "found"),
}
# Percent cut from each end. 2.5 is written out rather than derived from 0.95 because
# (1 - 0.95) / 2 * 100 is not exactly 2.5 in floating point, and evidence/34 cut exactly 2.5.
TAIL = 2.5
TAIL_ADJUSTED = TAIL / len(
    PAIRS
)  # spec.md: Bonferroni over the six pairs of one contrast


def draws(n):
    """evidence/34's seed resamples for n seeds: what its ana34.draws() gives with n seeds."""
    return np.random.default_rng(20261225).integers(0, n, size=(2000, n))


def load(path):
    """{(family, arm, kbit, D): {count: per-seed array over SEEDS}} from seedcounts.csv."""
    cells = defaultdict(lambda: defaultdict(lambda: np.zeros(len(SEEDS))))
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (
                r.pop("family"),
                r.pop("arm"),
                int(r.pop("kbit")),
                int(r.pop("deadline_s")),
            )
            i = SEEDS.index(int(r.pop("seed")))
            for k, v in r.items():
                cells[key][k][i] = int(v)
    # A plain dict, so that asking for a cell the counts lack fails instead of reading zeros.
    return dict(cells)


def span(seeds):
    """The slice of a per-seed array that holds a run of consecutive SEEDS."""
    return slice(SEEDS.index(seeds[0]), SEEDS.index(seeds[-1]) + 1)


def rate(c, q, seeds):
    """(point, resamples) of quantity q in one cell over a run of consecutive seeds."""
    a, b = (c[k][span(seeds)] for k in RATIO[q])
    idx = draws(len(seeds))
    return a.sum() / max(b.sum(), 1), a[idx].sum(1) / np.maximum(b[idx].sum(1), 1)


def interval(b, tail=TAIL):
    """Two-sided percentile interval of resamples b, with tail percent cut from each end."""
    return tuple(np.percentile(b, [tail, 100 - tail]))


def diff(cells, fam, arms, q, D, seeds, kbit=KBIT):
    """(point, resamples) of arms[0] - arms[1] within one outage condition."""
    (px, bx), (py, by) = (rate(cells[fam, arm, kbit, D], q, seeds) for arm in arms)
    return px - py, bx - by


def did(cells, pair, arms, q, D, seeds):
    """(point, resamples) of that arm difference in condition pair[0] minus the one in pair[1]."""
    (p0, b0), (p1, b1) = (diff(cells, fam, arms, q, D, seeds) for fam in pair)
    return p0 - p1, b0 - b1


def reading(lo, hi):
    """spec.md's word for one interval: the side of 0 it lies on, if it lies on one."""
    return "larger" if lo > 0 else "smaller" if hi < 0 else "not shown"


def check(cells, ev34):
    """(rows compared, mismatches) of the recomputed rates and arm differences against evidence/34's files."""
    compared, bad = 0, []
    for name, sub in WRITTEN.items():
        seeds = SPANS[name]
        with open(f"{ev34}/{sub}cells.csv") as f:
            for r in csv.DictReader(f):
                key = (r["family"], r["arm"], int(r["kbit"]), int(r["deadline_s"]))
                compared += 1
                if key not in cells:
                    bad.append(f"{sub}cells.csv {key}: no counts")
                    continue
                pt, b = rate(cells[key], r["quantity"], seeds)
                n = int(cells[key]["n"][span(seeds)].sum())
                got = [str(n), *(f"{v:.4f}" for v in (pt, *interval(b)))]
                want = [r["n_targets"], r["rate"], r["lo"], r["hi"]]
                if got != want:
                    bad.append(f"{sub}cells.csv {key} {r['quantity']}: {got} != {want}")
        with open(f"{ev34}/{sub}pairs.csv") as f:
            for r in csv.DictReader(f):
                fam, kbit, D = r["family"], int(r["kbit"]), int(r["deadline_s"])
                arms = tuple(r["pair"].split("-"))
                key = (fam, kbit, D, r["pair"])
                compared += 1
                if any((fam, arm, kbit, D) not in cells for arm in arms):
                    bad.append(f"{sub}pairs.csv {key}: no counts")
                    continue
                pt, b = diff(cells, fam, arms, r["quantity"], D, seeds, kbit)
                got = [f"{v:+.4f}" for v in (pt, *interval(b))]
                want = [r["diff"], r["lo"], r["hi"]]
                if got != want:
                    bad.append(f"{sub}pairs.csv {key} {r['quantity']}: {got} != {want}")
    return compared, bad


def rows(cells):
    """contrasts.csv: each arm difference in each condition, then in each pair of conditions."""
    # 2027-01-01 fix: the Bonferroni bounds were written on every pair row, but spec.md corrects only
    # the pairs of S and R at D = 20 s over all 20 seeds; a bound elsewhere invited a reading it rules out.
    corrected = {(arms, q) for _, arms, q in PRIMARY}
    out = []
    for name, seeds in SPANS.items():
        for D in (20, 30):
            for q in RATIO:
                for arms in ARMS:
                    label = "-".join(arms)
                    for fam in CONDS:
                        pt, b = diff(cells, fam, arms, q, D, seeds)
                        out.append(
                            [name, D, q, label, fam, pt, *interval(b), None, None]
                        )
                    primary = seeds == SEEDS and D == 20 and (arms, q) in corrected
                    for pair in PAIRS:
                        pt, b = did(cells, pair, arms, q, D, seeds)
                        adjusted = (
                            interval(b, TAIL_ADJUSTED) if primary else (None, None)
                        )
                        out.append(
                            [
                                name,
                                D,
                                q,
                                label,
                                "-".join(pair),
                                pt,
                                *interval(b),
                                *adjusted,
                            ]
                        )
    return out


def answer(name, words):
    """spec.md's two answer lines for one contrast, from the words of its six pairs."""
    against_none = [
        f"{p[0]} {w}" for p, w in words.items() if p[1] == "p00" and w != "not shown"
    ]
    shapes = [
        f"{p[0]}-{p[1]} {w}"
        for p, w in words.items()
        if p[1] != "p00" and w != "not shown"
    ]
    return [
        f"ANSWER {name}, outage against none: {', '.join(against_none) or 'no difference shown'}",
        f"ANSWER {name}, between outage shapes: {', '.join(shapes) or 'no difference shown'}",
    ]


def readings(cells):
    """spec.md's readings at D = 20 s over seeds 241-260, each machine's point value beside them."""
    out = []
    for name, arms, q in PRIMARY:
        label = f"{name} ({'-'.join(arms)} {q})"
        for fam in CONDS:
            pt, b = diff(cells, fam, arms, q, 20, SEEDS)
            lo, hi = interval(b)
            out.append(f"{label} in {fam}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        words = {}
        for pair in PAIRS:
            pt, b = did(cells, pair, arms, q, 20, SEEDS)
            (lo, hi), (alo, ahi) = interval(b), interval(b, TAIL_ADJUSTED)
            words[pair] = reading(lo, hi)
            m1, m2 = (
                did(cells, pair, arms, q, 20, SPANS[s])[0]
                for s in ("241-250", "251-260")
            )
            side = "same sign" if np.sign(m1) == np.sign(m2) else "signs differ"
            out.append(
                f"{label} {pair[0]}-{pair[1]}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] {words[pair]};"
                f" Bonferroni 6 [{alo:+.3f}, {ahi:+.3f}] {reading(alo, ahi)};"
                f" machines {m1:+.3f} / {m2:+.3f} {side}"
            )
        out += answer(name, words)
    return out


def main():
    """Check the counts against evidence/34's results, then write contrasts.csv and print the readings."""
    ap = argparse.ArgumentParser()
    ap.add_argument("seedcounts")
    ap.add_argument("--check", required=True, metavar="EV34_RESULTS")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = load(a.seedcounts)
    compared, bad = check(cells, a.check)
    if bad:
        # spec.md: counts that do not give back evidence/34's numbers were exported or read wrongly.
        sys.exit(
            "\n".join([f"check failed on {len(bad)} of {compared} rows:", *bad[:40]])
        )
    print(
        f"check: {compared} rows of evidence/34's cells.csv and pairs.csv (both machines, then each) recomputed to the same 4 decimals"
    )
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/contrasts.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "seeds",
                "deadline_s",
                "quantity",
                "arms",
                "conditions",
                "diff",
                "lo",
                "hi",
                "lo_adj",
                "hi_adj",
            ]
        )
        for r in rows(cells):
            w.writerow([*r[:5], *("" if v is None else f"{v:+.4f}" for v in r[5:])])
    for line in readings(cells):
        print(line)


if __name__ == "__main__":
    main()
