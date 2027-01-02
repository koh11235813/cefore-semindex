"""evidence/40: spec.md's verdicts L1-L3 at a 30 s deadline, then the descriptive differences.

    python3 -B ana40.py results/seedcounts.csv --out results > results/ana40.out

Reads the per-seed counts that ../38/seedcounts38.py --seeds 321-380 writes from evidence/40's runs.
Rates, differences and the seed bootstrap are evidence/38's (contrast38.py), with evidence/34's
draws shared by every cell, so every difference is paired by seed. spec.md decides on two 95 %
intervals at once, as evidence/39 does: evidence/34's percentile one, and a t one that corrects it
for few seeds.
"""

import argparse
import csv
import importlib.util
import math
import os
import sys

SEEDS = list(range(321, 381))


def contrast38_over(seeds):
    """A private copy of evidence/38's contrast38.py whose per-seed arrays run over these seeds.

    contrast38 indexes every per-seed array over its module-level SEEDS, which are evidence/34's.
    Setting them on a copy of its own keeps evidence/40's seeds out of the contrast38 that
    evidence/38 imports, even in one process.
    """
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "38", "contrast38.py"
    )
    spec = importlib.util.spec_from_file_location("contrast38_over_evidence40", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SEEDS = seeds
    return module


c38 = contrast38_over(SEEDS)  # evidence/38's loading, rates and bootstrap, unchanged
# Student t 97.5 % point for 59 degrees of freedom (seeds - 1), computed once by integrating the t
# density: spec.md's t interval for 60 seeds.
T975 = {59: 2.00100}
CONDS = ("p00", "u10", "e10", "g10")
# spec.md's verdicts: each outage shape against no outage at the 30 s deadline.
VERDICTS = (("L1", "u10"), ("L2", "e10"), ("L3", "g10"))
D = 30
# The cells spec.md runs; ana40 refuses counts that miss any of them on any seed.
DESIGN = {(fam, arm): SEEDS for fam in CONDS for arm in ("fn", "dn")}
SQUEEZE = ("fn", "dn")
# 2027-01-02 fix: spec.md lists a shape on its own only with this note, since it is picked from
# three uncorrected tests; the ANSWER line listed shapes without it.
UNCORRECTED = "shapes listed one by one are not corrected for the three comparisons"


def intervals(pt, b, n):
    """spec.md's two 95 % intervals of one difference over n seeds: percentile, then t."""
    half = T975[n - 1] * b.std(ddof=1) * math.sqrt(n / (n - 1))
    return c38.interval(b), (pt - half, pt + half)


def above(ivs, x=0.0):
    """Whether every interval lies above x: spec.md passes a lower end only if both pass."""
    return all(lo > x for lo, _ in ivs)


def missing(cells):
    """The (family, arm, D, seed) of spec.md's design that the counts lack, as printable strings."""
    gone = []
    for (fam, arm), seeds in DESIGN.items():
        for d in (20, 30):
            c = cells.get((fam, arm, c38.KBIT, d))
            for seed in seeds:
                if c is None or c["n"][SEEDS.index(seed)] == 0:
                    gone.append(f"{fam} {arm} D={d} seed {seed}")
    return gone


def text(pt, ivs):
    """One difference and its two intervals, three decimals."""
    (plo, phi), (tlo, thi) = ivs
    return f"{pt:+.3f}, percentile [{plo:+.3f}, {phi:+.3f}], t [{tlo:+.3f}, {thi:+.3f}]"


def squeeze_gap(cells, fam, q="unreached"):
    """(point, intervals) of S30(fam) - S30(p00) over the 60 seeds, or of the same difference in q."""
    pt, b = c38.did(cells, (fam, "p00"), SQUEEZE, q, D, SEEDS)
    return pt, intervals(pt, b, len(SEEDS))


def answer(passed, rises):
    """spec.md's sentence for L1-L3, worded by which path_up parts lie above 0."""
    shapes = [fam for _, fam in VERDICTS]
    if all(passed[fam] for fam in shapes):
        if all(rises[fam] for fam in shapes):
            return "at 30 s the squeeze is larger under all three outage shapes than with none"
        up = [fam for fam in shapes if rises[fam]]
        where = f"only under {', '.join(up)}" if up else "under none of them"
        # 2027-01-02 fix: "a rise ... is shown under" read as a demonstration shape by shape;
        # the line now says only where the interval lies.
        return (
            "at 30 s fn - dn unreached is larger under all three outage shapes than with none, "
            f"but the path_up part lies above 0 {where}, "
            "so the three are not called a squeeze together and no shape is called a squeeze "
            "on its own" + (f"; {UNCORRECTED}" if up else "")
        )
    won = [(name, fam) for name, fam in VERDICTS if passed[fam]]
    if won:
        # 2027-01-02 fix: shapes that passed without the others were called a squeeze on
        # uncorrected intervals, while the same evidence with all three passing was not;
        # spec.md now only lists them.
        # 2027-01-02 fix: the path_up list holds only the shapes that passed, as spec.md asks, and
        # now says so; unqualified, it denied a rise that another shape's own line showed.
        rose = [fam for _, fam in won if rises[fam]]
        return (
            f"only {', '.join(f'{name} ({fam})' for name, fam in won)} passed; the three shapes "
            "are not confirmed together and no shape is called a squeeze on its own; of the "
            f"shapes that passed, the path_up part lies above 0 under: {', '.join(rose) or 'none'}; "
            f"{UNCORRECTED}"
        )
    return (
        "evidence/38's and 39's differences at 30 s were not confirmed on these seeds"
    )


def verdicts(cells):
    """spec.md's verdict lines, ending with the ANSWER line its rules allow."""
    out, passed, rises = [], {}, {}
    for name, fam in VERDICTS:
        pt, ivs = squeeze_gap(cells, fam)
        passed[fam] = above(ivs)
        word = "passes" if passed[fam] else "does not pass"
        out.append(f"{name} S30({fam}) - S30(p00): {text(pt, ivs)} -> {word}")
    # Not a condition of L1-L3: spec.md only lets the path_up parts decide what is called a squeeze.
    for name, fam in VERDICTS:
        pt, ivs = squeeze_gap(cells, fam, "path_up")
        rises[fam] = above(ivs)
        word = "above 0" if rises[fam] else "not above 0"
        out.append(f"{name} path_up part, {fam} - p00: {text(pt, ivs)} -> {word}")
    out.append(f"ANSWER L: {answer(passed, rises)}")
    return out


def rows(cells):
    """contrasts40.csv: fn - dn per condition, then between conditions, both deadlines."""
    name, n = "321-380", len(SEEDS)
    out = []
    for d in (20, 30):
        for q in c38.RATIO:
            for fam in CONDS:
                pt, b = c38.diff(cells, fam, SQUEEZE, q, d, SEEDS)
                out.append([name, d, q, "fn-dn", fam, *fmt(pt, b, n)])
            # evidence/38's six pairs: each shape against no outage, then the shapes against each other.
            for pair in c38.PAIRS:
                pt, b = c38.did(cells, pair, SQUEEZE, q, d, SEEDS)
                out.append([name, d, q, "fn-dn", "-".join(pair), *fmt(pt, b, n)])
    return out


def fmt(pt, b, n):
    """A difference and its two intervals over n seeds, as the four-decimal strings the CSV holds."""
    (plo, phi), (tlo, thi) = intervals(pt, b, n)
    return [f"{v:+.4f}" for v in (pt, plo, phi, tlo, thi)]


def main():
    """Refuse incomplete counts, print spec.md's verdicts, and write contrasts40.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("seedcounts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = c38.load(a.seedcounts)
    gone = missing(cells)
    if gone:
        sys.exit(
            f"counts missing for {len(gone)} cells and seeds: " + "; ".join(gone[:10])
        )
    for line in verdicts(cells):
        print(line)
    with open(os.path.join(a.out, "contrasts40.csv"), "w", newline="") as f:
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
                "t_lo",
                "t_hi",
            ]
        )
        w.writerows(rows(cells))


if __name__ == "__main__":
    main()
