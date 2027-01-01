"""evidence/39: spec.md's verdicts K1, K2 and E1-E3, then the descriptive differences.

    python3 -B ana39.py results/seedcounts.csv --out results > results/ana39.out

Reads the per-seed counts that ../38/seedcounts38.py --seeds 281-320 writes from evidence/39's runs.
Rates, differences and the seed bootstrap are evidence/38's (contrast38.py), with evidence/34's
draws shared by every cell, so every difference is paired by seed. spec.md decides on two 95 %
intervals at once: evidence/34's percentile one, and a t one that corrects it for few seeds.
"""

import argparse
import csv
import importlib.util
import math
import os
import sys

SEEDS = list(range(281, 321))
E20_SEEDS = SEEDS[:20]  # spec.md: e20 runs on seeds 281-300 only


def contrast38_over(seeds):
    """A private copy of evidence/38's contrast38.py whose per-seed arrays run over these seeds.

    contrast38 indexes every per-seed array over its module-level SEEDS, which are evidence/34's.
    Setting them on a copy of its own keeps evidence/39's seeds out of the contrast38 that
    evidence/38 imports, even in one process.
    """
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "38", "contrast38.py"
    )
    spec = importlib.util.spec_from_file_location("contrast38_over_evidence39", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SEEDS = seeds
    return module


c38 = contrast38_over(SEEDS)  # evidence/38's loading, rates and bootstrap, unchanged
# Student t 97.5 % points by degrees of freedom (seeds - 1), computed once by integrating the t
# density: spec.md's t interval for 40 seeds and for e20's 20.
T975 = {39: 2.02269, 19: 2.09302}
MARGIN = -0.10  # evidence/34's line between a small and a large loss of discovery
CONDS = ("p00", "u10", "e10", "g10")
# The cells spec.md runs, each with its seeds; ana39 refuses counts that miss any of them.
DESIGN = {
    **{(fam, arm): SEEDS for fam in CONDS for arm in ("fn", "dn")},
    **{("e20", arm): E20_SEEDS for arm in ("fn", "fs", "dn")},
}
SQUEEZE = (("fn", "dn"), "unreached")


def intervals(pt, b, n):
    """spec.md's two 95 % intervals of one difference over n seeds: percentile, then t."""
    half = T975[n - 1] * b.std(ddof=1) * math.sqrt(n / (n - 1))
    return c38.interval(b), (pt - half, pt + half)


def above(ivs, x=0.0):
    """Whether every interval lies above x: spec.md passes a lower end only if both pass."""
    return all(lo > x for lo, _ in ivs)


def below(ivs, x=0.0):
    """Whether every interval lies below x."""
    return all(hi < x for _, hi in ivs)


def missing(cells):
    """The (family, arm, D, seed) of spec.md's design that the counts lack, as printable strings."""
    gone = []
    for (fam, arm), seeds in DESIGN.items():
        for D in (20, 30):
            c = cells.get((fam, arm, c38.KBIT, D))
            for seed in seeds:
                if c is None or c["n"][SEEDS.index(seed)] == 0:
                    gone.append(f"{fam} {arm} D={D} seed {seed}")
    return gone


def text(pt, ivs):
    """One difference and its two intervals, three decimals."""
    (plo, phi), (tlo, thi) = ivs
    return f"{pt:+.3f}, percentile [{plo:+.3f}, {phi:+.3f}], t [{tlo:+.3f}, {thi:+.3f}]"


def squeeze_gap(cells, fam, q="unreached"):
    """(point, intervals) of S(fam) - S(p00) over the 40 seeds, or of the same difference in q."""
    pt, b = c38.did(cells, (fam, "p00"), SQUEEZE[0], q, 20, SEEDS)
    return pt, intervals(pt, b, len(SEEDS))


def e20(cells, arms, q):
    """(point, intervals) of one arm difference under e20 over its 20 seeds."""
    pt, b = c38.diff(cells, "e20", arms, q, 20, E20_SEEDS)
    return pt, intervals(pt, b, len(E20_SEEDS))


def answer_k(passed, path_up):
    """spec.md's sentence for K1 and K2, worded by whether both path_up parts lie above 0."""
    if passed["K1"] and passed["K2"]:
        if path_up:
            return "the squeeze is larger under exponential and lognormal outages than with none"
        # 2027-01-01 fix: K was called a squeeze on unreached alone, though unreached also holds the
        # misses of a cut path (no_path), about 4 in 10 of evidence/38's gap; spec.md now asks path_up.
        return (
            "fn - dn unreached is larger under exponential and lognormal outages than with none, "
            "but a rise while the path was up is not shown, so it is not called a squeeze"
        )
    if passed["K1"] or passed["K2"]:
        one = "K1 (e10)" if passed["K1"] else "K2 (g10)"
        return f"only {one} passed; the two shapes are not confirmed together"
    return "evidence/38's differences were not confirmed on these seeds"


def answer_e(squeeze, restores, cost):
    """spec.md's reading of E1-E3, which is evidence/34's reading of V1-V3."""
    # 2027-01-01 fix: the head said "squeeze shown" when E1 passed, even where E2 failing meant
    # spec.md writes no squeeze; it now names the verdicts and leaves the word to the reading.
    head = (
        f"E1 {'passes' if squeeze else 'does not pass'}, "
        f"E2 {'passes' if restores else 'does not pass'}, discovery loss {cost}; "
    )
    if not (squeeze and restores):
        return (
            head
            + "the paper's claim is not shown under e20, and e20 is not called a squeeze"
        )
    # 2027-01-01 fix: the claim was printed only with a small loss of discovery; evidence/34 writes a
    # large loss beside the claim, and spec.md does the same with an undecided one and its interval.
    tail = {
        "not large": "",
        "large": ", written with its loss of discovery beside it",
        "undecided": ", written with its loss of discovery undecided and its interval",
    }
    return head + "the paper's claim holds under e20" + tail[cost]


def verdicts(cells):
    """spec.md's verdict lines, ending with the two ANSWER lines its rules allow."""
    out, passed, rises = [], {}, {}
    for name, fam in (("K1", "e10"), ("K2", "g10")):
        pt, ivs = squeeze_gap(cells, fam)
        passed[name] = above(ivs)
        word = "passes" if passed[name] else "does not pass"
        out.append(f"{name} S({fam}) - S(p00): {text(pt, ivs)} -> {word}")
    # Not a condition of K1 or K2: spec.md only lets both path_up parts decide whether K is a squeeze.
    for name, fam in (("K1", "e10"), ("K2", "g10")):
        pt, ivs = squeeze_gap(cells, fam, "path_up")
        rises[name] = above(ivs)
        word = "above 0" if rises[name] else "not above 0"
        out.append(f"{name} path_up part, {fam} - p00: {text(pt, ivs)} -> {word}")
    e1 = [e20(cells, ("fn", "dn"), q) for q in ("unreached", "path_up")]
    e2_ok, e2_un = e20(cells, ("fs", "fn"), "ok"), e20(cells, ("fs", "fn"), "unreached")
    e3 = e20(cells, ("fs", "fn"), "found")
    squeeze = all(above(ivs) for _, ivs in e1)
    restores = above(e2_ok[1]) and below(e2_un[1])
    cost = (
        "not large"
        if above(e3[1], MARGIN)
        else "large"
        if below(e3[1], MARGIN)
        else "undecided"
    )
    # 2027-01-01 fix: each pass word sat on its verdict's second line, where it read as that
    # quantity's own result; it now has a line of its own.
    out += [
        f"E1 e20 fn - dn unreached: {text(*e1[0])}",
        f"E1 e20 fn - dn path_up: {text(*e1[1])}",
        f"E1 both lower ends above 0 -> {'passes' if squeeze else 'does not pass'}",
        f"E2 e20 fs - fn ok: {text(*e2_ok)}",
        f"E2 e20 fs - fn unreached: {text(*e2_un)}",
        f"E2 ok lower end above 0, unreached upper end below 0 -> {'passes' if restores else 'does not pass'}",
        f"E3 e20 fs - fn found: {text(*e3)} -> {cost}",
        f"ANSWER K: {answer_k(passed, rises['K1'] and rises['K2'])}",
        f"ANSWER E: {answer_e(squeeze, restores, cost)}",
    ]
    return out


def rows(cells):
    """contrasts39.csv: arm differences per condition, then S between conditions, both deadlines."""
    spans = (
        ("281-320", SEEDS, CONDS, (("fn", "dn"),)),
        ("281-300", E20_SEEDS, ("e20",), c38.ARMS),
    )
    # evidence/38's six pairs over the 40 seeds, then e20 against none and against e10 over its 20.
    pairs = [("281-320", SEEDS, pair) for pair in c38.PAIRS]
    pairs += [("281-300", E20_SEEDS, ("e20", fam)) for fam in ("p00", "e10")]
    out = []
    for D in (20, 30):
        for q in c38.RATIO:
            for name, seeds, conds, arms_list in spans:
                for arms in arms_list:
                    for fam in conds:
                        pt, b = c38.diff(cells, fam, arms, q, D, seeds)
                        out.append(
                            [name, D, q, "-".join(arms), fam, *fmt(pt, b, len(seeds))]
                        )
            for name, seeds, pair in pairs:
                pt, b = c38.did(cells, pair, SQUEEZE[0], q, D, seeds)
                out.append(
                    [name, D, q, "fn-dn", "-".join(pair), *fmt(pt, b, len(seeds))]
                )
    return out


def fmt(pt, b, n):
    """A difference and its two intervals over n seeds, as the four-decimal strings the CSV holds."""
    (plo, phi), (tlo, thi) = intervals(pt, b, n)
    return [f"{v:+.4f}" for v in (pt, plo, phi, tlo, thi)]


def main():
    """Refuse incomplete counts, print spec.md's verdicts, and write contrasts39.csv."""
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
    with open(os.path.join(a.out, "contrasts39.csv"), "w", newline="") as f:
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
