"""evidence/38: how much the readings of S and R lean on 20 seeds being enough for a percentile interval.

    python3 -B smallsample38.py results/seedcounts.csv > results/smallsample38.out

A percentile interval over 20 seeds scales the seed-to-seed spread by sqrt(19/20) and uses normal
tails, so it is narrower than its label: under normal theory a 95 % interval leaves 0 with no
difference about 7.1 % of the time, and the Bonferroni one about 1.9 % against 0.83 %. This prints,
for the twelve pairs spec.md reads, the intervals contrast38.py reads beside symmetric ones that
undo both (the spread times sqrt(20/19), Student t tails with 19 degrees of freedom).
"""

import math
import sys

import contrast38 as c38

# Student t quantiles for 19 degrees of freedom, at 97.5 % and at 1 - 0.05 / 12 (Bonferroni over six
# pairs, two-sided), computed once by integrating the t density; they are constants of the method.
T95 = 2.09302
T_ADJUSTED = 2.94390


def main():
    """Print each read pair's percentile intervals and their small-sample counterparts."""
    cells = c38.load(sys.argv[1])
    n = len(c38.SEEDS)
    print(
        "pair: point, percentile 95 % | t 95 % | percentile Bonferroni 6 | t Bonferroni 6"
    )
    for name, arms, q in c38.PRIMARY:
        for pair in c38.PAIRS:
            pt, b = c38.did(cells, pair, arms, q, 20, c38.SEEDS)
            spread = b.std(ddof=1) * math.sqrt(n / (n - 1))
            cols = [
                c38.interval(b),
                (pt - T95 * spread, pt + T95 * spread),
                c38.interval(b, c38.TAIL_ADJUSTED),
                (pt - T_ADJUSTED * spread, pt + T_ADJUSTED * spread),
            ]
            text = " | ".join(
                f"[{lo:+.3f}, {hi:+.3f}] {c38.reading(lo, hi)}" for lo, hi in cols
            )
            print(f"{name} {pair[0]}-{pair[1]}: {pt:+.3f}, {text}")


if __name__ == "__main__":
    main()
