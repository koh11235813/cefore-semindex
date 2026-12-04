#!/usr/bin/env python3
"""Generalisation of evidence/27's gain_d1.py: any seed range, any set of CSVs.

gain_d1.py hardcoded seeds 81..100, one fixed CSV per label, and one fixed list of
differences (d1_2B against F, L_v2 and gemma_untuned). This script keeps its exact math
(`vals`, `interp`, `ci`, `word`, `gain`, the per-stream/pooled matrices, the bootstrap rng
20261128) and makes three things command-line arguments instead:

  --seeds RANGE          any seed range (default 81-100, same as gain_d1.py)
  --row LABEL=PATH:DECIDER  (repeatable) which row to pull for a label; a CSV's own
                          "decider" column need not equal the label used here (e.g.
                          evidence/27's SRC maps "L_orig(b)" to decider "b"), hence the
                          separate LABEL=PATH:DECIDER form rather than just PATH.
  --arms LABEL,LABEL,LABEL  the three fixed arms that define the log-log frontier
  --rule LABEL           (repeatable) a single decider's gain line
  --diff "NAME=LABEL_A,LABEL_B"  (repeatable) a paired-difference line: gain(LABEL_A) -
                          gain(LABEL_B), per stream, then the median (ticket 12's form)

Usage reproducing gain_d1.txt (evidence/27), given the same inputs on the command line,
must print byte-identical output for the same seed range; see evidence/28/RUN.txt (or the
run log quoting it) for the exact command and the `cmp` that checked it.
"""
import argparse
import csv
import math
import os

import numpy as np


def parse_seed_range(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def load(path, decider_name, seeds):
    seed_set = set(seeds)
    out = {}
    for r in csv.DictReader(open(path)):
        if r["decider"] == decider_name and int(r["seed"]) in seed_set:
            out[(int(r["seed"]), int(r["stream"]))] = r
    expect = len(seeds) * 40
    assert len(out) == expect, (path, decider_name, len(out), expect)
    return out


COLS = ("n4", "c4", "lat_ms", "polls")


# evidence/20/predict.py vals, interp, ci, word; evidence/25/predict.py gain (transcribed);
# unchanged from evidence/27's gain_d1.py.
def vals(m):
    n4, c4, lat, polls = m.sum(0)
    return lat / n4, polls / len(m), c4 / (n4 + c4)


def interp(pts, x):
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            w = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + w * (math.log(y1) - math.log(y0)))
    return None


def ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return 100 * lo, 100 * hi


def word(lo, hi):
    return "seen" if lo > 0 else ("reversed" if hi < 0 else "not-seen")


def gain(mats, arms, rule, idx=None):
    def v(n):
        return vals(mats[n] if idx is None else mats[n][idx])
    arm_pts = [(v(a)[1], v(a)[0]) for a in arms]
    o = sorted(arm_pts)
    if not all(y0 > y1 for (_, y0), (_, y1) in zip(o, o[1:])):
        return None
    d, p, _ = v(rule)
    f = interp(arm_pts, p)
    return None if f is None else 1 - d / f


def mat_stream(rows, seeds, rep):
    return np.array([[float(rows[(s, rep)][c]) for c in COLS] for s in seeds])


def parse_row_arg(spec):
    label, rest = spec.split("=", 1)
    path, decider = rest.rsplit(":", 1)
    return label, path, decider


def parse_diff_arg(spec):
    name, rest = spec.split("=", 1)
    a, b = rest.split(",", 1)
    return name, a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="81-100")
    ap.add_argument("--row", action="append", required=True,
                     help="LABEL=PATH:DECIDER, repeatable")
    ap.add_argument("--arms", required=True, help="LABEL,LABEL,LABEL (short,mid,long)")
    ap.add_argument("--rule", action="append", default=[],
                     help="LABEL to report on its own, repeatable, in order given")
    ap.add_argument("--diff", action="append", default=[],
                     help='"NAME=LABEL_A,LABEL_B", repeatable, in order given')
    ap.add_argument("--rng", type=int, default=20261128)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    seeds = parse_seed_range(args.seeds)
    n_seeds = len(seeds)
    arms = tuple(args.arms.split(","))
    assert len(arms) == 3, "--arms needs exactly 3 labels (short, mid, long)"

    rows_by_label = {}
    for spec in args.row:
        label, path, decider = parse_row_arg(spec)
        rows_by_label[label] = load(path, decider, seeds)

    rule_labels = list(args.rule)
    diffs = [parse_diff_arg(spec) for spec in args.diff]

    print("== mean score_ms over %d runs" % (n_seeds * 40))
    for label, rows in rows_by_label.items():
        print("  %-12s %.3f" % (label, np.mean([float(r["score_ms"]) for r in rows.values()])))

    print("\n== ticket 12 form: gain per stream over %d seeds, rng %d, median over 40 streams"
          % (n_seeds, args.rng))
    idx = np.random.default_rng(args.rng).integers(0, n_seeds, size=(args.boot, n_seeds))
    quant = [(r, (r,)) for r in rule_labels] + [(name, (a, b)) for name, a, b in diffs]
    for q, parts in quant:
        pts, tally, dropped = [], {"seen": 0, "not-seen": 0, "reversed": 0, "no line": 0}, 0
        for rep in range(40):
            mats = {k: mat_stream(rows_by_label[k], seeds, rep) for k in set(arms) | set(parts)}
            point = [gain(mats, arms, p) for p in parts]
            boot = []
            for row in idx:
                g = [gain(mats, arms, p, row) for p in parts]
                if any(x is None for x in g):
                    dropped += 1
                    continue
                boot.append(g[0] if len(g) == 1 else g[0] - g[1])
            if any(x is None for x in point) or not boot:
                tally["no line"] += 1
                continue
            lo, hi = ci(boot)
            pv = point[0] if len(point) == 1 else point[0] - point[1]
            pts.append((100 * pv, lo, hi))
            tally[word(lo, hi)] += 1
        a = np.array(pts)
        print("  %-18s median %+7.2f  [%+6.2f..%+6.2f]  streams %s  dropped %d" % (
            q, np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), tally, dropped))


if __name__ == "__main__":
    main()
