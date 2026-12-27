"""evidence/36: rates per share at 16 KiB, paired differences, and spec.md's verdicts.

    python3 -B ana36.py --store /home/lab_shared/ev36-runs --records <dir>/records.csv \\
        --share-dir /home/lab_shared/ev36-runs/_share \\
        --store35 /home/lab_shared/ev35-runs --records35 /home/lab_shared/ev35-ana/records.csv --out results

--records and --records35 are ../29/query_ana.py's records.csv. evidence/35's 16 KiB cells come in
through --store35: its diff sync as the reference, and its fn and fe to see whether this sweep's
0 and 20 % repeat them. Every interval is a seed bootstrap, two-sided 95 %, with ../35/ana35.py's
draws, so every difference is paired by seed. Outputs cells.csv, pairs.csv and the verdicts on stdout.
"""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../35"))
from ana35 import (  # noqa: E402
    KEYS,
    MARGIN,
    SEEDS,
    STRETCH_S,
    body_bytes,
    minus,
    one,
    rates,
    share_check,
    show,
    stalled,
    up_stretches,
    write,
)

SHARES = (0, 20, 40, 60, 80)
# label -> (which store, stage)
ARMS = {
    **{f"s{s}": ("36", f"s36e{s // 10}w8b016384") for s in SHARES},
    "fn35": ("35", "s35fnw8b016384"),
    "fe35": ("35", "s35few8b016384"),
    "dn35": ("35", "s35dnw8b016384"),
}


def count(store, records, stages):
    """{(stage, D): {name: per-seed counts}} for `stages`, from records.csv and the runs.

    The same counting as ../35/ana35.py's, keyed by stage instead of by arm and size."""
    cells, events = defaultdict(lambda: defaultdict(lambda: np.zeros(len(SEEDS)))), {}
    for r in csv.DictReader(open(records)):
        stage = r["stage"]
        if stage not in stages:
            continue
        i, run = SEEDS.index(int(r["seed"])), (stage, r["seed"])
        run_dir = f"{store}/{stage}/p{float(r['p']):g}/{r['seed']}"
        if run not in events:
            events[run] = json.load(open(one(f"{run_dir}/*.experiment.json")))["events"]
            for D in (20, 30):
                cells[stage, D]["body_bytes"][i] = body_bytes(run_dir)
                cells[stage, D]["runs"][i] = 1
        if r["match"].lower() != "true":
            continue
        created = float(r["created_s"])
        stored, fetched = (
            float(r[k]) if r[k] else float("inf")
            for k in ("stored_latency_s", "fetched_latency_s")
        )
        for D in (20, 30):
            if created > 130 - D:
                continue
            c = cells[stage, D]
            c["n"][i] += 1
            if stored > D:
                continue
            c["found"][i] += 1
            if fetched <= D:
                c["ok"][i] += 1
                continue
            c["unreached"][i] += 1
            longest = max(
                up_stretches(events[run], created + stored, created + D), default=0.0
            )
            c["path_up"][i] += longest >= STRETCH_S
    return cells


def trend(r, key):
    """(point, lo, hi) of the least-squares slope of `key` over the shares, per 20 points of share."""
    x = np.array(SHARES) / 20.0
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    point = sum(wi * r[f"s{s}"][key][0] for wi, s in zip(w, SHARES))
    boot = sum(wi * r[f"s{s}"][key][1] for wi, s in zip(w, SHARES))
    return (point, *np.percentile(boot, [2.5, 97.5]))


def verdicts(R):
    """spec.md's Z0 to Z2, then the reference, repeat and trend lines, at D = 20 s."""
    r = {arm: R[arm, 20] for arm in ARMS}
    lines, passing = [], []
    for s in SHARES[1:]:
        ok, miss, found = (
            minus(r[f"s{s}"][k], r["s0"][k]) for k in ("ok", "unreached", "found")
        )
        back = ok[1] > 0 and miss[2] < 0
        word = (
            "kept"
            if found[1] > -MARGIN
            else "lost"
            if found[2] < -MARGIN
            else "undecided"
        )
        lines.append(
            f"Z1 {s} %: the share brings the body back: {'yes' if back else 'not shown'} (ok {show(ok)}, unreached {show(miss)})"
        )
        lines.append(
            f"Z2 {s} %: discovery: {word}, {'lower' if found[2] < 0 else 'no loss shown'} {show(found)}"
        )
        if back:
            passing.append((s, word))
    kept = [s for s, word in passing if word == "kept"]
    if kept:
        z0 = f"yes, from {kept[0]} %"
    elif passing:
        z0 = (
            "only with a loss of discovery that is large or undecided ("
            + ", ".join(f"{s} %: {w}" for s, w in passing)
            + ")"
        )
    else:
        z0 = "not shown at any share up to 80 %"
    lines.insert(
        0,
        f"Z0 a share brings 16 KiB bodies back without a large loss of discovery: {z0}",
    )
    for s in SHARES:
        lines.append(
            f"ref {s} % - diff sync of evidence/35: ok {show(minus(r[f's{s}']['ok'], r['dn35']['ok']))}, "
            f"found {show(minus(r[f's{s}']['found'], r['dn35']['found']))}"
        )
    for mine, theirs in (("s0", "fn35"), ("s20", "fe35")):
        lines.append(
            f"repeat {mine} - evidence/35 {theirs[:2]}: ok {show(minus(r[mine]['ok'], r[theirs]['ok']))}, "
            f"found {show(minus(r[mine]['found'], r[theirs]['found']))}"
        )
    for key in ("found", "ok"):
        lines.append(f"trend {key} per 20 points of share: {show(trend(r, key))}")
    return lines


def flow(share_dir):
    """Per share, how fast the body class ran while it ran on each run's busiest port, from the
    one-second samples, and how often it was at or over its own guarantee."""
    lines = []
    for s in SHARES[1:]:
        rates_kbps = []
        for path in sorted(glob.glob(f"{share_dir}/{ARMS[f's{s}'][1]}_seed*.tsv")):
            ports = defaultdict(list)
            for line in open(path):
                c = line.rstrip("\n").split("\t")
                if c[1] == "tc" and c[4] == "5:10":
                    ports[c[2], c[3]].append((float(c[0]), int(c[5])))
            busiest = max(ports.values(), key=lambda v: v[-1][1] - v[0][1])
            rates_kbps += [
                (b1 - b0) * 8 / 1000 / (t1 - t0)
                for (t0, b0), (t1, b1) in zip(busiest, busiest[1:])
            ]
        v = np.array(rates_kbps)
        lines.append(
            f"{s} %: body class sending in {np.mean(v > 0):.0%} of samples, median {np.median(v[v > 0]) if (v > 0).any() else 0:.1f} kbps then, "
            f"at or over its {s} kbps guarantee in {np.mean(v >= s):.0%} of samples"
        )
    return lines


def main():
    """Read both sweeps, write the two tables, print the verdicts."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("store", "records", "share-dir", "store35", "records35", "out"):
        ap.add_argument(f"--{name}", required=True)
    a = ap.parse_args()
    if bad := stalled(a.share_dir):
        # spec.md: such a run is moved away and redone, whatever it scored.
        ap.error(f"runs with a stall must be redone first: {bad}")
    cells = {}
    for which, store, records in (
        ("36", a.store, a.records),
        ("35", a.store35, a.records35),
    ):
        stages = {stage: arm for arm, (w, stage) in ARMS.items() if w == which}
        for (stage, D), c in count(store, records, set(stages)).items():
            cells[stages[stage], D] = c
    for arm, (_, stage) in ARMS.items():
        for D in (20, 30):
            runs = int(cells[arm, D]["runs"].sum()) if (arm, D) in cells else 0
            assert runs == len(SEEDS), f"{stage}: {runs} runs, not {len(SEEDS)}"
    R = {key: rates(c) for key, c in cells.items()}
    os.makedirs(a.out, exist_ok=True)
    write(
        f"{a.out}/cells.csv",
        ["arm", "stage", "deadline_s", "n_targets", "quantity", "value", "lo", "hi"],
        (
            [
                arm,
                ARMS[arm][1],
                D,
                int(cells[arm, D]["n"].sum()),
                q,
                float(pt),
                *map(float, np.percentile(b, [2.5, 97.5])),
            ]
            for arm, D in sorted(R)
            for q, (pt, b) in R[arm, D].items()
        ),
    )
    pairs = (
        [(f"s{s}", "s0") for s in SHARES[1:]]
        + [(f"s{s}", "dn35") for s in SHARES]
        + [("s0", "fn35"), ("s20", "fe35")]
    )
    write(
        f"{a.out}/pairs.csv",
        ["deadline_s", "pair", "quantity", "diff", "lo", "hi"],
        (
            [D, f"{x}-{y}", q, *map(float, minus(R[x, D][q], R[y, D][q]))]
            for D in (20, 30)
            for x, y in pairs
            for q in (*KEYS, "body_kbps")
        ),
    )
    print("\n".join(verdicts(R) + flow(a.share_dir) + share_check(a.share_dir)))


if __name__ == "__main__":
    main()
