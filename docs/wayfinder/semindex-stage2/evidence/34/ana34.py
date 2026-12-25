"""evidence/34: rates per cell, paired arm differences, and spec.md's verdicts.

    python3 -B ana34.py --store /home/lab_shared/ev34-runs --records <dir>/records.csv [...] \\
        --share-dir /home/lab_shared/ev34-runs/_share --out results

--records takes query_ana.py's records.csv files (one per --p). Every interval is a seed
bootstrap, two-sided 95 %, and every cell uses the same draws, so differences are paired by seed.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
import numpy as np
from body_miss_cause import STRETCH_S, up_stretches
from stalls34 import stalled

SEEDS = list(range(241, 261))


def draws():
    """The seed resamples every cell shares."""
    return np.random.default_rng(20261225).integers(0, len(SEEDS), size=(2000, len(SEEDS)))


IDX = draws()
KEYS = ("ok", "found", "unreached", "path_up", "no_path")  # over targets
PAIRS = (
    ("fn", "dn"),
    ("fs", "fn"),
    ("fs", "dn"),
    ("fn", "fo"),
    ("dn", "do"),
    ("fe", "fn"),
    ("fs", "fe"),
)
DISC_MARGIN = 0.10  # spec.md: a discovery loss up to this is "not large"


def count(store, record_files):
    """{(family, arm, kbit, D): {count name: per-seed list}} from records.csv and the outage events."""
    cells, events = defaultdict(lambda: defaultdict(lambda: np.zeros(len(SEEDS)))), {}
    for path in record_files:
        for r in csv.DictReader(open(path)):
            if r["match"].lower() != "true" or int(r["seed"]) not in SEEDS:
                continue
            stage, seed, i = r["stage"], int(r["seed"]), SEEDS.index(int(r["seed"]))
            created = float(r["created_s"])
            st, fe = (
                float(r[k]) if r[k] else float("inf")
                for k in ("stored_latency_s", "fetched_latency_s")
            )
            if (stage, seed) not in events:
                d = f"{store}/{stage}/p{float(r['p']):g}/{seed}"
                name = [f for f in os.listdir(d) if f.endswith(".experiment.json")]
                assert len(name) == 1, d
                events[stage, seed] = json.load(open(f"{d}/{name[0]}"))["events"]
            for D in (20, 30):
                if created > 130 - D:
                    continue
                c = cells[stage[3:6], stage[6:8], int(stage[9:]), D]
                c["n"][i] += 1
                if st > D:
                    continue
                c["found"][i] += 1
                if st <= D - 5:
                    c["left5"][i] += 1
                    c["got5"][i] += fe - st <= 5
                if fe <= D:
                    c["ok"][i] += 1
                    continue
                c["unreached"][i] += 1
                longest = max(
                    up_stretches(events[stage, seed], created + st, created + D),
                    default=0.0,
                )
                c["path_up" if longest >= STRETCH_S else "no_path"][i] += 1
    return cells


def rates(c):
    """{name: (point, resamples)} for one cell."""

    def r(a, b):
        return (a.sum() / max(b.sum(), 1), a[IDX].sum(1) / np.maximum(b[IDX].sum(1), 1))

    return {**{k: r(c[k], c["n"]) for k in KEYS}, "got5": r(c["got5"], c["left5"])}


def interval(b):
    return tuple(np.percentile(b, [2.5, 97.5]))


def verdicts(diff):
    """spec.md's V1-V4 from diff(family, a, b, kbit, key) -> (point, lo, hi) at D = 20 s."""

    def base(a, b, k, kbit=100):
        return diff("u10", a, b, kbit, k)

    v1 = base("fn", "dn", "unreached")[1] > 0 and base("fn", "dn", "path_up")[1] > 0
    v2 = base("fs", "fn", "ok")[1] > 0 and base("fs", "fn", "unreached")[2] < 0
    loss = base("fs", "fn", "found")
    v3 = (
        "kept"
        if loss[1] > -DISC_MARGIN
        else "lost"
        if loss[2] < -DISC_MARGIN
        else "undecided"
    )
    v4 = [
        k
        for k in (30, 50, 100, 150, 200, 300, 400, 500, 1000)
        if base("fn", "dn", "ok", k)[2] < 0
    ]
    out = [
        f"V1 index traffic squeezes the body at 100 kbps: {'yes' if v1 else 'not shown'}",
        f"V2 the reserved share brings the body back: {'yes' if v2 else 'not shown'}",
        f"V3 discovery under the share: {v3} ({loss[0]:+.3f} [{loss[1]:+.3f}, {loss[2]:+.3f}], margin {DISC_MARGIN})",
        f"V4 rates (kbps) where full replication retrieves less than diff sync: {v4}",
    ]
    for x, y in (("fn", "fo"), ("dn", "do")):
        for kbit in (50, 100, 200, 300, 500):
            d = diff("u10", x, y, kbit, "found")
            word = "yes" if d[2] < 0 else "not shown"
            out.append(
                f"V6 {x}-{y} {kbit} kbps: names found with body fetches - without {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]; body traffic slows discovery: {word}"
            )
    for fam in ("p00", "e10", "g10"):
        d = diff(fam, "fn", "dn", 100, "unreached")
        out.append(
            f"V5 {fam}: body misses full - diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]: {'yes' if d[1] > 0 else 'not shown'}"
        )
    return out


def prio_verdicts(diff):
    """spec.md's W1 and W2, for the runs that tell the guarantee from the priority."""
    d = {(a, b, k): diff("u10", a, b, 100, k) for a, b in (("fe", "fn"), ("fs", "fe")) for k in KEYS}
    w1 = d["fe", "fn", "ok"][1] > 0 and d["fe", "fn", "unreached"][2] < 0
    w2 = d["fs", "fe", "ok"][1] > 0
    return [
        f"W1 the guarantee alone brings the body back: {'yes' if w1 else 'not shown'}",
        f"W2 serving the body first adds to it: {'yes' if w2 else 'not shown'}",
        *(f"{a}-{b} {k} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]" for (a, b, k), (p, lo, hi) in d.items()),
    ]


def share_check(share_dir):
    """Per stage: worst queue and drops on the host ports, and the bytes the body class carried."""
    acc = defaultdict(lambda: [0, 0, 0, 0])
    for f in sorted(os.listdir(share_dir)):
        last = {}
        for line in open(f"{share_dir}/{f}"):
            c = line.rstrip("\n").split("\t")
            if c[1] == "tc" and c[2] != "-":
                last[c[2], c[3], c[4]] = c
                a = acc[f.split("_seed")[0]]
                a[0] = max(a[0], int(c[8]))
        for (_, _, cls), c in last.items():
            a[1] += int(c[7]) if cls == "5:1" else 0
            a[2] += int(c[5]) if cls == "5:10" else 0
            a[3] += int(c[5]) if cls == "5:1" else 0
    return [
        f"{s}: longest host queue {a[0]} packets, dropped {a[1]}, body class {a[2]} of {a[3]} bytes"
        for s, a in sorted(acc.items())
    ]


def main():
    global SEEDS, IDX
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--share-dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=(241, 260), metavar=("FIRST", "LAST"))
    a = ap.parse_args()
    SEEDS = list(range(a.seeds[0], a.seeds[1] + 1))
    IDX = draws()
    if a.share_dir and (bad := stalled(a.share_dir)):
        # spec.md: such a run is moved away and redone, whatever it scored.
        ap.error(f"runs with a stall must be redone first: {bad}")
    R = {k: (c, rates(c)) for k, c in count(a.store, a.records).items()}
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "family",
                "arm",
                "kbit",
                "deadline_s",
                "n_targets",
                "quantity",
                "rate",
                "lo",
                "hi",
            ]
        )
        for key, (c, r) in sorted(R.items()):
            for q, (pt, b) in r.items():
                if key[1] in ("fo", "do") and q != "found":
                    continue
                w.writerow(
                    [
                        *key,
                        int(c["n"].sum()),
                        q,
                        *(f"{x:.4f}" for x in (pt, *interval(b))),
                    ]
                )

    def diff(fam, x, y, kbit, q, D=20):
        (px, bx), (py, by) = R[fam, x, kbit, D][1][q], R[fam, y, kbit, D][1][q]
        return (px - py, *interval(bx - by))

    with open(f"{a.out}/pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["family", "kbit", "deadline_s", "pair", "quantity", "diff", "lo", "hi"]
        )
        for fam, kbit, D in sorted({(k[0], k[2], k[3]) for k in R}):
            for x, y in PAIRS:
                if (fam, x, kbit, D) in R and (fam, y, kbit, D) in R:
                    # fo and do fetch no body, so only discovery can be compared with them.
                    for q in ("found",) if y in ("fo", "do") else (*KEYS, "got5"):
                        w.writerow(
                            [
                                fam,
                                kbit,
                                D,
                                f"{x}-{y}",
                                q,
                                *(f"{v:+.4f}" for v in diff(fam, x, y, kbit, q, D)),
                            ]
                        )
    lines = prio_verdicts(diff) if ("u10", "fe", 100, 20) in R else verdicts(diff)
    for line in lines + (share_check(a.share_dir) if a.share_dir else []):
        print(line)


if __name__ == "__main__":
    main()
