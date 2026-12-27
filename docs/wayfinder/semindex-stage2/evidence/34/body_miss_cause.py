#!/usr/bin/env python3
"""Split evidence/29 `body_unreached` targets by whether the h4-h0 path was up.

Read-only over the runs. A body is fetched end to end over all 4 links, while the
index moves hop by hop, so a name can be visible with no path to its body. Without
this split, a miss caused by an outage would be counted as index traffic
squeezing the body out.

For a target found within D, look at [found, created + D]:
  no_path  the longest stretch with all links up is under STRETCH_S (one chunk Interest lifetime)
  path_up  there was such a stretch, and the body still did not arrive in time
Also prints P(body within W s of finding the name) over targets found with at least W s left,
which removes "found too late to fetch" from the comparison.
Intervals: seed bootstrap, same draws as evidence/29 (default_rng(20261208), 2000 x 20).
"""

import argparse
import collections
import csv
import glob
import json
import numpy as np

STRETCH_S = 2.0
SEEDS = list(range(161, 181))
IDX = np.random.default_rng(20261208).integers(0, len(SEEDS), size=(2000, len(SEEDS)))


def up_stretches(events, lo, hi):
    """Stretches of [lo, hi] in which no link is down, from link_down/link_up events."""
    down, out, t = set(), [], 0.0
    for ev in sorted(
        (e for e in events if e["type"] in ("link_down", "link_up")),
        key=lambda e: e["at"],
    ):
        at, was_up = float(ev["at"]), not down
        (down.add if ev["type"] == "link_down" else down.discard)(
            tuple(sorted(ev["nodes"]))
        )
        if was_up and down:
            out.append((t, at))
        elif not was_up and not down:
            t = at
    if not down:
        out.append((t, float("inf")))
    clipped = [(max(a, lo), min(b, hi)) for a, b in out]
    return [b - a for a, b in clipped if b > a]


def ratio(num, den):
    """Pooled ratio over seeds and its seed-bootstrap resamples."""
    n, d = np.array(num, float), np.array(den, float)
    b = n[IDX].sum(1) / np.maximum(d[IDX].sum(1), 1)
    return n.sum() / max(d.sum(), 1), b


def show(pt, b):
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f"{pt:.3f} [{lo:.3f},{hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="/home/lab_shared/ev29-runs")
    ap.add_argument("--records", default="/home/lab_shared/ev29-ana/records.csv")
    ap.add_argument("--p", default="p0.2")
    a = ap.parse_args()
    C = collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0] * len(SEEDS))
    )
    cache = {}
    for r in csv.DictReader(open(a.records)):
        if r["match"].lower() != "true":
            continue
        stage, seed, created = r["stage"], int(r["seed"]), float(r["created_s"])
        i = SEEDS.index(seed)
        st = float(r["stored_latency_s"]) if r["stored_latency_s"] else None
        fe = float(r["fetched_latency_s"]) if r["fetched_latency_s"] else None
        if (stage, seed) not in cache:
            p = glob.glob(f"{a.store}/{stage}/{a.p}/{seed}/*.experiment.json")
            assert len(p) == 1, (stage, seed, p)
            cache[stage, seed] = json.load(open(p[0]))["events"]
        for D in (20, 30):
            if created > 130 - D:
                continue
            c = C[stage, D]
            c["n"][i] += 1
            if st is None or st > D:
                c["stale"][i] += 1
                continue
            c["found"][i] += 1
            for W in (5, 10):
                if st <= D - W:
                    c[f"left{W}"][i] += 1
                    c[f"got{W}"][i] += fe is not None and fe - st <= W
            if fe is not None and fe <= D:
                c["ok"][i] += 1
                continue
            longest = max(
                up_stretches(cache[stage, seed], created + st, created + D), default=0.0
            )
            c["path_up" if longest >= STRETCH_S else "no_path"][i] += 1
    res = {}
    for (stage, D), c in sorted(C.items()):
        z = [0] * len(SEEDS)

        def g(k):
            return c[k] if k in c else z

        out = {k: ratio(g(k), g("n")) for k in ("ok", "stale", "no_path", "path_up")}
        out |= {f"got{W}|left{W}": ratio(g(f"got{W}"), g(f"left{W}")) for W in (5, 10)}
        res[stage, D] = out
        print(
            stage, f"D{D} n={sum(g('n'))}", *[f"{k}={show(*v)}" for k, v in out.items()]
        )
    print("--- full minus diff, same seeds")
    for per in ("3p695", "6p0", "10p043"):
        for bw in ("nobw", "bw1p0", "bw0p1", "bw0p01"):
            for D in (20, 30):
                f, d = (
                    res.get((f"s29full{per}_{bw}", D)),
                    res.get((f"s29b{per}_{bw}", D)),
                )
                if f and d:
                    print(
                        per,
                        bw,
                        f"D{D}",
                        *[
                            f"{k}={show(f[k][0] - d[k][0], f[k][1] - d[k][1])}"
                            for k in f
                        ],
                    )


if __name__ == "__main__":
    ev = [
        {"type": "link_down", "at": 5, "nodes": [0, 1]},
        {"type": "link_down", "at": 7, "nodes": [1, 2]},
        {"type": "link_up", "at": 9, "nodes": [0, 1]},
        {"type": "link_up", "at": 12, "nodes": [1, 2]},
    ]
    assert up_stretches(ev, 4, 20) == [1, 8] and up_stretches(ev, 6, 11) == []
    main()
