"""evidence/35: rates per arm and body size, paired differences, and spec.md's verdicts.

    python3 -B ana35.py --store /home/lab_shared/ev35-runs --records <dir>/records.csv \\
        --share-dir /home/lab_shared/ev35-runs/_share --out results

--records is ../29/query_ana.py's records.csv. Every interval is a seed bootstrap, two-sided 95 %,
and every cell uses the same draws, so differences are paired by seed. Outputs cells.csv, pairs.csv
(arm against arm at one size), sizes.csv (size against 512 B in one arm) and the verdicts on stdout.
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../34"))
from body_miss_cause import STRETCH_S, up_stretches  # noqa: E402
from stalls34 import stalled  # noqa: E402

SEEDS = list(range(261, 281))
IDX = np.random.default_rng(20261227).integers(0, len(SEEDS), size=(2000, len(SEEDS)))
SIZES = (512, 4096, 16384, 65536, 81920, 131072)
KEYS = ("found", "ok", "unreached", "path_up")  # each over the targets
PAIRS = (("fe", "fn"), ("fn", "dn"), ("fe", "dn"))
MARGIN = 0.10  # evidence/34's line for a "large" loss of discovery
WINDOW_S = 120.0  # 10 to 130 s, the measured part of a run
STAGE = re.compile(r"s35(..)w(\d)b(\d{6})$")


def one(pattern):
    """The one file matching `pattern`."""
    found = glob.glob(pattern, recursive=True)
    assert len(found) == 1, (pattern, found)
    return found[0]


def body_bytes(run_dir):
    """Body bytes h4 took in. A fetch's `bytes` counts what earlier attempts held, so the
    largest per record is all of that record's."""
    best = defaultdict(int)
    with open(one(f"{run_dir}/**/h4/**/events.jsonl")) as f:
        for e in map(json.loads, f):
            if e["event"] == "body_fetch":
                best[e["seq"]] = max(best[e["seq"]], e["bytes"])
    return sum(best.values())


def count(store, records):
    """({(arm, bytes, D): {name: per-seed counts}}, the one chunk window) from records.csv and the runs."""
    cells, events, windows = defaultdict(lambda: defaultdict(lambda: np.zeros(len(SEEDS)))), {}, set()
    for r in csv.DictReader(open(records)):
        arm, window, size = STAGE.match(r["stage"]).groups()
        windows.add(window)
        i, run = SEEDS.index(int(r["seed"])), (r["stage"], r["seed"])
        run_dir = f"{store}/{r['stage']}/p{float(r['p']):g}/{r['seed']}"
        if run not in events:
            events[run] = json.load(open(one(f"{run_dir}/*.experiment.json")))["events"]
            for D in (20, 30):
                cells[arm, int(size), D]["body_bytes"][i] = body_bytes(run_dir)
                cells[arm, int(size), D]["runs"][i] = 1
        if r["match"].lower() != "true":
            continue
        created = float(r["created_s"])
        stored, fetched = (float(r[k]) if r[k] else float("inf") for k in ("stored_latency_s", "fetched_latency_s"))
        for D in (20, 30):
            if created > 130 - D:
                continue
            c = cells[arm, int(size), D]
            c["n"][i] += 1
            if stored > D:
                continue
            c["found"][i] += 1
            if fetched <= D:
                c["ok"][i] += 1
                continue
            c["unreached"][i] += 1
            longest = max(up_stretches(events[run], created + stored, created + D), default=0.0)
            c["path_up"][i] += longest >= STRETCH_S
    assert len(windows) == 1, f"runs of several windows: {windows}"
    return cells, windows.pop()


def rates(c):
    """{name: (point, resamples)} of one cell; body_kbps is the mean rate at which h4 took bodies in."""

    def ratio(a, b, k=1.0):
        return k * a.sum() / b.sum(), k * a[IDX].sum(1) / np.maximum(b[IDX].sum(1), 1)

    return {
        **{k: ratio(c[k], c["n"]) for k in KEYS},
        "body_kbps": ratio(c["body_bytes"], c["runs"], 8 / 1000 / WINDOW_S),
    }


def minus(a, b):
    """(point, lo, hi) of a - b, both (point, resamples)."""
    return (a[0] - b[0], *np.percentile(a[1] - b[1], [2.5, 97.5]))


def slope(pairs_by_size):
    """(point, lo, hi) of the least-squares slope, per doubling of the size, of a - b."""
    x = np.log2(SIZES) - np.mean(np.log2(SIZES))
    w = x / (x**2).sum()
    point = sum(wi * (a[0] - b[0]) for wi, (a, b) in zip(w, pairs_by_size))
    boot = sum(wi * (a[1] - b[1]) for wi, (a, b) in zip(w, pairs_by_size))
    return (point, *np.percentile(boot, [2.5, 97.5]))


def show(d):
    """One difference as text."""
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def verdicts(R):
    """spec.md's Y0 to Y3 at D = 20 s."""
    r = {(arm, size): R[arm, size, 20] for arm in ("fn", "fe", "dn") for size in SIZES}
    d = slope([(r["fe", s]["found"], r["fn", s]["found"]) for s in SIZES])
    out = [f"Y0 the guarantee costs more discovery as bodies grow: {'yes' if d[2] < 0 else 'not shown'} (per doubling {show(d)})"]
    for s in SIZES:
        d = minus(r["fe", s]["found"], r["fn", s]["found"])
        word = "kept" if d[1] > -MARGIN else "lost" if d[2] < -MARGIN else "undecided"
        out.append(f"Y1 {s} B: discovery under the guarantee: {word}, {'lower' if d[2] < 0 else 'no loss shown'} {show(d)}")
    for s in SIZES:
        ok, miss = (minus(r["fe", s][k], r["fn", s][k]) for k in ("ok", "unreached"))
        word = "yes" if ok[1] > 0 and miss[2] < 0 else "not shown"
        out.append(f"Y2 {s} B: the guarantee brings the body back: {word} (ok {show(ok)}, unreached {show(miss)})")
    for arm in ("fn", "fe", "dn"):
        for s in SIZES[1:]:
            d = minus(r[arm, s]["found"], r[arm, SIZES[0]]["found"])
            out.append(f"Y3 {arm} {s} B: discovery against 512 B: {'lower' if d[2] < 0 else 'no loss shown'} {show(d)}")
    return out


def share_check(share_dir):
    """Per stage: longest queue and packets dropped on the host ports, and the body class's bytes."""
    acc = defaultdict(lambda: [0, 0, 0, 0])
    for f in sorted(os.listdir(share_dir)):
        last, a = {}, acc[f.split("_seed")[0]]
        for line in open(f"{share_dir}/{f}"):
            c = line.rstrip("\n").split("\t")
            if c[1] == "tc" and c[2] != "-":
                last[c[2], c[3], c[4]] = c
                a[0] = max(a[0], int(c[8]))
        for (_, _, cls), c in last.items():
            a[1] += int(c[7]) if cls == "5:1" else 0
            a[2] += int(c[5]) if cls == "5:10" else 0
            a[3] += int(c[5]) if cls == "5:1" else 0
    return [f"{s}: longest host queue {a[0]} packets, dropped {a[1]}, body class {a[2]} of {a[3]} bytes" for s, a in sorted(acc.items())]


def flow(share_dir):
    """Per fe stage, how fast the body class ran while it ran, on each run's busiest port, pooled
    over the runs' one-second samples. body_kbps averages over outages too, so by itself it
    cannot tell an unused guarantee from a cut path."""
    acc = defaultdict(list)
    for path in sorted(glob.glob(f"{share_dir}/s35fe*.tsv")):
        ports = defaultdict(list)
        for line in open(path):
            c = line.rstrip("\n").split("\t")
            if c[1] == "tc" and c[4] == "5:10":
                ports[c[2], c[3]].append((float(c[0]), int(c[5])))
        busiest = max(ports.values(), key=lambda s: s[-1][1] - s[0][1])
        acc[os.path.basename(path).split("_seed")[0]] += [
            (b1 - b0) * 8 / 1000 / (t1 - t0) for (t0, b0), (t1, b1) in zip(busiest, busiest[1:])
        ]
    return [
        f"{s}: body class sending in {np.mean(np.array(v) > 0):.0%} of samples, median {np.median([x for x in v if x > 0] or [0]):.1f} kbps then, "
        f"at or over the 20 kbps guarantee in {np.mean(np.array(v) >= 20):.0%} of samples"
        for s, v in sorted(acc.items())
    ]


def write(path, header, rows):
    """One csv, numbers to four decimals."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([f"{x:.4f}" if isinstance(x, float) else x for x in row] for row in rows)


def main():
    """Read the runs, write the three tables, print the verdicts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--share-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if bad := stalled(a.share_dir):
        # spec.md: such a run is moved away and redone, whatever it scored.
        ap.error(f"runs with a stall must be redone first: {bad}")
    cells, window = count(a.store, a.records)
    for key, c in cells.items():
        assert c["runs"].sum() == len(SEEDS), f"{key}: {int(c['runs'].sum())} runs, not {len(SEEDS)}"
    R = {key: rates(c) for key, c in cells.items()}
    os.makedirs(a.out, exist_ok=True)
    write(
        f"{a.out}/cells.csv",
        ["arm", "body_bytes", "deadline_s", "n_targets", "quantity", "value", "lo", "hi"],
        (
            [*key, int(cells[key]["n"].sum()), q, float(pt), *map(float, np.percentile(b, [2.5, 97.5]))]
            for key in sorted(R)
            for q, (pt, b) in R[key].items()
        ),
    )
    write(
        f"{a.out}/pairs.csv",
        ["body_bytes", "deadline_s", "pair", "quantity", "diff", "lo", "hi"],
        (
            [s, D, f"{x}-{y}", q, *map(float, minus(R[x, s, D][q], R[y, s, D][q]))]
            for s in SIZES
            for D in (20, 30)
            for x, y in PAIRS
            for q in (*KEYS, "body_kbps")
        ),
    )
    write(
        f"{a.out}/sizes.csv",
        ["arm", "body_bytes", "deadline_s", "quantity", "diff_from_512", "lo", "hi"],
        (
            [arm, s, D, q, *map(float, minus(R[arm, s, D][q], R[arm, SIZES[0], D][q]))]
            for arm in ("fn", "fe", "dn")
            for s in SIZES[1:]
            for D in (20, 30)
            for q in KEYS
        ),
    )
    print(f"chunk window {window}")
    print("\n".join(verdicts(R) + flow(a.share_dir) + share_check(a.share_dir)))


if __name__ == "__main__":
    main()
