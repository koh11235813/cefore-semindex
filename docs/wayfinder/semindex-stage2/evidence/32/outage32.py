#!/usr/bin/env python3
"""Realised outage statistics per ev32 run and per stage.

Reads only `<run>/<name>.experiment.json` (the link_down/link_up events the
generator wrote), never the replay yaml. Down lengths are counted from those
event times inside the window [t0, stop_at_s]; a down still open at stop_at_s
is censored there and kept out of the length statistics (it is counted in
`open_at_end`), so the means describe completed outages only.
"""

import argparse
import csv
import glob
import json
import os
import statistics
import sys

T0_S = 10.0


def period_of(stage):
    """Return the state-poll period in seconds encoded in a 14-char stage name."""
    t = stage[7:10]  # e.g. "1p5"
    return float(t.replace("p", "."))


def run_stats(exp):
    """Return realised outage statistics of one run from its experiment dict."""
    stop = float(exp["stop_at_s"])
    open_at = {}
    lengths = []
    down_time = 0.0
    for ev in sorted(exp["events"], key=lambda e: e["at"]):
        if ev["type"] not in ("link_down", "link_up"):
            continue
        link = tuple(ev["nodes"])
        at = float(ev["at"])
        if ev["type"] == "link_down":
            open_at[link] = at
        elif link in open_at:
            start = open_at.pop(link)
            lengths.append(at - start)
            down_time += max(0.0, min(at, stop) - max(start, T0_S))
    for start in open_at.values():
        down_time += max(0.0, stop - max(start, T0_S))
    n_links = len(exp["links"])
    mean = statistics.fmean(lengths) if lengths else float("nan")
    cv = statistics.pstdev(lengths) / mean if len(lengths) > 1 and mean > 0 else float("nan")
    return {
        "n_down_completed": len(lengths),
        "mean_s": mean,
        "cv": cv,
        "max_s": max(lengths) if lengths else float("nan"),
        "open_at_end": len(open_at),
        "open_at_end_frac": len(open_at) / n_links,
        "down_frac_window": down_time / (n_links * (stop - T0_S)),
        "_lengths": lengths,
    }


def main(argv=None):
    """Write outage_by_run.csv and outage_by_stage.csv for a store."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True)
    ap.add_argument("--p", default="0.2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    by_stage = {}
    rows = []
    for path in sorted(glob.glob(f"{a.store}/s32*/p{a.p}/*/*.experiment.json")):
        exp = json.load(open(path))
        stage = path.split("/")[-4]
        seed = int(exp["seed"])
        st = run_stats(exp)
        T = period_of(stage)
        L = st.pop("_lengths")
        st["p_len_lt_T"] = sum(x < T for x in L) / len(L) if L else float("nan")
        rows.append({"stage": stage, "seed": seed, **st})
        by_stage.setdefault(stage, []).append((st, L, T))
    fields = list(rows[0].keys())
    with open(f"{a.out}/outage_by_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(f"{a.out}/outage_by_stage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "n_runs", "n_down_completed", "mean_s_pooled", "cv_pooled",
                    "max_s", "p_len_lt_T_pooled", "open_at_end_frac", "down_frac_window"])
        for stage, items in sorted(by_stage.items()):
            L = [x for _, ls, _ in items for x in ls]
            T = items[0][2]
            m = statistics.fmean(L)
            w.writerow([stage, len(items), len(L), f"{m:.3f}",
                        f"{statistics.pstdev(L) / m:.3f}", f"{max(L):.3f}",
                        f"{sum(x < T for x in L) / len(L):.4f}",
                        f"{statistics.fmean(s['open_at_end_frac'] for s, _, _ in items):.3f}",
                        f"{statistics.fmean(s['down_frac_window'] for s, _, _ in items):.4f}"])
    print(f"outage32: {len(rows)} runs over {len(by_stage)} stages", file=sys.stderr)


if __name__ == "__main__":
    main()
