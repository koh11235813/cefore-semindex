#!/usr/bin/env python3
"""Step 5 Final Comparison & Paired Bootstrap Analysis on seeds 81..100 (800 runs)."""
import argparse
import os
import statistics
import numpy as np

from eval_harness import (
    EV23,
    EV24,
    load_baseline_csv,
    paired_bootstrap,
    PR20,
    summarize_rows,
)

COL = 0
ARM_KEYS = {
    "const3.695": PR20.ARM_STAGES[0],
    "const6.000": PR20.ARM_STAGES[1],
    "const10.043": PR20.ARM_STAGES[2],
}


def rows_to_per_seed_m(rows):
    """Build per-seed array for PR20.gain: (n4, c4, lat, censored, polls) -> PR20 expects dict[COL]."""
    by_seed = {}
    for r in rows:
        s = r["seed"]
        if s not in by_seed:
            by_seed[s] = {"n4": 0, "c4": 0, "lat": 0.0, "cens": 0.0, "polls": 0}
        by_seed[s]["n4"] += r["n4"]
        by_seed[s]["c4"] += r["c4"]
        by_seed[s]["lat"] += r["lat_ms"]
        by_seed[s]["cens"] += r["censored_ms"]
        by_seed[s]["polls"] += r["polls"]
    seeds = sorted(by_seed)
    # PR20.gain reads (polls, delay_dropped) per seed? Let's check PR20.per_seed shape:
    # Actually ana24.py builds m_dict[key][COL] as 2D array of shape (n_seeds, 4) or structured!
    # Let's use PR20.per_seed if available or compute directly.
    arr = np.zeros((len(seeds), 2), dtype=np.float64)
    for i, s in enumerate(seeds):
        d = by_seed[s]
        # delay_dropped = lat / n4 (same as PR20 / ana24: sum(lat)/sum(n4) per seed)
        arr[i, 0] = float(d["polls"])
        arr[i, 1] = float(d["lat"]) / float(d["n4"]) if d["n4"] > 0 else 0.0
    return arr


def frontier_gain_ci(rows_rule, rows_arm3, rows_arm6, rows_arm10, boot_n=2000, boot_seed=20261122):
    """Compute Frontier Gain (%) = 1 - delay_dropped(rule) / loglog_line(polls) with 95% bootstrap CI."""
    def agg(rows_list, idx=None):
        by_s = {}
        for r in rows_list:
            s = r["seed"]
            by_s.setdefault(s, []).append(r)
        seeds = sorted(by_s)
        if idx is not None:
            chosen = [seeds[i] for i in idx]
        else:
            chosen = seeds
        polls = 0
        lat = 0.0
        n4 = 0
        for s in chosen:
            for r in by_s[s]:
                polls += r["polls"]
                lat += r["lat_ms"]
                n4 += r["n4"]
        return polls / len(chosen), lat / n4

    def eval_gain(idx=None):
        p3, d3 = agg(rows_arm3, idx)
        p6, d6 = agg(rows_arm6, idx)
        p10, d10 = agg(rows_arm10, idx)
        pr, dr = agg(rows_rule, idx)
        pts = sorted([(p10, d10), (p6, d6), (p3, d3)], key=lambda x: x[0])
        if not (pts[0][1] > pts[1][1] > pts[2][1]):
            return None
        if pr < pts[0][0] or pr > pts[2][0]:
            return None
        # Piecewise log-log interpolation
        if pr <= pts[1][0]:
            x0, y0 = np.log(pts[0][0]), np.log(pts[0][1])
            x1, y1 = np.log(pts[1][0]), np.log(pts[1][1])
        else:
            x0, y0 = np.log(pts[1][0]), np.log(pts[1][1])
            x1, y1 = np.log(pts[2][0]), np.log(pts[2][1])
        t = (np.log(pr) - x0) / (x1 - x0)
        line_d = float(np.exp(y0 + t * (y1 - y0)))
        return (1.0 - dr / line_d) * 100.0

    pt = eval_gain(None)
    rng = np.random.default_rng(boot_seed)
    n_seeds = len({r["seed"] for r in rows_rule})
    mat = rng.integers(0, n_seeds, size=(boot_n, n_seeds))
    vals = []
    dropped = 0
    for row_idx in mat:
        g = eval_gain(row_idx.tolist())
        if g is None:
            dropped += 1
        else:
            vals.append(g)
    lo = float(np.percentile(vals, 2.5)) if vals else float("nan")
    hi = float(np.percentile(vals, 97.5)) if vals else float("nan")
    return pt, lo, hi, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True, help="Pairs of name=path.csv")
    args = ap.parse_args()

    seeds = list(range(81, 101))
    ev23_csv = os.path.join(EV23, "eval.csv")
    ev24_csv = os.path.join(EV24, "eval24.csv")

    arm3 = load_baseline_csv(ev23_csv, "const3.695", seeds)
    arm6 = load_baseline_csv(ev23_csv, "const6.000", seeds)
    arm10 = load_baseline_csv(ev23_csv, "const10.043", seeds)
    f_rows = load_baseline_csv(ev23_csv, "F", seeds)
    m_orig = load_baseline_csv(ev24_csv, "a", seeds)
    l_orig = load_baseline_csv(ev23_csv, "b", seeds)

    datasets = [
        ("const3.695", arm3),
        ("const6.000", arm6),
        ("const10.043", arm10),
        ("F (formula)", f_rows),
        ("L_orig (cand b)", l_orig),
        ("M_orig (cand a)", m_orig),
    ]
    for spec in args.csvs:
        name, path = spec.split("=", 1)
        import csv
        loaded = []
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                loaded.append({
                    "decider": name,
                    "seed": int(r["seed"]),
                    "stream": int(r["stream"]),
                    "n4": int(r["n4"]),
                    "c4": int(r["c4"]),
                    "lat_ms": float(r["lat_ms"]),
                    "censored_ms": float(r["censored_ms"]),
                    "polls": int(r["polls"]),
                    "delay_ms": float(r["delay_ms"]),
                    "score_ms": float(r["score_ms"]),
                    "score_dropped_ms": float(r["score_dropped_ms"]),
                    "reads": int(r["reads"]),
                    "sends": int(r["sends"]),
                    "ties": int(r["ties"]),
                    "n_short": int(r["n_short"]),
                    "n_mid": int(r["n_mid"]),
                    "n_long": int(r["n_long"]),
                })
        datasets.append((name, loaded))

    print("\n=== SUMMARY TABLE (seeds 81..100, 800 runs) ===")
    print(f"{'Model':20s} | {'Score (ms)':>10s} | {'Polls':>7s} | {'Delay (ms)':>10s} | {'Cens':>6s} | {'Gain % (95% CI)':>24s} | {'Ties':>6s} | {'Arms (S/M/L)'}")
    print("-" * 115)
    for name, rows in datasets:
        s = summarize_rows(rows)
        if name.startswith("const"):
            gain_str = "--"
        else:
            pt, lo, hi, dr = frontier_gain_ci(rows, arm3, arm6, arm10)
            gain_str = f"{pt:+6.2f}% [{lo:+.2f}, {hi:+.2f}]" if pt is not None else "no line"
        arms_str = f"{s['arm_shares'][0]:.3f}/{s['arm_shares'][1]:.3f}/{s['arm_shares'][2]:.3f}"
        print(f"{name:20s} | {s['mean_score_ms']:10.3f} | {s['mean_polls']:7.3f} | {s['mean_delay_ms']:10.3f} | "
              f"{s['censored_share']:6.4f} | {gain_str:>24s} | {s['tie_rate']:6.4f} | {arms_str}")

    print("\n=== PAIRED BOOTSTRAP COMPARISONS (seed unit, 2000 resamples) ===")
    for name, rows in datasets:
        if name.startswith("const") or name in ("F (formula)", "L_orig (cand b)", "M_orig (cand a)"):
            continue
        for ref_name, ref_rows in [("F", f_rows), ("M_orig", m_orig), ("L_orig", l_orig), ("const6.000", arm6)]:
            pb = paired_bootstrap(rows, ref_rows)
            print(f"  {name:16s} - {ref_name:10s}: {pb['diff_ms']:+9.3f} ms  95% CI [{pb['ci95'][0]:+9.3f}, {pb['ci95'][1]:+9.3f}]  ({pb['n_a_lower']}/20 seeds lower)")


if __name__ == "__main__":
    main()
