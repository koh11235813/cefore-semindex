#!/usr/bin/env python3
"""Draw ev32 ok-vs-period and ok-vs-wire figures from results/wire_by_stage.csv only."""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMS = [("u10", "uniform 8-12 s"), ("e10", "exponential mean 10 s"),
        ("g10", "lognormal mean 10 s, sigma 1.5"), ("e20", "exponential mean 20 s")]
BWS = [("010", "10 kbps"), ("030", "30 kbps"), ("100", "100 kbps")]
PERIODS = [("1p0", 1.0), ("1p5", 1.5), ("2p0", 2.0), ("3p0", 3.0)]


def main(res):
    """Write fig_ok_vs_period.png and fig_ok_vs_wire.png into the results dir."""
    rows = {r["stage"]: r for r in csv.DictReader(open(os.path.join(res, "wire_by_stage.csv")))}
    for name, xkey in (("fig_ok_vs_period.png", None), ("fig_ok_vs_wire.png", "wire")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey="row", dpi=150)
        for row, d in enumerate(("20", "30")):
            for col, (bw, bwl) in enumerate(BWS):
                ax = axes[row][col]
                for fam, faml in FAMS:
                    pts = [(t, rows[f"s32{fam}t{tk}k{bw}"]) for tk, t in PERIODS
                           if f"s32{fam}t{tk}k{bw}" in rows]
                    if not pts:
                        continue
                    xs = [float(r["wire_tx_bytes_per_h0"]) / 1000 if xkey else t for t, r in pts]
                    ys = [float(r[f"ok_rate_D{d}"]) for _, r in pts]
                    lo = [y - float(r[f"ok_boot_lo_D{d}"]) for y, (_, r) in zip(ys, pts)]
                    hi = [float(r[f"ok_boot_hi_D{d}"]) - y for y, (_, r) in zip(ys, pts)]
                    ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=faml)
                    if xkey:
                        for (t, _), x, y in zip(pts, xs, ys):
                            ax.annotate(f"{t:g}s", (x, y), fontsize=7,
                                        xytext=(3, 3), textcoords="offset points")
                ax.set_title(f"{bwl}, D = {d} s")
                ax.set_xlabel("wire bytes per h0 record (KB)" if xkey else "state-poll period (s)")
                if col == 0:
                    ax.set_ylabel("ok rate")
                ax.grid(alpha=0.3)
        axes[0][2].legend(fontsize=8)
        fig.suptitle("ev32: seeds 181-200, p = 0.2, wv; bars = seed bootstrap 95 %")
        fig.tight_layout()
        fig.savefig(os.path.join(res, name))
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
