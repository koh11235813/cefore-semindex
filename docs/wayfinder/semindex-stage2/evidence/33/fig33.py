#!/usr/bin/env python3
"""Draw evidence/33's two figures from results/wire_by_run.csv, with curve33.py's own statistics.

fig_curve.png     pooled ok (D20, D30) with seed-bootstrap 95 % bands, the two families, and wire
                  bytes per h0 record on a second axis.
fig_crossing.png  the rescaled monotone ok gain g(p) and rescaled wire cost c(p), with T*.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import curve33 as c  # noqa: E402


def main(res: str) -> None:
    """Write both figures into the results directory."""
    d = c.load(os.path.join(res, "wire_by_run.csv"))
    rng = np.random.default_rng(c.RNG_SEED)
    n = len(c.SEEDS)
    draws = [rng.integers(0, n, n) for _ in range(c.N_BOOT)]
    full = np.arange(n)
    p = c.PERIODS

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for dl, col in (("D20", "C0"), ("D30", "C2")):
        r0 = c.pooled(d, full, dl)
        bs = np.array([c.pooled(d, i, dl) for i in draws])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        ax.fill_between(p, lo, hi, color=col, alpha=0.2)
        ax.plot(p, r0, "o-", color=col, label=f"pooled ok, D = {dl[1:]} s")
    rf = c.per_family(d, full, "D20")
    ax.plot(p, rf[0], "--", color="C0", alpha=0.6, label="uniform 8-12 s, D = 20 s")
    ax.plot(p, rf[1], ":", color="C0", alpha=0.8, label="exponential mean 10 s, D = 20 s")
    ax.set_xlabel("state-poll period (s)")
    ax.set_ylabel("ok rate")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    w0 = c.wire(d, full) / 1000
    ax2.plot(p, w0, "s-", color="C3", label="wire bytes per h0 record (KB)")
    ax2.set_ylabel("wire bytes per h0 record (KB)", color="C3")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set_title("ev33: 100 kbps, seeds 201-240, bands = seed bootstrap 95 %")
    fig.tight_layout()
    fig.savefig(os.path.join(res, "fig_curve.png"))
    plt.close(fig)

    r0 = c.pooled(d, full, "D20")
    iso = c.monotone_down(r0)
    g = (iso - iso[-1]) / (iso[0] - iso[-1])
    w = c.wire(d, full)
    cc = (w - w[-1]) / (w[0] - w[-1])
    t = c.crossing(r0, w)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot(p, g, "o-", label="g: share of the 1.4 -> 0.5 s ok gain (monotone fit, D = 20 s)")
    ax.plot(p, cc, "s-", color="C3", label="c: share of the 1.4 -> 0.5 s wire increase")
    ax.plot(p, (r0 - r0[-1]) / (r0[0] - r0[-1]), "x", color="C0", alpha=0.5,
            label="raw pooled ok, same rescaling")
    if not isinstance(t, str):
        ax.axvline(t, color="gray", ls="--")
        ax.text(t, 0.02, f" T* = {t:.1f} s", va="bottom")
    ax.set_xlabel("state-poll period (s)")
    ax.set_ylabel("share (0 at 1.4 s, 1 at 0.5 s)")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(res, "fig_crossing.png"))
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
