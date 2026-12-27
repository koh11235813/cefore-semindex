"""evidence/31: draw the period figures from wire31.py's wire_by_stage.csv.

Run with `PYTHONPATH=<checkout>/src` (for semindex.evalfig) and matplotlib installed:

    python3 fig31.py --stages results/wire_by_stage.csv --out results

Figures written (PNG):
- fig_ok_vs_wire.png: ok rate vs whole-network wire tx bytes per h0 record, one point per period,
  D = 20 s and D = 30 s panels, no limit and 100 kbps series (ev31 wire bytes only)
- fig_outcomes.png: stacked ok / stale_index / body_unreached per period, bandwidth x deadline panels
- fig_wire_vs_app.png: wire tx bytes vs application-level sync bytes (ctrl_sent) and all application
  bytes (total_all) per h0 record per period, and the wire / ctrl_sent ratio

Every number drawn is read off wire_by_stage.csv; nothing is recomputed here.
"""

from __future__ import annotations

import argparse
import csv
import os

from semindex.evalfig import PNG_DPI, _FONT_SIZE, _TEXT_PRIMARY, _TEXT_SECONDARY, _footnote, _new_figure, _style_axes

BWS = [("nobw", "no limit", "#257de0", "o", "-"), ("bw0p1", "100 kbps", "#d1495b", "s", "--")]
DS = [20, 30]
OUTCOMES = [
    ("ok_rate", "#257de0", "ok (body fetched)"),
    ("stale_index_rate", "#00b894", "stale_index (not indexed)"),
    ("body_unreached_rate", "#f47230", "body_unreached (indexed, body not fetched)"),
]
BOOT_NOTE = ("Error bars: 95% seed-level bootstrap percentile interval (2000 resamples, default_rng(20261208)), "
             "seeds 161-180, 20 runs per point. Wire bytes: tx bytes of all 8 switch ports in [t0+10 s, t0+130 s] "
             "/ h0 records created in the window.")  # fmt: skip


def load(path: str) -> dict[str, list[dict]]:
    """Rows per bandwidth, sorted by period; numeric columns as floats."""
    out: dict[str, list[dict]] = {}
    for r in csv.DictReader(open(path, newline="")):
        row = {}
        for k, v in r.items():
            try:
                row[k] = float(v)
            except ValueError:
                row[k] = v
        out.setdefault(r["bw"], []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: r["period_s"])
    return out


def ok_vs_wire(rows: dict[str, list[dict]]):
    """Figure (a): ok rate against wire bytes per h0, one point per period, per deadline panel."""
    fig = _new_figure(10.0, 4.6)
    axes = fig.subplots(1, 2, sharey=False)
    for ax, d in zip(axes, DS):
        _style_axes(ax)
        for bw, label, color, marker, ls in BWS:
            rs = rows[bw]
            x = [r["wire_tx_bytes_per_h0"] / 1000 for r in rs]
            y = [r[f"ok_rate_D{d}"] for r in rs]
            xerr = [[(r["wire_tx_bytes_per_h0"] - r["wire_tx_bytes_per_h0_boot_lo"]) / 1000 for r in rs],
                    [(r["wire_tx_bytes_per_h0_boot_hi"] - r["wire_tx_bytes_per_h0"]) / 1000 for r in rs]]  # fmt: skip
            yerr = [[r[f"ok_rate_D{d}"] - r[f"ok_boot_lo_D{d}"] for r in rs], [r[f"ok_boot_hi_D{d}"] - r[f"ok_rate_D{d}"] for r in rs]]
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, color=color, marker=marker, linestyle=ls, linewidth=1.6,
                        elinewidth=0.9, capsize=2.5, label=label, alpha=0.9, zorder=3)  # fmt: skip
            for r, xi, yi in zip(rs, x, y):
                dy = 10 if bw == "nobw" else -14
                ax.annotate(f"{r['period_s']:g} s", (xi, yi), textcoords="offset points", xytext=(6, dy),
                            fontsize=_FONT_SIZE - 1, color=color)  # fmt: skip
        ax.set_xlabel("wire tx KB per h0 record (all 8 switch ports)")
        ax.set_ylabel(f"ok rate (within D = {d} s)")
        ax.set_ylim(0.55, 1.01)
        ax.set_title(f"D = {d} s", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
        ax.legend(fontsize=_FONT_SIZE - 1, frameon=False, labelcolor=_TEXT_PRIMARY, loc="lower right")
    fig.suptitle("evidence/31: ok rate vs wire bytes, fixed-period diff sync 0.5-3.695 s",
                 fontsize=_FONT_SIZE + 2, color=_TEXT_PRIMARY)  # fmt: skip
    _footnote(fig, BOOT_NOTE)
    return fig


def outcomes(rows: dict[str, list[dict]]):
    """Figure (b): stacked ok / stale_index / body_unreached shares per period, bandwidth x deadline panels."""
    fig = _new_figure(10.0, 6.4)
    axes = fig.subplots(2, 2, sharey=True)
    for i, (bw, label, *_rest) in enumerate(BWS):
        rs = rows[bw]
        xs = list(range(len(rs)))
        for j, d in enumerate(DS):
            ax = axes[i][j]
            _style_axes(ax)
            bottom = [0.0] * len(rs)
            for col, color, olabel in OUTCOMES:
                v = [r[f"{col}_D{d}"] for r in rs]
                ax.bar(xs, v, bottom=bottom, color=color, width=0.65, label=olabel, zorder=3)
                if col != "ok_rate":
                    for x, b, vi in zip(xs, bottom, v):
                        if vi >= 0.012:
                            ax.text(x, b + vi / 2, f"{vi:.3f}", ha="center", va="center", fontsize=_FONT_SIZE - 2, color="white")
                else:
                    for x, vi in zip(xs, v):
                        ax.text(x, vi - 0.04, f"{vi:.3f}", ha="center", va="top", fontsize=_FONT_SIZE - 1, color="white")
                bottom = [b + vi for b, vi in zip(bottom, v)]
            ax.set_xticks(xs, [f"{r['period_s']:g} s" for r in rs], fontsize=_FONT_SIZE)
            ax.set_ylim(0.5, 1.0)
            ax.set_title(f"{label}, D = {d} s", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
            if j == 0:
                ax.set_ylabel("share of target records")
            if i == 1:
                ax.set_xlabel("fixed sync period")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=_FONT_SIZE - 1, labelcolor=_TEXT_PRIMARY)
    _footnote(fig, "evidence/31 outcome split per period; the y axis starts at 0.5. Shares of the zone1 target records created in the window, seeds 161-180 pooled "
                   "(460-461 records at D = 20 s, 393-394 at D = 30 s). Bars sum to 1.")  # fmt: skip
    return fig


def wire_vs_app(rows: dict[str, list[dict]]):
    """Figure (c): wire bytes and application bytes per h0 per period, and their ratios."""
    fig = _new_figure(10.0, 4.6)
    ax1, ax2 = fig.subplots(1, 2)
    for ax in (ax1, ax2):
        _style_axes(ax)
    series = [("wire_tx_bytes_per_h0", "wire tx (all switch ports)", "#3b3b98"),
              ("total_all_per_h0", "app: sync + body + probe (total_all)", "#00b894"),
              ("ctrl_sent_per_h0", "app: sync only (ctrl_sent)", "#f47230")]  # fmt: skip
    for bw, label, _c, marker, ls in BWS:
        rs = rows[bw]
        p = [r["period_s"] for r in rs]
        for col, slabel, color in series:
            ax1.plot(p, [r[col] / 1000 for r in rs], color=color, marker=marker, linestyle=ls, linewidth=1.5,
                     label=f"{slabel}, {label}", zorder=3)  # fmt: skip
        ax2.plot(p, [r["wire_over_ctrl_sent"] for r in rs], color="#3b3b98", marker=marker, linestyle=ls,
                 label=f"wire / ctrl_sent, {label}", zorder=3)  # fmt: skip
        ax2.plot(p, [r["wire_over_total_all"] for r in rs], color="#00b894", marker=marker, linestyle=ls,
                 label=f"wire / total_all, {label}", zorder=3)  # fmt: skip
    periods = [r["period_s"] for r in rows["nobw"]]
    for ax in (ax1, ax2):
        ax.set_xticks(periods, [f"{p:g}" for p in periods], fontsize=_FONT_SIZE)
        ax.set_xlabel("fixed sync period (s)")
    ax1.set_ylim(0, None)
    ax1.set_ylabel("KB per h0 record")
    ax1.set_title("Wire bytes and application bytes", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
    ax1.legend(fontsize=_FONT_SIZE - 2, frameon=False, labelcolor=_TEXT_PRIMARY, loc="upper right")
    ax2.set_ylim(1.75, 2.05)
    ax2.set_ylabel("ratio")
    ax2.set_title("Wire / application bytes", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
    ax2.legend(fontsize=_FONT_SIZE - 2, frameon=False, labelcolor=_TEXT_PRIMARY, loc="lower right")
    fig.suptitle("evidence/31: wire bytes vs application-level bytes per period", fontsize=_FONT_SIZE + 2, color=_TEXT_PRIMARY)
    _footnote(fig, "All three per h0 record, pooled over the same 20 runs per stage. Wire bytes count every hop "
                   "and the Ethernet/IP/UDP/Cefore headers; ctrl_sent and total_all count names and payloads "
                   "once at the sender. Solid: no limit; dashed: 100 kbps.")  # fmt: skip
    return fig


def main() -> int:
    """Entry point: read wire_by_stage.csv and write the three PNGs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stages", required=True, help="wire31.py's wire_by_stage.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = load(args.stages)
    for stem, make in (("fig_ok_vs_wire", ok_vs_wire), ("fig_outcomes", outcomes), ("fig_wire_vs_app", wire_vs_app)):
        path = os.path.join(args.out, f"{stem}.png")
        make(rows).savefig(path, dpi=PNG_DPI)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
