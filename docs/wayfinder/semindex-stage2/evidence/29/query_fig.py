"""evidence/29: draw spec.md's figures from query_ana.py's summary.csv.

Run with `PYTHONPATH=<checkout>/src` and the `plot` extra installed:

    python3 query_fig.py --summary <ana-out>/summary.csv --prefix s29 --out <dir>

Stage names are <prefix><arm>_<bw>, arm one of ARMS and bw one of BANDWIDTHS
(the production sweep uses prefix s29, the trial t29); other stages are ignored.
Two kinds of figure, each written as PNG and SVG:

- fig_ok_vs_bytes_<bw>_D<D>: per bandwidth and per D, the ok rate against sync
  bytes per h0 record (log x). The three full-sync periods form one line, the
  three fixed-period diff-sync periods another; T37r and F are lone markers.
  Error bars are the seed-bootstrap 95% interval (ok_boot_lo / ok_boot_hi).
- fig_outcomes_D<D>: per D, one panel per bandwidth with a stacked bar per arm:
  ok, body_unreached and stale_index as shares of the targets.

Every number drawn is read off summary.csv; nothing is recomputed here.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys

from semindex.evalfig import PNG_DPI, _FONT_SIZE, _TEXT_PRIMARY, _TEXT_SECONDARY, _footnote, _new_figure, _style_axes

# (arm suffix, family, legend/axis label, full-sync or diff period in seconds or None)
ARMS = [
    ("full3p695", "full", "full 3.695 s", 3.695),
    ("full6p0", "full", "full 6.0 s", 6.0),
    ("full10p043", "full", "full 10.043 s", 10.043),
    ("b3p695", "diff", "diff 3.695 s", 3.695),
    ("b6p0", "diff", "diff 6.0 s", 6.0),
    ("b10p043", "diff", "diff 10.043 s", 10.043),
    ("t37r", "t37r", "T37r", None),
    ("f", "f", "F", None),
]
BANDWIDTHS = [("nobw", "no limit"), ("bw0p01", "10 kbps"), ("bw0p1", "100 kbps"), ("bw1p0", "1 Mbps")]
# Categorical slots 1-4 of the dataviz reference palette, validated for CVD
# separation on white; slots 2-4 sit under 3:1 contrast, so every family also
# has its own marker and a legend entry, and identity never rests on color.
FAMILY_STYLE = {
    "full": ("#257de0", "o", "full-index sync (3 periods)"),
    "diff": ("#f47230", "s", "fixed-period diff sync (3 periods)"),
    "t37r": ("#00b894", "D", "diff sync, rule T37r"),
    "f": ("#f2a600", "^", "diff sync, formula F"),
}
OUTCOMES = [
    ("ok", "#257de0", "ok (body fetched)"),
    ("body_unreached", "#f47230", "body_unreached (indexed, body not fetched)"),
    ("stale_index", "#00b894", "stale_index (not indexed)"),
]
BOOT_NOTE = (
    "Error bars: 95% percentile interval of a bootstrap over seeds (2000 resamples, runs drawn with replacement). "
    "x: application-level sync bytes sent by all nodes in the window / records h0 created in the window; "
    "body fetches are not counted."
)


def _num(text: str) -> float | None:
    """A summary.csv cell as a float; None for an empty cell."""
    return float(text) if text != "" else None


def read_summary(path: str, prefix: str) -> dict[tuple[str, str, float], dict]:
    """(arm, bw, D) -> summary row with numeric cells as floats, for the stages named <prefix><arm>_<bw>."""
    arms = "|".join(a for a, *_ in ARMS)
    bws = "|".join(b for b, _ in BANDWIDTHS)
    name = re.compile(rf"^{re.escape(prefix)}({arms})_({bws})$")
    rows = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            m = name.match(row["stage"])
            if not m:
                continue
            parsed = {k: (v if k == "stage" else _num(v)) for k, v in row.items()}
            rows[(m.group(1), m.group(2), parsed["deadline_s"])] = parsed
    return rows


def _save(fig, out: str, stem: str) -> list[str]:
    """Write `fig` as <stem>.png and <stem>.svg into `out`; return both paths."""
    paths = []
    for ext in ("png", "svg"):
        path = os.path.join(out, f"{stem}.{ext}")
        fig.savefig(path, dpi=PNG_DPI, facecolor="white")
        paths.append(path)
    return paths


def _n_note(rows: list[dict]) -> str:
    """'n runs per arm a-b, targets per arm c-d' over the rows drawn."""
    runs = sorted({int(r["n_runs"]) for r in rows})
    targets = sorted({int(r["n_targets"]) for r in rows})
    return f"Runs per arm: {runs[0]}-{runs[-1]}; targets per arm: {targets[0]}-{targets[-1]}."


def ok_vs_bytes_figure(rows: dict, bw: str, bw_label: str, d: float, prefix: str):
    """One axes: ok rate vs bytes per h0 record for every arm present at (bw, D); None when no arm has both."""
    drawn = []
    fig = _new_figure(6.4, 4.6)
    ax = fig.add_subplot()
    _style_axes(ax)
    for family, (color, marker, label) in FAMILY_STYLE.items():
        pts = []
        for arm, fam, arm_label, period in ARMS:
            r = rows.get((arm, bw, d))
            if fam != family or r is None or r["ok_rate"] is None or r["bytes_per_h0_record"] is None:
                continue
            pts.append((r, arm_label, period))
        if not pts:
            continue
        drawn.extend(r for r, _, _ in pts)
        xs = [r["bytes_per_h0_record"] for r, _, _ in pts]
        ys = [r["ok_rate"] for r, _, _ in pts]
        yerr = [
            [y - (r["ok_boot_lo"] if r["ok_boot_lo"] is not None else y) for (r, _, _), y in zip(pts, ys)],
            [(r["ok_boot_hi"] if r["ok_boot_hi"] is not None else y) - y for (r, _, _), y in zip(pts, ys)],
        ]
        ax.errorbar(
            xs, ys, yerr=yerr, color=color, marker=marker, markersize=7, markeredgecolor="white",
            linewidth=2 if len(pts) > 1 else 0, elinewidth=1.2, capsize=3, label=label, zorder=3,
        )  # fmt: skip
        for (r, _, period), x, y in zip(pts, xs, ys):
            if period is not None:
                ax.annotate(f"{period:g} s", (x, y), xytext=(6, 4), textcoords="offset points",
                            fontsize=_FONT_SIZE - 1, color=_TEXT_SECONDARY)  # fmt: skip
    if not drawn:
        return None
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("sync bytes per h0 record (bytes, log scale)")
    ax.set_ylabel(f"ok rate: share of targets fetched within D = {d:g} s")
    ax.set_title(f"Within-deadline retrieval vs sync cost, bandwidth {bw_label}, D = {d:g} s ({prefix}*)",
                 fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)  # fmt: skip
    ax.legend(fontsize=_FONT_SIZE - 1, frameon=False, labelcolor=_TEXT_PRIMARY, loc="best")
    _footnote(fig, f"{_n_note(drawn)} Labels give the sync period. {BOOT_NOTE}")
    return fig


def outcomes_figure(rows: dict, d: float, prefix: str):
    """One panel per bandwidth present at D, a stacked bar per arm; None when no row has the three rates."""
    bws = [(b, lab) for b, lab in BANDWIDTHS if any(rows.get((a, b, d)) for a, *_ in ARMS)]
    if not bws:
        return None
    fig = _new_figure(3.2 * len(bws) + 2.6, 4.8)
    axes = fig.subplots(1, len(bws), sharey=True, squeeze=False)[0]
    drawn = []
    for ax, (bw, bw_label) in zip(axes, bws):
        _style_axes(ax)
        ax.grid(False, axis="x")
        labels = [label for _, _, label, _ in ARMS]
        for i, (arm, *_rest) in enumerate(ARMS):
            r = rows.get((arm, bw, d))
            if r is None or any(r[f"{c}_rate"] is None for c, _, _ in OUTCOMES):
                continue
            drawn.append(r)
            bottom = 0.0
            for c, color, legend in OUTCOMES:
                ax.bar(i, r[f"{c}_rate"], bottom=bottom, width=0.75, color=color, edgecolor="white",
                       linewidth=1.0, label=legend)  # fmt: skip
                bottom += r[f"{c}_rate"]
        ax.set_xticks(range(len(ARMS)), labels, rotation=60, ha="right", fontsize=_FONT_SIZE - 1)
        ax.set_title(f"bandwidth {bw_label}", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
        ax.set_ylim(0, 1.0)
    if not drawn:
        return None
    axes[0].set_ylabel(f"share of targets (D = {d:g} s)")
    handles, legends = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in legends:
                handles.append(h)
                legends.append(lab)
    fig.legend(handles, legends, loc="outside right center", ncols=1, fontsize=_FONT_SIZE - 1, frameon=False,
               labelcolor=_TEXT_PRIMARY)  # fmt: skip
    fig.suptitle(f"Outcome of each target within D = {d:g} s, per arm and bandwidth ({prefix}*)",
                 fontsize=_FONT_SIZE + 2, color=_TEXT_PRIMARY)  # fmt: skip
    _footnote(fig, f"{_n_note(drawn)} Each class is judged within D of the record's creation; pooled counts over runs, "
                   "so the three shares sum to 1 per bar.")
    return fig


def main(argv: list[str] | None = None) -> int:
    """Read summary.csv and write every figure that has data; prints the written paths."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", required=True, help="query_ana.py's summary.csv")
    parser.add_argument("--prefix", default="s29", help="stage name prefix (s29 for production, t29 for the trial)")
    parser.add_argument("--out", required=True, help="directory the PNG and SVG files are written to")
    args = parser.parse_args(argv)
    rows = read_summary(args.summary, args.prefix)
    if not rows:
        print(f"query_fig: no stage in {args.summary} matches {args.prefix}<arm>_<bw>", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)
    written = []
    for d in sorted({d for _, _, d in rows}):
        for bw, bw_label in BANDWIDTHS:
            fig = ok_vs_bytes_figure(rows, bw, bw_label, d, args.prefix)
            if fig is not None:
                written += _save(fig, args.out, f"fig_ok_vs_bytes_{bw}_D{d:g}")
        fig = outcomes_figure(rows, d, args.prefix)
        if fig is not None:
            written += _save(fig, args.out, f"fig_outcomes_D{d:g}")
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
