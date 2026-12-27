"""evidence/30: draw sensitivity figures from ana30.py comparison.csv.

Run with `PYTHONPATH=<checkout>/src` and the `plot` extra installed:

    python3 fig30.py --comparison /home/lab_shared/ev30-ana/comparison.csv --out /home/lab_shared/ev30-ana
    python3 fig30.py --selftest

Figures written (each as PNG and SVG):
- fig_fixed_period_sensitivity_D<D>: ok rate and sync cost vs fixed sync period (2.0-10.043 s)
- fig_rule_grid_heatmap_<bw>_D<D>: 24-cell reset-on-timeout rule grid (i_min_s x factor x i_max_s)
- fig_ok_vs_bytes_<bw>_D<D>: all 34 arms (ev29 8 + ev30 26), ok rate vs sync bytes/h0 record
- fig_outcomes_<bw>_D<D>: horizontal stacked outcomes (ok / body_unreached / stale_index) for all 34 arms

Every number drawn is read off comparison.csv; nothing is recomputed here.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile

import matplotlib.patches as mpatches
import numpy as np

from semindex.evalfig import (
    PNG_DPI,
    _FONT_SIZE,
    _TEXT_PRIMARY,
    _TEXT_SECONDARY,
    _footnote,
    _new_figure,
    _style_axes,
)

BANDWIDTHS = [("nobw", "no limit"), ("bw0p1", "100 kbps")]
IMINS = [2.0, 2.7, 3.695]
FACTORS = [1.25, 1.5, 2.0, 3.0]
IMAXS = [6.0, 10.043]

OUTCOMES = [
    ("ok", "#257de0", "ok (body fetched)"),
    ("body_unreached", "#f47230", "body_unreached (indexed, body not fetched)"),
    ("stale_index", "#00b894", "stale_index (not indexed)"),
]

IMIN_COLORS = {
    2.0: "#009e73",
    2.7: "#0072b2",
    3.695: "#cc79a7",
}

BOOT_NOTE = (
    "Error bars: 95% seed-level bootstrap percentile interval (2000 resamples, default_rng(20261208)). "
    "Sync bytes: application-level sync bytes sent by all nodes in window / h0 records created in window."
)


def _num(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


def read_comparison(path: str) -> list[dict]:
    str_cols = {"stage", "arm", "source", "family", "label", "bw", "bw_label"}
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: (v if k in str_cols else _num(v)) for k, v in row.items()})
    return rows


def _save(fig, out: str, stem: str) -> list[str]:
    paths = []
    for ext in ("png", "svg"):
        path = os.path.join(out, f"{stem}.{ext}")
        fig.savefig(path, dpi=PNG_DPI, facecolor="white")
        paths.append(path)
    return paths


def _n_note(rows: list[dict]) -> str:
    runs = sorted({int(r["n_runs"]) for r in rows if r["n_runs"] is not None})
    targets = sorted({int(r["n_targets"]) for r in rows if r["n_targets"] is not None})
    if not runs:
        return ""
    r_txt = f"{runs[0]}" if runs[0] == runs[-1] else f"{runs[0]}-{runs[-1]}"
    t_txt = f"{targets[0]}" if targets[0] == targets[-1] else f"{targets[0]}-{targets[-1]}"
    return f"Runs per arm: {r_txt}; targets per arm: {t_txt}."


def fixed_period_figure(rows: list[dict], d: float):
    """Left: ok rate vs fixed sync period; Right: sync KB/h0-record vs fixed sync period."""
    sub = [
        r for r in rows
        if r["deadline_s"] == d
        and r["family"] in ("diff_fixed", "full")
        and r["ok_rate"] is not None
        and r["period_s"] is not None
    ]
    if not sub:
        return None
    fig = _new_figure(10.5, 4.5)
    ax1, ax2 = fig.subplots(1, 2)
    for ax in (ax1, ax2):
        _style_axes(ax)

    series = [
        ("diff_fixed", "nobw", "#f47230", "o", "-", "diff sync, no limit (7 periods)"),
        ("diff_fixed", "bw0p1", "#d9480f", "s", "--", "diff sync, 100 kbps (7 periods)"),
        ("full", "nobw", "#257de0", "^", "-", "full-index sync, no limit (ev29, 3 periods)"),
        ("full", "bw0p1", "#1b4f9c", "v", "--", "full-index sync, 100 kbps (ev29, 3 periods)"),
    ]
    drawn = []
    for fam, bw, color, marker, ls, label in series:
        pts = sorted(
            [r for r in sub if r["family"] == fam and r["bw"] == bw],
            key=lambda r: r["period_s"],
        )
        if not pts:
            continue
        drawn.extend(pts)
        xs = [r["period_s"] for r in pts]
        ys = [r["ok_rate"] for r in pts]
        yerr = [
            [y - (r["ok_boot_lo"] if r["ok_boot_lo"] is not None else y) for r, y in zip(pts, ys)],
            [(r["ok_boot_hi"] if r["ok_boot_hi"] is not None else y) - y for r, y in zip(pts, ys)],
        ]
        ax1.errorbar(
            xs, ys, yerr=yerr, color=color, marker=marker, linestyle=ls,
            markersize=6, markeredgecolor="white", linewidth=1.8, elinewidth=1.1,
            capsize=3, label=label, zorder=3,
        )
        bpts = [r for r in pts if r["bytes_per_h0_record"] is not None]
        if bpts:
            bxs = [r["period_s"] for r in bpts]
            bys = [r["bytes_per_h0_record"] / 1000.0 for r in bpts]
            byerr = [
                [
                    y - ((r["bytes_per_h0_record_boot_lo"] / 1000.0) if r["bytes_per_h0_record_boot_lo"] is not None else y)
                    for r, y in zip(bpts, bys)
                ],
                [
                    ((r["bytes_per_h0_record_boot_hi"] / 1000.0) if r["bytes_per_h0_record_boot_hi"] is not None else y) - y
                    for r, y in zip(bpts, bys)
                ],
            ]
            ax2.errorbar(
                bxs, bys, yerr=byerr, color=color, marker=marker, linestyle=ls,
                markersize=6, markeredgecolor="white", linewidth=1.8, elinewidth=1.1,
                capsize=3, label=label, zorder=3,
            )

    periods = sorted({r["period_s"] for r in drawn})
    for ax in (ax1, ax2):
        ax.set_xticks(periods, [f"{p:g}" for p in periods], fontsize=_FONT_SIZE - 1)
        ax.set_xlabel("fixed sync period (s)")
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel(f"ok rate (within D = {d:g} s)")
    ax1.set_title("Retrieval rate vs fixed period", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
    ax2.set_yscale("log")
    ax2.set_ylabel("sync KB per h0 record (log scale)")
    ax2.set_title("Sync traffic vs fixed period", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
    ax1.legend(fontsize=_FONT_SIZE - 1, frameon=False, labelcolor=_TEXT_PRIMARY, loc="lower left")
    fig.suptitle(
        f"Sensitivity to fixed sync period (D = {d:g} s, ev29 + ev30)",
        fontsize=_FONT_SIZE + 2, color=_TEXT_PRIMARY,
    )
    _footnote(fig, f"{_n_note(drawn)} {BOOT_NOTE}")
    return fig


def rule_grid_heatmap_figure(rows: list[dict], bw: str, bw_label: str, d: float):
    """Side-by-side heatmaps for i_max_s = 6.0 s and 10.043 s across i_min_s x factor."""
    sub = [
        r for r in rows
        if r["deadline_s"] == d and r["bw"] == bw and r["family"] == "rule_reset" and r["ok_rate"] is not None
    ]
    if not sub:
        return None
    by_key = {(r["i_min_s"], r["factor"], r["i_max_s"]): r for r in sub}

    fig = _new_figure(10.2, 4.6)
    axes = fig.subplots(1, 2, sharey=True)
    im = None
    for ax, imax in zip(axes, IMAXS):
        mat = np.full((len(IMINS), len(FACTORS)), np.nan)
        for ri, imin in enumerate(IMINS):
            for ci, fac in enumerate(FACTORS):
                r = by_key.get((imin, fac, imax))
                if r is not None and r["ok_rate"] is not None:
                    mat[ri, ci] = r["ok_rate"]
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(FACTORS)), [f"x{f:g}" for f in FACTORS], fontsize=_FONT_SIZE)
        ax.set_yticks(range(len(IMINS)), [f"{m:g} s" for m in IMINS], fontsize=_FONT_SIZE)
        ax.set_xlabel("backoff factor")
        ax.set_title(f"i_max = {imax:g} s", fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY)
        for ri, imin in enumerate(IMINS):
            for ci, fac in enumerate(FACTORS):
                r = by_key.get((imin, fac, imax))
                val = mat[ri, ci]
                if r is None or math.isnan(val):
                    ax.text(ci, ri, "—", ha="center", va="center", color="#666666", fontsize=_FONT_SIZE)
                    continue
                txt_color = "white" if val < 0.55 else "#111111"
                tag = ""
                if r["arm"] == "t37r":
                    tag = "\n[T37r, ev29]"
                elif r["arm"] == "f":
                    tag = "\n[F, ev29]"
                kb = f"\n{r['bytes_per_h0_record'] / 1000.0:.2f} KB" if r["bytes_per_h0_record"] is not None else ""
                lo = r["ok_boot_lo"]
                hi = r["ok_boot_hi"]
                ci_txt = f"\n[{lo:.2f}, {hi:.2f}]" if lo is not None and hi is not None else ""
                ax.text(
                    ci, ri, f"{val:.2f}{ci_txt}{kb}{tag}",
                    ha="center", va="center", color=txt_color, fontsize=_FONT_SIZE - 2,
                )
                if r["source"] == "ev29":
                    rect = mpatches.Rectangle(
                        (ci - 0.48, ri - 0.48), 0.96, 0.96,
                        fill=False, edgecolor="#ffd43b", linewidth=2.0,
                    )
                    ax.add_patch(rect)
    axes[0].set_ylabel("i_min_s")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
        cbar.set_label(f"ok rate (D = {d:g} s)", fontsize=_FONT_SIZE)
    fig.suptitle(
        f"Reset-on-timeout poll-rule grid: ok rate, bandwidth {bw_label}, D = {d:g} s",
        fontsize=_FONT_SIZE + 2, color=_TEXT_PRIMARY,
    )
    _footnote(
        fig,
        f"{_n_note(sub)} Yellow box = reused evidence/29 arms (T37r and F). "
        "Cell text: ok rate, [95% seed-bootstrap CI], sync KB/h0 record.",
    )
    return fig


def ok_vs_bytes_figure(rows: list[dict], bw: str, bw_label: str, d: float):
    """All 34 arms: ok rate vs sync bytes per h0 record (log x)."""
    sub = [
        r for r in rows
        if r["deadline_s"] == d
        and r["bw"] == bw
        and r["ok_rate"] is not None
        and r["bytes_per_h0_record"] is not None
    ]
    if not sub:
        return None
    fig = _new_figure(7.8, 5.2)
    ax = fig.add_subplot()
    _style_axes(ax)

    # Full-index sync curve (ev29)
    full_pts = sorted([r for r in sub if r["family"] == "full"], key=lambda r: r["period_s"])
    if full_pts:
        xs = [r["bytes_per_h0_record"] for r in full_pts]
        ys = [r["ok_rate"] for r in full_pts]
        yerr = [
            [y - (r["ok_boot_lo"] if r["ok_boot_lo"] is not None else y) for r, y in zip(full_pts, ys)],
            [(r["ok_boot_hi"] if r["ok_boot_hi"] is not None else y) - y for r, y in zip(full_pts, ys)],
        ]
        ax.errorbar(
            xs, ys, yerr=yerr, color="#257de0", marker="o", markersize=6.5, markeredgecolor="white",
            linewidth=1.8, elinewidth=1.0, capsize=2.5, label="full-index sync (ev29, 3 periods)", zorder=3,
        )
        for r, x, y in zip(full_pts, xs, ys):
            ax.annotate(
                f"{r['period_s']:g}s", (x, y), xytext=(5, 3), textcoords="offset points",
                fontsize=_FONT_SIZE - 2, color=_TEXT_SECONDARY,
            )

    # Fixed-period diff sync curve (ev29 + ev30, 7 periods)
    diff_pts = sorted([r for r in sub if r["family"] == "diff_fixed"], key=lambda r: r["period_s"])
    if diff_pts:
        xs = [r["bytes_per_h0_record"] for r in diff_pts]
        ys = [r["ok_rate"] for r in diff_pts]
        yerr = [
            [y - (r["ok_boot_lo"] if r["ok_boot_lo"] is not None else y) for r, y in zip(diff_pts, ys)],
            [(r["ok_boot_hi"] if r["ok_boot_hi"] is not None else y) - y for r, y in zip(diff_pts, ys)],
        ]
        ax.errorbar(
            xs, ys, yerr=yerr, color="#f47230", marker="s", markersize=6.5, markeredgecolor="white",
            linewidth=1.8, elinewidth=1.0, capsize=2.5, label="fixed diff sync (7 periods, 2.0-10.043 s)", zorder=4,
        )
        for r, x, y in zip(diff_pts, xs, ys):
            ax.annotate(
                f"{r['period_s']:g}s", (x, y), xytext=(-22, 4), textcoords="offset points",
                fontsize=_FONT_SIZE - 2, color="#b84a14",
            )

    # 24 rule_reset points colored by i_min_s, shaped by i_max_s
    for imin in IMINS:
        for imax, marker in ((6.0, "D"), (10.043, "^")):
            pts = [
                r for r in sub
                if r["family"] == "rule_reset" and r["i_min_s"] == imin and r["i_max_s"] == imax
            ]
            if not pts:
                continue
            xs = [r["bytes_per_h0_record"] for r in pts]
            ys = [r["ok_rate"] for r in pts]
            ax.scatter(
                xs, ys, color=IMIN_COLORS[imin], marker=marker, s=42, alpha=0.88,
                edgecolors="white", linewidths=0.6,
                label=f"rule i_min={imin:g}s, i_max={imax:g}s", zorder=5,
            )

    # Highlight ev29 T37r and F
    for r in sub:
        if r["arm"] in ("t37r", "f"):
            ax.scatter(
                [r["bytes_per_h0_record"]], [r["ok_rate"]],
                facecolors="none", edgecolors="#111111", s=110, linewidths=1.4, zorder=6,
            )
            tag = "T37r" if r["arm"] == "t37r" else "F"
            ax.annotate(
                tag, (r["bytes_per_h0_record"], r["ok_rate"]), xytext=(6, -10),
                textcoords="offset points", fontsize=_FONT_SIZE - 1, fontweight="bold", color=_TEXT_PRIMARY,
            )

    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("sync bytes per h0 record (bytes, log scale)")
    ax.set_ylabel(f"ok rate (within D = {d:g} s)")
    ax.set_title(
        f"All 34 settings: ok rate vs sync cost, bandwidth {bw_label}, D = {d:g} s",
        fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY,
    )
    ax.legend(fontsize=_FONT_SIZE - 2, frameon=False, labelcolor=_TEXT_PRIMARY, loc="best", ncols=2)
    _footnote(fig, f"{_n_note(sub)} Circled markers = reused evidence/29 T37r and F. {BOOT_NOTE}")
    return fig


def outcomes_figure(rows: list[dict], bw: str, bw_label: str, d: float):
    """Horizontal stacked bar chart across all arms present at (bw, D)."""
    sub = [
        r for r in rows
        if r["deadline_s"] == d
        and r["bw"] == bw
        and all(r[f"{c}_rate"] is not None for c, _, _ in OUTCOMES)
    ]
    if not sub:
        return None
    fig_h = max(4.5, 0.28 * len(sub) + 1.8)
    fig = _new_figure(9.0, fig_h)
    ax = fig.add_subplot()
    _style_axes(ax)
    ax.grid(False, axis="y")

    y_pos = list(range(len(sub)))
    for i, r in enumerate(sub):
        left = 0.0
        for c, color, legend in OUTCOMES:
            val = r[f"{c}_rate"]
            ax.barh(
                i, val, left=left, height=0.74, color=color, edgecolor="white", linewidth=0.6,
                label=legend if i == 0 else None,
            )
            left += val

    # Visual separators between arm groups
    prev_group = None
    for i, r in enumerate(sub):
        grp = (r["family"], r["i_max_s"])
        if prev_group is not None and grp != prev_group:
            ax.axhline(i - 0.5, color="#888888", linestyle="--", linewidth=0.7, alpha=0.7)
        prev_group = grp

    labels = [f"{r['label']} [{r['source']}]" for r in sub]
    ax.set_yticks(y_pos, labels, fontsize=_FONT_SIZE - 1.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(f"share of targets (D = {d:g} s)")
    ax.set_title(
        f"Target outcomes within D = {d:g} s, bandwidth {bw_label} (all {len(sub)} arms)",
        fontsize=_FONT_SIZE + 1, color=_TEXT_PRIMARY,
    )
    ax.legend(fontsize=_FONT_SIZE - 1, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=3)
    _footnote(fig, f"{_n_note(sub)} Shares are pooled counts over runs and sum to 1 per bar.")
    return fig


def selftest() -> int:
    """Render all figure families on synthetic 68-stage data and check outputs."""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    ana_path = os.path.join(here, "ana30.py")
    spec = importlib.util.spec_from_file_location("ev30_ana30", ana_path)
    ana = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ana
    spec.loader.exec_module(ana)

    rows = []
    for i, arm in enumerate(ana.ARMS):
        for bw, bw_label in BANDWIDTHS:
            for d in (20.0, 30.0):
                base_ok = max(0.1, min(0.9, 0.75 - 0.015 * i + (0.1 if d == 30.0 else 0.0) - (0.08 if bw == "bw0p1" else 0.0)))
                stale = max(0.05, 1.0 - base_ok - 0.1)
                body_u = max(0.0, 1.0 - base_ok - stale)
                b_rec = 30000.0 if arm.family == "full" else 2600.0 + 40.0 * (i % 7)
                rows.append({
                    "stage": arm.stage(bw),
                    "arm": arm.arm,
                    "source": arm.source,
                    "family": arm.family,
                    "label": arm.label,
                    "bw": bw,
                    "bw_label": bw_label,
                    "period_s": arm.period_s,
                    "i_min_s": arm.i_min_s,
                    "factor": arm.factor,
                    "i_max_s": arm.i_max_s,
                    "deadline_s": d,
                    "n_runs": 20,
                    "n_targets": 460,
                    "n_discovered": int(460 * (1 - stale)),
                    "discovered_rate": 1 - stale,
                    "discovered_lo": 0.0, "discovered_hi": 1.0, "discovered_boot_lo": 0.0, "discovered_boot_hi": 1.0,
                    "ok_rate": base_ok,
                    "ok_lo": max(0.0, base_ok - 0.04), "ok_hi": min(1.0, base_ok + 0.04),
                    "ok_boot_lo": max(0.0, base_ok - 0.06), "ok_boot_hi": min(1.0, base_ok + 0.06),
                    "stale_index_rate": stale,
                    "stale_index_lo": 0.0, "stale_index_hi": 1.0, "stale_index_boot_lo": 0.0, "stale_index_boot_hi": 1.0,
                    "body_unreached_rate": body_u,
                    "body_unreached_lo": 0.0, "body_unreached_hi": 1.0, "body_unreached_boot_lo": 0.0, "body_unreached_boot_hi": 1.0,
                    "n_ok": int(460 * base_ok),
                    "n_stale_index": int(460 * stale),
                    "n_body_unreached": int(460 * body_u),
                    "n_runs_bytes": 20,
                    "bytes_per_h0_record": b_rec,
                    "bytes_per_h0_record_boot_lo": b_rec * 0.9,
                    "bytes_per_h0_record_boot_hi": b_rec * 1.1,
                    "bytes_per_record": b_rec * 0.5,
                })
    with tempfile.TemporaryDirectory() as td:
        csv_path = os.path.join(td, "comparison.csv")
        out_dir = os.path.join(td, "figs")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ana.COMPARISON_FIELDS)
            w.writeheader()
            w.writerows(rows)
        rc = main(["--comparison", csv_path, "--out", out_dir])
        assert rc == 0, rc
        # Expected: 2 fixed_period + 4 heatmaps + 4 ok_vs_bytes + 4 outcomes = 14 stems x 2 formats = 28 files
        files = sorted(os.listdir(out_dir))
        assert len(files) == 28, f"expected 28 files, got {len(files)}: {files}"
        for fn in files:
            assert os.path.getsize(os.path.join(out_dir, fn)) > 1000, fn
    print("fig30 selftest: ok (28 files rendered)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true", help="render synthetic 68-stage figures and verify outputs")
    parser.add_argument("--comparison", help="ana30.py comparison.csv")
    parser.add_argument("--out", help="directory PNG and SVG files are written to")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.comparison or not args.out:
        parser.error("--comparison and --out are required unless --selftest is given")
    rows = read_comparison(args.comparison)
    if not rows:
        print(f"fig30: no rows in {args.comparison}", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)
    written: list[str] = []
    deadlines = sorted({r["deadline_s"] for r in rows if r["deadline_s"] is not None})
    for d in deadlines:
        fig = fixed_period_figure(rows, d)
        if fig is not None:
            written += _save(fig, args.out, f"fig_fixed_period_sensitivity_D{d:g}")
        for bw, bw_label in BANDWIDTHS:
            for fn, stem in (
                (rule_grid_heatmap_figure, f"fig_rule_grid_heatmap_{bw}_D{d:g}"),
                (ok_vs_bytes_figure, f"fig_ok_vs_bytes_{bw}_D{d:g}"),
                (outcomes_figure, f"fig_outcomes_{bw}_D{d:g}"),
            ):
                fig = fn(rows, bw, bw_label, d)
                if fig is not None:
                    written += _save(fig, args.out, stem)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
