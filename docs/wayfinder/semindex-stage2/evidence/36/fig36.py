"""Draw evidence/36's two figures, D = 20 s: the rates by the body's share (fig_share.png), and the
seed-paired differences from the 0 % arm that the verdicts read (fig_share_diff.png).

python3 -B fig36.py results/cells.csv results/pairs.csv OUT_DIR
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

cells, pairs, out = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update(
    {
        "font.family": "IPAGothic",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999",
        "text.color": "#191919",
    }
)


def triple(r, keys):
    """One row's point value and interval ends as floats."""
    return tuple(float(r[k]) for k in keys)


R = {
    (r["arm"], r["quantity"]): triple(r, ("value", "lo", "hi"))
    for r in csv.DictReader(open(cells))
    if r["deadline_s"] == "20"
}
P = {
    (r["pair"], r["quantity"]): triple(r, ("diff", "lo", "hi"))
    for r in csv.DictReader(open(pairs))
    if r["deadline_s"] == "20"
}
SHARES = (20, 40, 60, 80)
TICKS = (0, *SHARES)
# ../35/fig35.py's colours and marks: the 0 % arm is the same scheme as its 全索引複製, so it gets that
# orange circle; the guaranteed shares get its green triangle. The green is under 3:1 against white,
# so the series also carry labels at their right ends.
DIFF_COLOR, SHARE_COLOR, NONE_COLOR = "#257de0", "#00b894", "#f47230"


def bars(ax, xs, v, color, mark, label):
    """Points with their 95 % intervals as asymmetric error bars."""
    return ax.errorbar(
        xs,
        [p for p, _, _ in v],
        yerr=[[p - lo for p, lo, _ in v], [hi - p for p, _, hi in v]],
        color=color,
        marker=mark,
        ms=7,
        lw=2,
        elinewidth=1,
        label=label,
    )


def axis(ax, title, ticks):
    """Shared look of every panel: title, share ticks, light horizontal grid."""
    ax.set_title(title, loc="left")
    ax.set_xticks(ticks, [f"{s} %" for s in ticks], fontsize=9)
    ax.set_xlim(ticks[0] - 6, 96)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.set_xlabel("本体に保証した帯域の割合（16 KiB の本体）")


fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, col, title in (
    (axes[0], "found", "名前が見つかった割合"),
    (axes[1], "ok", "本体まで取れた割合"),
):
    # Diff sync has no share: it is evidence/35's arm on the same seeds, drawn across as a reference,
    # with its own 95 % interval as the band.
    p, lo, hi = R["dn35", col]
    band = ax.axhspan(lo, hi, color=DIFF_COLOR, alpha=0.08, lw=0)
    line = ax.axhline(p, color=DIFF_COLOR, lw=2, ls="--")
    ax.annotate(
        "差分同期",
        (1, p),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
    )
    share = bars(
        ax,
        SHARES,
        [R[f"s{s}", col] for s in SHARES],
        SHARE_COLOR,
        "^",
        "全索引複製 + 本体への保証",
    )
    none = bars(ax, [0], [R["s0", col]], NONE_COLOR, "o", "全索引複製（保証なし）")
    ax.annotate(
        "全索引複製 + 保証",
        (SHARES[-1], R[f"s{SHARES[-1]}", col][0]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
    )
    axis(ax, title, TICKS)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("対象レコードに対する割合（100 kbps、期限 20 秒）")
fig.legend(
    [(Patch(color=DIFF_COLOR, alpha=0.08), line), share, none],
    [
        "差分同期（evidence/35、同じ seed。帯は 95 % 区間）",
        "全索引複製 + 本体への保証",
        "全索引複製（保証なし）",
    ],
    frameon=False,
    ncol=3,
    loc="upper center",
    fontsize=10,
)
fig.text(
    0.01,
    0.01,
    "縦の線と帯は腕ごとの 95 % 区間。判定は seed で対にした差で読む（fig_share_diff.png）。",
    fontsize=8,
    color="#555",
)
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(f"{out}/fig_share.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, col, title in (
    (axes[0], "found", "発見の差（保証あり − 保証なし）"),
    (axes[1], "ok", "取得の差（保証あり − 保証なし）"),
):
    ax.axhline(0, color="#999", lw=1)
    bars(ax, SHARES, [P[f"s{s}-s0", col] for s in SHARES], SHARE_COLOR, "^", None)
    axis(ax, title, SHARES)
axes[0].set_xlim(14, 96)
axes[1].set_xlim(14, 96)
# Z2's line: a lower end above it is "no large loss", an upper end below it is "a large loss".
axes[0].axhline(-0.10, color="#666", lw=1, ls="--")
axes[0].annotate(
    "−0.10（Z2 の線）",
    (0, -0.10),
    xycoords=("axes fraction", "data"),
    xytext=(6, -4),
    textcoords="offset points",
    ha="left",
    va="top",
    fontsize=9,
)
axes[0].set_ylabel("seed で対にした差と 95 % 区間（100 kbps、期限 20 秒）")
fig.tight_layout()
fig.savefig(f"{out}/fig_share_diff.png", dpi=200)
