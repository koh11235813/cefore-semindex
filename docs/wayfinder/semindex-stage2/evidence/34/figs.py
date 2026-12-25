"""Draw the paper's two figures from results/cells.csv (u10 outages, D = 20 s).

python3 -B figs.py results/cells.csv OUT_DIR
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

cells, out = sys.argv[1], sys.argv[2]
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
R = {
    (r["arm"], int(r["kbit"]), r["quantity"]): tuple(
        float(r[k]) for k in ("rate", "lo", "hi")
    )
    for r in csv.DictReader(open(cells))
    if r["family"] == "u10" and r["deadline_s"] == "20"
}
KBITS = (30, 50, 100, 150, 200, 300, 400, 500, 1000)
ARMS = [
    ("dn", "差分同期", "#257de0", "s", 1.03),
    ("fs", "全索引複製 + 本体の取り分 20 %", "#00b894", "^", 1.0),
    ("fn", "全索引複製", "#f47230", "o", 0.97),
]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, col, title in (
    (axes[0], "found", "名前が見つかった割合"),
    (axes[1], "ok", "本体まで取れた割合"),
):
    for arm, name, color, mark, shift in ARMS:
        v = [R[arm, k, col] for k in KBITS]
        ax.errorbar(
            [
                k * shift for k in KBITS
            ],  # apart, so the intervals do not cover each other
            [p for p, _, _ in v],
            yerr=[[p - lo for p, lo, _ in v], [hi - p for p, _, hi in v]],
            color=color,
            marker=mark,
            ms=7,
            lw=2,
            elinewidth=1,
            label=name,
        )
    ax.set_title(title, loc="left")
    ax.set_xscale("log")
    ax.set_xticks(KBITS, [str(k) for k in KBITS], fontsize=9)
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.set_xlabel("リンクの帯域 (kbps、対数目盛)")
axes[0].set_ylabel("対象レコードに対する割合（期限 20 秒）")
fig.legend(
    *axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center"
)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{out}/fig1_bandwidth.png", dpi=200)

# One accent: the only failure the reserved share is meant to remove.
PARTS = [
    ("ok", "本体まで取れた", "#4a4a4a", "white"),
    ("path_up", "見えたが取れない：道は 2 秒以上つながっていた", "#e8590c", "#191919"),
    (
        "no_path",
        "見えたが取れない：残り時間に道が続けて 2 秒つながらなかった",
        "#a3a3a3",
        "#191919",
    ),
    ("lost", "名前が見つからない", "#e0e0e0", "#191919"),
]
fig, ax = plt.subplots(figsize=(10, 3.7))
rows = [("fn", "全索引複製"), ("fs", "全索引複製\n+ 本体の取り分"), ("dn", "差分同期")]
for y, (arm, _) in enumerate(rows):
    left = 0
    for part, name, color, ink in PARTS:
        v = 1 - R[arm, 100, "found"][0] if part == "lost" else R[arm, 100, part][0]
        ax.barh(
            y,
            v,
            left=left,
            color=color,
            height=0.55,
            edgecolor="white",
            lw=2,
            label=name if y == 0 else None,
        )
        if v > 0.05:
            ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", color=ink)
        else:
            ax.annotate(
                f"{v:.3f}",
                (left + v / 2, y - 0.28),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
        left += v
ax.set_yticks(range(3), [name for _, name in rows])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("対象レコードに対する割合（100 kbps、期限 20 秒）")
fig.legend(
    *ax.get_legend_handles_labels(),
    frameon=False,
    ncol=2,
    loc="upper center",
    fontsize=10,
)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(f"{out}/fig2_failures.png", dpi=200)
