"""Draft the paper's two figures from evidence/29's runs.csv (D = 20 s, period 3.695 s)."""

import csv
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs, out = sys.argv[1], sys.argv[2]
plt.rcParams.update(
    {
        "font.family": "WenQuanYi Zen Hei",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999",
        "text.color": "#191919",
    }
)
SEEDS = range(161, 181)
IDX = np.random.default_rng(20261208).integers(0, 20, size=(2000, 20))
R = {
    (r["stage"], int(r["seed"])): r
    for r in csv.DictReader(open(runs))
    if float(r["deadline_s"]) == 20
}
ARMS = [("full", "全索引複製", "#f47230", "o"), ("b", "差分同期", "#257de0", "s")]
BWS = [
    ("bw0p01", "10 kbps"),
    ("bw0p1", "100 kbps"),
    ("bw1p0", "1 Mbps"),
    ("nobw", "制限なし"),
]


def rate(arm, bw, col):
    a = np.array(
        [
            [int(R[f"s29{arm}3p695_{bw}", s][c]) for c in (col, "n_targets")]
            for s in SEEDS
        ],
        float,
    )
    b = a[IDX].sum(1)
    lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    return a[:, 0].sum() / a[:, 1].sum(), lo, hi


fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
for ax, col, title in (
    (axes[0], "n_discovered", "名前が見つかった割合"),
    (axes[1], "n_ok", "本体まで取れた割合"),
):
    for k, (arm, name, color, mk) in enumerate(ARMS):
        v = np.array([rate(arm, bw, col) for bw, _ in BWS])
        x = np.arange(4) + (k - 0.5) * 0.08
        ax.errorbar(
            x[:3],
            v[:3, 0],
            yerr=[v[:3, 0] - v[:3, 1], v[:3, 2] - v[:3, 0]],
            color=color,
            marker=mk,
            ms=7,
            lw=2,
            elinewidth=1,
            label=name,
        )
        ax.errorbar(
            x[3:],
            v[3:, 0],
            yerr=[v[3:, 0] - v[3:, 1], v[3:, 2] - v[3:, 0]],
            color=color,
            marker=mk,
            ms=7,
            lw=2,
            elinewidth=1,
        )
        ax.annotate(
            f"{v[1, 0]:.2f}",
            (x[1], v[1, 0]),
            xytext=(9, -13 if arm == "full" else 7),
            textcoords="offset points",
            fontsize=10,
        )
    ax.set_title(title, loc="left")
    ax.set_xticks(range(4), [n for _, n in BWS])
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.set_xlabel("リンクの帯域")
axes[0].set_ylabel("対象レコードに対する割合(期限 20 秒)")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{out}/fig1_bandwidth.png", dpi=200)

fig, ax = plt.subplots(figsize=(9, 3.6))
rows = [
    ("full", "bw0p1", "全索引複製・100 kbps"),
    ("b", "bw0p1", "差分同期・100 kbps"),
    ("full", "nobw", "全索引複製・制限なし"),
    ("b", "nobw", "差分同期・制限なし"),
]
cols = [
    ("n_ok", "本体まで取れた", "#257de0", "white"),
    ("n_body_unreached", "名前は見えたが本体が取れない", "#f47230", "#191919"),
    ("n_stale_index", "名前が見つからない", "#c9c9c9", "#191919"),
]
for y, (arm, bw, _) in enumerate(rows):
    left = 0
    for col, name, color, ink in cols:
        v = rate(arm, bw, col)[0]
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
        ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", color=ink)
        left += v
ax.set_yticks(range(4), [r[2] for r in rows])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("対象レコードに対する割合(期限 20 秒)")
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0))
fig.tight_layout()
fig.savefig(f"{out}/fig2_failures.png", dpi=200)
