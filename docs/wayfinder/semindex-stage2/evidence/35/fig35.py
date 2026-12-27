"""Draw evidence/35's figure from results/cells.csv: discovery and retrieval by body size, D = 20 s.

python3 -B fig35.py results/cells.csv OUT_DIR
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
    (r["arm"], int(r["body_bytes"]), r["quantity"]): tuple(float(r[k]) for k in ("value", "lo", "hi"))
    for r in csv.DictReader(open(cells))
    if r["deadline_s"] == "20"
}
SIZES = {512: "512 B", 4096: "4 KB", 16384: "16 KB", 65536: "64", 81920: "80", 131072: "128 KB"}
# ../34/figs.py's colours and marks, so a scheme looks the same in both figures.
ARMS = (
    ("dn", "差分同期", "#257de0", "s", 1.05),
    ("fe", "全索引複製 + 本体に 20 % 保証", "#00b894", "^", 1.0),
    ("fn", "全索引複製", "#f47230", "o", 0.95),
)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, col, title in ((axes[0], "found", "名前が見つかった割合"), (axes[1], "ok", "本体まで取れた割合")):
    for arm, name, color, mark, shift in ARMS:
        v = [R[arm, s, col] for s in SIZES]
        ax.errorbar(
            [s * shift for s in SIZES],  # apart, so the intervals do not cover each other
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
    ax.set_xticks(list(SIZES), SIZES.values(), fontsize=9)
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.set_xlabel("本体の大きさ（対数目盛）")
axes[0].set_ylabel("対象レコードに対する割合（100 kbps、期限 20 秒）")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{out}/fig_body_size.png", dpi=200)
