"""evidence/37's timeline of one record whose outcome the share changed (spec.md, 時系列の図).

    PYTHONPATH=$W/src python3 -B timeline37.py extract --store /home/lab_shared/ev34-prio \\
        --records <dir>/prio/records.csv --without s34u10fnk0100 --with s34u10fsk0100 --out results
    python3 -B timeline37.py plot results/timeline.csv results/fig_timeline.png

extract picks the record by spec.md's rule and writes timeline.csv (and prints the choice); it reads
the runs, so it runs where the store is. plot draws the figure from timeline.csv alone.

The agent at src 0dc60a4 logs no line when it starts a body fetch, only one body_fetch line when an
attempt settles. The request times are therefore reconstructed from h4's queue rule: one fetch at a
time, in queue order; a first attempt joins the queue at its query_match, a retry
BODY_FETCH_RETRY_WAIT_S after the failed attempt settled. So an attempt starts at
max(the time it joined, the previous body_fetch line on h4), within one agent loop.
"""

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "34"))
from body_miss_cause import STRETCH_S, up_stretches  # noqa: E402

D = 20.0
WINDOW_END_S = 130.0
# evidence/34's later deadline. The figure stops here; a lane whose fetches went on past it says
# at its right edge how they ended, so one long tail cannot squeeze the first 20 s.
PLOT_END_S = 30.0
RETRY_WAIT_S = 2.0  # agent.BODY_FETCH_RETRY_WAIT_S at 0dc60a4
SEEDS = range(241, 261)
ORIGIN, QUERY_NODE = "h0", "h4"


def read_records(path, stage):
    """{(seed, seq): (created_s, stored_latency_s, fetched_latency_s)} of one stage's zone1 records."""
    out = {}
    for r in csv.DictReader(open(path)):
        if (
            r["stage"] != stage
            or r["match"].lower() != "true"
            or int(r["seed"]) not in SEEDS
        ):
            continue
        st, fe = (
            float(r[k]) if r[k] else float("inf")
            for k in ("stored_latency_s", "fetched_latency_s")
        )
        out[int(r["seed"]), int(r["seq"])] = (float(r["created_s"]), st, fe)
    return out


def run_dir(store, stage, seed):
    """The run directory evalrun wrote for (stage, p 0.2, seed)."""
    return f"{store}/{stage}/p0.2/{seed}"


def outages(store, stage, seed):
    """The run's link_down/link_up events, as the generator scheduled them (seconds from t0)."""
    (path,) = glob.glob(f"{run_dir(store, stage, seed)}/*.experiment.json")
    return json.load(open(path))["events"]


def down_spans(events, lo, hi):
    """Spans of [lo, hi] in which at least one link is down: the complement of up_stretches."""
    down, out, t = set(), [], None
    for ev in sorted(
        (e for e in events if e["type"] in ("link_down", "link_up")),
        key=lambda e: e["at"],
    ):
        was_down = bool(down)
        (down.add if ev["type"] == "link_down" else down.discard)(
            tuple(sorted(ev["nodes"]))
        )
        if not was_down and down:
            t = float(ev["at"])
        elif was_down and not down:
            out.append((t, float(ev["at"])))
    if down:
        out.append((t, float("inf")))
    return [(max(a, lo), min(b, hi)) for a, b in out if min(b, hi) > max(a, lo)]


def choose(store, records, without, with_):
    """spec.md's rule: the candidate whose with-share time from discovery to body is nearest the median."""
    a, b = read_records(records, without), read_records(records, with_)
    cands = []
    for key, (created, st, fe) in sorted(a.items()):
        if key not in b or created > WINDOW_END_S - D or not (st <= D < fe):
            continue
        longest = max(
            up_stretches(outages(store, without, key[0]), created + st, created + D),
            default=0.0,
        )
        _, st_b, fe_b = b[key]
        if longest >= STRETCH_S and fe_b <= D:
            cands.append((fe_b - st_b, key))
    if not cands:
        sys.exit("no record matches spec.md's rule")
    med = statistics.median(x for x, _ in cands)
    gap, key = min((abs(x - med), k) for x, k in cands)
    return key, len(cands), med


def reconstruct(h4_events, seq, t0_ms, created_s):
    """[(attempt, start_s, settle_s, success)] of h4's fetches of (h0, seq), and the time h4 found the
    record, both in seconds from the record's creation. See the module docstring for the rule."""
    ev = sorted(h4_events, key=lambda e: e["ts_ms"])
    joined = {
        e["seq"]: e["ts_ms"]
        for e in ev
        if e.get("event") == "query_match" and e.get("origin") == ORIGIN
    }
    settled, out, prev = {}, [], None
    for e in ev:
        if e.get("event") != "body_fetch" or e.get("origin") != ORIGIN:
            continue
        s, n = e["seq"], e["attempt"]
        ready = joined[s] if n == 1 else settled[s, n - 1] + RETRY_WAIT_S * 1000.0
        start = ready if prev is None else max(ready, prev)
        settled[s, n], prev = e["ts_ms"], e["ts_ms"]
        if s == seq:
            out.append(
                (
                    n,
                    (start - t0_ms) / 1000.0 - created_s,
                    (e["ts_ms"] - t0_ms) / 1000.0 - created_s,
                    e["success"],
                )
            )
    return out, (joined[seq] - t0_ms) / 1000.0 - created_s


def h4_attempts(store, stage, seed, seq, created_s):
    """reconstruct() over one run's h4 events, with t0 derived the way query_ana.py derives it."""
    from semindex import evalagg
    from semindex.analyze import discover_node_events
    from semindex.check import read_results

    d = run_dir(store, stage, seed)
    nodes = discover_node_events(d)
    results = read_results(d) if os.path.isfile(f"{d}/results.json") else None
    t0 = evalagg.derive_t0_ms(nodes, results).t0_ms
    return reconstruct(nodes[QUERY_NODE], seq, t0, created_s)


def extract(a):
    """Pick the record, then write one row per drawn mark for both arms."""
    key, n, med = choose(a.store, a.records, a.without, a.with_)
    seed, seq = key
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for arm, stage in (("without", a.without), ("with", a.with_)):
        created, st, fe = read_records(a.records, stage)[key]
        attempts, found = h4_attempts(a.store, stage, seed, seq, created)
        # The marks come from the same log lines as records.csv's latencies (record_stored and
        # query_match share one ts_ms), so a disagreement means the run or t0 was misread.
        first_ok = min((end for _, _, end, ok in attempts if ok), default=float("inf"))
        if not (
            math.isclose(found, st, abs_tol=0.01)
            and math.isclose(first_ok, fe, abs_tol=0.01)
        ):
            sys.exit(
                f"{arm}: h4's log disagrees with records.csv (found {found:.3f} vs {st:.3f},"
                f" body {first_ok:.3f} vs {fe:.3f})"
            )
        rows.append([arm, stage, seed, seq, "discovered", "", f"{found:.3f}", "", ""])
        for n_, start, end, ok in attempts:
            rows.append(
                [arm, stage, seed, seq, "attempt", n_, f"{start:.3f}", f"{end:.3f}", ok]
            )
        for lo, hi in down_spans(
            outages(a.store, stage, seed), created, created + PLOT_END_S
        ):
            rows.append(
                [
                    arm,
                    stage,
                    seed,
                    seq,
                    "link_down",
                    "",
                    f"{lo - created:.3f}",
                    f"{hi - created:.3f}",
                    "",
                ]
            )
        print(
            f"{arm} {stage}: created {created:.2f} s, found +{st:.2f} s, body +{fe:.2f} s, attempts {len(attempts)}"
        )
    with open(f"{a.out}/timeline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "stage",
                "seed",
                "seq",
                "mark",
                "attempt",
                "t_s",
                "end_s",
                "success",
            ]
        )
        w.writerows(rows)
    print(
        f"candidates {n}, median with-share discovery-to-body {med:.2f} s, chosen seed {seed} seq {seq}"
    )


def plot(a):
    """Two lanes, without and with the share, against seconds since the record was created."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "IPAGothic",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c2c2c2",
            "text.color": "#191919",
        }
    )
    rows = list(csv.DictReader(open(a.timeline)))
    lanes = {"without": (1, "取り分なし"), "with": (0, "取り分あり")}
    # Status colours for the attempts (each also has its own mark and a legend entry), neutral ink for
    # the rest, and a light grey band for the outages, behind everything.
    FAIL, OK, INK, DOWN = "#dc3c3d", "#0aac23", "#333333", "#d9d9d9"
    fig, ax = plt.subplots(figsize=(10, 3.6))
    # Room past the deadline for a body that came just after it, up to PLOT_END_S.
    ends = [float(r["end_s"]) for r in rows if r["mark"] == "attempt"]
    xmax = min(max([D + 3] + [e + 1 for e in ends]), PLOT_END_S)
    for r in rows:
        y = lanes[r["arm"]][0]
        t = float(r["t_s"])
        if r["mark"] == "link_down":
            ax.fill_between(
                [t, min(float(r["end_s"]), xmax)],
                y - 0.32,
                y + 0.32,
                color=DOWN,
                lw=0,
                zorder=0,
            )
        elif r["mark"] == "discovered":
            ax.plot(t, y, marker="D", ms=8, color=INK, zorder=3)
        elif r["mark"] == "attempt" and t < xmax:
            end, ok = float(r["end_s"]), r["success"] == "True"
            ax.plot(
                [t, min(end, xmax)],
                [y, y],
                color=OK if ok else FAIL,
                lw=2.5,
                solid_capstyle="butt",
                zorder=2,
            )
            ax.plot(t, y, marker="|", ms=14, mew=2, color=INK, zorder=3)
            if end <= xmax:
                ax.plot(
                    end,
                    y,
                    marker="o" if ok else "X",
                    ms=9,
                    color=OK if ok else FAIL,
                    zorder=4,
                )
    for arm, (y, _) in lanes.items():
        tries = [r for r in rows if r["arm"] == arm and r["mark"] == "attempt"]
        if not any(float(r["end_s"]) > xmax for r in tries):
            continue
        got = [r for r in tries if r["success"] == "True"]
        note = (
            f"本体は +{float(got[0]['end_s']):.1f} 秒（{got[0]['attempt']} 回目の試み）→"
            if got
            else f"本体は最後まで届かなかった（試み {len(tries)} 回）→"
        )
        ax.text(xmax - 0.1, y - 0.36, note, ha="right", va="top", fontsize=9, color=INK)
    ax.axvline(D, color=INK, lw=1, ls="--")
    ax.text(D + 0.15, 1.42, f"期限 {D:.0f} 秒", fontsize=10, va="center")
    stage = {r["arm"]: r["stage"] for r in rows}
    ax.set_yticks(
        [v for v, _ in lanes.values()],
        [f"{name}\n({stage[arm][6:8]})" for arm, (_, name) in lanes.items()],
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("record が作られてからの秒")
    ax.grid(axis="x", color="#e7e7e7")
    ax.set_axisbelow(True)
    seed, seq = rows[0]["seed"], rows[0]["seq"]
    ax.set_title(
        f"取り分の有無で結果が変わった record の例（seed {seed}、h0 の seq {seq}、100 kbps）",
        loc="left",
    )
    handles = [
        Line2D([], [], marker="D", ls="", color=INK, ms=7, label="名前を見つけた"),
        Line2D(
            [],
            [],
            marker="|",
            ls="",
            color=INK,
            ms=12,
            mew=2,
            label="本体を頼んだ（推定）",
        ),
        Line2D(
            [0, 1],
            [0, 0],
            color=FAIL,
            lw=2.5,
            marker="X",
            ms=8,
            label="取得の試み：失敗",
        ),
        Line2D(
            [0, 1],
            [0, 0],
            color=OK,
            lw=2.5,
            marker="o",
            ms=8,
            label="取得の試み：本体が届いた",
        ),
        Patch(color=DOWN, label="どれかの link が切れていた"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.01,
        0.005,
        "頼んだ時刻はログに無く、h4 の待ち行列の決まりから推定した（誤差は agent の loop 1 周ほど）。選び方は spec.md。",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(a.png, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--store", required=True)
    e.add_argument("--records", required=True)
    e.add_argument("--without", required=True)
    e.add_argument("--with", dest="with_", required=True)
    e.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("timeline")
    p.add_argument("png")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else plot(a)


if __name__ == "__main__":
    main()
