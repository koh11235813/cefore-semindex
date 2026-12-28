"""evidence/37's timeline of one record whose outcome the share changed (spec.md, 時系列の図).

    PYTHONPATH=$W/src python3 -B timeline37.py extract --store /home/lab_shared/ev34-prio \\
        --records <dir>/prio/records.csv --without s34u10fnk0100 --with s34u10fsk0100 --out results
    python3 -B timeline37.py plot results/timeline.csv results/fig_timeline.png

extract picks the record by spec.md's rule and writes timeline.csv (and prints the choice); it reads
the runs, so it runs where the store is. It also writes candidates.csv: for every candidate, when each
arm found the record and first asked for its body (a description added after the record was picked).
plot draws the figure from timeline.csv alone.

The agent at src 0dc60a4 logs no line when it starts a body fetch, only one body_fetch line when an
attempt settles, and one more as it stops: it ends the fetch still in flight and logs it, as failed
unless it had just finished (stop_line). Every fetch that started therefore has a line, so whether and
how often a record was asked for is in the log; when is not. Start times are reconstructed from h4's
queue rule: one fetch at a time, first come first served; a first attempt joins the queue at its
query_match, a retry BODY_FETCH_RETRY_WAIT_S after the failed attempt settled. Taking the order from
the body_fetch lines, a fetch starts when it joined or when the one before it settled, whichever is
later. That is off by up to about one receive timeout (0.1 s): a retry that comes due while the agent
waits in receive() starts only when that call returns.
"""

import argparse
import collections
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
D_MS = D * 1000.0
WINDOW_END_S = 130.0
# evidence/34's later deadline. The figure stops here; a lane whose fetches went on past it says
# at its right edge how they ended, so one long tail cannot squeeze the first 20 s.
PLOT_END_S = 30.0
RETRY_WAIT_S = 2.0  # agent.BODY_FETCH_RETRY_WAIT_S at 0dc60a4
SEEDS = range(241, 261)
ORIGIN, QUERY_NODE = "h0", "h4"
ARMS = ("without", "with")
# other_seq: the record an other_attempt row fetched; state: where this record stood in h4's queue
# when the agent stopped (stop rows only). An empty success is a fetch the stop cut short.
COLUMNS = [
    "arm",
    "stage",
    "seed",
    "seq",
    "mark",
    "attempt",
    "t_s",
    "end_s",
    "success",
    "other_seq",
    "state",
]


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


def experiment(store, stage, seed):
    """The run's experiment file, as the generator wrote it."""
    (path,) = glob.glob(f"{run_dir(store, stage, seed)}/*.experiment.json")
    return json.load(open(path))


def outages(store, stage, seed):
    """The run's link_down/link_up events, as the generator scheduled them (seconds from t0)."""
    return experiment(store, stage, seed)["events"]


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


def candidates(store, records, without, with_):
    """spec.md's candidates: [(with-share ms from discovery to body, (seed, seq))].

    The latencies are records.csv's floats, compared with D exactly as query_ana.py compares them. Both
    are whole ms of the log over 1000, so their difference is taken back to whole ms.
    """
    a, b = read_records(records, without), read_records(records, with_)
    out = []
    for key, (created, st, fe) in sorted(a.items()):
        if key not in b or created > WINDOW_END_S - D or not (st <= D < fe):
            continue
        longest = max(
            up_stretches(outages(store, without, key[0]), created + st, created + D),
            default=0.0,
        )
        _, st_b, fe_b = b[key]
        if longest >= STRETCH_S and fe_b <= D:
            out.append((round(fe_b * 1000) - round(st_b * 1000), key))
    return out


def choose(store, records, without, with_):
    """spec.md's rule: the candidate whose with-share time from discovery to body is nearest the
    median, a tie going to the smaller seed, then seq. Returns the key, the number of candidates, the
    median, the chosen distance from it and how many candidates share that distance (ms)."""
    cands = candidates(store, records, without, with_)
    if not cands:
        sys.exit("no record matches spec.md's rule")
    # Whole ms and a median of whole or half ms: the distances are exact, so are the ties.
    med = statistics.median(x for x, _ in cands)
    gap, key = min((abs(x - med), k) for x, k in cands)
    return key, len(cands), med, gap, sum(1 for x, _ in cands if abs(x - med) == gap)


def body_fetches(h4_events):
    """h4's body_fetch lines for ORIGIN's records, in log order."""
    return [
        e
        for e in sorted(h4_events, key=lambda e: e["ts_ms"])
        if e.get("event") == "body_fetch" and e.get("origin") == ORIGIN
    ]


def stop_line(h4_events, stop_ms):
    """The body_fetch line h4 wrote as it stopped, for the fetch it held then; None if it held none.

    The loop's own lines come before the stop, so this is the last body_fetch line if that one is at
    or after it. A loop that checked the clock a moment before the stop can still write a line a few
    ms after it; such a line, with nothing in flight behind it, is read as this one.
    """
    fetches = body_fetches(h4_events)
    return fetches[-1] if fetches and fetches[-1]["ts_ms"] >= stop_ms else None


def starts(h4_events):
    """{(seq, attempt): start_ms} of every fetch h4 started for ORIGIN's records (module docstring)."""
    joined = {
        e["seq"]: e["ts_ms"]
        for e in h4_events
        if e.get("event") == "query_match" and e.get("origin") == ORIGIN
    }
    out, settled, prev = {}, {}, None
    for e in body_fetches(h4_events):
        s, n = e["seq"], e["attempt"]
        ready = joined[s] if n == 1 else settled[s, n - 1] + RETRY_WAIT_S * 1000.0
        out[s, n] = ready if prev is None else max(ready, prev)
        settled[s, n] = prev = e["ts_ms"]
    return out


def reconstruct(h4_events, seq, created_ms, stop_ms):
    """[(attempt, start_ms, end_ms, success)] of every fetch h4 started for (ORIGIN, seq), and the
    time h4 found the record, all in ms from the record's creation. success is None for a fetch the
    stop cut short; its end is the line h4 wrote as it stopped."""
    start, last = starts(h4_events), stop_line(h4_events, stop_ms)
    found = next(
        e["ts_ms"]
        for e in h4_events
        if e.get("event") == "query_match"
        and e.get("origin") == ORIGIN
        and e["seq"] == seq
    )
    attempts = [
        (
            e["attempt"],
            start[seq, e["attempt"]] - created_ms,
            e["ts_ms"] - created_ms,
            None if e is last and not e["success"] else e["success"],
        )
        for e in body_fetches(h4_events)
        if e["seq"] == seq
    ]
    return attempts, found - created_ms


def queue_state(h4_events, seq, stop_ms):
    """Where (ORIGIN, seq) stood in h4's body-fetch queue when the agent stopped, from the log alone.

    'served' once a fetch of it succeeded; 'in flight' if the stop cut its fetch short; 'cooling' if
    its last attempt failed less than RETRY_WAIT_S before the stop; 'waiting' if it was found and its
    next attempt never started (no line); else 'never matched'. Cooling and waiting are told apart at
    the stop itself, which can be off by the one receive() in which the agent would notice the retry.
    """
    mine = [e for e in body_fetches(h4_events) if e["seq"] == seq]
    if any(e["success"] for e in mine):
        return "served"
    if mine and mine[-1] is stop_line(h4_events, stop_ms):
        return "in flight"
    if mine and mine[-1]["ts_ms"] + RETRY_WAIT_S * 1000.0 >= stop_ms:
        return "cooling"
    if any(
        e.get("event") == "query_match"
        and e.get("origin") == ORIGIN
        and e["seq"] == seq
        for e in h4_events
    ):
        return "waiting"
    return "never matched"


def h4_run(store, stage, seed):
    """h4's events of one run, its t0 (derived the way query_ana.py derives it), and when the agents
    stopped their loops: t0 plus the experiment's stop_at_s, in ms."""
    from semindex import evalagg
    from semindex.analyze import discover_node_events
    from semindex.check import read_results

    d = run_dir(store, stage, seed)
    nodes = discover_node_events(d)
    results = read_results(d) if os.path.isfile(f"{d}/results.json") else None
    t0 = evalagg.derive_t0_ms(nodes, results).t0_ms
    return (
        nodes[QUERY_NODE],
        t0,
        t0 + experiment(store, stage, seed)["stop_at_s"] * 1000.0,
    )


def cached_run(runs, store, stage, seed):
    """h4_run, read once per run: the candidates share seeds."""
    if (stage, seed) not in runs:
        runs[stage, seed] = h4_run(store, stage, seed)
    return runs[stage, seed]


def sec(ms):
    """ms as timeline.csv's seconds."""
    return f"{ms / 1000.0:.3f}"


def extract(a):
    """Pick the record, write one row per drawn mark for both arms, then describe every candidate."""
    key, n, med, gap, ties = choose(a.store, a.records, a.without, a.with_)
    seed, seq = key
    os.makedirs(a.out, exist_ok=True)
    rows, runs = [], {}
    for arm, stage in zip(ARMS, (a.without, a.with_)):
        created, st, fe = read_records(a.records, stage)[key]
        ev, t0, stop_ms = cached_run(runs, a.store, stage, seed)
        created_ms = t0 + round(created * 1000)
        attempts, found = reconstruct(ev, seq, created_ms, stop_ms)
        # The marks come from the same log lines as records.csv's latencies (record_stored and
        # query_match share one ts_ms), so a disagreement means the run or t0 was misread.
        first_ok = min((end for _, _, end, ok in attempts if ok), default=math.inf)
        if not (
            math.isclose(found / 1000.0, st, abs_tol=0.01)
            and math.isclose(first_ok / 1000.0, fe, abs_tol=0.01)
        ):
            sys.exit(
                f"{arm}: h4's log disagrees with records.csv (found {found / 1000.0:.3f} vs"
                f" {st:.3f}, body {first_ok / 1000.0:.3f} vs {fe:.3f})"
            )
        base = [arm, stage, seed, seq]
        rows.append(base + ["discovered", "", sec(found), "", "", "", ""])
        for n_, start_ms, end_ms, ok in attempts:
            rows.append(base + ["attempt", n_, sec(start_ms), sec(end_ms), ok, "", ""])
        # What h4's one fetch slot did for the other records over the plotted span.
        start, last = starts(ev), stop_line(ev, stop_ms)
        for e in body_fetches(ev):
            lo = start[e["seq"], e["attempt"]] - created_ms
            hi = e["ts_ms"] - created_ms
            if e["seq"] != seq and hi > 0 and lo < PLOT_END_S * 1000.0:
                ok = None if e is last and not e["success"] else e["success"]
                rows.append(
                    base
                    + [
                        "other_attempt",
                        e["attempt"],
                        sec(lo),
                        sec(hi),
                        ok,
                        e["seq"],
                        "",
                    ]
                )
        state = queue_state(ev, seq, stop_ms)
        rows.append(base + ["stop", "", sec(stop_ms - created_ms), "", "", "", state])
        # Nothing after the stop is in the log, so the outages are drawn up to it.
        stop_s = (stop_ms - t0) / 1000.0
        for lo, hi in down_spans(
            outages(a.store, stage, seed), created, min(created + PLOT_END_S, stop_s)
        ):
            rows.append(
                base
                + [
                    "link_down",
                    "",
                    f"{lo - created:.3f}",
                    f"{hi - created:.3f}",
                    "",
                    "",
                    "",
                ]
            )
        print(
            f"{arm} {stage}: created {created:.2f} s, found +{st:.2f} s, body +{fe:.2f} s,"
            f" attempts {len(attempts)}, stop +{(stop_ms - created_ms) / 1000.0:.2f} s,"
            f" then: {state}"
        )
    with open(f"{a.out}/timeline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(
        f"candidates {n}, median with-share discovery-to-body {med / 1000.0:.4f} s, chosen seed"
        f" {seed} seq {seq}, {gap:g} ms from it ({ties} candidate(s) at that distance)"
    )
    census(a, runs)


def slot_idle(h4_events, lo_ms, hi_ms):
    """The longest stretch of [lo_ms, hi_ms] in which h4's fetch slot held no fetch."""
    start = starts(h4_events)
    busy = sorted(
        (start[e["seq"], e["attempt"]], e["ts_ms"]) for e in body_fetches(h4_events)
    )
    longest, t = 0.0, lo_ms
    for a, b in busy:
        if b <= t:
            continue
        if a >= hi_ms:
            break
        longest, t = max(longest, a - t), max(t, b)
    return max(longest, hi_ms - t)


def census(a, runs):
    """candidates.csv: for every candidate, when each arm found the record, first asked for its body,
    how many attempts started by the deadline, when the body came, and where the record stood when the
    agent stopped; then a summary of both arms, and the check that h4's slot never stood idle while a
    candidate waited for it before the deadline, which a one-at-a-time, first-come-first-served queue
    requires. Deadlines are compared in whole ms from the record's creation, as query_ana.py's are.
    """
    recs = {s: read_records(a.records, s) for s in (a.without, a.with_)}
    cols = (
        "created_s",
        "found_s",
        "first_request_s",
        "attempts_by_deadline",
        "body_s",
        "at_stop",
    )
    out, idle = [], []
    tally = {arm: collections.Counter() for arm in ARMS}
    waits = {arm: [] for arm in ARMS}
    for _, (seed, seq) in candidates(a.store, a.records, a.without, a.with_):
        row = {"seed": seed, "seq": seq}
        for arm, stage in zip(ARMS, (a.without, a.with_)):
            created = recs[stage][seed, seq][0]
            ev, t0, stop_ms = cached_run(runs, a.store, stage, seed)
            created_ms = t0 + round(created * 1000)
            attempts, found = reconstruct(ev, seq, created_ms, stop_ms)
            asked = [start_ms for _, start_ms, _, _ in attempts]
            first = min(asked, default=math.inf)
            body = min((end for _, _, end, ok in attempts if ok), default=math.inf)
            values = (
                created,
                found / 1000.0,
                first / 1000.0,
                sum(1 for t in asked if t <= D_MS),
                body / 1000.0,
                queue_state(ev, seq, stop_ms),
            )
            row.update({f"{arm}_{c}": v for c, v in zip(cols, values)})
            if first <= D_MS:
                tally[arm]["by"] += 1
                tally[arm]["body_by"] += body <= D_MS
            else:
                tally[arm]["later" if first < math.inf else "never"] += 1
            waits[arm].append(first - found)
            idle.append(
                slot_idle(ev, created_ms + found, created_ms + min(first, D_MS))
            )
        out.append(row)
    names = ["seed", "seq"] + [f"{arm}_{c}" for arm in ARMS for c in cols]
    with open(f"{a.out}/candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        for r in out:
            w.writerow(
                {k: f"{v:.3f}" if isinstance(v, float) else v for k, v in r.items()}
            )
    for arm in ARMS:
        c = tally[arm]
        print(
            f"{arm} share, of {len(out)} candidates: first request by the deadline {c['by']}"
            f" (body by it {c['body_by']}), not by it {c['later'] + c['never']}"
            f" (asked later {c['later']}, never asked before the stop {c['never']});"
            f" median wait from discovery to the first request, never asked counting as"
            f" infinite: {statistics.median(waits[arm]) / 1000.0:.2f} s"
        )
    print(
        f"longest idle stretch of h4's slot while a candidate waited, before the deadline:"
        f" {max(idle) / 1000.0:.3f} s"
    )


def plot(a):
    """Two lanes, without and with the share, against seconds since the record was created; under
    each, what h4's fetch slot was doing for the other records."""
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
    # Status colours for this record's attempts (each also has its own mark and a legend entry),
    # neutral ink and grey for the rest, and a light grey band for the outages, behind everything.
    FAIL, OK, INK, DOWN, SLOT = "#dc3c3d", "#0aac23", "#333333", "#d9d9d9", "#a6a6a6"
    # The slot row under each lane; the band's reach above and below the lane.
    SLOT_DY, TOP, BOTTOM = 0.24, 0.3, 0.36
    WAIT = dict(color=INK, lw=1.2, ls=(0, (1, 2)), zorder=2)
    END_NOTE = {
        "waiting": "順番が来ないまま\nrun が終わった",
        "in flight": "取得の途中で\nrun が終わった",
        "cooling": "取り直しを待つうちに\nrun が終わった",
    }

    def marks(arm, mark):
        """timeline.csv's rows of one arm and one mark, in file order."""
        return [r for r in rows if r["arm"] == arm and r["mark"] == mark]

    stop = {arm: float(marks(arm, "stop")[0]["t_s"]) for arm in lanes}
    state = {arm: marks(arm, "stop")[0]["state"] for arm in lanes}
    ends = [float(r["end_s"]) for r in rows if r["mark"] == "attempt"]
    # Room past the deadline for a body that came just after it; when a lane ends unserved within
    # PLOT_END_S, the whole span, to say right of the run's end how the record stood.
    unserved = any(state[arm] != "served" and stop[arm] < PLOT_END_S for arm in lanes)
    xmax = (
        PLOT_END_S
        if unserved
        else min(max([D + 3] + [e + 1 for e in ends]), PLOT_END_S)
    )
    fig, ax = plt.subplots(figsize=(10, 4.4))
    captions = []
    for arm, (y, _) in lanes.items():
        for r in marks(arm, "link_down"):
            lo, hi = float(r["t_s"]), min(float(r["end_s"]), xmax)
            ax.fill_between([lo, hi], y - BOTTOM, y + TOP, color=DOWN, lw=0, zorder=0)
        for r in marks(arm, "other_attempt"):
            lo, end = max(float(r["t_s"]), 0.0), float(r["end_s"])
            hi = min(end, xmax)
            if hi <= lo:
                continue
            # A 2 px gap at the end keeps back-to-back fetches apart.
            ax.plot(
                [lo, max(lo, hi - 0.05)],
                [y - SLOT_DY] * 2,
                color=SLOT,
                lw=5,
                solid_capstyle="butt",
                zorder=1,
            )
            if r["success"] == "False" and end <= xmax:
                ax.plot(
                    end - 0.05, y - SLOT_DY, "x", ms=5, mew=1.5, color=INK, zorder=2
                )
        found = float(marks(arm, "discovered")[0]["t_s"])
        # Over the request's tick, which a request a moment after discovery would put under it.
        ax.plot(found, y, marker="D", ms=8, color=INK, mec="white", mew=1, zorder=5)
        ready = found  # when this record joined h4's queue for its next attempt
        tries = marks(arm, "attempt")
        for r in tries:
            t, end, ok = float(r["t_s"]), float(r["end_s"]), r["success"] == "True"
            # An attempt the stop cut short has no outcome: ink, no end mark.
            colour = {"True": OK, "False": FAIL}.get(r["success"], INK)
            if t > ready:
                ax.plot([ready, min(t, xmax)], [y, y], **WAIT)
            if t < xmax:
                ax.plot(
                    [t, min(end, xmax)],
                    [y, y],
                    color=colour,
                    lw=2.5,
                    solid_capstyle="butt",
                    zorder=2,
                )
                ax.plot(t, y, marker="|", ms=14, mew=2, color=INK, zorder=3)
                # A body is an open ring over the diamond, so a body that came a moment after
                # discovery leaves both visible; a failure is a filled X under it.
                if end <= xmax and ok:
                    ax.plot(
                        end, y, marker="o", ms=11, mfc="none", mec=OK, mew=2, zorder=6
                    )
                elif end <= xmax and r["success"]:
                    ax.plot(
                        end,
                        y,
                        marker="X",
                        ms=9,
                        color=FAIL,
                        mec="white",
                        mew=1,
                        zorder=4,
                    )
            ready = end + RETRY_WAIT_S
        if state[arm] == "waiting" and stop[arm] > ready:
            ax.plot([ready, min(stop[arm], xmax)], [y, y], **WAIT)
        if stop[arm] <= xmax:
            ax.plot([stop[arm]] * 2, [y - BOTTOM, y + TOP], color=INK, lw=1.5, zorder=3)
        # The lane's times in words (marks a moment apart overlap), placed once the layout is set.
        got = [r for r in tries if r["success"] == "True"]
        asked = float(tries[0]["t_s"]) if tries else None
        if got:
            words = f"{found:.2f} 秒に見つけ、{asked:.2f} 秒に頼み、{float(got[0]['end_s']):.2f} 秒に本体が届いた"
        elif tries:
            words = f"{found:.2f} 秒に見つけ、{asked:.2f} 秒に頼んだ"
        else:
            words = f"{found:.2f} 秒に見つけた"
        captions.append((found, y, words))
        if any(float(r["end_s"]) > xmax for r in tries) or (
            state[arm] != "served" and stop[arm] > xmax
        ):
            note = (
                f"本体は +{float(got[0]['end_s']):.1f} 秒（{got[0]['attempt']} 回目の試み）→"
                if got
                else f"本体は最後まで届かなかった（試み {len(tries)} 回）→"
            )
            ax.text(xmax - 0.1, y + 0.1, note, ha="right", va="bottom", fontsize=9)
        elif state[arm] != "served":
            # Right of the run's end, where nothing else is drawn.
            ax.text(
                stop[arm] + 0.25,
                y,
                END_NOTE.get(state[arm], "本体が届かないまま\nrun が終わった"),
                ha="left",
                va="center",
                fontsize=9,
            )
    ax.axvline(D, color=INK, lw=1, ls="--")
    ax.text(D + 0.15, 1.42, f"期限 {D:.0f} 秒", fontsize=10, va="center")
    if stop["with"] <= xmax:
        ax.text(stop["with"], -0.42, "run の終わり", fontsize=9, ha="center", va="top")
    stage = {r["arm"]: r["stage"] for r in rows}
    ax.set_yticks(
        [v for v, _ in lanes.values()],
        [f"{name}\n({stage[arm][6:8]})" for arm, (_, name) in lanes.items()],
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.62, 1.6)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("record が作られてからの秒")
    ax.grid(axis="x", color="#e7e7e7")
    ax.set_axisbelow(True)
    first = marks("without", "discovered")[0]
    ax.set_title(
        f"取り分の有無で結果が変わった record の例（seed {first['seed']}、h0 の seq {first['seq']}、100 kbps）",
        loc="left",
    )
    handles = [
        Line2D([], [], marker="D", ls="", color=INK, ms=7, label="名前を見つけた"),
        Line2D([0, 1], [0, 0], label="本体の順番を待っていた", **WAIT),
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
            ms=9,
            mfc="white",
            mew=2,
            label="取得の試み：本体が届いた",
        ),
        Line2D(
            [0, 1],
            [0, 0],
            color=SLOT,
            lw=5,
            marker="x",
            mec=INK,
            ms=5,
            label="h4 がほかの record を取っていた（× は失敗）",
        ),
        Patch(color=DOWN, label="どれかの link が切れていた"),
    ]
    # 2026-12-28 fix: the legend listed the run's end even when both runs ended past the plotted span
    # and no line was drawn. Only when a lane's run ends inside the span is its line drawn.
    if any(stop[arm] <= xmax for arm in lanes):
        handles.append(
            Line2D(
                [],
                [],
                marker="|",
                ls="",
                color=INK,
                ms=12,
                mew=1.5,
                label="run の終わり",
            )
        )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.01,
        0.005,
        "頼んだ時刻はログに無く、h4 の待ち行列の決まりから推定した（誤差は最大で約 0.1 秒）。"
        "頼まなかったことと試みの決着はログのとおり。選び方は spec.md。",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    # Left of the diamond where the words fit, else from the plot's left edge.
    renderer = fig.canvas.get_renderer()
    for found, y, words in captions:
        text = ax.text(found - 0.3, y + 0.1, words, ha="right", va="bottom", fontsize=9)
        box = text.get_window_extent(renderer)
        if ax.transData.inverted().transform((box.x0, box.y0))[0] < 0:
            text.set_x(0.15)
            text.set_ha("left")
    fig.savefig(a.png, dpi=200)


def main():
    """extract (where the runs are) or plot (from timeline.csv)."""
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
