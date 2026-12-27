"""evidence/31: whole-network wire bytes per run, joined with app-level bytes and ok rates.

Run with `PYTHONPATH=<checkout>/src` (the checkout whose src equals 5f2f558):

    python3 -B wire31.py --store /home/lab_shared/ev31-runs --p 0.2 --seeds 161-180 \
        --deadline-s 20 30 --zone zone1 --out /home/lab_shared/ev31-ana/wire
    python3 -B wire31.py --selftest [--selftest-tsv <a wire_watch.sh file>]

Wire input: <store>/_wire/<stage>_seed<seed>.tsv written by wire_watch.sh around each
evalrun call (header, then one "if" line per switch port per 0.5 s tick, plus one "tc"
line per traffic-control class on that port).

Window: t0 from evalagg.derive_t0_ms (as query_ana and traffic31), window
[t0 + WINDOW_START_S, t0 + WINDOW_END_S] = [t0 + 10 s, t0 + 130 s]. Per port and counter,
the samples are unwrapped into one cumulative series (a new ifindex, or a counter that went
down, starts a new segment whose counter is taken to have been 0 at the previous sample),
and the value at each window edge is the linear interpolation between the two samples
bracketing it. A port whose samples do not reach both edges is "uncovered". Samples are
kept in file order, which is the order each port was read in; a ts lower than the one
before it in that order ("ts_back", e.g. CLOCK_REALTIME stepped back by NTP) makes the
series unusable, since neither sorting nor interpolating it gives the true window delta.

Whole-network wire bytes = sum over the 8 switch ports of the tx_bytes delta: every frame
crossing a host-to-host hop leaves the switch through exactly one port. Bytes are what
the veth counts (Ethernet header and up, no FCS or preamble) and include everything on
the wire: sync, body fetches, h2 probes, ARP and IPv6 neighbour discovery. rx is the
frames hosts put into the switches; rx - tx is what the switches or the HTB classes did
not pass on (drops, frames into a port that is down). Link i joins h_i and h_{i+1}
through s_i: s_i-eth2 tx goes towards h_{i+1} ("right"), s_i-eth1 tx towards h_i ("left").

A run counts for the wire columns of a stage only when every one of the 8 ports is present,
covered and without ts_back (wire_ok); a reset inside the window, a sample gap above MAX_GAP_S and
malformed lines are flagged but do not exclude the run. Per stage, every per-h0 number is a
ratio of sums over the same runs: valid (query_ana), with app window evidence (traffic31)
and wire_ok. The app columns (ctrl_sent = ev30's numerator, total_all) come from
traffic31.analyze_run on that same run set, so wire / app ratios compare like with like.
ok rates and their seed-bootstrap intervals are query_ana.summarize over all valid runs,
exactly as evidence/29 and /30 report them.

Name length: every sync name carries the group (`<stage>_p020_seed<seed>`), 25 chars for
s31b0p5_nobw up to 28 for s31b3p695_bw0p1, once per frame on every hop.
wire_name_offset_hi_per_h0 = (group_len - 25) x wire tx packets / h0 records is an upper
bound of that offset (as if every frame carried one group name).

Outputs in --out: wire_by_run.csv, wire_by_stage.csv.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import importlib.util
import os
import sys
import tempfile

N_SWITCHES = 4
PORTS = tuple(f"s{i}-eth{j}" for i in range(N_SWITCHES) for j in (1, 2))
IF_COLS = ("tx_bytes", "rx_bytes", "tx_packets", "rx_packets", "tx_dropped")
TC_COLS = ("tx_bytes", "tx_packets", "tx_dropped")  # tc "Sent" bytes, pkt and dropped
HEADER = ("ts", "kind", "iface", "key", *IF_COLS)
MAX_GAP_S = 2.0
L_REF = 25
ARMS = (("b0p5", 0.5), ("b1p0", 1.0), ("b1p5", 1.5), ("b2p0", 2.0), ("b3p695", 3.695))
BWS = ("nobw", "bw0p1")
APP_COLS = ("group_len", "n_h0_created_window", "n_all_created_window", "ctrl_sent", "total_all",
            "body_int", "body_data", "probe_int", "probe_data", "n_interests")  # fmt: skip


def stages() -> list[tuple[str, str, float, str]]:
    """(stage, arm, period_s, bw) for the 10 stages of main31.sh, in its order."""
    return [(f"s31{arm}_{bw}", arm, period, bw) for arm, period in ARMS for bw in BWS]


# -- reading and windowing the wire file -------------------------------------


def parse_wire(path: str) -> tuple[dict[tuple, list], int]:
    """Read a wire_watch.sh file into series and count lines it could not read.

    Series keys are ("if", iface) and ("tc", iface, class); each value is a list of
    (ts, segment key, {col: int}) in file order. The segment key is the ifindex for "if"
    series (a recreated port gets a new one) and None for "tc" series.
    """
    series: dict[tuple, list] = collections.defaultdict(list)
    bad = 0
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if tuple(header) != HEADER:
            raise ValueError(f"{path}: unexpected header {header}")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            try:
                if len(parts) != len(HEADER):
                    raise ValueError
                ts = float(parts[0])
                kind, iface, key = parts[1], parts[2], parts[3]
                if kind == "if":
                    vals = {c: int(v) for c, v in zip(IF_COLS, parts[4:])}
                    series[("if", iface)].append((ts, key, vals))
                elif kind == "tc":
                    vals = {"tx_bytes": int(parts[4]), "tx_packets": int(parts[6]), "tx_dropped": int(parts[8])}
                    series[("tc", iface, key)].append((ts, None, vals))
                else:
                    raise ValueError
            except ValueError:
                bad += 1
    return dict(series), bad


def unwrap(points: list, cols: tuple[str, ...]) -> tuple[list[float], dict[str, list[float]], list[float]]:
    """Times, each column's cumulative counter and the times of resets for one series.

    Samples stay in file order; the caller rejects a series whose times go backwards. A
    sample starts a new segment when its segment key differs from the previous one or any
    column went down. The new segment's counters are taken to have been 0 at the previous
    sample, so each cumulative series stays continuous and the first new sample's counts are
    spread over the interval since that previous sample.
    """
    times: list[float] = []
    cum: dict[str, list[float]] = {c: [] for c in cols}
    resets: list[float] = []
    offset = dict.fromkeys(cols, 0)
    prev = None
    for ts, key, vals in points:
        if prev is not None and (key != prev[0] or any(vals[c] < prev[1][c] for c in cols)):
            for c in cols:
                offset[c] += prev[1][c]
            resets.append(ts)
        times.append(ts)
        for c in cols:
            cum[c].append(offset[c] + vals[c])
        prev = (key, vals)
    return times, cum, resets


def interp(times: list[float], cum: list[float], t: float) -> float:
    """Linear interpolation of cum at t, with times[0] <= t <= times[-1]."""
    i = bisect.bisect_left(times, t)
    if times[i] == t:
        return cum[i]
    t0, t1, c0, c1 = times[i - 1], times[i], cum[i - 1], cum[i]
    return c0 + (c1 - c0) * (t - t0) / (t1 - t0)


def series_window(points: list, cols: tuple[str, ...], ws: float, we: float) -> dict:
    """Window deltas of one series' columns; none when the samples miss an edge or ts goes backwards."""
    times, cum, resets = unwrap(points, cols)
    n_ts_back = sum(1 for a, b in zip(times, times[1:]) if b < a)
    covered = bool(times) and times[0] <= ws and times[-1] >= we
    gaps = [b - a for a, b in zip(times, times[1:]) if b > ws and a < we]
    out = {"covered": covered, "max_gap_s": max(gaps, default=0.0), "n_resets": sum(1 for r in resets if ws < r <= we),
           "n_ts_back": n_ts_back}
    if covered and not n_ts_back:
        for col in cols:
            out[col] = interp(times, cum[col], we) - interp(times, cum[col], ws)
    return out


def wire_window(series: dict[tuple, list], bad_lines: int, ws: float, we: float) -> dict:
    """One run's wire columns over [ws, we] (epoch seconds), with its flags."""
    row: dict = {"n_bad_lines": bad_lines}
    flags = []
    per_port = {}
    for port in PORTS:
        pts = series.get(("if", port))
        per_port[port] = series_window(pts, IF_COLS, ws, we) if pts else None
    missing = [p for p, w in per_port.items() if w is None]
    uncovered = [p for p, w in per_port.items() if w is not None and not w["covered"]]
    gappy = [p for p, w in per_port.items() if w is not None and w["max_gap_s"] > MAX_GAP_S]
    ts_back = [p for p, w in per_port.items() if w is not None and w["n_ts_back"]]
    reset = [p for p, w in per_port.items() if w is not None and w["covered"] and w["n_resets"]]
    for name, ports in (("missing", missing), ("uncovered", uncovered), ("ts_back", ts_back),
                        (f"gap>{MAX_GAP_S:g}s", gappy), ("reset", reset)):  # fmt: skip
        if ports:
            flags.append(f"{name}:{'+'.join(ports)}")
    if bad_lines:
        flags.append(f"bad_lines:{bad_lines}")
    row["wire_ok"] = not missing and not uncovered and not ts_back
    row["n_ports"] = len(PORTS) - len(missing)
    row["max_gap_s"] = max((w["max_gap_s"] for w in per_port.values() if w), default=None)
    tc = {k: series_window(v, TC_COLS, ws, we) for k, v in series.items() if k[0] == "tc"}
    tc_bad = [f"{k[1]}/{k[2]}" for k, w in tc.items() if not w["covered"] or w["n_ts_back"]]
    tc_reset = [f"{k[1]}/{k[2]}" for k, w in tc.items() if w["covered"] and w["n_resets"]]
    if tc_bad:
        flags.append(f"tc_uncovered:{'+'.join(tc_bad)}")
    if tc_reset:
        flags.append(f"tc_reset:{'+'.join(tc_reset)}")
    row["wire_flags"] = ";".join(flags)
    row["n_tc_classes"] = len(tc)
    if not row["wire_ok"]:
        return row
    for col in IF_COLS:
        row[f"wire_{col}"] = sum(w[col] for w in per_port.values())
    row["rx_minus_tx_bytes"] = row["wire_rx_bytes"] - row["wire_tx_bytes"]
    for i in range(N_SWITCHES):
        row[f"link{i}_right_tx_bytes"] = per_port[f"s{i}-eth2"]["tx_bytes"]
        row[f"link{i}_left_tx_bytes"] = per_port[f"s{i}-eth1"]["tx_bytes"]
    if tc and not tc_bad:
        for col in TC_COLS:
            row[f"tc_{col}"] = sum(w[col] for w in tc.values())
    return row


WIRE_FIELDS = [
    "wire_ok", "wire_flags", "n_ports", "n_bad_lines", "max_gap_s", "n_tc_classes",
    *[f"wire_{c}" for c in IF_COLS], "rx_minus_tx_bytes",
    *[f"link{i}_{d}_tx_bytes" for i in range(N_SWITCHES) for d in ("right", "left")],
    *[f"tc_{c}" for c in TC_COLS],
]  # fmt: skip


# -- joining with query_ana and traffic31 -----------------------------------


def _load(name: str, path: str):
    """Import a sibling evidence script by path, as ana30.py loads query_ana."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def per_h0(rows: list[dict], col: str) -> float | None:
    """Ratio of sums: col over n_h0_created_window across rows (None without h0 records)."""
    den = sum(r["n_h0_created_window"] for r in rows)
    return sum(r[col] for r in rows) / den if den else None


def stage_row(stage: str, arm: str, period: float, bw: str, runs: list[dict], seeds: list[int], qa, summary: dict) -> dict:
    """One stage's row: ok rates from query_ana's summary, wire and app bytes per h0 over the wire_ok runs."""
    joined = [r for r in runs if r.get("wire_ok") and r.get("ctrl_sent") is not None]
    out = {"stage": stage, "arm": arm, "period_s": period, "bw": bw,
           "group_len": len(f"{stage}_p020_seed{seeds[0]}"), "n_runs": len(runs), "n_runs_wire": len(joined)}  # fmt: skip
    for d, s in sorted(summary.items()):
        tag = f"D{d:g}"
        out[f"n_targets_{tag}"] = s["n_targets"]
        for c in ("ok_rate", "ok_boot_lo", "ok_boot_hi", "stale_index_rate", "body_unreached_rate"):
            out[f"{c}_{tag}"] = s[c]
    for col in ("wire_tx_bytes", "wire_rx_bytes", "wire_tx_packets", "ctrl_sent", "total_all"):
        out[f"{col}_per_h0"] = per_h0(joined, col) if joined else None
    if joined:
        pos = {seed: i for i, seed in enumerate(seeds)}
        num, den = [0.0] * len(seeds), [0.0] * len(seeds)
        for r in joined:
            num[pos[r["seed"]]] += r["wire_tx_bytes"]
            den[pos[r["seed"]]] += r["n_h0_created_window"]
        lo, hi = qa.boot_ratio_interval(num, den, qa.boot_indices(len(seeds)))
        out["wire_tx_bytes_per_h0_boot_lo"], out["wire_tx_bytes_per_h0_boot_hi"] = lo, hi
        out["wire_over_ctrl_sent"] = sum(r["wire_tx_bytes"] for r in joined) / sum(r["ctrl_sent"] for r in joined)
        out["wire_over_total_all"] = sum(r["wire_tx_bytes"] for r in joined) / sum(r["total_all"] for r in joined)
        for i in range(N_SWITCHES):
            for d in ("right", "left"):
                out[f"link{i}_{d}_tx_bytes_per_h0"] = per_h0(joined, f"link{i}_{d}_tx_bytes")
        out["wire_tx_dropped_sum"] = sum(r["wire_tx_dropped"] for r in joined)
        out["rx_minus_tx_bytes_per_h0"] = per_h0(joined, "rx_minus_tx_bytes")
        tc_rows = [r for r in joined if r.get("tc_tx_bytes") is not None]
        out["n_runs_tc"] = len(tc_rows)
        out["tc_dropped_sum"] = sum(r["tc_tx_dropped"] for r in tc_rows) if tc_rows else None
        out["wire_name_offset_hi_per_h0"] = (out["group_len"] - L_REF) * out["wire_tx_packets_per_h0"]
    return out


def run(args: argparse.Namespace) -> int:
    """Score every ev31 run under --store and write the two CSVs; returns the exit code."""
    import semindex  # noqa: F401  # before traffic31: its semindex submodules then come from this PYTHONPATH
    from semindex import evalagg, evalgen
    from semindex.analyze import discover_node_events
    from semindex.check import read_results

    here = os.path.dirname(os.path.abspath(__file__))
    qa = _load("ev29_query_ana", os.path.join(here, "..", "29", "query_ana.py"))
    tr = _load("ev31_traffic31", os.path.join(here, "traffic31.py"))
    seeds = qa.parse_seeds(args.seeds)
    deadlines = sorted(args.deadline_s)
    attr_filter = {"zone": args.zone}
    wire_dir = args.wire_dir or os.path.join(args.store, "_wire")
    os.makedirs(args.out, exist_ok=True)

    run_rows, stage_rows = [], []
    for stage, arm, period, bw in stages():
        scored_runs, rows, valid = [], [], []
        for ref in evalagg.discover_runs(args.store, stage):
            if ref.p != args.p or ref.seed not in seeds:
                continue
            row: dict = {"stage": stage, "seed": ref.seed}
            rows.append(row)
            try:
                fields, scored = qa.analyze_one(ref, attr_filter, deadlines)
            except qa.RunSkip as exc:
                row["skip_reason"] = str(exc)
                continue
            scored_runs.append((fields, scored))
            valid.append(row)
            for d in deadlines:
                pd = scored["per_deadline"][d]
                row[f"n_targets_D{d:g}"], row[f"n_ok_D{d:g}"] = pd["n_targets"], pd["n_ok"]
            app = tr.analyze_run((args.store, stage, ref.seed, ref.run_dir))
            if app["skip_reason"]:
                row["skip_reason"] = f"app_{app['skip_reason']}"
            else:
                row.update({k: app[k] for k in APP_COLS})
            t0_ms = evalagg.derive_t0_ms(discover_node_events(ref.run_dir), read_results(ref.run_dir)).t0_ms
            ws = t0_ms / 1000.0 + evalgen.WINDOW_START_S
            we = t0_ms / 1000.0 + evalgen.WINDOW_END_S
            row["t0_ms"] = t0_ms
            tsv = os.path.join(wire_dir, f"{stage}_seed{ref.seed}.tsv")
            if not os.path.isfile(tsv):
                row.update({"wire_ok": False, "wire_flags": "no_wire_file"})
                continue
            row.update(wire_window(*parse_wire(tsv), ws, we))
        summary, _ = qa.summarize({stage: scored_runs}, deadlines, seeds)
        stage_rows.append(stage_row(stage, arm, period, bw, valid, seeds, qa, {s["deadline_s"]: s for s in summary}))
        run_rows.extend(rows)

    run_fields = ["stage", "seed", "skip_reason", "t0_ms", *APP_COLS,
                  *[f"n_{x}_D{d:g}" for d in deadlines for x in ("targets", "ok")], *WIRE_FIELDS]  # fmt: skip
    stage_fields = list(dict.fromkeys(k for r in stage_rows for k in r))
    evalagg._write_csv(os.path.join(args.out, "wire_by_run.csv"), run_fields, run_rows)
    evalagg._write_csv(os.path.join(args.out, "wire_by_stage.csv"), stage_fields, stage_rows)
    n_skip = sum(1 for r in run_rows if r.get("skip_reason"))
    n_bad = sum(1 for r in run_rows if not r.get("skip_reason") and not r.get("wire_ok"))
    n_flag = sum(1 for r in run_rows if r.get("wire_flags"))
    print(f"wire31: {len(run_rows)} runs over {len(stage_rows)} stages; {n_skip} skipped, "
          f"{n_bad} without full wire coverage, {n_flag} with wire flags", file=sys.stderr)  # fmt: skip
    for r in run_rows:
        if r.get("skip_reason") or r.get("wire_flags"):
            print(f"  {r['stage']} seed {r['seed']}: {r.get('skip_reason') or ''} {r.get('wire_flags') or ''}", file=sys.stderr)
    return 0


# -- self-test ----------------------------------------------------------------


def selftest(real_tsv: str | None) -> int:
    """Check parsing, interpolation, resets, coverage flags and per-h0 pooling on synthetic samples."""
    t0 = 1_800_000_000.0
    ws, we = t0 + 10.0, t0 + 130.0

    def line(ts, kind, iface, key, *vals):
        """One TSV line as wire_watch.sh writes it."""
        return "\t".join([f"{ts:.6f}", kind, iface, str(key), *map(str, vals)]) + "\n"

    def rate(port: str) -> int:
        """Synthetic tx bytes/s of a port; rx is twice that."""
        return 100 * (PORTS.index(port) + 1)

    lines = ["\t".join(HEADER) + "\n"]
    for k in range(0, 300):  # 0.5 s ticks from t0 - 5 s to t0 + 144.5 s
        ts = t0 - 5.0 + 0.5 * k
        el = ts - (t0 - 5.0)
        for port in PORTS:
            tx = int(rate(port) * el)
            idx = 7
            if port == "s1-eth2" and ts >= t0 + 70.0:  # recreated at t0 + 70 s: new ifindex, counter from 0
                idx, tx = 99, int(rate(port) * (ts - (t0 + 69.5)))
            lines.append(line(ts, "if", port, idx, tx, 2 * tx, tx // 100, tx // 50, 0))
        if ts < t0 + 50.0:  # HTB class counters reset at t0 + 50 s (a re-applied bandwidth)
            sent = int(1000 * el)
        else:
            sent = int(1000 * (ts - (t0 + 49.5)))
        lines.append(line(ts, "tc", "s0-eth1", "htb/5:1", sent, "-", sent // 100, "-", 3 if ts > t0 + 100 else 0))
    lines.append("1800000001.0\tif\ts0-eth1\n")  # a line cut by the watcher being killed
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.tsv")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        series, bad = parse_wire(path)
    assert bad == 1, bad
    row = wire_window(series, bad, ws, we)
    assert row["wire_ok"] is True and row["n_ports"] == 8, row
    assert row["wire_flags"] == "reset:s1-eth2;bad_lines:1;tc_reset:s0-eth1/htb/5:1", row["wire_flags"]
    want_tx = sum(rate(p) * 120 for p in PORTS)
    assert abs(row["wire_tx_bytes"] - want_tx) < 1e-6, (row["wire_tx_bytes"], want_tx)
    assert abs(row["wire_rx_bytes"] - 2 * want_tx) < 1e-6
    assert abs(row["rx_minus_tx_bytes"] - want_tx) < 1e-6
    assert abs(row["link1_right_tx_bytes"] - rate("s1-eth2") * 120) < 1e-6
    assert abs(row["link0_left_tx_bytes"] - rate("s0-eth1") * 120) < 1e-6
    assert abs(row["tc_tx_bytes"] - 1000 * 120) < 1e-6 and row["tc_tx_dropped"] == 3, row
    assert row["max_gap_s"] == 0.5

    # Window edges between samples: the delta is interpolated, not snapped to a sample.
    pts = [(0.0, "1", {"tx_bytes": 0}), (1.0, "1", {"tx_bytes": 1000})]
    w = series_window(pts, ("tx_bytes",), 0.25, 0.75)
    assert w["covered"] and abs(w["tx_bytes"] - 500.0) < 1e-9, w
    # A counter that goes down without an ifindex change is a reset too.
    t, c, r = unwrap([(0.0, None, {"x": 50, "y": 5}), (1.0, None, {"x": 80, "y": 5}), (2.0, None, {"x": 10, "y": 6})], ("x", "y"))
    assert c == {"x": [50, 80, 90], "y": [5, 5, 11]} and r == [2.0], (c, r)

    # CLOCK_REALTIME stepped back 1 s at t = 50 s: file order kept, the series rejected, not
    # read as a reset (sorting by ts used to add the whole counter at the step: 17100 vs 12000).
    stepped = [(0.5 * k - (1.0 if k >= 100 else 0.0), "7", {"tx_bytes": 50 * k}) for k in range(300)]
    w = series_window(stepped, ("tx_bytes",), 10.0, 130.0)
    assert w["n_ts_back"] == 1 and w["n_resets"] == 0 and "tx_bytes" not in w, w
    back = dict(series)
    back[("if", "s2-eth2")] = [(ts - (1.0 if ts >= t0 + 50.0 else 0.0), k, v) for ts, k, v in series[("if", "s2-eth2")]]
    row3 = wire_window(back, 0, ws, we)
    assert row3["wire_ok"] is False and "ts_back:s2-eth2" in row3["wire_flags"] and "wire_tx_bytes" not in row3, row3

    # A port that vanishes before the window ends, and one never seen.
    cut = {k: [p for p in v if p[0] < t0 + 120.0] if k == ("if", "s3-eth2") else v for k, v in series.items()}
    del cut[("if", "s2-eth1")]
    row2 = wire_window(cut, 0, ws, we)
    assert row2["wire_ok"] is False and row2["n_ports"] == 7, row2
    assert row2["wire_flags"].startswith("missing:s2-eth1;uncovered:s3-eth2;reset:s1-eth2"), row2["wire_flags"]
    assert "wire_tx_bytes" not in row2

    # A stalled watcher is flagged but the run still counts.
    stalled = {k: [p for p in v if not t0 + 60.0 < p[0] < t0 + 63.0] for k, v in series.items()}
    assert "gap>2s:" in wire_window(stalled, 0, ws, we)["wire_flags"]

    # Per-h0 is a ratio of sums, not a mean of per-run ratios.
    assert per_h0([{"a": 10, "n_h0_created_window": 1}, {"a": 30, "n_h0_created_window": 3}], "a") == 10.0

    if real_tsv:
        series, bad = parse_wire(real_tsv)
        assert bad == 0 and series, (real_tsv, bad)
        for key, pts in series.items():
            times = [p[0] for p in pts]
            assert times == sorted(times), key
            w = series_window(pts, IF_COLS if key[0] == "if" else TC_COLS, times[0], times[-1])
            _, c, _ = unwrap(pts, ("tx_bytes",))
            assert abs(w["tx_bytes"] - (c["tx_bytes"][-1] - c["tx_bytes"][0])) < 1e-6, key
        print(f"wire31 selftest: {real_tsv} parsed, {len(series)} series, {sum(map(len, series.values()))} samples")
    print("wire31 selftest: ok")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The CLI; every option except the self-test ones is required for a real run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true", help="check the wire arithmetic on synthetic samples and exit")
    parser.add_argument("--selftest-tsv", help="with --selftest: also parse this real wire_watch.sh output")
    parser.add_argument("--store", help="evalrun store root of the ev31 runs")
    parser.add_argument("--wire-dir", help="wire files (default <store>/_wire)")
    parser.add_argument("--p", type=float, help="disconnect rate directory to read (p<p>)")
    parser.add_argument("--seeds", nargs="+", help="seeds or inclusive ranges, e.g. 161-180")
    parser.add_argument("--deadline-s", type=float, nargs="+", help="deadlines D in seconds")
    parser.add_argument("--zone", help="query filter zone, as in query_ana")
    parser.add_argument("--out", help="directory the CSVs are written to")
    args = parser.parse_args(argv)
    if not args.selftest:
        missing = [o for o in ("store", "p", "seeds", "deadline_s", "zone", "out") if getattr(args, o) is None]
        if missing:
            parser.error("missing " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point: the self-test, or a scoring pass over the ev31 store."""
    args = parse_args(argv)
    return selftest(args.selftest_tsv) if args.selftest else run(args)


if __name__ == "__main__":
    sys.exit(main())
