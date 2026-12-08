"""evidence/29: score h0's matching records against a deadline D at the query node.

Run with `PYTHONPATH=<checkout>/src`:

    python3 query_ana.py --store /home/lab_shared/semindex-eval --stages s11a s6b3p695 \
        --p 0.2 --seeds 1-80 --deadline-s 10 20 30 --zone zone1 --out <dir>
    python3 query_ana.py --selftest

A target is a record of origin h0 whose attrs match the filter and that h0 created
inside the window no later than window_end - D, so every target has the whole of D
to be found in. Per (target, D) it is `stale_index` when the query node did not
store it within D of its creation, else `ok` when a successful body_fetch at the
query node landed within D, else `body_unreached`. A run with no query (no
query_filter in meta.json and no query_match/body_fetch line at the query node)
cannot say anything about bodies, so a discovered target's class is left empty there.
2026-12-08: so is a run without body_bytes in meta.json, query or not: its h0
records all name the one seed body put at t0, so a fetch says nothing about a
record's own body.

The bytes columns: control_bytes_sent_window is the sum over every node of the
application-level control bytes it sent (sync Interest names and reply names
plus payloads) inside [WINDOW_START_S, WINDOW_END_S]; body fetches are not in it.
bytes_per_h0_record divides that by the records h0 created inside the window and
bytes_per_record by the records every origin created there. Both are every
origin's sync traffic over a record count, not per target and not h0's share.
In summary.csv they pool only the runs whose every node has window evidence
(n_runs_bytes), while the rates pool all n_runs, so the two axes can rest on
different runs when n_runs_bytes < n_runs.

Intervals: every rate and bytes_per_h0_record carries a seed-level bootstrap
95% interval (<col>_boot_lo / <col>_boot_hi), the interval spec.md fixes; the
Wilson columns (<col>_lo / <col>_hi) are kept beside them only to show how much
they understate the spread, since targets inside one run are not independent.
The bootstrap resamples runs, not targets: one index matrix of BOOT_N rows, each
row len(seeds) draws with replacement from positions in the sorted --seeds list,
drawn once from default_rng(BOOT_SEED). Every stage and every D uses that same
matrix, so resample b picks the same seeds in every stage, and a later paired
comparison (stage A minus stage B, or D=20 against D=30, per resample) can
rebuild it with boot_indices(len(seeds)) and take differences row by row. A
resample's rate is the pooled ratio of counts summed over its drawn runs, never
a mean of per-run rates. A seed in --seeds with no included run in a stage
(missing or skipped) contributes zero counts whenever it is drawn there, so
such a stage's resamples hold fewer runs than len(seeds); n_runs shows it.
Resamples whose drawn runs hold no target (or no h0 record, for bytes) have no
ratio and are left out of the percentiles (numpy's default linear
interpolation at 2.5 and 97.5). numpy comes with the `plot` extra.

Inputs are only meta.json, results.json, the generator's <name>.experiment.json and
every node's events.jsonl. Record attrs come from the schedule the generator wrote
(experiment.json), cross-checked against evalgen._record_schedule, never from the
per-node agent configs. Window, t0, windowed control bytes, Wilson and Kaplan-Meier
are evalagg's own functions, imported rather than copied.

Outputs in --out: runs.csv (one row per run and D), records.csv (one row per in-window
h0 record of an included run), summary.csv (one row per stage and D) and latency.csv
(one row per stage and population: the query node's discovery latency of h0's records,
Kaplan-Meier over follow-up window_end - created).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

from semindex import evalagg, evalgen, gen
from semindex.analyze import _created_ts_by_key, discover_node_events
from semindex.check import CheckUsageError, read_results
from semindex.evalvalid import RECORD_SCHEDULE_SLACK_S

ORIGIN_HOST = 0
ORIGIN = f"h{ORIGIN_HOST}"
ATTR_KEYS = ("zone", "disaster", "media")
CLASSES = ("ok", "stale_index", "body_unreached")
LATENCY_QUANTILES = (0.5, 0.9, 0.99)
BOOT_N = 2000
BOOT_SEED = 20261208
BOOT_PERCENTILES = (2.5, 97.5)


class RunSkip(Exception):
    """A run this script refuses to score; the message is the reason written to runs.csv."""


def parse_seeds(tokens: list[str]) -> list[int]:
    """`["1-80", "90"]` -> [1, ..., 80, 90]: each token is one seed or an inclusive range."""
    seeds: set[int] = set()
    for token in tokens:
        for part in token.split(","):
            lo, sep, hi = part.partition("-")
            seeds.update(range(int(lo), int(hi) + 1) if sep else [int(lo)])
    return sorted(seeds)


def read_meta_dict(run_dir: str) -> dict:
    """`<run_dir>/meta.json` as a dict; RunSkip when it is missing or not an object."""
    try:
        with open(os.path.join(run_dir, "meta.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunSkip(f"meta_unreadable:{type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise RunSkip("meta_not_object")
    return data


def h0_schedule(run_dir: str, seed: int, meta: dict) -> list[dict]:
    """h0's schedule entries (at_s plus attrs), from the generator and checked against the stored experiment.

    meta.json carries no k or workload for runs recorded before those knobs existed,
    and such runs could only have used k = 1 and the default load. The stored
    experiment.json, when present, must agree entry for entry: a disagreement means
    the generator changed since the run, and the recomputed attrs would be wrong.
    """
    k = meta.get("k") if isinstance(meta.get("k"), int) else 1
    workload = meta.get("workload") if isinstance(meta.get("workload"), str) else evalgen.DEFAULT_WORKLOAD
    fields = ("at_s", *ATTR_KEYS)
    recomputed = [{f: e[f] for f in fields} for e in evalgen._record_schedule(ORIGIN_HOST, seed, k, workload)]
    for path in glob.glob(os.path.join(run_dir, "*.experiment.json")):
        with open(path, "r", encoding="utf-8") as f:
            stored = json.load(f).get("schedule", {}).get(str(ORIGIN_HOST))
        if stored is not None and [{f: e.get(f) for f in fields} for e in stored] != recomputed:
            raise RunSkip("schedule_differs_from_experiment_json")
    return recomputed


def attrs_match(entry: dict, attr_filter: dict) -> bool:
    """Whether a schedule entry holds every filter value, the agent's own query rule."""
    return all(entry.get(key) == value for key, value in attr_filter.items())


def _earliest(events: list[dict], event_name: str, success_only: bool = False) -> dict[int, float]:
    """seq -> earliest ts_ms of `event_name` lines for origin h0 in one node's events."""
    out: dict[int, float] = {}
    for event in events:
        if event.get("event") != event_name or event.get("origin") != ORIGIN:
            continue
        if success_only and event.get("success") is not True:
            continue
        seq, ts = event["seq"], event["ts_ms"]
        if seq not in out or ts < out[seq]:
            out[seq] = ts
    return out


def score_run(
    nodes: dict[str, list[dict]],
    t0_ms: float,
    schedule: list[dict],
    attr_filter: dict,
    query_node: str,
    deadlines_s: list[float],
    body_measured: bool,
) -> dict:
    """Score one run's events: per-record rows, per-D class counts and windowed control bytes.

    Raises RunSkip when h0's created records do not line up with its schedule (a
    restart or a lost line), since then a seq's attrs cannot be trusted.
    """
    if query_node not in nodes:
        raise RunSkip(f"no_events_for_query_node:{query_node}")
    window_start_ms = t0_ms + evalgen.WINDOW_START_S * 1000.0
    window_end_ms = t0_ms + evalgen.WINDOW_END_S * 1000.0
    created = _created_ts_by_key(nodes)
    entry_by_seq = dict(zip(gen.creation_seqs([e["at_s"] for e in schedule]), schedule))
    h0_created = {seq: ts for (origin, seq), ts in created.items() if origin == ORIGIN}
    if set(h0_created) != set(entry_by_seq):
        raise RunSkip("h0_created_seqs_differ_from_schedule")
    for seq, ts in h0_created.items():
        if abs((ts - t0_ms) / 1000.0 - entry_by_seq[seq]["at_s"]) > RECORD_SCHEDULE_SLACK_S:
            raise RunSkip(f"h0_seq{seq}_created_off_schedule")

    in_window = {key: ts for key, ts in created.items() if window_start_ms <= ts <= window_end_ms}
    n_h0_window = sum(1 for origin, _ in in_window if origin == ORIGIN)
    sent, _ = evalagg._window_control_bytes(nodes, window_start_ms, window_end_ms)
    # A node without window evidence makes the run's total unknown, not smaller.
    bytes_sent = None if any(v is None for v in sent.values()) else sum(sent.values())

    stored = _earliest(nodes[query_node], "record_stored")
    fetched = _earliest(nodes[query_node], "body_fetch", success_only=True)
    records = []
    for seq in sorted(h0_created):
        created_ts = h0_created[seq]
        if not window_start_ms <= created_ts <= window_end_ms:
            continue
        stored_ts, fetched_ts = stored.get(seq), fetched.get(seq)
        records.append(
            {
                "seq": seq,
                **{key: entry_by_seq[seq][key] for key in ATTR_KEYS},
                "match": attrs_match(entry_by_seq[seq], attr_filter),
                "created_s": (created_ts - t0_ms) / 1000.0,
                "stored_latency_s": None if stored_ts is None else (stored_ts - created_ts) / 1000.0,
                "fetched_latency_s": None if fetched_ts is None else (fetched_ts - created_ts) / 1000.0,
                "follow_up_s": (window_end_ms - created_ts) / 1000.0,
                "censored": stored_ts is None or stored_ts > window_end_ms,
            }
        )

    per_deadline = {}
    for d in deadlines_s:
        targets = [r for r in records if r["match"] and r["created_s"] <= evalgen.WINDOW_END_S - d]
        counts = {"n_targets": len(targets), "n_discovered": 0, **{f"n_{c}": 0 for c in CLASSES}}
        for r in targets:
            discovered = r["stored_latency_s"] is not None and r["stored_latency_s"] <= d
            counts["n_discovered"] += discovered
            if not discovered:
                counts["n_stale_index"] += 1
            elif body_measured:
                retrieved = r["fetched_latency_s"] is not None and r["fetched_latency_s"] <= d
                counts["n_ok" if retrieved else "n_body_unreached"] += 1
        if not body_measured:
            counts["n_ok"] = counts["n_body_unreached"] = None
        per_deadline[d] = counts
    return {
        "records": records,
        "per_deadline": per_deadline,
        "n_h0_created_window": n_h0_window,
        "n_all_created_window": len(in_window),
        "control_bytes_sent_window": bytes_sent,
    }


def measures_bodies(meta: dict, query_node_events: list[dict]) -> bool:
    """Whether a run's body fetches say anything about h0's per-record bodies: it ran a
    query (by meta.json or by its query node's own lines) and gave h0's records bodies."""
    ran_query = meta.get("query_filter") is not None or any(
        e.get("event") in ("query_match", "body_fetch") for e in query_node_events
    )
    return meta.get("body_bytes") is not None and ran_query


def analyze_one(run: evalagg.RunRef, attr_filter: dict, deadlines_s: list[float]) -> tuple[dict, dict]:
    """Read and score one run dir; returns (run-level fields, score_run output). RunSkip on refusal."""
    if not evalagg.run_has_done_marker(run.run_dir):
        raise RunSkip("no_DONE")
    status, flags = evalagg.read_meta(run.run_dir)
    if status != "valid":
        raise RunSkip(f"status_{status}")
    meta = read_meta_dict(run.run_dir)
    schedule = h0_schedule(run.run_dir, run.seed, meta)
    try:
        nodes = discover_node_events(run.run_dir)
        results = read_results(run.run_dir) if os.path.isfile(os.path.join(run.run_dir, "results.json")) else None
        t0 = evalagg.derive_t0_ms(nodes, results)
    except CheckUsageError as exc:
        raise RunSkip(f"unreadable:{exc}") from exc
    query_host = meta.get("query_host", evalgen.DEFAULT_QUERY_HOST)
    query_node = f"h{query_host}"
    meta_filter = meta.get("query_filter")
    body_measured = measures_bodies(meta, nodes.get(query_node, []))
    # Records outside the run's own query were never fetched, so scoring them
    # against another filter would count them as body_unreached.
    if body_measured and meta_filter is not None and meta_filter != attr_filter:
        raise RunSkip("query_filter_differs_from_cli")
    scored = score_run(nodes, t0.t0_ms, schedule, attr_filter, query_node, deadlines_s, body_measured)
    run_fields = {"seed": run.seed, "t0_source": t0.source, "query_node": query_node, "body_measured": body_measured}
    return run_fields, scored


def _ratio(num: float | None, den: int) -> float | None:
    """num / den, or None when either is missing or den is 0."""
    return None if num is None or not den else num / den


def _rate_cols(prefix: str, x: int | None, n: int) -> dict:
    """`<prefix>_rate` with its Wilson 95% interval; all None when x is unknown or n is 0."""
    ci = evalagg.wilson_interval(x, n) if x is not None and n else None
    return {
        f"{prefix}_rate": _ratio(x, n),
        f"{prefix}_lo": ci[0] if ci else None,
        f"{prefix}_hi": ci[1] if ci else None,
    }


def boot_indices(n_seeds: int) -> np.ndarray:
    """The (BOOT_N, n_seeds) matrix of positions into the sorted seed list, from a fresh default_rng(BOOT_SEED)."""
    return np.random.default_rng(BOOT_SEED).integers(0, n_seeds, size=(BOOT_N, n_seeds))


def boot_ratio_interval(num: list[float], den: list[float], idx: np.ndarray) -> tuple[float | None, float | None]:
    """Percentile interval of sum(num) / sum(den) over the runs each row of `idx` draws.

    `num` and `den` are per-seed totals in sorted-seed order. Rows with a zero
    denominator have no ratio and are dropped; (None, None) when none is left.
    """
    nums = np.asarray(num, dtype=float)[idx].sum(axis=1)
    dens = np.asarray(den, dtype=float)[idx].sum(axis=1)
    has_den = dens > 0
    if not has_den.any():
        return None, None
    lo, hi = np.percentile(nums[has_den] / dens[has_den], BOOT_PERCENTILES)
    return float(lo), float(hi)


def _boot_cols(prefix: str, num: list[float] | None, den: list[float], idx: np.ndarray) -> dict:
    """`<prefix>_boot_lo` / `<prefix>_boot_hi`; both None when the numerator is unknown."""
    lo, hi = boot_ratio_interval(num, den, idx) if num is not None else (None, None)
    return {f"{prefix}_boot_lo": lo, f"{prefix}_boot_hi": hi}


def summarize(
    stage_runs: dict[str, list[tuple[dict, dict]]], deadlines_s: list[float], seeds: list[int]
) -> tuple[list, list]:
    """Pool included runs per stage into (summary rows per D, latency rows per population).

    Body classes are pooled only when every included run of the stage measured
    bodies; a mix would rate ok over a subset while counting targets over all.
    `seeds` is the sorted --seeds list the bootstrap resamples positions of.
    """
    summary, latency = [], []
    pos = {seed: i for i, seed in enumerate(seeds)}
    idx = boot_indices(len(seeds))

    def per_seed(runs: list[tuple[dict, dict]], value) -> list[float]:
        """value(scored) summed per seed position; seeds without a run stay 0."""
        out = [0.0] * len(seeds)
        for f, s in runs:
            out[pos[f["seed"]]] += value(s)
        return out

    for stage, runs in stage_runs.items():
        bytes_runs = [(f, s) for f, s in runs if s["control_bytes_sent_window"] is not None]
        total_bytes = sum(s["control_bytes_sent_window"] for _, s in bytes_runs)
        bytes_cols = {
            "n_runs_bytes": len(bytes_runs),
            "bytes_per_h0_record": _ratio(total_bytes, sum(s["n_h0_created_window"] for _, s in bytes_runs)),
            "bytes_per_record": _ratio(total_bytes, sum(s["n_all_created_window"] for _, s in bytes_runs)),
            **_boot_cols(
                "bytes_per_h0_record",
                per_seed(bytes_runs, lambda s: s["control_bytes_sent_window"]),
                per_seed(bytes_runs, lambda s: s["n_h0_created_window"]),
                idx,
            ),
        }
        all_body = bool(runs) and all(f["body_measured"] for f, _ in runs)
        for d in deadlines_s:
            n = sum(s["per_deadline"][d]["n_targets"] for _, s in runs)
            n_by_seed = per_seed(runs, lambda s: s["per_deadline"][d]["n_targets"])
            row = {"stage": stage, "deadline_s": d, "n_runs": len(runs), "n_targets": n}
            row["n_discovered"] = sum(s["per_deadline"][d]["n_discovered"] for _, s in runs)
            row.update(_rate_cols("discovered", row["n_discovered"], n))
            row.update(_boot_cols("discovered", per_seed(runs, lambda s: s["per_deadline"][d]["n_discovered"]), n_by_seed, idx))
            for c in CLASSES:
                known = all_body or c == "stale_index"
                x = sum(s["per_deadline"][d][f"n_{c}"] for _, s in runs) if known else None
                row[f"n_{c}"] = x
                row.update(_rate_cols(c, x, n))
                x_by_seed = per_seed(runs, lambda s: s["per_deadline"][d][f"n_{c}"]) if known else None
                row.update(_boot_cols(c, x_by_seed, n_by_seed, idx))
            row.update(bytes_cols)
            summary.append(row)
        for population in ("match", "all_h0"):
            samples = [
                evalagg.Sample(r["follow_up_s"], delivered=False)
                if r["censored"]
                else evalagg.Sample(r["stored_latency_s"], delivered=True)
                for _, s in runs
                for r in s["records"]
                if population == "all_h0" or r["match"]
            ]
            steps = evalagg.kaplan_meier_steps(samples)
            row = {"stage": stage, "population": population, "n": len(samples)}
            row["n_censored"] = sum(1 for x in samples if not x.delivered)
            for q in LATENCY_QUANTILES:
                row[f"km_q{round(q * 100)}_s"] = evalagg.km_quantile(steps, q)
            latency.append(row)
    return summary, latency


RUNS_FIELDS = [
    "stage", "p", "seed", "skip_reason", "t0_source", "query_node", "body_measured",
    "n_h0_created_window", "n_all_created_window", "control_bytes_sent_window",
    "bytes_per_h0_record", "bytes_per_record",
    "deadline_s", "n_targets", "n_discovered", *[f"n_{c}" for c in CLASSES],
]  # fmt: skip
RECORDS_FIELDS = [
    "stage", "p", "seed", "seq", *ATTR_KEYS, "match", "created_s",
    "stored_latency_s", "fetched_latency_s", "follow_up_s", "censored",
]  # fmt: skip
SUMMARY_FIELDS = [
    "stage", "deadline_s", "n_runs", "n_targets", "n_discovered",
    *[f"{c}_{s}" for c in ("discovered", *CLASSES) for s in ("rate", "lo", "hi", "boot_lo", "boot_hi")],
    *[f"n_{c}" for c in CLASSES],
    "n_runs_bytes", "bytes_per_h0_record", "bytes_per_h0_record_boot_lo", "bytes_per_h0_record_boot_hi",
    "bytes_per_record",
]  # fmt: skip
LATENCY_FIELDS = ["stage", "population", "n", "n_censored", *[f"km_q{round(q * 100)}_s" for q in LATENCY_QUANTILES]]


def run(args: argparse.Namespace) -> int:
    """Score every selected run and write the four CSVs; returns the process exit code."""
    attr_filter = {key: getattr(args, key) for key in ATTR_KEYS if getattr(args, key) is not None}
    if not attr_filter:
        print("query_ana: give at least one of --zone, --disaster, --media", file=sys.stderr)
        return 2
    seeds = parse_seeds(args.seeds)
    deadlines = sorted(args.deadline_s)
    os.makedirs(args.out, exist_ok=True)
    runs_rows, record_rows = [], []
    stage_runs: dict[str, list[tuple[dict, dict]]] = {}
    for stage in args.stages:
        stage_runs[stage] = []
        # Seeds are filtered on the directory name before any file in a run is opened.
        for ref in evalagg.discover_runs(args.store, stage):
            if ref.p != args.p or ref.seed not in seeds:
                continue
            base = {"stage": stage, "p": ref.p, "seed": ref.seed}
            try:
                fields, scored = analyze_one(ref, attr_filter, deadlines)
            except RunSkip as exc:
                runs_rows.append({**base, "skip_reason": str(exc)})
                continue
            stage_runs[stage].append((fields, scored))
            run_cols = {
                **base,
                **fields,
                "n_h0_created_window": scored["n_h0_created_window"],
                "n_all_created_window": scored["n_all_created_window"],
                "control_bytes_sent_window": scored["control_bytes_sent_window"],
                "bytes_per_h0_record": _ratio(scored["control_bytes_sent_window"], scored["n_h0_created_window"]),
                "bytes_per_record": _ratio(scored["control_bytes_sent_window"], scored["n_all_created_window"]),
            }
            for d in deadlines:
                runs_rows.append({**run_cols, "deadline_s": d, **scored["per_deadline"][d]})
            record_rows.extend({**base, **r} for r in scored["records"])
    summary, latency = summarize(stage_runs, deadlines, seeds)
    for name, fields, rows in (
        ("runs.csv", RUNS_FIELDS, runs_rows),
        ("records.csv", RECORDS_FIELDS, record_rows),
        ("summary.csv", SUMMARY_FIELDS, summary),
        ("latency.csv", LATENCY_FIELDS, latency),
    ):
        evalagg._write_csv(os.path.join(args.out, name), fields, rows)
    skipped = [r for r in runs_rows if r.get("skip_reason")]
    print(f"query_ana: {sum(len(v) for v in stage_runs.values())} runs scored, {len(skipped)} skipped", file=sys.stderr)
    for r in skipped:
        print(f"  skipped {r['stage']} p{r['p']:g} seed {r['seed']}: {r['skip_reason']}", file=sys.stderr)
    return 0


def selftest() -> int:
    """Check score_run's boundaries on a hand-built run; returns 0, or raises AssertionError."""
    t0 = 1_000_000.0
    schedule = [
        {"at_s": 20.0, "zone": "zone1", "disaster": "flood", "media": "text"},
        {"at_s": 20.0, "zone": "zone2", "disaster": "flood", "media": "text"},
        {"at_s": 40.0, "zone": "zone1", "disaster": "fire", "media": "image"},
        {"at_s": 110.0, "zone": "zone1", "disaster": "fire", "media": "image"},
        {"at_s": 120.0, "zone": "zone1", "disaster": "fire", "media": "image"},
    ]

    def ms(s: float) -> float:
        """Seconds after t0 as an absolute ts_ms."""
        return t0 + s * 1000.0

    def life(sent_at_open: int, sent_at_close: int) -> list[dict]:
        """One node life that has window evidence: a snapshot at the open and a final counters line."""
        return [
            {"event": "counters_snapshot", "ts_ms": ms(10.0), "control_bytes_sent": sent_at_open, "control_bytes_received": 0},
            {"event": "counters", "ts_ms": ms(130.0), "control_bytes_sent": sent_at_close, "control_bytes_received": 0},
        ]  # fmt: skip

    h0 = [{"event": "record_created", "origin": "h0", "seq": s, "ts_ms": ms(a)} for s, a in [(1, 20), (2, 20), (3, 40), (4, 110), (5, 120)]]
    h4 = [
        {"event": "record_stored", "origin": "h0", "seq": 1, "ts_ms": ms(30.0)},
        {"event": "record_stored", "origin": "h0", "seq": 1, "ts_ms": ms(25.0)},  # the earlier store wins
        {"event": "record_stored", "origin": "h0", "seq": 2, "ts_ms": ms(21.0)},  # not matching zone1
        {"event": "record_stored", "origin": "h0", "seq": 3, "ts_ms": ms(41.0)},
        {"event": "body_fetch", "origin": "h0", "seq": 3, "success": False, "ts_ms": ms(44.0)},
        {"event": "body_fetch", "origin": "h0", "seq": 3, "success": True, "ts_ms": ms(51.0)},  # 11 s: after D=10
        {"event": "body_fetch", "origin": "h0", "seq": 1, "success": True, "ts_ms": ms(30.0)},  # exactly D=10
        {"event": "record_stored", "origin": "h0", "seq": 4, "ts_ms": ms(130.0)},  # exactly D=20, at window end
    ]
    nodes = {"h0": h0 + life(0, 100), "h1": life(5, 55), "h2": life(0, 0), "h3": life(0, 0), "h4": h4 + life(0, 10)}
    f = {"zone": "zone1"}
    out = score_run(nodes, t0, schedule, f, "h4", [10.0, 20.0], body_measured=True)
    # D=10: targets are zone1 seqs 1, 3, 4 and 5 (seq 5 created exactly at 130 - 10); seq 1 is ok with its
    # fetch exactly at D, seq 3's fetch lands at 11 s, seqs 4 and 5 are not stored within D.
    assert out["per_deadline"][10.0] == {
        "n_targets": 4, "n_discovered": 2, "n_ok": 1, "n_stale_index": 2, "n_body_unreached": 1,
    }, out["per_deadline"][10.0]  # fmt: skip
    # D=20: seq 5 is past 130 - 20 and drops out; seq 3's fetch now counts, seq 4 is stored exactly at D
    # (seq 4 itself created exactly at 130 - 20) but never fetched.
    assert out["per_deadline"][20.0] == {
        "n_targets": 3, "n_discovered": 3, "n_ok": 2, "n_stale_index": 0, "n_body_unreached": 1,
    }, out["per_deadline"][20.0]  # fmt: skip
    assert out["control_bytes_sent_window"] == 160, out["control_bytes_sent_window"]
    assert (out["n_h0_created_window"], out["n_all_created_window"]) == (5, 5)
    rec = {r["seq"]: r for r in out["records"]}
    assert (rec[1]["stored_latency_s"], rec[5]["censored"], rec[5]["follow_up_s"]) == (5.0, True, 10.0)

    unmeasured = score_run(nodes, t0, schedule, f, "h4", [10.0], body_measured=False)
    assert unmeasured["per_deadline"][10.0] == {
        "n_targets": 4, "n_discovered": 2, "n_ok": None, "n_stale_index": 2, "n_body_unreached": None,
    }, unmeasured["per_deadline"][10.0]  # fmt: skip

    no_window = dict(nodes, h2=[])
    assert score_run(no_window, t0, schedule, f, "h4", [10.0], True)["control_bytes_sent_window"] is None

    late = dict(nodes, h0=[dict(e, ts_ms=e["ts_ms"] + 2000.0) if e.get("seq") == 3 else e for e in nodes["h0"]])
    try:
        score_run(late, t0, schedule, f, "h4", [10.0], True)
    except RunSkip as exc:
        assert str(exc) == "h0_seq3_created_off_schedule", str(exc)
    else:
        raise AssertionError("a record created 2 s off schedule was scored")

    fetch_line = [{"event": "body_fetch"}]
    assert measures_bodies({"query_filter": {}, "body_bytes": 64}, [])
    assert measures_bodies({"body_bytes": 64}, fetch_line)
    assert not measures_bodies({"query_filter": {}}, fetch_line)  # every record names the seed body
    assert not measures_bodies({"body_bytes": 64}, [])

    assert parse_seeds(["1-3", "7,9"]) == [1, 2, 3, 7, 9]
    selftest_bootstrap()
    print("query_ana selftest: ok")
    return 0


def selftest_bootstrap() -> None:
    """Check the seed bootstrap on five synthetic seeds: fixed draws, pooled ratios, shared indices."""
    idx = boot_indices(5)
    assert idx.shape == (BOOT_N, 5) and (idx == boot_indices(5)).all()  # a fresh rng: every caller gets the same rows
    assert idx[0].tolist() == [2, 4, 4, 2, 1], idx[0].tolist()
    x, n = [1, 3, 0, 2, 4], [4, 4, 2, 5, 6]
    assert boot_ratio_interval(x, n, idx) == (0.23529411764705882, 0.64), boot_ratio_interval(x, n, idx)
    # The same interval from a plain loop: each row's ratio pools counts, it is not a mean of per-seed rates.
    pooled = [sum(x[i] for i in row) / sum(n[i] for i in row) for row in idx.tolist()]
    assert tuple(float(v) for v in np.percentile(pooled, BOOT_PERCENTILES)) == boot_ratio_interval(x, n, idx)
    # Seeds with no run (zero counts): rows drawing only those have no ratio and drop out.
    assert boot_ratio_interval([0, 0, 1, 0, 0], [0, 0, 5, 0, 0], idx) == (0.2, 0.2)
    assert boot_ratio_interval([1, 2, 3, 4, 5], [2, 4, 6, 8, 10], idx) == (0.5, 0.5)
    assert boot_ratio_interval([0] * 5, [0] * 5, idx) == (None, None)

    def scored(n_t: int, n_ok: int, n_stale: int, sent: int | None, n_h0: int) -> dict:
        """A score_run-shaped dict for one run with one D=20 and no records."""
        per_d = {"n_targets": n_t, "n_discovered": n_t - n_stale, "n_ok": n_ok,
                 "n_stale_index": n_stale, "n_body_unreached": n_t - n_stale - n_ok}  # fmt: skip
        return {"records": [], "per_deadline": {20.0: per_d}, "n_h0_created_window": n_h0,
                "n_all_created_window": 2 * n_h0, "control_bytes_sent_window": sent}  # fmt: skip

    seeds = [161, 162, 163, 164, 165]
    counts = [(4, 1, 1), (4, 3, 0), (2, 0, 2), (5, 2, 1), (6, 4, 1)]
    a = [({"seed": s, "body_measured": True}, scored(*c, 100 * s, 10)) for s, c in zip(seeds, counts)]
    # Stage b lacks seed 161 and has no bytes for seed 162: those positions count 0 when drawn.
    b = [({"seed": s, "body_measured": True}, scored(*c, None if s == 162 else 1000, 10)) for s, c in zip(seeds, counts)][1:]
    rows, _ = summarize({"a": a, "b": b}, [20.0], seeds)
    ra, rb = rows
    assert (ra["ok_boot_lo"], ra["ok_boot_hi"]) == boot_ratio_interval([1, 3, 0, 2, 4], [4, 4, 2, 5, 6], idx)
    assert (rb["ok_boot_lo"], rb["ok_boot_hi"]) == boot_ratio_interval([0, 3, 0, 2, 4], [0, 4, 2, 5, 6], idx)
    assert (ra["discovered_boot_lo"], ra["discovered_boot_hi"]) == boot_ratio_interval([3, 4, 0, 4, 5], [4, 4, 2, 5, 6], idx)
    assert (ra["stale_index_boot_lo"], ra["body_unreached_boot_hi"]) == (
        boot_ratio_interval([1, 0, 2, 1, 1], [4, 4, 2, 5, 6], idx)[0],
        boot_ratio_interval([2, 1, 0, 2, 1], [4, 4, 2, 5, 6], idx)[1],
    )
    sent_a = [100.0 * s for s in seeds]
    assert (ra["bytes_per_h0_record_boot_lo"], ra["bytes_per_h0_record_boot_hi"]) == boot_ratio_interval(sent_a, [10] * 5, idx)
    assert (rb["bytes_per_h0_record_boot_lo"], rb["bytes_per_h0_record_boot_hi"]) == (100.0, 100.0)
    # A stage with an unmeasured body run has no ok interval, but stale_index still has one.
    c = [(dict(f, body_measured=f["seed"] != 163), s) for f, s in a]
    rc = summarize({"c": c}, [20.0], seeds)[0][0]
    assert (rc["ok_boot_lo"], rc["ok_boot_hi"], rc["stale_index_boot_lo"] is not None) == (None, None, True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The CLI; every option except --selftest is required for a real run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true", help="check the scoring on a synthetic run and exit")
    parser.add_argument("--store", help="evalrun store root")
    parser.add_argument("--stages", nargs="+", help="stage directory names under --store")
    parser.add_argument("--p", type=float, help="disconnect rate directory to read (p<p>)")
    parser.add_argument("--seeds", nargs="+", help="seeds or inclusive ranges, e.g. 1-80 90")
    parser.add_argument("--deadline-s", type=float, nargs="+", help="deadlines D in seconds")
    for key in ATTR_KEYS:
        parser.add_argument(f"--{key}", help=f"filter: records whose {key} equals this")
    parser.add_argument("--out", help="directory the CSVs are written to")
    args = parser.parse_args(argv)
    if not args.selftest:
        missing = [o for o in ("store", "stages", "p", "seeds", "deadline_s", "out") if getattr(args, o) is None]
        if missing:
            parser.error("missing " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point: the self-check, or a scoring pass over the store."""
    args = parse_args(argv)
    return selftest() if args.selftest else run(args)


if __name__ == "__main__":
    sys.exit(main())
