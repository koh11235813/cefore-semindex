#!/usr/bin/env python3
"""evidence/31 (analysis only): where the ev30 "バイト／h0" bytes go, plus the traffic ev30 leaves out.

Run (read-only on every input; writes only the two CSVs below):

    /home/lab_shared/cefore-semindex/.venv/bin/python3 -B /home/lab_shared/ev31-ana/traffic31.py

(The semindex package is still imported from the ev29run checkout via sys.path.)

Inputs per run dir <root>/<stage>/p0.2/<seed>/: meta.json, DONE, results.json,
<group>.experiment.json, <group>/hN.json (schedule and sync_mode only), and
debug/node_dirs/hN/semindex/events.jsonl. Nothing else under node_dirs is opened.
The semindex code is imported from the ev29run checkout (src == 5f2f558), with
bytecode writing off so that checkout is not touched.

Definitions (all bytes are application-level UTF-8 name lengths plus payloads, as
the agents count them; no TLV, header, L2 or per-hop multiplication):

- ctrl_sent: ev30's numerator. Sum over h0..h4 of evalagg._window_control_bytes
  (control_bytes_sent, final `counters` minus the t0+10 s `counters_snapshot`,
  restart-aware). bytes_per_h0 = ctrl_sent / n_h0_created_window; per stage it is
  a ratio of sums over runs with window evidence, exactly as query_ana.summarize.
- Interest side of ctrl_sent, rebuilt per node from `decision` rows inside the same
  counter window (same life choice as evalagg; inside the snapshot's life, rows
  after the snapshot line by (ts_ms, file position)):
    int_poll       len(build_state_name(group, neighbor, node, ts_ms)) per state_poll row
                   (full mode: build_snapshot_name(..., None), the first page)
    int_page_cont  full mode only, continuation-page names: per snapshot_done
                   (pages-1) and per snapshot_abandoned (pages) Interests, each with an
                   assumed 6-char cursor ("h0.100"); APPROXIMATE (cursor not logged)
    int_rec_first  len(build_record_name(group, neighbor, origin, seq)) for the first
                   occurrence of (node, origin, seq) in fetch_plan rows over the node's
                   whole history (all lives)
    int_rec_retry  the same for every later occurrence (re-sent fetches)
- data_served = ctrl_sent - all Interest names above: Data the holder agents sent
  (state replies, record Data, snapshot pages), summed over nodes. Not logged per
  message; checked >= 0 per node.
- Record Data size of (holder, origin, seq) = len(record name) + len(canonical record
  payload), rebuilt exactly with schema.canonical_bytes from the origin's hN.json
  schedule entry and its record_created ts_ms (observed_at).
    rec_data_retry_lo  Data of retry attempts that were answered: the record was
                       stored from that neighbor and the stored copy came on an attempt
                       index > 1 (diff mode; lower bound)
    rec_data_retry_hi  Data of every retry attempt in the window, as if each was
                       answered (upper bound; a holder answers a fetch only if the
                       Interest reached it)
    retry_lo = int_rec_retry + rec_data_retry_lo; retry_hi = int_rec_retry + rec_data_retry_hi
    first_lo = ctrl_sent - retry_hi; first_hi = ctrl_sent - retry_lo
    ("first attempts" = everything in ctrl_sent that is not a record-fetch retry or
    its Data: polls, replies, first fetches and their Data. Polls are never retried.)
- body (h4 query, not in ev30): body_int / body_data = h4's window deltas of
  (bytes_sent - control_bytes_sent) and (bytes_received - control_bytes_received),
  life-aware like evalagg. Split by attempt from h4 `body_fetch` rows inside the
  window: per row, Interest = len(content_name) (one 512 B chunk), Data =
  len(content_name)+bytes when bytes > 0. The row reconstruction is reported next to
  the counter delta; they can differ (a row is written when an attempt settles, an
  attempt cut at stop has no row).
- probe (h2, not in ev30): h2's non-control window deltas.
- total_all = ctrl_sent + sum over nodes of non-control sent and received deltas
  (= body + probe Interests and content Data). control_bytes_received is not added:
  it would count sync traffic a second time.
- Name-length offset: every sync name carries the group (= run name, e.g.
  s30b2p0_nobw_p020_seed161, 25 chars). offset = (len(group) - L_REF) x n_names with
  L_REF = 25. n_names = Interests sent (exact count) + Data served (not logged):
  lo uses Data delivered (diff: state_rx + record_stored + conflict; full: the
  `pages` of snapshot_done/abandoned, one Data per page), hi uses Interests sent
  (every Interest answered). total_all gets the same correction.
  bytes_per_h0_namecorr_{lo,hi} = (ctrl_sent - the larger / smaller offset) / n_h0,
  i.e. the bytes as if every group were L_REF chars long.
- Counts (window): polls, state_rx, late replies, polls whose recorded
  last_poll_status (previous poll's outcome) is timed_out / pending / answered,
  state_poll_reschedule rows, fetch attempts first/retry, fetch_timeout,
  fetch_backoff by cause, snapshot_done / snapshot_abandoned, body attempts,
  failed body attempts, body max attempt, restarts (agent_start lines - 1).
"""

from __future__ import annotations

import collections
import csv
import glob
import io
import json
import os
import subprocess
import sys
from multiprocessing import Pool

sys.dont_write_bytecode = True
sys.path.insert(0, "/home/lab_shared/wt/semindex-ev29run/src")

from semindex import evalagg, evalgen, gen, holder_state, names, schema  # noqa: E402
from semindex.analyze import _created_ts_by_key, discover_node_events  # noqa: E402
from semindex.check import read_results  # noqa: E402
from semindex.store import OriginProgress  # noqa: E402

EV30_ROOT = "/home/lab_shared/ev30-runs"
EV29_ROOT = "/home/lab_shared/ev29-runs"
EV29_ARMS = ("s29b3p695", "s29b6p0", "s29b10p043", "s29t37r", "s29f", "s29full3p695", "s29full6p0", "s29full10p043")
BWS = ("nobw", "bw0p1")
SEEDS = range(161, 181)
P_DIR = "p0.2"
OUT_DIR = "/home/lab_shared/ev31-ana"
EV30_RUNS_CSV = "/home/lab_shared/ev30-ana/runs.csv"
REPO = "/home/lab_shared/cefore-semindex"
EV30_REF = "fork/feat/semindex-ev30-interval-sensitivity:docs/wayfinder/semindex-stage2/evidence/30/results/comparison.csv"
L_REF = 25
CONT_CURSOR = ("h0", 100)  # assumed cursor for full-mode continuation pages (not logged)

SUM_COLS = [
    "n_h0_created_window", "n_all_created_window", "ctrl_sent", "ctrl_recv",
    "int_poll", "int_page_cont", "int_rec_first", "int_rec_retry", "data_served",
    "rec_data_retry_lo", "rec_data_retry_hi", "retry_lo", "retry_hi",
    "body_int", "body_data", "body_int_a1_rows", "body_data_a1_rows", "body_int_retry_rows", "body_data_retry_rows",
    "probe_int", "probe_data", "total_all",
    "n_interests", "n_data_delivered", "name_offset_lo", "name_offset_hi",
    "n_polls", "n_state_rx", "n_late_reply", "n_status_timed_out", "n_status_pending", "n_status_answered",
    "n_reschedule", "n_fetch_first", "n_fetch_retry", "n_fetch_timeout", "n_backoff_timeout", "n_backoff_rejected",
    "n_snap_done", "n_snap_abandoned", "n_body_attempts", "n_body_fail", "n_body_retry_attempts", "n_restarts",
    "n_neg_served_nodes",
]


def window_rows(events: list[dict], ws: float, we: float) -> list[dict] | None:
    """Events of one node inside its counter window, chosen life by life exactly as
    evalagg._node_window_control_bytes chooses which counter deltas to add."""
    lives = evalagg._split_lives(events)
    if not any(any(e.get("event") == "counters_snapshot" for e in life) for life in lives):
        return None
    out: list[dict] = []
    last_idx = len(lives) - 1
    for idx, life in enumerate(lives):
        final_i = next((i for i in range(len(life) - 1, -1, -1) if life[i].get("event") == "counters"), None)
        if final_i is None:
            continue
        snap_i = next((i for i, e in enumerate(life) if e.get("event") == "counters_snapshot"), None)
        final = life[final_i]
        if snap_i is not None:
            snap_ts = life[snap_i]["ts_ms"]
            # The snapshot is captured before the step's sends but written later, so order by ts first.
            out.extend(
                e for i, e in enumerate(life)
                if i != snap_i and i != final_i and (e["ts_ms"] > snap_ts or (e["ts_ms"] == snap_ts and i > snap_i))
            )
        elif (idx == last_idx and final["ts_ms"] <= we + evalagg._STOP_DETECTION_LATE_SLACK_MS) or ws <= final["ts_ms"] <= we:
            out.extend(e for i, e in enumerate(life) if i != final_i)
    return out


def window_counters(events: list[dict], ws: float, we: float) -> dict | None:
    """All four transport counters' window deltas, same life logic as evalagg (which does only the control pair)."""
    keys = ("bytes_sent", "bytes_received", "control_bytes_sent", "control_bytes_received")
    lives = evalagg._split_lives(events)
    if not any(any(e.get("event") == "counters_snapshot" for e in life) for life in lives):
        return None
    tot = dict.fromkeys(keys, 0)
    last_idx = len(lives) - 1
    for idx, life in enumerate(lives):
        final = next((e for e in reversed(life) if e.get("event") == "counters"), None)
        if final is None:
            continue
        snap = next((e for e in life if e.get("event") == "counters_snapshot"), None)
        if snap is not None:
            for k in keys:
                tot[k] += final[k] - snap[k]
        elif (idx == last_idx and final["ts_ms"] <= we + evalagg._STOP_DETECTION_LATE_SLACK_MS) or ws <= final["ts_ms"] <= we:
            for k in keys:
                tot[k] += final[k]
    return tot


def record_payload_sizes(run_dir: str, group: str, nodes: dict) -> dict[tuple[str, int], int]:
    """(origin, seq) -> canonical record payload length, from the origin's own schedule and record_created ts."""
    created = _created_ts_by_key(nodes)
    sizes = {}
    for cfg_path in glob.glob(os.path.join(run_dir, group, "h[0-9]*.json")):
        node = os.path.basename(cfg_path)[:-5]
        if not node[1:].isdigit():
            continue
        with open(cfg_path, encoding="utf-8") as f:
            sched = json.load(f).get("schedule") or []
        for entry, seq in zip(sched, gen.creation_seqs([e["at_s"] for e in sched])):
            ts = created.get((node, seq))
            if ts is None:
                continue
            rec = schema.IndexRecord(
                origin=node, seq=seq, content_name=entry["content_name"], zone=entry["zone"],
                disaster=entry["disaster"], media=entry["media"], observed_at=int(ts),
            )
            sizes[(node, seq)] = len(schema.canonical_bytes(rec))
    return sizes


def analyze_run(args: tuple[str, str, int, str]) -> dict:
    root, stage, seed, run_dir = args
    base = {"stage": stage, "seed": seed, "source": "ev30" if root == EV30_ROOT else "ev29"}
    if not evalagg.run_has_done_marker(run_dir):
        return {**base, "skip_reason": "no_DONE"}
    status, _ = evalagg.read_meta(run_dir)
    if status != "valid":
        return {**base, "skip_reason": f"status_{status}"}
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    group = f"{meta['stage']}_p020_seed{seed}"
    with open(os.path.join(run_dir, f"{group}.experiment.json"), encoding="utf-8") as f:
        assert json.load(f)["group"] == group, (run_dir, group)
    with open(os.path.join(run_dir, group, "h1.json"), encoding="utf-8") as f:
        full = json.load(f).get("sync_mode") == "full"
    nodes = discover_node_events(run_dir)
    t0 = evalagg.derive_t0_ms(nodes, read_results(run_dir)).t0_ms
    ws, we = t0 + evalgen.WINDOW_START_S * 1000.0, t0 + evalgen.WINDOW_END_S * 1000.0
    created = _created_ts_by_key(nodes)
    in_win = [k for k, ts in created.items() if ws <= ts <= we]
    row = {**base, "group_len": len(group), "full_mode": full,
           "n_h0_created_window": sum(1 for o, _ in in_win if o == "h0"), "n_all_created_window": len(in_win)}
    ev_sent, _ = evalagg._window_control_bytes(nodes, ws, we)
    if any(v is None for v in ev_sent.values()):
        return {**row, "skip_reason": "no_window_evidence"}
    payload = record_payload_sizes(run_dir, group, nodes)
    c = collections.Counter()
    served_by: dict[str, int] = {}
    win: dict[str, list[dict]] = {}
    attempts: dict[str, list] = {}  # node -> in-window fetch attempts (neighbor, origin, seq, idx)
    stored_attempt: dict[str, dict] = {}  # node -> (origin, seq) -> attempt idx of the attempt that stored it
    for node, events in nodes.items():
        cnt = window_counters(events, ws, we)
        assert cnt["control_bytes_sent"] == ev_sent[node], (run_dir, node)
        rows = window_rows(events, ws, we)
        win[node] = rows
        win_ids = {id(e) for e in rows}
        c["ctrl_sent"] += cnt["control_bytes_sent"]
        c["ctrl_recv"] += cnt["control_bytes_received"]
        nc_sent = cnt["bytes_sent"] - cnt["control_bytes_sent"]
        nc_recv = cnt["bytes_received"] - cnt["control_bytes_received"]
        c["total_all"] += nc_sent + nc_recv
        if node == "h4":
            c["body_int"] += nc_sent
            c["body_data"] += nc_recv
        elif node == "h2":
            c["probe_int"] += nc_sent
            c["probe_data"] += nc_recv
        c["n_restarts"] += sum(1 for e in events if e.get("event") == "agent_start") - 1
        # Whole-history pass: attempt index per (origin, seq), so a fetch sent before the window is known.
        seen = collections.Counter()
        last_attempt: dict[tuple[str, int], tuple[str, int]] = {}
        node_int = 0
        attempts[node] = []
        stored_attempt[node] = {}
        for e in events:
            inside = id(e) in win_ids
            ev, kind = e.get("event"), e.get("kind")
            if ev == "decision" and kind == "fetch_plan":
                nb = e["action"]["neighbor"]
                for origin, seq in e["action"]["fetched"]:
                    seen[(origin, seq)] += 1
                    idx = seen[(origin, seq)]
                    last_attempt[(origin, seq)] = (nb, idx)
                    if inside:
                        n = len(names.build_record_name(group, nb, origin, seq))
                        c["int_rec_first" if idx == 1 else "int_rec_retry"] += n
                        c["n_fetch_first" if idx == 1 else "n_fetch_retry"] += 1
                        node_int += n
                        attempts[node].append((nb, origin, seq, idx))
            elif ev == "record_stored" and inside:
                la = last_attempt.get((e["origin"], e["seq"]))
                if la is not None and la[0] == e["holder"]:
                    stored_attempt[node][(e["origin"], e["seq"])] = la[1]
            if not inside:
                continue
            if ev == "decision" and kind == "state_poll":
                nb, ts = e["action"]["neighbor"], int(e["ts_ms"])
                name = (names.build_snapshot_name(group, nb, node, ts, None) if full
                        else names.build_state_name(group, nb, node, ts))
                c["int_poll"] += len(name)
                node_int += len(name)
                c["n_polls"] += 1
                c[f"n_status_{e['state'].get('last_poll_status')}"] += 1
            elif ev == "decision" and kind == "state_poll_reschedule":
                c["n_reschedule"] += 1
            elif ev == "decision" and kind == "fetch_backoff":
                c[f"n_backoff_{e['action']['cause']}"] += 1
            elif ev == "fetch_timeout":
                c["n_fetch_timeout"] += 1
            elif ev == "state_rx":
                c["n_state_rx"] += 1
            elif ev == "state_poll_late_reply":
                c["n_late_reply"] += 1
            elif ev in ("snapshot_done", "snapshot_abandoned"):
                c["n_snap_done" if ev == "snapshot_done" else "n_snap_abandoned"] += 1
                c["n_pages_delivered"] += e["pages"]
                n_cont = e["pages"] - 1 if ev == "snapshot_done" else e["pages"]
                n_cont = max(n_cont, 0)
                ln = len(names.build_snapshot_name(group, e["neighbor"], node, int(e["epoch_ms"]), CONT_CURSOR))
                c["int_page_cont"] += n_cont * ln
                c["n_page_cont"] += n_cont
                node_int += n_cont * ln
            elif ev == "body_fetch" and node == "h4":
                ln = len(e["content_name"])
                d = ln + e["bytes"] if e["bytes"] > 0 else 0
                tag = "a1" if e["attempt"] == 1 else "retry"
                c[f"body_int_{tag}_rows"] += ln
                c[f"body_data_{tag}_rows"] += d
                c["n_body_attempts"] += 1
                c["n_body_fail"] += e["success"] is not True
                c["n_body_retry_attempts"] += e["attempt"] > 1
                c["body_max_attempt"] = max(c["body_max_attempt"], e["attempt"])
        served = ev_sent[node] - node_int
        served_by[node] = served
        c["n_neg_served_nodes"] += served < 0
    c["data_served"] = sum(served_by.values())
    # Record Data for retries: hi = every retry attempt answered; lo = only the retry attempts that stored the record.
    for node, att in attempts.items():
        for nb, origin, seq, idx in att:
            if idx == 1:
                continue
            size = len(names.build_record_name(group, nb, origin, seq)) + payload.get((origin, seq), 0)
            c["rec_data_retry_hi"] += size
            if not full and stored_attempt[node].get((origin, seq)) == idx:
                c["rec_data_retry_lo"] += size
    c["retry_lo"] = c["int_rec_retry"] + c["rec_data_retry_lo"]
    c["retry_hi"] = c["int_rec_retry"] + c["rec_data_retry_hi"]
    c["total_all"] += c["ctrl_sent"]
    c["n_interests"] = c["n_polls"] + c["n_fetch_first"] + c["n_fetch_retry"] + c["n_page_cont"]
    # state_rx is logged for late replies too, so state_poll_late_reply is not added.
    c["n_data_delivered"] = c["n_pages_delivered"] if full else sum(
        1 for rows in win.values() for e in rows if e.get("event") in ("state_rx", "record_stored", "conflict")
    )
    dl = len(group) - L_REF
    c["name_offset_lo"] = dl * (c["n_interests"] + c["n_data_delivered"])
    c["name_offset_hi"] = dl * (2 * c["n_interests"])
    row.update({k: c[k] for k in SUM_COLS if k not in row})
    row["body_max_attempt"] = c["body_max_attempt"]
    row["min_served_node"] = min(served_by.values())
    row["skip_reason"] = ""
    return row


def runs_to_scan() -> list[tuple[str, str, int, str]]:
    stages = [(EV30_ROOT, os.path.basename(d)) for d in sorted(glob.glob(os.path.join(EV30_ROOT, "s30*"))) if os.path.isdir(d)]
    stages += [(EV29_ROOT, f"{a}_{b}") for a in EV29_ARMS for b in BWS]
    out = []
    for root, stage in stages:
        for seed in SEEDS:
            d = os.path.join(root, stage, P_DIR, str(seed))
            assert os.path.isdir(d), d
            out.append((root, stage, seed, d))
    return out


def ratio(a, b):
    return None if not b else a / b


def main() -> int:
    jobs = runs_to_scan()
    with Pool(8) as pool:
        rows = pool.map(analyze_run, jobs, chunksize=4)

    # Proof 1: per-run numerator and denominator equal ev30-ana/runs.csv (written by query_ana via ana30.py).
    ref = {}
    with open(EV30_RUNS_CSV, newline="") as f:
        for r in csv.DictReader(f):
            ref[(r["stage"], int(r["seed"]))] = r
    mism = []
    for r in rows:
        x = ref[(r["stage"], r["seed"])]
        assert not x["skip_reason"] and not r["skip_reason"], (r["stage"], r["seed"])
        if int(x["control_bytes_sent_window"]) != r["ctrl_sent"] or int(x["n_h0_created_window"]) != r["n_h0_created_window"]:
            mism.append((r["stage"], r["seed"], x["control_bytes_sent_window"], r["ctrl_sent"]))
    print(f"per-run check vs {EV30_RUNS_CSV}: {len(rows)} runs, {len(mism)} mismatches {mism[:5]}")

    comp = list(csv.DictReader(io.StringIO(subprocess.run(
        ["git", "-C", REPO, "show", EV30_REF], check=True, capture_output=True, text=True).stdout)))
    comp_by = {(r["stage"], float(r["deadline_s"])): r for r in comp}

    by_stage: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_stage[r["stage"]].append(r)
    stage_rows = []
    max_rel = 0.0
    for stage, rs in by_stage.items():
        s = {k: sum(r[k] for r in rs) for k in SUM_COLS}
        n = s["n_h0_created_window"]
        c20, c30 = comp_by[(stage, 20.0)], comp_by[(stage, 30.0)]
        ev30_b = float(c20["bytes_per_h0_record"])
        mine = ratio(s["ctrl_sent"], n)
        max_rel = max(max_rel, abs(mine - ev30_b) / ev30_b)
        out = {
            "stage": stage, "source": rs[0]["source"], "family": c20["family"], "label": c20["label"], "bw": c20["bw"],
            "n_runs": len(rs), "group_len": rs[0]["group_len"],
            "ok_D20": float(c20["ok_rate"]), "ok_D30": float(c30["ok_rate"]),
            "ev30_bytes_per_h0": ev30_b, "bytes_per_h0": mine,
            "retry_lo_per_h0": ratio(s["retry_lo"], n), "retry_hi_per_h0": ratio(s["retry_hi"], n),
            "first_lo_per_h0": ratio(s["ctrl_sent"] - s["retry_hi"], n), "first_hi_per_h0": ratio(s["ctrl_sent"] - s["retry_lo"], n),
            "retry_share_lo": ratio(s["retry_lo"], s["ctrl_sent"]), "retry_share_hi": ratio(s["retry_hi"], s["ctrl_sent"]),
            "int_poll_per_h0": ratio(s["int_poll"] + s["int_page_cont"], n),
            "int_rec_first_per_h0": ratio(s["int_rec_first"], n), "int_rec_retry_per_h0": ratio(s["int_rec_retry"], n),
            "data_served_per_h0": ratio(s["data_served"], n),
            "body_per_h0": ratio(s["body_int"] + s["body_data"], n),
            "body_retry_rows_per_h0": ratio(s["body_int_retry_rows"] + s["body_data_retry_rows"], n),
            "probe_per_h0": ratio(s["probe_int"] + s["probe_data"], n),
            "total_all_per_h0": ratio(s["total_all"], n),
            "sync_plus_body_per_h0": ratio(s["ctrl_sent"] + s["body_int"] + s["body_data"], n),
            "name_offset_lo_per_h0": ratio(s["name_offset_lo"], n), "name_offset_hi_per_h0": ratio(s["name_offset_hi"], n),
            # min/max because the offset is negative when len(group) < L_REF (s29f).
            "bytes_per_h0_namecorr_lo": ratio(s["ctrl_sent"] - max(s["name_offset_lo"], s["name_offset_hi"]), n),
            "bytes_per_h0_namecorr_hi": ratio(s["ctrl_sent"] - min(s["name_offset_lo"], s["name_offset_hi"]), n),
            # Polls with no reply logged (diff mode only; full mode logs no state_rx).
            "n_poll_unanswered": None if rs[0]["full_mode"] else s["n_polls"] - s["n_state_rx"],
            "total_all_per_h0_namecorr_lo": ratio(s["total_all"] - max(s["name_offset_lo"], s["name_offset_hi"]), n),
            "total_all_per_h0_namecorr_hi": ratio(s["total_all"] - min(s["name_offset_lo"], s["name_offset_hi"]), n),
            "body_rows_vs_counter": ratio(s["body_int_a1_rows"] + s["body_data_a1_rows"] + s["body_int_retry_rows"] + s["body_data_retry_rows"],
                                          s["body_int"] + s["body_data"]),
            "min_served_node": min(r["min_served_node"] for r in rs),
            "body_max_attempt": max(r["body_max_attempt"] for r in rs),
            **{k: s[k] for k in SUM_COLS},
        }
        stage_rows.append(out)
    print(f"stage check vs comparison.csv bytes_per_h0_record: {len(stage_rows)} stages, max relative diff {max_rel:.2e}")
    print(f"negative served-Data nodes: {sum(r['n_neg_served_nodes'] for r in rows)}")

    for path, data in ((os.path.join(OUT_DIR, "traffic_by_run.csv"), rows), (os.path.join(OUT_DIR, "traffic_by_stage.csv"), stage_rows)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print("wrote", path, len(data), "rows")
    return 0 if not mism else 1


if __name__ == "__main__":
    sys.exit(main())
