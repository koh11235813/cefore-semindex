#!/usr/bin/env python3
"""Stationary, polled-peer-aligned feature extractor for observe.observation records.

Reads ONLY `obs` returned by `observe.observation(state, resolved, history, now, neighbor)`.
No node names, no absolute timestamps, no simulator-only fields.
"""
import os
import sys
import numpy as np

from eval_harness import REPO_ROOT  # resolves path

_F24 = None


def _get_f24():
    global _F24
    if _F24 is None:
        for root in (REPO_ROOT, "/home/yamakawa/Development/semindex-learn/repo24"):
            ev24 = os.path.join(root, "docs/wayfinder/semindex-stage2/evidence/24")
            if os.path.isfile(os.path.join(ev24, "features.py")):
                if ev24 not in sys.path:
                    sys.path.insert(0, ev24)
                import features as F24
                _F24 = F24
                break
        if _F24 is None:
            raise RuntimeError("Cannot locate evidence/24/features.py")
    return _F24


def _safe_float(v, default=0.0):
    return default if v is None else float(v)


def extract_stationary(obs):
    """Extract stationary, polled-peer-aligned feature vector (float32 1D numpy array)."""
    feats = []

    # 1. Resolution (7 dims)
    res = obs["resolved"]
    if res is None:
        feats.extend([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    else:
        trig = res["trigger"]
        emp = res["empty"]
        feats.extend([
            1.0,
            float(res["poll_age_s"]),
            1.0 if trig == "answered" else 0.0,
            1.0 if trig == "timed_out" else 0.0,
            1.0 if emp is None else 0.0,
            1.0 if emp is False else 0.0,
            1.0 if emp is True else 0.0,
        ])

    # 2. Pair scalars (8 dims)
    feats.append(float(obs["in_flight"]))
    feats.append(float(obs["consecutive_poll_timeouts"]))
    lps = obs["last_poll_status"]
    feats.extend([
        1.0 if lps is None else 0.0,
        1.0 if lps == "answered" else 0.0,
        1.0 if lps == "timed_out" else 0.0,
        1.0 if lps == "pending" else 0.0,
    ])
    fta = obs["fetch_timeout_age_s"]
    feats.append(0.0 if fta is None else 1.0)
    feats.append(0.0 if fta is None else float(fta))

    # 3. Counts & polled_peer flag (4 dims)
    pp = obs["polled_peer"]
    feats.append(float(obs["origins_shown"]))
    feats.append(1.0 if obs["origins_omitted"] else 0.0)
    feats.append(float(obs["peers_known"]))
    feats.append(1.0 if pp is not None else 0.0)

    # 4. Polled-peer aligned origin aggregations + top-4 origin relative slots
    origins = obs["origins"]
    peer_present_cnt = 0
    peer_ahead_cnt = 0
    peer_behind_eq_cnt = 0
    peer_gap_sum = 0.0
    peer_gap_max = 0.0
    self_ahead_told_sum = 0.0
    self_ahead_told_max = 0.0
    self_ahead_told_cnt = 0
    missing_sum = 0.0
    missing_max = 0.0
    missing_cnt = 0
    other_ahead_cnt = 0
    other_gap_sum = 0.0
    other_gap_max = 0.0

    origin_slots = []
    for org in origins:
        self_hi = float(org["hi"])
        miss = float(org["missing"])
        missing_sum += miss
        if miss > missing_max:
            missing_max = miss
        if miss > 0:
            missing_cnt += 1

        pp_adv = None
        other_max_gap = 0.0
        for adv in org["advertised"]:
            gap = max(0.0, float(adv["hi"]) - self_hi)
            if pp is not None and adv["peer"] == pp:
                pp_adv = adv
            else:
                if gap > 0:
                    other_ahead_cnt += 1
                other_gap_sum += gap
                if gap > other_gap_max:
                    other_gap_max = gap
                if gap > other_max_gap:
                    other_max_gap = gap

        if pp_adv is not None:
            peer_present_cnt += 1
            pgap = max(0.0, float(pp_adv["hi"]) - self_hi)
            tgap = max(0.0, self_hi - float(pp_adv["notified_max"]))
            if pgap > 0:
                peer_ahead_cnt += 1
            else:
                peer_behind_eq_cnt += 1
            peer_gap_sum += pgap
            if pgap > peer_gap_max:
                peer_gap_max = pgap
            if tgap > 0:
                self_ahead_told_cnt += 1
            self_ahead_told_sum += tgap
            if tgap > self_ahead_told_max:
                self_ahead_told_max = tgap
            origin_slots.append([1.0, 1.0, miss, pgap, tgap, other_max_gap])
        else:
            origin_slots.append([1.0, 0.0, miss, 0.0, 0.0, other_max_gap])

    feats.extend([
        float(peer_present_cnt),
        float(peer_ahead_cnt),
        float(peer_behind_eq_cnt),
        peer_gap_sum,
        peer_gap_max,
        self_ahead_told_sum,
        self_ahead_told_max,
        float(self_ahead_told_cnt),
        missing_sum,
        missing_max,
        float(missing_cnt),
        float(other_ahead_cnt),
        other_gap_sum,
        other_gap_max,
    ])  # 14 dims

    # Pad/truncate to 4 origin slots (4 * 6 = 24 dims)
    for i in range(4):
        if i < len(origin_slots):
            feats.extend(origin_slots[i])
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # 5. Exchange history summary (newest-first, 15 dims)
    exs = obs["exchanges"]
    n_ex = len(exs)
    consec_empty = 0
    for ex in exs:
        if ex["trigger"] == "answered" and ex["empty"] is True:
            consec_empty += 1
        else:
            break
    consec_nonempty = 0
    for ex in exs:
        if ex["trigger"] == "answered" and ex["empty"] is False:
            consec_nonempty += 1
        else:
            break
    consec_to = 0
    for ex in exs:
        if ex["trigger"] == "timed_out":
            consec_to += 1
        else:
            break

    last_ival = float(exs[0]["interval_s"]) if n_ex >= 1 else 6.0
    prev_ival = float(exs[1]["interval_s"]) if n_ex >= 2 else 6.0
    last_wait = float(exs[0]["waited_s"]) if n_ex >= 1 else 0.0
    last_clamp = 1.0 if (n_ex >= 1 and exs[0]["clamped"]) else 0.0

    age_nonempty = 120.0
    for ex in exs:
        if ex["trigger"] == "answered" and ex["empty"] is False:
            age_nonempty = float(ex["age_s"])
            break
    age_to = 120.0
    for ex in exs:
        if ex["trigger"] == "timed_out":
            age_to = float(ex["age_s"])
            break

    top4 = exs[:4]
    empty_rate_4 = sum(1.0 for ex in top4 if ex["empty"] is True) / len(top4) if top4 else 0.0
    to_rate_4 = sum(1.0 for ex in top4 if ex["trigger"] == "timed_out") / len(top4) if top4 else 0.0
    nonempty_cnt_8 = sum(1.0 for ex in exs if ex["empty"] is False)
    mean_ival_4 = (sum(float(ex["interval_s"]) for ex in top4) / len(top4)) if top4 else 6.0
    mean_wait_4 = (sum(float(ex["waited_s"]) for ex in top4) / len(top4)) if top4 else 0.0

    feats.extend([
        float(n_ex),
        float(consec_empty),
        float(consec_nonempty),
        float(consec_to),
        last_ival,
        prev_ival,
        last_wait,
        last_clamp,
        age_nonempty,
        age_to,
        empty_rate_4,
        to_rate_4,
        nonempty_cnt_8,
        mean_ival_4,
        mean_wait_4,
    ])  # 15 dims

    # 6. Newest 4 individual exchanges (4 * 9 = 36 dims)
    for i in range(4):
        if i < n_ex:
            ex = exs[i]
            feats.extend([
                1.0,
                float(ex["age_s"]),
                1.0 if ex["trigger"] == "answered" else 0.0,
                1.0 if ex["trigger"] == "timed_out" else 0.0,
                1.0 if ex["empty"] is True else 0.0,
                1.0 if ex["empty"] is False else 0.0,
                float(ex["interval_s"]),
                float(ex["waited_s"]),
                1.0 if ex["clamped"] else 0.0,
            ])
        else:
            feats.extend([0.0] * 9)

    return np.asarray(feats, dtype=np.float32)


def extract_full(obs):
    """Concatenate stationary features with evidence/24's 261-dim raw vector."""
    s = extract_stationary(obs)
    r = np.asarray(_get_f24().vector(obs), dtype=np.float32)
    return np.concatenate([s, r])


def extract(obs, mode="stationary"):
    if mode == "stationary":
        return extract_stationary(obs)
    if mode == "full":
        return extract_full(obs)
    raise ValueError(f"Unknown feature mode: {mode}")


if __name__ == "__main__":
    import gzip, json, time
    import observe as OBS

    with gzip.open("/home/lab_shared/semindex-learn/ev22/labels_p0.2.jsonl.gz", "rt") as f:
        rows = [json.loads(f.readline()) for _ in range(200)]

    # Test node-name invariance
    swap = {"h0": "h4", "h1": "h3", "h2": "h2", "h3": "h1", "h4": "h0"}
    def rename_obj(x):
        if isinstance(x, str):
            return swap.get(x, x)
        if isinstance(x, list):
            return [rename_obj(v) for v in x]
        if isinstance(x, dict):
            return {rename_obj(k): rename_obj(v) for k, v in x.items()}
        return x

    t0 = time.perf_counter()
    for r in rows:
        obs1 = OBS.observation(r["state"], r["resolved"], r["history"], r["ts_ms"], r["neighbor"])
        r2 = rename_obj(r)
        obs2 = OBS.observation(r2["state"], r2["resolved"], r2["history"], r2["ts_ms"], r2["neighbor"])
        v1 = extract_stationary(obs1)
        v2 = extract_stationary(obs2)
        assert np.allclose(v1, v2), "Node-name invariance failed!"
        assert not np.isnan(v1).any(), "NaN in stationary features!"
        vf = extract_full(obs1)
        assert not np.isnan(vf).any(), "NaN in full features!"
    dt = (time.perf_counter() - t0) / len(rows) * 1000
    print(f"feat_v2 OK: stationary_dim={len(v1)}, full_dim={len(vf)}, avg_extract_ms={dt:.3f}")
