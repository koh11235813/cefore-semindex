#!/usr/bin/env python3
"""On-policy DAgger counterfactual dataset generator (seeds 1..70 ONLY).

Rolls in with a chosen policy (F or M-v2 .npz), samples stratified decision points k,
and evaluates all 3 arms (3.695, 6.0, 10.043) with N passes continuing with the rollout policy.
Outputs both .npz (for M-v2) and .jsonl.gz (rendered text + scores for L-v2).
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import random
import statistics
import time
import numpy as np

for _name, _value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
                      ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(_name, _value)

from eval_harness import ARMS, check_allowed_seeds, LBL, PORT, SCORE  # noqa: E402
from feat_v2 import extract_full  # noqa: E402
from m_v2_decider import Mv2Decider  # noqa: E402
import observe as OBS  # noqa: E402


def load_policy_spec(policy_arg):
    if policy_arg == "F":
        return ("F", None)
    data = np.load(policy_arg, allow_pickle=False)
    return ("M", {k: data[k] for k in data.files})


def make_policy_obj(spec):
    kind, payload = spec
    if kind == "F":
        return LBL.F()
    return Mv2Decider(payload)


class DaggerDecider:
    """Roll-in with policy, force `arm` at ordinal `target_k`, then continue with policy."""

    def __init__(self, policy_spec, target_k=None, forced_arm=None, pass_suffix=None):
        self.policy = make_policy_obj(policy_spec)
        self.target_k = target_k
        self.forced_arm = forced_arm
        self.pass_suffix = pass_suffix
        self.engine = None
        self.n_res = 0
        self.switched = False
        self.captured = []

    def __call__(self, obs):
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            return self.policy(obs)

        ordinal = self.n_res
        self.n_res += 1

        if self.target_k is None:
            # Pure roll-in capture pass
            record = OBS.observation(obs["state"], obs["resolved"], obs["history"],
                                     w["ts_ms"], w["neighbor"])
            chosen = self.policy(obs)
            self.captured.append((ordinal, record, chosen))
            return chosen

        if ordinal < self.target_k:
            return self.policy(obs)

        if ordinal == self.target_k and not self.switched:
            self.switched = True
            if self.engine is not None:
                self.engine.rekey_streams(self.pass_suffix)
            # Update policy memory if it tracks pairs
            if hasattr(self.policy, "mem"):
                self.policy.mem[pair] = self.forced_arm
            elif hasattr(self.policy, "ival"):
                self.policy.ival[pair] = self.forced_arm
            return self.forced_arm

        return self.policy(obs)


def _sim_with_dagger(run, decider, lag_seed):
    engine = PORT.Engine(run, "B", None, None, None, lag_seed, lag_seed)
    decider.engine = engine
    events = engine.go()
    return events


_G_SPEC = None


def _worker_init(spec):
    global _G_SPEC
    _G_SPEC = spec


def _process_one_run(task):
    p, seed, max_per_run, n_passes, tag = task
    check_allowed_seeds([seed], "gen_dagger")
    run_base = LBL.run_dict(p, seed)
    lag_seed = f"dagger_rollin:{tag}:p{p}:s{seed}"

    # 1. Roll-in pass to capture all resolution decisions
    cap_dec = DaggerDecider(_G_SPEC, target_k=None)
    run_cap = dict(run_base, decider=cap_dec)
    _sim_with_dagger(run_cap, cap_dec, lag_seed)
    captured = cap_dec.captured
    if not captured:
        return []

    # Stratified sampling across the trajectory
    n_tot = len(captured)
    if n_tot <= max_per_run:
        picked = captured
    else:
        idxs = np.linspace(0, n_tot - 1, max_per_run, dtype=int).tolist()
        picked = [captured[i] for i in idxs]

    results = []
    for ordinal, record, rollin_arm in picked:
        arm_scores = {}
        for arm in ARMS:
            ps_list = []
            for p_idx in range(n_passes):
                dec = DaggerDecider(
                    _G_SPEC,
                    target_k=ordinal,
                    forced_arm=arm,
                    pass_suffix=f"dpass:{tag}:{ordinal}:{p_idx}",
                )
                run_p = dict(run_base, decider=dec)
                evs = _sim_with_dagger(run_p, dec, lag_seed)
                t = SCORE.terms(evs, run_base["t0"])
                ps_list.append(SCORE.delay(t) + LBL.WEIGHT * t[4])
            arm_scores[arm] = statistics.fmean(ps_list)

        vec = extract_full(record)
        txt_legend = OBS.render(record, legend=True)
        txt_nolegend = OBS.render(record, legend=False)
        results.append({
            "seed": seed,
            "p": p,
            "k": ordinal,
            "rollin_arm": rollin_arm,
            "vec": vec,
            "scores": [arm_scores[ARMS[0]], arm_scores[ARMS[1]], arm_scores[ARMS[2]]],
            "text_legend": txt_legend,
            "text_nolegend": txt_nolegend,
        })
    return results


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="'F' or path to M-v2 .npz")
    ap.add_argument("--seeds", default="1-70")
    ap.add_argument("--ps", default="0.2,0.4")
    ap.add_argument("--max-per-run", type=int, default=8)
    ap.add_argument("--passes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    seeds = check_allowed_seeds(parse_seeds(args.seeds), "gen_dagger")
    ps = [float(x) for x in args.ps.split(",")]
    spec = load_policy_spec(args.policy)
    tasks = [(p, s, args.max_per_run, args.passes, args.tag) for p in ps for s in seeds]

    t0 = time.time()
    all_rows = []
    with mp.Pool(processes=args.workers, initializer=_worker_init, initargs=(spec,)) as pool:
        for res in pool.imap_unordered(_process_one_run, tasks):
            all_rows.extend(res)

    all_rows.sort(key=lambda r: (r["p"], r["seed"], r["k"]))
    X = np.stack([r["vec"] for r in all_rows]).astype(np.float32)
    scores = np.array([r["scores"] for r in all_rows], dtype=np.float32)
    s_arr = np.array([r["seed"] for r in all_rows], dtype=np.int32)
    p_arr = np.array([r["p"] for r in all_rows], dtype=np.float32)

    np.savez_compressed(args.out_npz, X=X, scores=scores, seeds=s_arr, ps=p_arr)

    with gzip.open(args.out_jsonl, "wt", encoding="utf-8") as fh:
        for r in all_rows:
            obj = {
                "seed": r["seed"],
                "p": r["p"],
                "k": r["k"],
                "rollin_arm": r["rollin_arm"],
                "scores": r["scores"],
                "text_legend": r["text_legend"],
                "text_nolegend": r["text_nolegend"],
            }
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    best_arms = scores.argmin(axis=1)
    counts = [int((best_arms == i).sum()) for i in range(3)]
    print(f"Generated {len(all_rows)} DAgger rows in {dt:.1f}s ({args.workers} workers)")
    print(f"  Best-arm distribution: {counts} (3.695 / 6.0 / 10.043)")
    print(f"  Saved {args.out_npz} and {args.out_jsonl}")


if __name__ == "__main__":
    main()
