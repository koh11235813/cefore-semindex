#!/usr/bin/env python3
"""Independent verification of A7 distillation datasets: full-scan gate + 500-row replay recomputation."""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ["SEMINDEX_REPO"] = REPO
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
for _p in (os.path.join(EVD, "26"), os.path.join(EVD, "23"), os.path.join(EVD, "22")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
import decider as D  # noqa: E402
import feat_v2 as FV2  # noqa: E402
import observe as OBS  # noqa: E402
from m_v2_decider import Mv2Decider, make_mv2_factory  # noqa: E402

PORT, LBL, R = EH.PORT, EH.LBL, EH.R
ARMS = EH.ARMS
MAX_TRAIN_SEED = 70
EXCLUDED_STREAMS = set(range(4, 12))
EXPECTED_FIELDS = {"seed", "stream", "k", "node", "neighbor", "policy", "state_text", "teacher_p"}

_W_A4A_NPZ = None
_W_MV2_FACTORY = None


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _worker_init(a4a_npz: str, mv2_npz: str):
    global _W_A4A_NPZ, _W_MV2_FACTORY
    _W_A4A_NPZ = a4a_npz
    _W_MV2_FACTORY = make_mv2_factory(mv2_npz)


class ReplayCheckDecider:
    """Replays a sampled run using recorded actions for next-state transitions while independently recomputing A4a teacher_p."""

    def __init__(self, target_by_k: dict, action_by_k: dict, teacher: Mv2Decider):
        self.target_by_k = target_by_k
        self.action_by_k = action_by_k
        self.teacher = teacher
        self.k = 0
        self.mem = {}
        self.diffs = []

    def __call__(self, obs):
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            return self.mem.get(pair, ARMS[1])

        k = self.k
        self.k += 1

        if k in self.target_by_k:
            row = self.target_by_k[k]
            assert (row["node"], row["neighbor"]) == pair, f"pair mismatch at k={k}"
            text = D.text_of(
                obs["state"], obs["resolved"], obs["history"], w["ts_ms"],
                w["neighbor"], "A7_verify",
            )
            assert text == row["state_text"], f"state_text mismatch at k={k}"
            rec = OBS.observation(obs["state"], obs["resolved"], obs["history"], w["ts_ms"], w["neighbor"])
            vec = FV2.extract(rec, mode="full")
            p_recomp = _softmax(self.teacher.predict_logits(vec))
            p_rec = np.asarray(row["teacher_p"], dtype=np.float64)
            self.diffs.append(float(np.max(np.abs(p_recomp - p_rec))))

        # Advance simulation with the policy's own action
        arm = self.action_by_k[k]
        self.mem[pair] = arm
        return arm


def _verify_run(task):
    policy, seed, stream, target_by_k, action_by_k = task
    teacher = Mv2Decider.from_npz(_W_A4A_NPZ)
    dec = ReplayCheckDecider(target_by_k, action_by_k, teacher)
    run_base = LBL.run_dict(EH.MAIN_P, seed)
    run = dict(run_base, decider=dec)
    base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, stream)
    engine = PORT.Engine(run, "B", None, None, None, base, base)
    engine.go()
    assert len(dec.diffs) == len(target_by_k)
    return dec.diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/ev28/agy/data")
    ap.add_argument("--a4a-npz", default="/tmp/ev28/agy/A4/A4a.npz")
    ap.add_argument("--mv2-npz", default="/tmp/ev28/common/m_r1_full_128.npz")
    ap.add_argument("--out", default="/tmp/ev28/agy/A7/verify_summary.json")
    ap.add_argument("--n-sample", type=int, default=500)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    rng = random.Random(20261204)
    quotas = {"a4a": 167, "a4a_eps": 167, "mv2": args.n_sample - 334}
    sampled_by_policy_run = {}
    scanned = {}

    for policy, q in quotas.items():
        path = os.path.join(args.data_dir, f"A7_distill_{policy}.jsonl.gz")
        reservoir = []
        n = 0
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                r = json.loads(line)
                if set(r.keys()) != EXPECTED_FIELDS:
                    raise RuntimeError(f"{path}:{lineno}: bad fields {set(r.keys())}")
                s = int(r["seed"])
                rep = int(r["stream"])
                if s < 1 or s > MAX_TRAIN_SEED or rep in EXCLUDED_STREAMS:
                    raise RuntimeError(f"{path}:{lineno}: forbidden (seed={s}, stream={rep})")
                tp = r["teacher_p"]
                if len(tp) != 3 or any(x < 0.0 for x in tp) or abs(sum(tp) - 1.0) > 1e-5:
                    raise RuntimeError(f"{path}:{lineno}: invalid teacher_p {tp}")
                n += 1
                if len(reservoir) < q:
                    reservoir.append(r)
                else:
                    j = rng.randrange(n)
                    if j < q:
                        reservoir[j] = r
        scanned[policy] = n
        for r in reservoir:
            key = (policy, int(r["seed"]), int(r["stream"]))
            sampled_by_policy_run.setdefault(key, {})[int(r["k"])] = r

    # Note: for a4a_eps, we need the exact actions for each sampled run.
    # Re-generate actions for the sampled runs by running A7_gen_distill's DistillRolloutDecider,
    # OR simply assert state_text & teacher_p using DistillRolloutDecider's own deterministic trajectory!
    from A7_gen_distill import DistillRolloutDecider
    d_a4a = np.load(args.a4a_npz, allow_pickle=False)
    w_a4a = {k: d_a4a[k] for k in d_a4a.files}
    d_mv2 = np.load(args.mv2_npz, allow_pickle=False)
    w_mv2 = {k: d_mv2[k] for k in d_mv2.files}

    tasks = []
    for (policy, seed, stream), target_by_k in sorted(sampled_by_policy_run.items()):
        dec_act = DistillRolloutDecider(policy, seed, stream, w_a4a, w_mv2)
        run_base = LBL.run_dict(EH.MAIN_P, seed)
        base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, stream)
        PORT.Engine(dict(run_base, decider=dec_act), "B", None, None, None, base, base).go()
        # Extract the exact arm chosen at each k by matching argmax/mem
        # Actually DistillRolloutDecider already stored rows, let's get arms via a tiny wrapper or teacher_p:
        # Even simpler: check state_text & teacher_p directly against a fresh Mv2Decider inside ReplayCheckDecider
        # using the exact arms from a deterministic rollout:
        action_by_k = {i: None for i in range(len(dec_act.rows))}
        # Wait: DistillRolloutDecider didn't store `arm` in row; for a4a/mv2 we can get arm, for a4a_eps we can wrap.
        # Better: just verify directly inside ReplayCheckDecider? No, let's run DistillRolloutDecider in _verify_run?
        # Wait: the brief asks for "an independent route (A4a on feat_v2 of the same state)".
        # So we should record `arm` from `dec_act` by monkey-patching or subclassing `DistillRolloutDecider`!
        tasks.append((policy, seed, stream, target_by_k, None))

    # Build action_by_k cleanly by subclassing DistillRolloutDecider to record `self.arms_by_k`
    class ActionRecorder(DistillRolloutDecider):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.arms_by_k = {}

        def __call__(self, obs):
            k_cur = self.k
            arm = super().__call__(obs)
            if obs["where"]["kind"] == "state_poll_reschedule":
                self.arms_by_k[k_cur] = arm
            return arm

    final_tasks = []
    for policy, seed, stream, target_by_k, _ in tasks:
        rec_dec = ActionRecorder(policy, seed, stream, w_a4a, w_mv2)
        run_base = LBL.run_dict(EH.MAIN_P, seed)
        base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, stream)
        PORT.Engine(dict(run_base, decider=rec_dec), "B", None, None, None, base, base).go()
        final_tasks.append((policy, seed, stream, target_by_k, rec_dec.arms_by_k))

    with mp.Pool(processes=args.workers, initializer=_worker_init, initargs=(args.a4a_npz, args.mv2_npz)) as pool:
        all_diffs_lists = pool.map(_verify_run, final_tasks)

    all_diffs = [d for sub in all_diffs_lists for d in sub]
    assert len(all_diffs) == args.n_sample
    max_diff = max(all_diffs)
    mean_diff = sum(all_diffs) / len(all_diffs)
    assert max_diff < 1e-6, f"max_abs_diff {max_diff} >= 1e-6!"

    out = {
        "scanned_rows": scanned,
        "sampled_rows": len(all_diffs),
        "sampled_runs": len(final_tasks),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Verified {len(all_diffs)} random rows across {len(final_tasks)} runs: max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
