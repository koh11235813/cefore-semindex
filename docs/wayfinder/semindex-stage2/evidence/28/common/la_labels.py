#!/usr/bin/env python3
"""Lookahead labeler for evidence/28's DAgger training data (seeds 1-70 only).

A direct generalisation of `headroom.md` Appendix A's `headroom_oracle.py` `Lookahead`: at every
resolution-time decision before the agent's stop instant (`R.STOP_AT_MS`), the labeler forks the
whole running simulation once per (arm, pass); each child forces that arm now, hands every later
decision of every pair to an F continuation (`headroom.md`'s chosen signal, `LA_F_J4`: F suffix,
4 re-keyed passes), runs to the end and reports its evidence/22 score to the parent over a pipe.
The parent averages each arm's P scores into `costs` and writes one label row per decision.

The one thing `headroom_oracle.py` does NOT need and this script DOES: headroom_oracle's `Lookahead`
both generates the costs AND is the trajectory (it always takes the lowest-cost arm). Here the
decision that actually advances the run -- the `arm` field of each label row, and the only thing
that changes the state the NEXT decision sees -- comes from a separate `traj` object: `F`
(evidence/22 `label.F`), `M_v2_full` (evidence/26 `m_v2_decider.Mv2Decider`, CPU, loaded from
`../26/m_r1_full_128.npz`), or a replayed d1 rollout trace (`TraceReplay`, reading the format
`d1_trace.py` writes). The fork loop's cost estimate is always relative to F-from-here regardless
of which policy is generating the trajectory, so labels from different trajectories are directly
comparable and a later DAgger round can swap the trajectory for the d1 model currently being tuned
without touching the cost estimate's meaning.

Why the continuation is seeded from a plain dict and not from the trajectory object itself: `traj`
may be an `F` (continuous `ival` floats), an `Mv2Decider` (discrete `mem` arms) or a `TraceReplay`
(discrete `mem` arms); all three expose that per-pair history under either `.mem` or `.ival`
(`_pair_memory` reads whichever is there), and an `F` continuation accepts either kind of value as
a seed for `ival` (it only ever reads and re-derives it with `port.f_update`), so one `LBL.F(seed)`
construction works for every trajectory kind without a per-kind branch in the fork loop.

Output: one gzip JSONL row per labelled decision --
  seed, stream, k (decision index within that (seed, stream) run), node, neighbor,
  state_text (exactly `decider.text_of`'s rendering -- the text the trajectory decider was given),
  arm (the trajectory's real decision, whatever `traj.__call__` returned -- a float, not
  necessarily one of the three fixed arms, when `traj` is F), costs (list of 3 floats, evidence/22
  score, mean over `passes` re-keyed F-continuation children, arm order = `eval_harness.ARMS`),
  pass_std (population stdev of the same per-arm scores, 0.0 when `passes` <= 1).

Trained models read `costs` directly (an expected-cost loss over `d1lora.abc_logits`) or derive a
cross-entropy target from `argmin(costs)`; both are left to the training script, not this one.

Hard gate: seeds above 70 are refused by `check_train_seeds` on every entry point (`run_one`,
`main`), because evidence/28 spec.md section 1 reserves 71-80/81-100/121-160 for dev, final and
never -- this file generates TRAINING data only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
import time

# ----------------------------------------------------------------------------------------------- #
# The shared, already-tested replay/scoring stack, found the way the sibling scripts in this
# directory (`dev_cpu.py`, `eval_d1lora.py`) find it: evidence/22 (port/score/label/decider) and
# evidence/26 (eval_harness/m_v2_decider), under the repo this file itself lives in by default, or
# under `$ROOT/repo` on hpc-debian (eval_d1lora.py's own convention) when ROOT is set.
# ----------------------------------------------------------------------------------------------- #
ROOT = os.environ.get("ROOT")
if ROOT:
    REPO = os.path.realpath(os.path.join(ROOT, "repo"))
    EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
else:
    EVD = "/home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence"
for _p in (os.path.join(EVD, "22"), os.path.join(EVD, "23"), os.path.join(EVD, "26")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_harness as EH  # noqa: E402
import decider as D  # noqa: E402  (D.text_of: the exact state-text rendering a decider is given)
from m_v2_decider import make_mv2_factory  # noqa: E402

PORT, SCORE, LBL, R = EH.PORT, EH.SCORE, EH.LBL, EH.R
ARMS = EH.ARMS                 # (3.695, 6.0, 10.043), evidence/22 port.ARMS
WEIGHT = EH.WEIGHT

MAX_TRAIN_SEED = 70            # evidence/28 spec.md section 1: training data is seeds 1-70 only


def check_train_seeds(seeds, where):
    """`check_allowed_seeds` plus the training-only ceiling this file adds: no seed above 70.

    Separate from `EH.check_allowed_seeds` (which allows up to 100) because la_labels.py is a
    TRAINING-data generator, not an eval command; a caller that wants dev/final rows uses
    `dev_cpu.py` or `eval_d1lora.py` instead, both of which keep EH's 100-seed ceiling.
    """
    seeds = [int(s) for s in seeds]
    bad = sorted(s for s in seeds if s < 1 or s > MAX_TRAIN_SEED)
    if bad:
        raise RuntimeError(f"{where}: la_labels is TRAINING data only, seeds 1-{MAX_TRAIN_SEED}; "
                            f"got {bad}")
    return EH.check_allowed_seeds(seeds, where)


# ----------------------------------------------------------------------------------------------- #
# Trajectory policies
# ----------------------------------------------------------------------------------------------- #
def _pair_memory(traj):
    """The per-pair dict `traj` keeps its last discrete decision in: `F.ival`, `Mv2Decider.mem`,
    `TraceReplay.mem`. Read generically (by attribute, not by `isinstance`) so a new trajectory
    kind only needs to expose one of these two names, never a new branch here."""
    if hasattr(traj, "mem"):
        return traj.mem
    return traj.ival


class TraceReplayError(RuntimeError):
    pass


class TraceReplay:
    """Replays one (seed, stream)'s recorded (idx, node, neighbor, arm) trace as a decider.

    Resolution-time calls consume `rows` (sorted by `idx`) one at a time and assert the recorded
    pair matches the pair the live engine is asking about -- the one way a replay can tell a trace
    recorded against a DIFFERENT run's decision order from the run it is now being asked to drive.
    Send-time calls return the pair's last recorded arm, `ARMS[1]` before any resolution has set
    one -- `decider.L.__call__`'s own send-time convention (`SEND_START = ARMS[1]`), which is what
    makes a replay score identically to the rollout that produced the trace (proof (b)).
    """

    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: r["idx"])
        self.pos = 0
        self.mem = {}

    def __call__(self, obs):
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            return self.mem.get(pair, ARMS[1])
        if self.pos >= len(self.rows):
            raise TraceReplayError(f"trace exhausted at decision {self.pos}, engine asked {pair}")
        rec = self.rows[self.pos]
        self.pos += 1
        rec_pair = (rec["node"], rec["neighbor"])
        if rec_pair != pair:
            raise TraceReplayError(
                f"trace/engine order mismatch at decision {self.pos - 1}: "
                f"trace has {rec_pair}, engine asked {pair}")
        arm = float(rec["arm"])
        self.mem[pair] = arm
        return arm


def build_trajectory(kind, mv2_npz=None, trace_rows=None):
    """One fresh trajectory-policy instance, per the module docstring's three kinds."""
    if kind == "F":
        return LBL.F()
    if kind == "M_v2_full":
        if mv2_npz is None:
            raise ValueError("M_v2_full trajectory needs --mv2-npz")
        return make_mv2_factory(mv2_npz)()
    if kind == "trace":
        if trace_rows is None:
            raise ValueError("trace trajectory needs --trace-in rows for this (seed, stream)")
        return TraceReplay(trace_rows)
    raise ValueError(f"unknown trajectory kind {kind!r}")


def load_trace_rows(path, seed, stream):
    """The rows of `path` (jsonl or jsonl.gz, `d1_trace.py`'s or this file's own `--trace-out`
    format) belonging to one (seed, stream) -- every other row is a different trajectory's and
    must not leak into this one's replay."""
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if int(rec["seed"]) == seed and int(rec["stream"]) == stream:
                rows.append(rec)
    return rows


# ----------------------------------------------------------------------------------------------- #
# The labeler
# ----------------------------------------------------------------------------------------------- #
CHILD_FD = None          # set only inside a forked child (mirrors headroom_oracle.py)


class LaLabeler:
    """One (seed, stream) trajectory, labelled for DAgger-style training.

    See the module docstring for the fork loop's shape; it is headroom_oracle.py's `Lookahead`
    fork loop verbatim, with two changes: the continuation is always F (never M, never clairvoyant
    -- `headroom.md`'s chosen `LA_F_J4` signal), and the REAL decision that advances the run comes
    from `self.traj`, not from `min(costs)`.
    """

    def __init__(self, traj, passes, seed, stream, rekey_prefix="la"):
        self.traj = traj
        self.passes = passes
        self.seed = seed
        self.stream = stream
        # The re-key suffix prefix (`rekey_streams(f"{prefix}:k{k}j{j}")`) only has to be distinct
        # from another caller's prefix sharing the same engine process; it does not have to match
        # headroom_oracle.py's own "hr" prefix for la_labels's own generation to be correct. Kept
        # overridable (not hardcoded "la") so a test can pass "hr" and get bit-identical per-pass
        # draws to headroom_oracle.py's `Lookahead` for the SAME (seed, stream, decision, arm,
        # pass) -- proof (c)'s own way of checking this fork loop against that one, number for
        # number, rather than only by eye.
        self.rekey_prefix = rekey_prefix
        self.engine = self.t0 = None
        self.base = None        # set only inside a forked child: every later call routes to it
        self.k = 0
        self.reads = self.sends = 0
        self.skipped = 0
        self.rows = []           # label rows (only written when self.passes > 0)
        self.trace = []          # (k, node, neighbor, arm) for every resolution, any passes value

    def __call__(self, obs):
        global CHILD_FD
        if self.base is not None:
            return self.base(obs)
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            self.sends += 1
            return self.traj(obs)

        k = self.k
        self.k += 1
        self.reads += 1
        if w["ts_ms"] - self.t0 >= R.STOP_AT_MS:
            # Past the agent's stop instant every arm ties (headroom_oracle's own skip rule): no
            # poll this decision schedules is ever scored, so no fork and no label row either.
            self.skipped += 1
            arm = self.traj(obs)
            self.trace.append((k, pair[0], pair[1], arm))
            return arm

        if self.passes > 0:
            mem_snapshot = dict(_pair_memory(self.traj))
            means, stds = {}, {}
            for arm in ARMS:
                sc = []
                for j in range(self.passes):
                    rfd, wfd = os.pipe()
                    pid = os.fork()
                    if pid == 0:
                        os.close(rfd)
                        CHILD_FD = wfd
                        f = LBL.F(mem_snapshot)
                        f.ival[pair] = arm
                        self.base = f
                        self.engine.rekey_streams(f"{self.rekey_prefix}:k{k}j{j}")
                        return arm
                    os.close(wfd)
                    buf = b""
                    while True:
                        chunk = os.read(rfd, 256)
                        if not chunk:
                            break
                        buf += chunk
                    os.close(rfd)
                    _pid2, st = os.waitpid(pid, 0)
                    if st != 0 or not buf:
                        raise RuntimeError(
                            f"la_labels child failed seed={self.seed} stream={self.stream} "
                            f"k={k} arm={arm} j={j} status={st}")
                    sc.append(float(buf.decode()))
                means[arm] = statistics.fmean(sc)
                stds[arm] = statistics.pstdev(sc) if len(sc) > 1 else 0.0
            text = D.text_of(obs["state"], obs["resolved"], obs["history"], w["ts_ms"],
                              w["neighbor"], "la_labels at a resolution")
            real_arm = self.traj(obs)
            self.rows.append({
                "seed": self.seed, "stream": self.stream, "k": k,
                "node": pair[0], "neighbor": pair[1],
                "state_text": text,
                "arm": real_arm,
                "costs": [means[a] for a in ARMS],
                "pass_std": [stds[a] for a in ARMS],
            })
        else:
            real_arm = self.traj(obs)
        self.trace.append((k, pair[0], pair[1], real_arm))
        return real_arm


def _score_of(events, t0):
    t = SCORE.terms(events, t0)
    return t, SCORE.delay(t) + WEIGHT * t[4]


def run_one(task):
    """(eval_row, label_rows, trace_rows) for one (seed, stream) trajectory.

    `eval_row` has exactly `eval_harness.write_eval_csv`'s columns, so this file's `--out-csv`
    reproduces the eval_harness CSV shape for the trajectory it ran -- what proof (a) compares
    against `eval_harness.evaluate_decider`'s own rows for F and M_v2_full.
    """
    traj_kind, seed, stream, passes, mv2_npz, trace_in = task
    check_train_seeds([seed], "la_labels.run_one")
    run_base = LBL.run_dict(EH.MAIN_P, seed)
    trace_rows = load_trace_rows(trace_in, seed, stream) if traj_kind == "trace" else None
    traj = build_trajectory(traj_kind, mv2_npz=mv2_npz, trace_rows=trace_rows)
    labeler = LaLabeler(traj, passes, seed, stream)
    run = dict(run_base, decider=labeler)
    base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, stream)
    engine = PORT.Engine(run, "B", None, None, None, base, base)
    labeler.engine = engine
    labeler.t0 = run["t0"]
    # A forked child (set inside `LaLabeler.__call__`, global `CHILD_FD`) must never fall through
    # to the eval-row/label-row code below: it is not the real run, only a one-arm-forced probe,
    # and its job is to report its score to the parent over the pipe and exit -- exactly
    # headroom_oracle.py's own `run_one` (evidence/28 common/headroom.md Appendix A). Omitting
    # this was a real bug caught by proof (c): every forked child fell through to `return`, so the
    # parent's `os.read` got nothing and `__call__` raised "child failed ... status=...".
    try:
        events = engine.go()
        t, score = _score_of(events, run["t0"])
    except BaseException:
        if CHILD_FD is not None:
            os._exit(3)
        raise
    if CHILD_FD is not None:
        os.write(CHILD_FD, repr(score).encode())
        os.close(CHILD_FD)
        os._exit(0)
    n4, c4, lat, censored, polls = t
    eval_row = {
        "decider": f"la_{traj_kind}", "seed": seed, "stream": stream,
        "n4": n4, "c4": c4, "lat_ms": lat, "censored_ms": censored, "polls": polls,
        "delay_ms": SCORE.delay(t), "score_ms": score,
        "score_dropped_ms": SCORE.delay_dropped(t) + WEIGHT * polls,
        # `ties`/`n_short`/`n_mid`/`n_long` are decider.L-specific bookkeeping that F and
        # M_v2_full's own `__call__`s do not keep (F's decisions are not even always one of the
        # three fixed arms); zero rather than omitted, so write_eval_csv's fixed column set holds.
        "reads": labeler.reads, "sends": labeler.sends, "ties": 0,
        "n_short": 0, "n_mid": 0, "n_long": 0,
    }
    trace_rows_out = [{"seed": seed, "stream": stream, "idx": k, "node": n, "neighbor": nb,
                       "arm": arm} for (k, n, nb, arm) in labeler.trace]
    return eval_row, labeler.rows, trace_rows_out


def parse_range(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def _write_jsonl_gz(path, rows):
    with gzip.open(path, "wt") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectory", required=True, choices=("F", "M_v2_full", "trace"))
    ap.add_argument("--seeds", default="1-70")
    ap.add_argument("--streams", default="0-3")
    ap.add_argument("--passes", type=int, default=4,
                     help="F-continuation passes per arm per decision; 0 disables forking "
                          "entirely (plain trajectory rollout, still traced, no label rows)")
    ap.add_argument("--mv2-npz",
                     default=os.path.join(EVD, "26", "m_r1_full_128.npz"),
                     help="weights for the M_v2_full trajectory (evidence/26's m_r1_full_128.npz)")
    ap.add_argument("--trace-in", default=None,
                     help="trace file to replay (required when --trajectory trace)")
    ap.add_argument("--out", default=None, help="label rows, jsonl.gz (omit with --passes 0)")
    ap.add_argument("--out-csv", default=None, help="eval_harness-shaped CSV of this trajectory")
    ap.add_argument("--trace-out", default=None, help="this trajectory's own trace, jsonl.gz")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.trajectory == "trace" and not args.trace_in:
        ap.error("--trajectory trace needs --trace-in")

    seeds = check_train_seeds(parse_range(args.seeds), "la_labels.main")
    streams = parse_range(args.streams)
    tasks = [(args.trajectory, s, r, args.passes, args.mv2_npz, args.trace_in)
             for s in seeds for r in streams]

    t0 = time.time()
    import multiprocessing as mp
    with mp.Pool(processes=args.workers) as pool:
        results = pool.map(run_one, tasks)
    dt = time.time() - t0

    eval_rows = [r[0] for r in results]
    label_rows = [row for r in results for row in r[1]]
    trace_rows = [row for r in results for row in r[2]]
    eval_rows.sort(key=lambda r: (r["seed"], r["stream"]))

    if args.out:
        _write_jsonl_gz(args.out, label_rows)
    if args.out_csv:
        EH.write_eval_csv(args.out_csv, eval_rows)
    if args.trace_out:
        _write_jsonl_gz(args.trace_out, trace_rows)

    mean_score = statistics.fmean(r["score_ms"] for r in eval_rows)
    print(f"[{args.trajectory}] {len(eval_rows)} runs, {len(label_rows)} label rows, "
          f"{len(trace_rows)} traced decisions in {dt:.1f}s "
          f"(workers={args.workers}): mean score_ms={mean_score:.3f}")


if __name__ == "__main__":
    main()
