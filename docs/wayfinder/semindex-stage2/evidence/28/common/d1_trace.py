#!/usr/bin/env python3
"""Roll d1 (+ optional LoRA adapter) out on seeds 1-70 (GPU), scoring exactly like `eval_d1lora.py`,
and record the resulting (seed, stream, decision index, arm) trace `la_labels.py`'s `TraceReplay`
reads.

A copy of `eval_d1lora.py`'s own `_gpu_run_one`, loading the model and the decider the same way
(same `load_d1`, same `decider.L`, same `QUESTION`/`ORDER`, same `PORT.sim` call) and adding the
one thing that file does not need: a running count of resolution-time decisions and the arm chosen
at each, written to `--trace-out` in the format `la_labels.load_trace_rows` reads. `eval_d1lora.py`
is evidence/28's frozen eval command (spec.md section 2: it must reproduce evidence/27's rows
byte for byte); this file imports it rather than re-deriving `load_d1`/the scoring arithmetic, so
the two can never drift against each other (the Notice in this repo's CLAUDE.md: do not recreate
an existing function).

The `--out-csv` this script writes is byte-for-byte the same shape `eval_d1lora.py --out-csv`
writes for the same model/adapter/seeds/streams (same row dict, same `write_eval_csv`): running
both on the same inputs and diffing the two CSVs is `d1_trace.py`'s own version of proof (a).

Training-only: seeds above 70 are refused (`check_train_seeds`), unlike `eval_d1lora.py` itself
(which allows up to 100, for dev/final rows) -- this file is never the one that scores seeds 71+.
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

ROOT = os.environ.get("ROOT", "/tmp/ev28")
os.environ["ROOT"] = ROOT
# Same directory this script itself sits in (common/), so `import eval_d1lora` finds it whether
# invoked from ROOT/common or copied elsewhere on the hpc-debian path; eval_d1lora.py's own import
# of `d1lora` (only when --adapter is given) resolves the same way.
_HERE = os.path.dirname(os.path.realpath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import eval_d1lora as ED  # noqa: E402  (load_d1, D, PORT, R, SCORE, LBL, ARMS, LAG_PREFIX, QUESTION)

D, PORT, R, SCORE, LBL = ED.D, ED.PORT, ED.R, ED.SCORE, ED.LBL
ARMS = ED.ARMS
LAG_PREFIX = ED.LAG_PREFIX

MAX_TRAIN_SEED = 70


def check_train_seeds(seeds, where):
    """la_labels.check_train_seeds's rule, restated here rather than imported: this file has no
    other reason to import la_labels.py (a CPU-only replay module) onto a GPU worker process, and
    the rule is three lines -- evidence/28 spec.md section 1, seeds 1-70 for training data only."""
    seeds = [int(s) for s in seeds]
    bad = sorted(s for s in seeds if s < 1 or s > MAX_TRAIN_SEED)
    if bad:
        raise RuntimeError(f"{where}: d1_trace is TRAINING data only, seeds 1-{MAX_TRAIN_SEED}; "
                            f"got {bad}")
    return seeds


class TracingL:
    """`decider.L`, wrapped to also record (decision index, node, neighbor, arm) for every
    resolution-time call -- the trace `la_labels.py`'s `TraceReplay` later replays.

    Wraps rather than subclasses `decider.L`: `D.L` is evidence/28's shared, already-tested decider
    (train/serve parity proven at batch 1, per `d1lora.py`'s module docstring), and this file must
    not fork its behaviour to add instrumentation -- every read/pick/tie/name check `D.L.__call__`
    makes still runs, unchanged, on every call this wrapper forwards.
    """

    def __init__(self, read_three, tok=None):
        self.inner = D.L(read_three, tok=tok)
        self.trace = []     # (idx, node, neighbor, arm), resolution-time calls only
        self.idx = 0

    def assert_empty(self, where):
        return self.inner.assert_empty(where)

    def __call__(self, obs):
        w = obs["where"]
        is_resolution = w["kind"] == "state_poll_reschedule"
        arm = self.inner(obs)
        if is_resolution:
            pair = (w["node"], w["neighbor"])
            self.trace.append((self.idx, pair[0], pair[1], arm))
            self.idx += 1
        return arm

    # eval_d1lora._gpu_run_one's row builder reads these straight off the decider.
    @property
    def reads(self):
        return self.inner.reads

    @property
    def sends(self):
        return self.inner.sends

    @property
    def ties(self):
        return self.inner.ties

    @property
    def arms(self):
        return self.inner.arms


_W_MODEL = None
_W_RUN_CACHE = {}


def _gpu_worker_init(device, adapter_dir):
    global _W_MODEL, _W_RUN_CACHE
    _W_MODEL = ED.load_d1(device, adapter_dir=adapter_dir)
    _W_RUN_CACHE = {}


def _read_three(prompt):
    return ED.read_three(_W_MODEL, prompt)


def _trace_run_one(task):
    """`eval_d1lora._gpu_run_one`'s row (unchanged field-for-field) plus this run's trace rows."""
    name, seed, rep = task
    if seed not in _W_RUN_CACHE:
        _W_RUN_CACHE[seed] = LBL.run_dict(0.2, seed)
    run_base = _W_RUN_CACHE[seed]
    dec = TracingL(_read_three, tok=None)
    dec.assert_empty(f"{name} s={seed} r={rep}")
    run = dict(run_base, decider=dec)
    base = R.rep_seed(LAG_PREFIX, 0.2, seed, rep)
    events, engine = PORT.sim(run, None, base, base)

    t = SCORE.terms(events, run["t0"])
    n4, c4, lat, censored, polls = t
    delay_ms = SCORE.delay(t)
    score_ms = delay_ms + LBL.WEIGHT * polls
    score_dropped_ms = SCORE.delay_dropped(t) + LBL.WEIGHT * polls

    row = {
        "decider": name, "seed": seed, "stream": rep,
        "n4": n4, "c4": c4, "lat_ms": lat, "censored_ms": censored, "polls": polls,
        "delay_ms": delay_ms, "score_ms": score_ms, "score_dropped_ms": score_dropped_ms,
        "reads": dec.reads, "sends": dec.sends, "ties": dec.ties,
        "n_short": dec.arms[ARMS[0]], "n_mid": dec.arms[ARMS[1]], "n_long": dec.arms[ARMS[2]],
    }
    trace_rows = [{"seed": seed, "stream": rep, "idx": i, "node": n, "neighbor": nb, "arm": a}
                  for (i, n, nb, a) in dec.trace]
    return row, trace_rows


def parse_range(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="d1_2B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the untuned model")
    ap.add_argument("--seeds", default="1-70")
    ap.add_argument("--streams", default="0-3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-csv", default=None, help="same shape eval_d1lora.py --out-csv writes")
    ap.add_argument("--trace-out", required=True, help="jsonl.gz, la_labels.py's trace format")
    args = ap.parse_args()

    seeds = check_train_seeds(parse_range(args.seeds), "d1_trace")
    streams = parse_range(args.streams)
    tasks = [(args.name, s, r) for s in seeds for r in streams]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_gpu_worker_init,
                  initargs=(args.device, args.adapter)) as pool:
        results = pool.map(_trace_run_one, tasks)

    rows = sorted((r[0] for r in results), key=lambda r: (r["seed"], r["stream"]))
    trace_rows = [t for r in results for t in r[1]]
    dt = time.time() - t0

    s = ED.summarize_rows(rows) if hasattr(ED, "summarize_rows") else None
    print(f"[{args.name}] {len(rows)} runs, {len(trace_rows)} traced decisions, "
          f"in {dt:.1f}s (workers={args.workers})"
          + (f": score={s['mean_score_ms']:.3f}" if s else ""))

    if args.out_csv:
        ED.write_eval_csv(args.out_csv, rows)
        print(f"Saved {args.out_csv}")

    import gzip
    import json
    with gzip.open(args.trace_out, "wt") as fh:
        for row in trace_rows:
            fh.write(json.dumps(row) + "\n")
    print(f"Saved {args.trace_out}")


if __name__ == "__main__":
    main()
