#!/usr/bin/env python3
"""Verified replay evaluation harness for retrain_v2.

Imports evidence/22 (port, score, observe, label) and evidence/20 (predict) read-only.
Enforces seed <= 100 on all paths (never touches measuring seeds 121..160).
"""
import argparse
import csv
import importlib.util
import multiprocessing as mp
import os
import statistics
import sys
import time

for _name, _value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
                      ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(_name, _value)

if "STORE" not in os.environ and os.path.isdir("/home/yamakawa/Development/semindex-learn/store"):
    os.environ["STORE"] = "/home/yamakawa/Development/semindex-learn/store"

import numpy as np  # noqa: E402


def resolve_repo_root():
    """Locate the cefore-semindex worktree root (local or hpc-debian)."""
    candidates = [
        os.environ.get("SEMINDEX_REPO", ""),
        "/home/lab_shared/wt/semindex-ev25",
        "/home/yamakawa/Development/semindex-learn/repo",
        "/home/lab_shared/cefore-semindex",
    ]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "docs/wayfinder/semindex-stage2/evidence/22")):
            return os.path.abspath(c)
    raise RuntimeError("Cannot locate semindex-stage2/evidence/22 in any known repo path")


REPO_ROOT = resolve_repo_root()
SRC_DIR = os.path.join(REPO_ROOT, "src")
EV20 = os.path.join(REPO_ROOT, "docs/wayfinder/semindex-stage2/evidence/20")
EV22 = os.path.join(REPO_ROOT, "docs/wayfinder/semindex-stage2/evidence/22")
EV23 = os.path.join(REPO_ROOT, "docs/wayfinder/semindex-stage2/evidence/23")
EV24 = os.path.join(REPO_ROOT, "docs/wayfinder/semindex-stage2/evidence/24")

for p in (SRC_DIR, EV22):
    if p not in sys.path:
        sys.path.insert(0, p)

import port as PORT    # noqa: E402
import score as SCORE  # noqa: E402
import label as LBL    # noqa: E402

_spec20 = importlib.util.spec_from_file_location("predict20", os.path.join(EV20, "predict.py"))
PR20 = importlib.util.module_from_spec(_spec20)
sys.modules["predict20"] = PR20
_spec20.loader.exec_module(PR20)

R = PORT.R
ARMS = tuple(PORT.ARMS)
WEIGHT = float(LBL.WEIGHT)
MAIN_P = 0.2
LAG_PREFIX = "pairlag:%s" % LBL.PR.STREAM_LABEL
BOOT_N = 2000
BOOT_SEED = 20261122


def check_allowed_seeds(seeds, where="eval_harness"):
    """Enforce seed <= 100 (and specifically reject 121..160)."""
    seeds = [int(s) for s in seeds]
    bad_meas = sorted(s for s in seeds if 121 <= s <= 160)
    if bad_meas:
        raise RuntimeError(f"{where}: FORBIDDEN measuring seeds 121..160: {bad_meas}")
    PORT.check_seeds(seeds, where)
    return seeds


class FirstCallEmpty:
    """Wrapper asserting per-pair memory is empty on the simulation's first call."""

    def __init__(self, inner, where):
        self.inner = inner
        self.where = where
        self.checked = False

    def __call__(self, obs):
        if not self.checked:
            self.checked = True
            for attr in ("mem", "ival"):
                if hasattr(self.inner, attr):
                    mem = getattr(self.inner, attr)
                    if mem is not None and len(mem) != 0:
                        raise RuntimeError(f"{self.where}: non-empty memory at first call")
        return self.inner(obs)


def _worker_init(factory_spec):
    global _G_FACTORY, _G_RUN_CACHE
    _G_FACTORY = factory_spec
    _G_RUN_CACHE = {}


def _run_one_task(task):
    name, seed, rep = task
    if seed not in _G_RUN_CACHE:
        _G_RUN_CACHE[seed] = LBL.run_dict(MAIN_P, seed)
    run_base = _G_RUN_CACHE[seed]
    inner = _G_FACTORY()
    wrapper = FirstCallEmpty(inner, f"{name} s={seed} r={rep}")
    run = dict(run_base, decider=wrapper)
    base = R.rep_seed(LAG_PREFIX, MAIN_P, seed, rep)
    events, engine = PORT.sim(run, None, base, base)
    if not wrapper.checked:
        raise RuntimeError(f"{name} s={seed} r={rep}: wrapper never called")

    t = SCORE.terms(events, run["t0"])
    n4, c4, lat, censored, polls = t
    delay_ms = SCORE.delay(t)
    score_ms = delay_ms + WEIGHT * polls
    score_dropped_ms = SCORE.delay_dropped(t) + WEIGHT * polls

    row = {
        "decider": name,
        "seed": seed,
        "stream": rep,
        "n4": n4,
        "c4": c4,
        "lat_ms": lat,
        "censored_ms": censored,
        "polls": polls,
        "delay_ms": delay_ms,
        "score_ms": score_ms,
        "score_dropped_ms": score_dropped_ms,
        "reads": getattr(inner, "reads", engine.decider_ord["state_poll_reschedule"]),
        "sends": getattr(inner, "sends", engine.decider_ord["state_poll"]),
        "ties": getattr(inner, "ties", 0),
        "n_short": getattr(inner, "arms", {}).get(ARMS[0], 0),
        "n_mid": getattr(inner, "arms", {}).get(ARMS[1], 0),
        "n_long": getattr(inner, "arms", {}).get(ARMS[2], 0),
    }
    return row


def make_const_3695():
    return PORT.const_decider(ARMS[0])


def make_const_6000():
    return PORT.const_decider(ARMS[1])


def make_const_10043():
    return PORT.const_decider(ARMS[2])


def make_f():
    return LBL.F()


def evaluate_decider(name, factory_fn, seeds, streams, n_workers=1):
    """Run (seed, stream) grid for a decider factory and return sorted rows."""
    seeds = check_allowed_seeds(seeds, f"evaluate_decider({name})")
    streams = [int(r) for r in streams]
    tasks = [(name, s, r) for s in seeds for r in streams]
    if n_workers <= 1:
        _worker_init(factory_fn)
        rows = [_run_one_task(t) for t in tasks]
    else:
        with mp.Pool(processes=n_workers, initializer=_worker_init, initargs=(factory_fn,)) as pool:
            rows = pool.map(_run_one_task, tasks, chunksize=max(1, len(tasks) // (n_workers * 4)))
    rows.sort(key=lambda r: (r["seed"], r["stream"]))
    return rows


def summarize_rows(rows):
    """Compute aggregate statistics from evaluation rows."""
    n = len(rows)
    mean_score = statistics.fmean(r["score_ms"] for r in rows)
    mean_polls = statistics.fmean(r["polls"] for r in rows)
    mean_delay = statistics.fmean(r["delay_ms"] for r in rows)
    tot_n4 = sum(r["n4"] for r in rows)
    tot_c4 = sum(r["c4"] for r in rows)
    censored_share = tot_c4 / (tot_n4 + tot_c4) if (tot_n4 + tot_c4) > 0 else 0.0
    tot_reads = sum(r["reads"] for r in rows)
    tot_ties = sum(r["ties"] for r in rows)
    n_short = sum(r["n_short"] for r in rows)
    n_mid = sum(r["n_mid"] for r in rows)
    n_long = sum(r["n_long"] for r in rows)
    tot_arms = n_short + n_mid + n_long
    return {
        "n_runs": n,
        "mean_score_ms": mean_score,
        "mean_polls": mean_polls,
        "mean_delay_ms": mean_delay,
        "censored_share": censored_share,
        "tot_reads": tot_reads,
        "tot_ties": tot_ties,
        "tie_rate": (tot_ties / tot_reads) if tot_reads > 0 else 0.0,
        "arm_shares": (
            (n_short / tot_arms) if tot_arms > 0 else 0.0,
            (n_mid / tot_arms) if tot_arms > 0 else 0.0,
            (n_long / tot_arms) if tot_arms > 0 else 0.0,
        ),
    }


def per_seed_scores(rows):
    """Return sorted list of seeds and numpy array of per-seed mean score_ms."""
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], []).append(r["score_ms"])
    seeds = sorted(by_seed)
    vals = np.array([statistics.fmean(by_seed[s]) for s in seeds], dtype=np.float64)
    return seeds, vals


def paired_bootstrap(rows_a, rows_b, boot_n=BOOT_N, boot_seed=BOOT_SEED):
    """Paired bootstrap of (A - B) score_ms by seed unit."""
    sa, va = per_seed_scores(rows_a)
    sb, vb = per_seed_scores(rows_b)
    if sa != sb:
        raise RuntimeError(f"paired_bootstrap: seed mismatch {sa} != {sb}")
    diff = va - vb
    point = float(np.mean(diff))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(sa), size=(boot_n, len(sa)))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    n_better = int(np.sum(diff < 0.0))
    return {"diff_ms": point, "ci95": (lo, hi), "n_a_lower": n_better, "n_seeds": len(sa)}


def load_baseline_csv(path, decider_name, seeds=None):
    """Load rows for `decider_name` from an archived eval CSV (e.g. eval.csv, eval24.csv)."""
    out = []
    seed_set = set(seeds) if seeds is not None else None
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            if r["decider"] != decider_name:
                continue
            s = int(r["seed"])
            if seed_set is not None and s not in seed_set:
                continue
            out.append({
                "decider": decider_name,
                "seed": s,
                "stream": int(r["stream"]),
                "n4": int(r["n4"]),
                "c4": int(r["c4"]),
                "lat_ms": float(r["lat_ms"]),
                "censored_ms": float(r["censored_ms"]),
                "polls": int(r["polls"]),
                "delay_ms": float(r["delay_ms"]),
                "score_ms": float(r["score_ms"]),
                "score_dropped_ms": float(r["score_dropped_ms"]),
                "reads": int(r["reads"]) if r.get("reads") else int(r["ord_resched"]),
                "sends": int(r["sends"]) if r.get("sends") else int(r["ord_poll"]),
                "ties": int(r["ties"]) if r.get("ties") else 0,
                "n_short": int(r["n_short"]) if r.get("n_short") else 0,
                "n_mid": int(r["n_mid"]) if r.get("n_mid") else 0,
                "n_long": int(r["n_long"]) if r.get("n_long") else 0,
            })
    check_allowed_seeds([r["seed"] for r in out], f"load_baseline_csv({decider_name})")
    out.sort(key=lambda r: (r["seed"], r["stream"]))
    return out


def write_eval_csv(path, rows):
    """Save evaluation rows to CSV."""
    cols = ("decider", "seed", "stream", "n4", "c4", "lat_ms", "censored_ms", "polls",
            "delay_ms", "score_ms", "score_dropped_ms", "reads", "sends", "ties",
            "n_short", "n_mid", "n_long")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})


def run_gate1(n_workers=5):
    """Verification Gate 1: reproduce F and const6.000 on seeds 81..100 (40 streams)."""
    seeds = list(range(81, 101))
    streams = list(range(40))
    t0 = time.time()
    rows_f = evaluate_decider("F", make_f, seeds, streams, n_workers=n_workers)
    rows_6 = evaluate_decider("const6.000", make_const_6000, seeds, streams, n_workers=n_workers)
    dt = time.time() - t0
    sf = summarize_rows(rows_f)
    s6 = summarize_rows(rows_6)
    print(f"Gate 1 completed in {dt:.1f}s (workers={n_workers})")
    print(f"  F          score={sf['mean_score_ms']:.3f} ms  polls={sf['mean_polls']:.3f}  delay={sf['mean_delay_ms']:.3f}")
    print(f"  const6.000 score={s6['mean_score_ms']:.3f} ms  polls={s6['mean_polls']:.3f}  delay={s6['mean_delay_ms']:.3f}")
    if f"{sf['mean_score_ms']:.3f}" != "36150.829":
        raise SystemExit(f"GATE 1 FAILED: F={sf['mean_score_ms']:.3f} != 36150.829")
    if f"{s6['mean_score_ms']:.3f}" != "37035.920":
        raise SystemExit(f"GATE 1 FAILED: const6.000={s6['mean_score_ms']:.3f} != 37035.920")
    print("GATE 1 PASSED: exact match with evidence/23/ana.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate1", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    if args.gate1:
        run_gate1(n_workers=args.workers)
