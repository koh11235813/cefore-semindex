#!/usr/bin/env python3
"""headroom2.py: the schedule-blind one-step lookahead (`headroom2_rule.md`).

`headroom.md` Appendix A's `headroom_oracle.py` `Lookahead` (F continuation, 4 re-keyed
passes, i.e. the `LA_F_J4` signal) is reused UNCHANGED for everything except one new
behaviour, gated by `--blind`: before a forked child continues its forced arm to the end
of the run, it has its FUTURE disconnect schedule and FUTURE record-creation times
replaced by a donor seed's -- so that a child's apparent "lookahead" strength can no
longer come from knowing in advance when this particular seed's own outage ends or its
next record appears.  `--blind`'s own purpose and reading rule are `headroom2_rule.md`'s;
this file only implements the swap.

WHAT A RUNNING ENGINE'S SCHEDULE ACTUALLY IS (read from evidence/13 `replay.py`,
evidence/18 `bound.py`, evidence/15 `onoff.py`, evidence/21 `predict.py`)

- The disconnect schedule lives in `engine.timeline`: `{frozenset(node_a_int,
  node_b_int): [(ts_ms, is_up), ...]}`, set once at `_Engine.__init__` from `run
  ["timeline"]` and read FRESH on every call to `delivers()` (whenever a packet's
  delivery is decided). It is never copied into anything the heap holds, so reassigning
  the ATTRIBUTE at any point changes every delivery decision made after that point and
  touches no decision already made.
- The record-creation schedule is NOT read live. `_Engine.go()` reads `run["created"]`
  exactly once, before the agent's first poll, and pushes one `(ts, P_CREATE, origin,
  None, lambda...)` entry per row straight onto `self.heap`. By the time a decider's
  `__call__` runs (let alone forks), every one of this run's `record_created` events is
  already sitting in the heap as a closure over its own `(origin, seq)` -- mutating
  `run["created"]` after `go()` has started has NO EFFECT. The only way to change what
  this run still creates is to edit `self.heap` itself: every `P_CREATE` entry still in
  it at any instant is, by the heap's own invariant, an event that has not fired yet,
  i.e. the full and exact set of this run's remaining future creates (no timestamp
  comparison needed to tell past from future -- the heap already is that partition).

WHAT `--blind` SWAPS, PRECISELY, AND WHY (the fork happens inside a child process made
by `os.fork()`, so every mutation below is local to that one child; the parent and every
sibling child keep the run they were already running)

1. **Disconnect schedule (`engine.timeline`), per link:**
   - Every event strictly before the fork instant is KEPT exactly as it was -- this is
     the "keeping everything before the fork as it happened" the caller asked for, and
     it is also the reason a blind child can still reason about what has already
     happened to each link.
   - The link's REALIZED state at the fork instant (the one `delivers()` would read, had
     nothing changed) is computed, and so is the DONOR's state at the same RELATIVE
     offset from its own `t0` (not the same absolute instant -- the donor is a different
     seed with, in general, a different `t0`; see "re-anchoring" below). If the two
     differ, one synthetic event is written at the fork instant itself, carrying the
     donor's state. Omitting this was considered and rejected: without it, a child whose
     true link happened to be down at the fork, with the donor silent until long after,
     would run the rest of its 130 s with a FIXED link, every arm censored alike, and the
     lookahead would be comparing noise rather than measuring anything -- `delivers()`
     reads the state as of the LAST event strictly before a send, so a stale `is_up`
     dominates everything after it, not just the instant of the fork.
   - Every donor event AT OR AFTER the fork's relative offset is appended, re-anchored
     onto the child's own clock (below), replacing the truth entirely from the fork
     onward. Clamped to the fork instant if the arithmetic would otherwise place it a
     float epsilon before it, so no injected event can be read as already past at the
     moment it is spliced in.
   - **Re-anchoring.** `run["timeline"]`'s timestamps are absolute (`t0 + offset`), and
     the two seeds' `t0`s are in general different stored or borrowed real-run clocks
     (`predict.py` `run_dict`/`donor_seed`). "The donor's future" has to mean the
     donor's future MEASURED FROM ITS OWN `t0`, replayed onto the child's own `t0` at the
     same offset -- `new_ts = child_t0 + (donor_ts - donor_t0)` -- not the donor's events
     at the same wall-clock instant, which would mix two unrelated clocks.
   - Diagnostic: the number of links where the synthetic "state at fork" event actually
     changed anything (a non-zero count only shows the fork landed inside an outage one
     seed had and the other did not) is printed when `HEADROOM2_DEBUG_BLIND=1` and the
     decision index matches `HEADROOM2_DEBUG_K` (proof (b); not wired into the per-run
     CSV, which stays byte-compatible with `headroom_oracle.py`'s own columns).

2. **Record-creation times, per origin (`h0`, `h4` -- the two chain endpoints;
   `predict.py`'s `created` rows are `(ts, origin, seq)`, `seq` 1-based and CONTIGUOUS
   per origin, `evidence/15 onoff.py gen_created`'s `enumerate(secs, 1)`):**
   - Every `P_CREATE` heap entry still unfired at the fork is dropped (all of them, by
     the invariant above -- this already IS "only the future", no `ts` comparison is
     possible or needed). Its `(origin, seq)` is read back out of the dropped lambda's
     own defaults (`fn.__defaults__`), not recomputed, so there is no second place that
     could disagree with what `go()` actually scheduled.
   - For each origin, the next seq this run owes is `engine.nodes[origin].org(origin)
     .hi + 1` -- the node's own contiguous-held counter, which by construction equals
     the smallest seq just dropped for that origin (asserted below) UNLESS that origin
     had already created its own last record before the fork, in which case nothing was
     dropped for it and the counter alone decides where new ones start.
   - The donor's OWN creates at or after its matching relative offset are re-anchored the
     same way as the timeline (`child_t0 + (donor_ts - donor_t0)`, clamped to the fork
     instant) and pushed with FRESH, CONTIGUOUS seq numbers continuing from that count --
     never the donor's own seq labels, which belong to a different run's count and would
     either collide with what this child already folded or leave a gap `fold()`'s
     `seq == hi + 1` contiguity check cannot close. This is "record-creation TIMES (and
     which origin, and how many)" swapped, not "these exact numbered records" -- the
     identity a record is addressed by inside this one run is this run's own business,
     the same way a live node downstream never sees another run's sequence numbers
     either.

WHAT THE CHILD STILL KNOWS, EVEN BLIND (so the caller does not read a low number as more
than `headroom2_rule.md` says it is)

- Everything strictly before the fork is exactly the true run: every link's real history,
  every record already created, every reply already exchanged. Blindness is **only**
  about what has not happened yet at the instant of the fork.
- The donor is drawn from seeds 1-70 only (training seeds, never a dev/final/never seed;
  `donor_seed_for`, asserted in `apply_blind_swap`), but the child otherwise keeps the
  FULL engine state headroom.md's own caveat names: every node's holdings and every
  pending timer, continuous across the fork. A policy that reads only `decider.text_of`'s
  per-node state never sees any of this (the fork keeps the SIMULATOR exact, not the
  observation a learner would get); `--blind` closes the "knows this seed's own future
  schedule" gap `headroom2_rule.md` names, and no other one.
- Within one (decision `k`, pass `j`), the three arms share ONE donor (hashed on
  `(seed, stream, k, j)`, never on `arm`) -- the same property `headroom_oracle.py`'s own
  re-key suffix (`f"hr:k{k}j{j}"`, no arm in it) already has, and for the same reason:
  the three arms of one pass must differ only in the arm forced, not in which future they
  are each shown.

    PYTHONDONTWRITEBYTECODE=1 /home/lab_shared/cefore-semindex/.venv/bin/python3 -B \
      headroom2.py --out la_f_j4.csv --streams 0-3              # LA_F_J4, unchanged
    PYTHONDONTWRITEBYTECODE=1 /home/lab_shared/cefore-semindex/.venv/bin/python3 -B \
      headroom2.py --blind --out la_blind.csv --streams 0-3     # schedule-blind
"""
import argparse
import csv
import hashlib
import heapq
import multiprocessing as mp
import os
import statistics
import sys
import time

# ------------------------------------------------------------------------------------- #
# Repo/path resolution: la_labels.py's own convention (evidence/28 common/la_labels.py),
# so this file finds the same `eval_harness` whether run from the local worktree or from
# hpc-debian's synced copy under `$ROOT/repo` (eval_d1lora.py's and la_labels.py's ROOT).
# ------------------------------------------------------------------------------------- #
ROOT = os.environ.get("ROOT")
if ROOT:
    REPO = os.path.realpath(os.path.join(ROOT, "repo"))
    EVD = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence")
    os.environ.setdefault("SEMINDEX_REPO", REPO)
else:
    EVD = "/home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence"
if EVD + "/26" not in sys.path:
    sys.path.insert(0, EVD + "/26")
import eval_harness as EH  # noqa: E402

PORT, SCORE, LBL, R = EH.PORT, EH.SCORE, EH.LBL, EH.R
ARMS = EH.ARMS                 # (3.695, 6.0, 10.043), evidence/22 port.ARMS
WEIGHT = EH.WEIGHT
DEV = list(range(71, 81))      # spec.md section 1: dev seeds only, never a wider range

DONOR_LO, DONOR_HI = 1, 70     # spec.md section 1: training seeds, the only legal donors

CHILD_FD = None                # set only inside a forked child (mirrors headroom_oracle.py)

# {donor_seed: {"t0": float, "timeline_rel": {pair: [(off_ms, is_up), ...]},
#               "created_rel": {origin: [off_ms, ...]}}}
# Built ONCE in the parent, before `mp.Pool` forks its workers, so every worker process
# inherits it by copy-on-write and no worker (let alone any of its forked children) ever
# calls `LBL.run_dict` again for a donor it has already seen. `main()` populates this
# before creating the pool; a direct import (e.g. from a proof script) populates it
# lazily through `donor_table`.
DONOR_TABLE: dict[int, dict] = {}


def donor_table(seed):
    """The donor's own schedule, as offsets from ITS OWN `t0` (cached, see above)."""
    cached = DONOR_TABLE.get(seed)
    if cached is not None:
        return cached
    run = LBL.run_dict(EH.MAIN_P, seed)
    t0 = run["t0"]
    timeline_rel = {pair: [(ts - t0, bool(up)) for ts, up in events]
                    for pair, events in run["timeline"].items()}
    created_rel: dict[str, list] = {}
    for ts, origin, _seq in run["created"]:
        created_rel.setdefault(origin, []).append(ts - t0)
    for offs in created_rel.values():
        offs.sort()
    entry = {"t0": t0, "timeline_rel": timeline_rel, "created_rel": created_rel}
    DONOR_TABLE[seed] = entry
    return entry


def build_donor_tables():
    """Populate `DONOR_TABLE` for every legal donor, once, in the parent process.

    Called from `main()` before `mp.Pool` is created (so every pool worker, and every
    child a worker later `os.fork()`s for a lookahead decision, inherits the already-
    built dict by copy-on-write) and from proof scripts that exercise `apply_blind_swap`
    directly without going through `main()`.
    """
    for seed in range(DONOR_LO, DONOR_HI + 1):
        donor_table(seed)


def donor_seed_for(seed, stream, k, j):
    """The one donor shared by all three arms of decision `k`, pass `j` (never on `arm`:
    the fairness property `headroom_oracle.py`'s own `f"hr:k{k}j{j}"` re-key suffix
    already has -- see the module docstring's "what the child still knows").

    `hashlib.sha256`, not builtin `hash()`: Python salts `hash()` of a string per
    process (`PYTHONHASHSEED`), which would make the donor for the SAME (seed, stream,
    k, j) differ between a `mp.Pool` worker and a later check run, or between two
    processes started with a different seed -- this has to be the same number every
    time, in every process, forever, for proof (b) and for a re-run to mean anything.

    `HEADROOM2_SELF_DONOR` (test hook only, never set in a production run): forces the
    donor to be `seed` itself, so a direct comparison against the plain (non-blind) run
    of the SAME seed is an identity check on the splice arithmetic -- the two runs then
    differ only in extra, no-op work (re-anchoring a seed's schedule onto its own clock
    is the identity map), and must score EXACTLY alike. Only usable on seeds 1-70 (the
    legal donor range), which is why it is a test hook and not a CLI flag: the dev seeds
    this file actually measures (71-80) can never be a donor of themselves.
    """
    if os.environ.get("HEADROOM2_SELF_DONOR"):
        assert DONOR_LO <= seed <= DONOR_HI, seed
        return seed
    digest = hashlib.sha256(f"{seed}:{stream}:{k}:{j}".encode()).digest()
    n = int.from_bytes(digest[:8], "big")
    return DONOR_LO + n % (DONOR_HI - DONOR_LO + 1)


def apply_blind_swap(engine, fork_ts, donor_seed, debug=False):
    """Mutate `engine` in place: see the module docstring's two numbered sections.

    Must only be called inside a freshly `os.fork()`ed child (every write here is a
    write to that child's own copy of the engine). Returns (n_flips, n_injected) for the
    `HEADROOM2_DEBUG_BLIND` print; not otherwise used.
    """
    assert DONOR_LO <= donor_seed <= DONOR_HI, donor_seed
    dt = donor_table(donor_seed)
    child_t0 = engine.t0
    donor_t0 = dt["t0"]
    fork_off = fork_ts - child_t0

    # -- 1. disconnect schedule, per link -------------------------------------------- #
    n_flips = 0
    new_timeline = {}
    debug_pairs = []     # proof (b): (pair, true_future, donor_future) for a debug print
    for pair in set(engine.timeline) | set(dt["timeline_rel"]):
        true_events = engine.timeline.get(pair, [])
        true_before = [(ts, up) for ts, up in true_events if ts < fork_ts]
        true_future = [(ts, up) for ts, up in true_events if ts >= fork_ts]
        true_state_at_fork = true_before[-1][1] if true_before else True

        donor_events = dt["timeline_rel"].get(pair, [])
        donor_state_at_fork = True
        donor_future = []
        for off, up in donor_events:
            if off < fork_off:
                donor_state_at_fork = up
            else:
                donor_future.append((max(child_t0 + off, fork_ts), up))

        merged = list(true_before)
        if donor_state_at_fork != true_state_at_fork:
            merged.append((fork_ts, donor_state_at_fork))
            n_flips += 1
        merged.extend(donor_future)
        merged.sort(key=lambda e: e[0])
        new_timeline[pair] = merged
        if debug and (true_future != donor_future or true_state_at_fork != donor_state_at_fork):
            debug_pairs.append((pair, true_future, donor_future))
    engine.timeline = new_timeline

    # -- 2. record-creation times, per origin ---------------------------------------- #
    dropped_seq: dict[str, list] = {}
    kept_heap = []
    for entry in engine.heap:
        if entry[1] == R.P_CREATE:
            origin, seq = entry[5].__defaults__
            dropped_seq.setdefault(origin, []).append(seq)
        else:
            kept_heap.append(entry)
    engine.heap = kept_heap
    heapq.heapify(engine.heap)

    n_injected = 0
    injected_log: dict[str, list] = {}   # proof (b): origin -> [(ts, seq), ...] just pushed
    origins = set(dropped_seq) | set(dt["created_rel"])
    for origin in origins:
        next_seq = engine.nodes[origin].org(origin).hi + 1
        if origin in dropped_seq:
            assert next_seq == min(dropped_seq[origin]), (
                "gap in dropped creates", origin, next_seq, sorted(dropped_seq[origin]))
        future_offs = [off for off in dt["created_rel"].get(origin, []) if off >= fork_off]
        for i, off in enumerate(future_offs):
            ts = max(child_t0 + off, fork_ts)
            seq = next_seq + i
            engine.push(ts, R.P_CREATE, origin, None,
                        lambda t, o=origin, s=seq: engine.ev_create(t, o, s))
            n_injected += 1
            if debug:
                injected_log.setdefault(origin, []).append((ts, seq))

    if debug:
        sys.stderr.write(
            f"[headroom2 blind] donor={donor_seed} fork_ts={fork_ts} flips={n_flips} "
            f"injected={n_injected} dropped_seq={dict(dropped_seq)}\n")
        for pair, tf, df in debug_pairs[:3]:
            sys.stderr.write(f"  link {sorted(pair)}: true_future={tf[:4]} "
                              f"donor_future={df[:4]}\n")
        for origin, rows in list(injected_log.items())[:2]:
            donor_check = [off for off in dt["created_rel"].get(origin, []) if off >= fork_off]
            sys.stderr.write(
                f"  created {origin}: injected(ts,seq)={rows[:4]} "
                f"donor_offsets(ts=child_t0+off)={[round(child_t0 + o, 1) for o in donor_check[:4]]}\n")
    return n_flips, n_injected


class Lookahead2:
    """`headroom_oracle.py`'s `Lookahead` with the suffix fixed to F (this file's only
    continuation -- `headroom2_rule.md` names `LA_F_J4` as the signal, not a knob), and
    one addition: when `blind` is set, every forked child's future schedule is swapped
    for a donor's (`apply_blind_swap`) right after it re-keys its own lag/jitter streams.
    """

    def __init__(self, passes, blind, seed, stream):
        self.passes = passes
        self.blind = blind
        self.seed = seed
        self.stream = stream
        self.base = None
        self.last = {}
        self.engine = self.t0 = None
        self.k = 0
        self.reads = self.sends = self.ties = self.skipped = 0
        self.arms = {a: 0 for a in ARMS}
        self.margins = []
        self.flips_total = self.injected_total = 0

    def make_suffix(self, pair, arm):
        f = LBL.F(self.last)
        f.ival[pair] = arm
        return f

    def __call__(self, obs):
        global CHILD_FD
        if self.base is not None:
            return self.base(obs)
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            self.sends += 1
            return self.last.get(pair, ARMS[1])
        self.reads += 1
        k = self.k
        self.k += 1
        if w["ts_ms"] - self.t0 >= R.STOP_AT_MS:
            # Past the agent's stop: no poll it schedules is scored, every arm ties.
            self.skipped += 1
            self.last[pair] = ARMS[0]
            return ARMS[0]
        means = {}
        for arm in ARMS:
            sc = []
            for j in range(self.passes):
                rfd, wfd = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(rfd)
                    CHILD_FD = wfd
                    self.base = self.make_suffix(pair, arm)
                    # Re-key suffix must be byte-identical to headroom_oracle.py's own
                    # ("hr:k{k}j{j}", never "arm" in it -- see the module docstring's
                    # "what the child still knows"): proof (a) compares headroom2.py's
                    # own LA_F_J4 against headroom_oracle.py's row for the SAME (seed,
                    # stream), and a different suffix string draws a different lag/
                    # jitter stream from this point on, which is a silent, non-obvious
                    # way for the two files' "same" decider to stop being the same run.
                    self.engine.rekey_streams(f"hr:k{k}j{j}")
                    if self.blind:
                        donor = donor_seed_for(self.seed, self.stream, k, j)
                        debug = (os.environ.get("HEADROOM2_DEBUG_BLIND")
                                 and k == int(os.environ.get("HEADROOM2_DEBUG_K", "-1")))
                        f, n = apply_blind_swap(self.engine, w["ts_ms"], donor, debug=debug)
                        self.flips_total += f
                        self.injected_total += n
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
                    raise RuntimeError(f"child failed k={k} arm={arm} j={j} status={st}")
                sc.append(float(buf.decode()))
            means[arm] = statistics.fmean(sc)
        order = sorted(ARMS, key=lambda a: (means[a], ARMS.index(a)))
        margin = means[order[1]] - means[order[0]]
        if margin == 0.0:
            self.ties += 1
        self.margins.append(margin)
        best = order[0]
        self.arms[best] += 1
        self.last[pair] = best
        return best


def score_of(events, t0):
    t = SCORE.terms(events, t0)
    return t, SCORE.delay(t) + WEIGHT * t[4]


def run_one(task):
    seed, rep, passes, blind = task
    assert seed in DEV, seed
    started = time.time()
    run_base = LBL.run_dict(EH.MAIN_P, seed)
    dec = Lookahead2(passes, blind, seed, rep)
    run = dict(run_base, decider=dec)
    base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, rep)
    engine = PORT.Engine(run, "B", None, None, None, base, base)
    dec.engine = engine
    dec.t0 = run["t0"]
    try:
        events = engine.go()
        t, score = score_of(events, run["t0"])
    except BaseException:
        if CHILD_FD is not None:
            os._exit(3)
        raise
    if CHILD_FD is not None:
        os.write(CHILD_FD, repr(score).encode())
        os.close(CHILD_FD)
        os._exit(0)
    n4, c4, lat, censored, polls = t
    name = "LA_blind" if blind else "LA_F_J4"
    return {"decider": name, "seed": seed, "stream": rep, "n4": n4, "c4": c4, "lat_ms": lat,
            "censored_ms": censored, "polls": polls, "delay_ms": SCORE.delay(t),
            "score_ms": score, "score_dropped_ms": SCORE.delay_dropped(t) + WEIGHT * polls,
            "reads": dec.reads, "sends": dec.sends, "ties": dec.ties,
            "n_short": dec.arms[ARMS[0]], "n_mid": dec.arms[ARMS[1]],
            "n_long": dec.arms[ARMS[2]], "fired": engine.provisional_fired,
            "median_margin": statistics.median(dec.margins) if dec.margins else 0.0,
            "blind_flips": dec.flips_total, "blind_injected": dec.injected_total,
            "wall_s": time.time() - started}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blind", action="store_true",
                     help="swap every forked child's future schedule for a donor's (1-70)")
    ap.add_argument("--passes", type=int, default=4, help="F-continuation passes per arm")
    ap.add_argument("--streams", default="0-3")
    ap.add_argument("--seeds", default="71-80")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.streams.split("-"))
    s0, s1 = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(s0, s1 + 1))
    assert set(seeds) <= set(DEV), seeds
    if a.blind:
        build_donor_tables()   # once, in the parent, before the pool forks (see docstring)
    tasks = [(s, r, a.passes, a.blind) for s in seeds for r in range(lo, hi + 1)]
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        rows = []
        for row in pool.imap_unordered(run_one, tasks):
            rows.append(row)
            print(row, flush=True)
    rows.sort(key=lambda r: (r["seed"], r["stream"]))
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wall %.1f s, %d rows -> %s" % (time.time() - t0, len(rows), a.out), flush=True)


if __name__ == "__main__":
    main()
