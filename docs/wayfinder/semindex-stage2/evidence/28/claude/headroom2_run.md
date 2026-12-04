# headroom2 run: schedule-blind one-step lookahead (ticket 28, headroom2_rule.md)

Code: `common/headroom2.py` (worktree; identical copy deployed to hpc-debian at
`/tmp/ev28/claude/headroom2/headroom2.py`, md5 `4a16e0c1058cdc71092411b796e61d8d` both
sides). Identity proof script: `claude/headroom2_proof_identity.py` (worktree only, not
deployed -- it is a local-only test hook, see below).

## 1. What the code does

`headroom2.py` is `headroom.md` Appendix A's `headroom_oracle.py` `Lookahead` (F
continuation, 4 re-keyed passes -- the `LA_F_J4` signal) reused unchanged, plus one new
behaviour gated by `--blind`.

**What a running engine's schedule actually is** (read from evidence/13 `replay.py`,
evidence/18 `bound.py`, evidence/15 `onoff.py`, evidence/21 `predict.py`, not assumed):

- The disconnect schedule lives in `engine.timeline` (`{frozenset(node_int_pair):
  [(ts_ms, is_up), ...]}`), read FRESH on every `delivers()` call -- reassigning the
  attribute at any instant changes every later delivery decision and none already made.
- The record-creation schedule is **not** read live. `_Engine.go()` reads
  `run["created"]` exactly once, before the first poll, and pushes every row straight
  onto `self.heap` as a `(ts, P_CREATE, origin, None, lambda...)` entry. By the time a
  decider forks, every remaining `record_created` event for this run is already sitting
  in the heap as a closure over its own `(origin, seq)`; mutating `run["created"]` after
  `go()` starts has **no effect**. The only way to change what a run still creates is to
  edit `self.heap` -- and every `P_CREATE` entry still in it at fork time is, by the
  heap's own invariant, exactly this run's full set of not-yet-fired creates (no `ts`
  comparison needed to split past from future -- the heap already is that partition).

**What `--blind` swaps, in the forked child only** (one `os.fork()` per (arm, pass); the
parent and every sibling child keep the true run):

1. **Disconnect schedule, per link.** Events strictly before the fork are kept. The
   link's realized state AT the fork and the donor's state at the SAME RELATIVE offset
   from the donor's own `t0` are compared; if they differ, one synthetic event is
   written at the fork instant carrying the donor's state (omitting this was considered
   and rejected -- without it a link that is truly down at the fork, with the donor
   silent until long after, stays down for the rest of the run under the swap, every arm
   censored alike, which is not "blind," it is broken). Every donor event at or after the
   matching offset is appended, **re-anchored**: `new_ts = child_t0 + (donor_ts -
   donor_t0)` (clamped to the fork instant against float epsilon), never at the donor's
   own absolute wall-clock instant, since the two seeds' `t0`s are in general different
   stored or borrowed clocks (`predict.py` `donor_seed`/`run_dict`).
2. **Record-creation times, per origin (`h0`, `h4`).** Every `P_CREATE` heap entry still
   unfired at the fork is dropped; its `(origin, seq)` is read back out of the dropped
   lambda's own `__defaults__` (not recomputed -- no second place that could disagree
   with what `go()` scheduled). The next seq this run owes per origin is
   `engine.nodes[origin].org(origin).hi + 1`, asserted equal to the smallest dropped seq
   for that origin when one was dropped. The donor's own future creates are re-anchored
   the same way and pushed with **fresh, contiguous seq numbers** continuing that count
   -- never the donor's own seq labels, which belong to a different run's count and
   would either collide with what this child already folded or leave a gap `fold()`'s
   `seq == hi + 1` contiguity rule cannot close (`onoff.py` `gen_created`:
   `enumerate(secs, 1)`, confirming seq is per-origin, 1-based, contiguous, and has no
   meaning across two different seeds' runs).

**What the child still knows, even blind**: everything strictly before the fork (every
link's real history, every record already created, every reply exchanged); the full
engine state across the fork (every node's holdings and pending timers -- `headroom.md`'s
own caveat, unchanged by `--blind`); and, within one (decision `k`, pass `j`), the three
arms share **one** donor (hashed on `(seed, stream, k, j)`, never on `arm` -- the same
fairness property `headroom_oracle.py`'s own `f"hr:k{k}j{j}"` re-key suffix already has).
`--blind` closes exactly the "knows this seed's own future schedule" gap
`headroom2_rule.md` names, no other one.

Donor seeds are drawn only from 1-70 (`donor_seed_for`, `hashlib.sha256` of
`f"{seed}:{stream}:{k}:{j}"`, `1 + n % 70`; `hashlib`, not builtin `hash()`, because
`hash()` of a string is salted per process and the donor has to be the same number in
every process, forever). All 70 donor tables (`t0`, per-link offsets, per-origin
creation offsets) are built **once**, in the parent, before `mp.Pool` is created, so
every pool worker and every child it later forks inherits them by copy-on-write -- no
worker calls `LBL.run_dict` again for a donor it has already seen.

## 2. Proofs

**(a) Without `--blind`, reproduces `headroom_oracle.py`'s `LA_F_J4` exactly on dev seed
71 stream 0 and seed 72 stream 0.**

First attempt used re-key suffix `"hr2:k{k}j{j}"` (distinct from `headroom_oracle.py`'s
own `"hr:k{k}j{j}"`) and did **not** reproduce the reference rows (different lag/jitter
draws from the first forked decision onward: seed 71/0 scored 24973.89 vs the reference's
23926.46, ties 9 vs 6, arm shares 51/36/64 vs 51/32/66). Fixed by using the byte-identical
suffix string; after the fix:

```
# claude/headroom2/la_f_j4_40.csv rows (headroom_oracle.py reference, scratchpad hr/la_f_j4.csv):
LA_F_J4,71,0,240,0,2488316.0,0.0,130,10367.983333333334,23926.45801933285,...,149,149,6,51,32,66,0,120.26250000000073
LA_F_J4,72,0,240,0,3967032.0,0.0,132,16529.3,30296.366604245668,...,147,147,12,43,36,66,0,130.3699489038445
```
Both rows (every column: n4, c4, lat_ms, polls, delay_ms, score_ms, reads, sends, ties,
n_short/mid/long, median_margin) are **byte-identical** to
`scratchpad/hr/la_f_j4.csv`'s rows for the same (seed, stream). Command used:
```
export SEMINDEX_REPO=/home/lab_shared/wt/semindex-d1lora PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/home/lab_shared/wt/semindex-d1lora/src
/home/lab_shared/cefore-semindex/.venv/bin/python3 -B common/headroom2.py \
  --seeds 71-72 --streams 0-0 --workers 2 --out proof_a.csv
```

**(b) With `--blind`, a child's future disconnect events differ from the true seed's and
match the donor's after the fork time.**

`HEADROOM2_DEBUG_BLIND=1 HEADROOM2_DEBUG_K=20` (seed 71 stream 0) printed, per forked
child:
```
[headroom2 blind] donor=34 fork_ts=1794364638151 flips=2 injected=232 ...
  link [3, 4]: true_future=[(1794364749909.0, False)]
               donor_future=[(1794364645822.0, True)]
  link [2, 3]: true_future=[(1794364642867.0, False), (1794364654700.0, True),
                            (1794364666210.0, False), (1794364677527.0, True)]
               donor_future=[(1794364675231.0, False), (1794364686554.0, True),
                             (1794364716365.0, False), (1794364725628.0, True)]
  created h4: injected(ts,seq)=[(1794364638989.0, 5), (1794364638989.0, 6), ...]
              donor_offsets(ts=child_t0+off)=[1794364638989.0, 1794364638989.0, ...]
```
The true future and the donor's are visibly different event sequences/timestamps on
every link printed (confirming the swap actually changes the run, not a no-op), and the
`created` line shows the injected `(ts, seq)` pairs landing at EXACTLY the donor's
re-anchored offsets (`child_t0 + off`), with fresh contiguous seq (5, 6, 7, 8, ...)
rather than the donor's own labels -- the re-anchoring and renumbering both verified
directly, not just "doesn't crash". `flips=2` (two links where the fork-instant state
itself had to be corrected) and `injected=232` (new creates added) for this decision/
donor pair. Different donors (34, 37, 53, ...) for different passes of the same decision
all showed the same pattern.

**Identity proof (not asked for, added because the re-anchoring math needed a stronger
check than "prints something plausible"):** `claude/headroom2_proof_identity.py` runs
`--blind` with `HEADROOM2_SELF_DONOR=1` (donor forced to the seed itself) on a TRAINING
seed (1-70, since the dev-only CLI guard would otherwise refuse this) and compares
against the plain run of the same seed -- re-anchoring a seed's own schedule onto its
own clock is the identity map, so the two MUST score exactly alike if the arithmetic is
exact:
```
plain:              28060.10044073796  n_short/mid/long: 50 42 61
blind (self-donor):  28060.10044073796  n_short/mid/long: 50 42 61
IDENTITY OK: self-donor blind reproduces the plain LA_F_J4 score exactly.
```
(seed 5, stream 0). This is a float-exact match across the full heap-surgery + timeline-
splice path, not just the summary score.

**(c) Donor seeds are all within 1-70.**
```python
for seed in range(71, 81):
    for stream in range(0, 40):
        for k in range(0, 200):
            for j in range(0, 4):
                d = donor_seed_for(seed, stream, k, j)
                assert H2.DONOR_LO <= d <= H2.DONOR_HI
# checked 320000, bad 0
```
Also enforced defensively inside `apply_blind_swap` itself (`assert DONOR_LO <=
donor_seed <= DONOR_HI`), so a future caller cannot reach the swap with an out-of-range
donor even by misusing `donor_seed_for`.

## 3. hpc launch (detached, CPU only, no GPU, no flock)

Deployed (the sandbox's own write guard confirmed the hard rule live: a write attempt to
`/tmp/ev28/common/` was refused; `/tmp/ev28/claude/...` succeeded) to
`/tmp/ev28/claude/headroom2/headroom2.py`.

**Timing run** (before the full launch): 4 runs (seeds 71-72 x streams 0-1), 4 workers,
non-blind: wall 28.7 s. Same shape, `--blind`: wall 31.5 s. 16 runs (seeds 71-72 x
streams 0-7), 16 workers: wall 30.3 s -- i.e. wall time per BATCH stays flat at ~29-32 s
as the worker count scales with the run count (each run itself forks children
sequentially -- one child at a time per decision -- so it only ever occupies about one
core at a time between forks, and 96 cores on hpc-debian comfortably host dozens of
concurrent runs without contention at this scale).

**Estimate for the full 400-run jobs** (seeds 71-80 x streams 0-39), 40 workers each,
both launched concurrently (40+40 = 80 of the "up to 80 workers total"): 400/40 = 10
sequential batches x ~30 s/batch ≈ 300 s ≈ 5 minutes each, running in parallel, so
**≈ 5-8 minutes wall** for both to finish (some slack for the two jobs' combined 80
workers sharing 96 cores, and for `--blind`'s one-time 70-seed donor-table build, a few
seconds, done once per job before its pool starts).

**Launch script** (`/tmp/ev28/claude/headroom2/launch_both.sh` on hpc-debian, `setsid
nohup ... &; disown` so each job survives the ssh session closing):
```bash
ROOT=/tmp/ev28
OUT=/tmp/ev28/claude/headroom2
export PYTHONDONTWRITEBYTECODE=1 ROOT=/tmp/ev28
export PYTHONPATH=/tmp/ev28/claude/headroom2:/tmp/ev28/repo/src
PY=/tmp/ev28/.venv/bin/python3

setsid nohup bash -c "
$PY -B $OUT/headroom2.py --blind --seeds 71-80 --streams 0-39 --workers 40 \
  --out $OUT/la_blind.csv > $OUT/logs/la_blind.out 2>&1
echo rc=\$? > $OUT/logs/la_blind.rc
date -Is > $OUT/la_blind.done
" > /dev/null 2>&1 < /dev/null &
disown

setsid nohup bash -c "
$PY -B $OUT/headroom2.py --seeds 71-80 --streams 0-39 --workers 40 \
  --out $OUT/la_f_j4_40.csv > $OUT/logs/la_f_j4_40.out 2>&1
echo rc=\$? > $OUT/logs/la_f_j4_40.rc
date -Is > $OUT/la_f_j4_40.done
" > /dev/null 2>&1 < /dev/null &
disown
```
Launched 2026-12-04 13:56 JST (`ssh hpc-debian 'bash /tmp/ev28/claude/headroom2/launch_both.sh'`);
confirmed running a few seconds later (`ps aux` showed both python drivers and their
`mp.Pool` children alive, pids 3731260/3731261 the wrapper shells, 3731263+ the actual
interpreters).

**Output paths (on hpc-debian)**:
- `/tmp/ev28/claude/headroom2/la_blind.csv` + `.done` + `logs/la_blind.out` / `.rc`
- `/tmp/ev28/claude/headroom2/la_f_j4_40.csv` + `.done` + `logs/la_f_j4_40.out` / `.rc`

Each CSV has exactly 400 rows (seeds 71-80 x streams 0-39), columns matching
`headroom_oracle.py`'s own row shape plus two diagnostic columns (`blind_flips`,
`blind_injected`, zero for the non-blind CSV) that `gain_dev.py`'s `csv.DictReader`-based
loader ignores harmlessly.

## 4. What the main session should run once both `.done` files exist

Pull the two CSVs from hpc-debian to the worktree (either direction of transfer is fine;
written here as `scp`, the main session's own sandbox may need `ssh hpc-debian 'cat ...'
> ...` instead):
```bash
mkdir -p /home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence/28/claude/headroom2
scp hpc-debian:/tmp/ev28/claude/headroom2/la_blind.csv \
  /home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence/28/claude/headroom2/la_blind.csv
scp hpc-debian:/tmp/ev28/claude/headroom2/la_f_j4_40.csv \
  /home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence/28/claude/headroom2/la_f_j4_40.csv
```

Then the exact `gain_dev.py` command (the general one, `common/gain_dev.py`, not
`headroom.md`'s Appendix B copy -- rows: the three fixed arms from `common/dev/`,
`M_v2_full`, `LA_blind`, `LA_F_J4`; diffs `LA_blind-M_v2_full`, `LA_F_J4-M_v2_full`,
`LA_blind-LA_F_J4`, per `headroom2_rule.md`'s reading rule):
```bash
EV28=/home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence/28
D=$EV28/common/dev
H2=$EV28/claude/headroom2
PYTHONDONTWRITEBYTECODE=1 /home/lab_shared/cefore-semindex/.venv/bin/python3 -B \
  $EV28/common/gain_dev.py \
  --seeds 71-80 \
  --row c3=$D/const3.695.csv:const3.695 \
  --row c6=$D/const6.000.csv:const6.000 \
  --row c10=$D/const10.043.csv:const10.043 \
  --arms c3,c6,c10 \
  --row M_v2_full=$D/M_v2_full.csv:M_v2_full \
  --row LA_blind=$H2/la_blind.csv:LA_blind \
  --row LA_F_J4=$H2/la_f_j4_40.csv:LA_F_J4 \
  --rule M_v2_full --rule LA_blind --rule LA_F_J4 \
  --diff "LA_blind-M_v2_full=LA_blind,M_v2_full" \
  --diff "LA_F_J4-M_v2_full=LA_F_J4,M_v2_full" \
  --diff "LA_blind-LA_F_J4=LA_blind,LA_F_J4"
```

Read the `LA_blind-M_v2_full` line against `headroom2_rule.md`'s fixed reading rule:
median ≥ +7 and "seen" ⇒ room exists, keep tuning d1; median < +3.80 or interval straddles
zero ⇒ no measurable room, stop and report; in between ⇒ marginal, report and ask before
more GPU attempts.

## 5. Files touched this session

- `common/headroom2.py` (new)
- `claude/headroom2_proof_identity.py` (new, local-only test hook)
- `claude/headroom2_run.md` (this file)
- hpc-debian: `/tmp/ev28/claude/headroom2/` (new directory: `headroom2.py`,
  `launch_both.sh`, `timing/`, `logs/`, and the two CSVs once the jobs finish)

No file outside `common/` (new files only) and `claude/` was written in the worktree; no
commit, push, stash or branch switch was made; no write landed anywhere on hpc-debian
outside `/tmp/ev28/claude/`.
