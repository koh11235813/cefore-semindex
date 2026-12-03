# evidence/25 results

Computed by ana.py from perrun.csv here, the frozen predict_report.txt, the checks/ output of arms.py and parity.py (already run by checks.sh), the stored runs' meta.json, the decider record directories' lclient.json files, and RUN.txt's L server stop line. The pass lines, the bands, the predictions and the verdict words are spec.md's; the gain, the frontier and the bootstrap are predict.py's own functions, imported and called, not reimplemented (see the module docstring). The verdicts of lines 1, 3, 4 and 5 and the line 7 table name the number of seeds they used (line 2 names runs read per stage; line 6 reads no run), and a line computed on fewer than 40 seeds gets the word `incomplete` in place of its verdict. Verdict words are spec.md's spelling ("not seen"; predict.py's own token is `not-seen`).

One cell: p 0.2, workload w0, the s6 outage shape, seeds 121 to 160, 280 runs over seven stages.

| stage | arm or rule | setting |
|---|---|---|
| `s12b3p695` | B3 | fixed 3.695 s, jitter 0.1 |
| `s12b6p0` | B6 | fixed 6.0 s, jitter 0.1 |
| `s12b10p043` | B10 | fixed 10.043 s, jitter 0.1 |
| `s12t37r` | T37r | rule, i_min 3.695, factor 2, i_max 10.043, reset |
| `s12f` | F | the pinned F, i_min 3.695, factor 1.5, i_max 10.043, reset |
| `s12m` | M | M_v2_full, through mdecider.py |
| `s12l` | L | L_v2, through ldecider.py and lserver.py on hpc-debian |

The predicted constants carried in ana.py were checked against predict_report.txt at run time: 12 rows of predicted numbers, every one equal to the digits that file prints. The five baseline stages' ticket 07 constants (EV20_BASELINE, EV20_GAIN) were independently recomputed from ../20/perrun.csv with this script's own pooling and matched before any line below was computed. A mismatch in either check stops the script.

`semindex` modules importing evidence/20's predict.py pulled in (none by this script's own code; see the module docstring), each checked to resolve under this worktree's own `src`: semindex, semindex.cefpyco_transport, semindex.engine, semindex.evalgen, semindex.gen, semindex.holder_state, semindex.names, semindex.schema, semindex.store, semindex.tracker, semindex.transport.

## Line 1: all 280 runs DONE and valid, and the decider's own counts

### Defects (reported first, before any other conclusion -- spec.md, `seam.md` 13.3)

`orphan` above 0 in any decider run's `decider_counts`, or a FAIL (or a non-zero return code) in checks/index.tsv.

No `orphan` above 0, no `parity.py` FAIL and no `arms.py` FAIL on any run, and every one of the 360 expected checks appears once in checks/index.tsv with rc 0 and its PASS line: no defect to report, and no stage's lines are held.

### DONE, valid, flags

DONE means a row exists in perrun.csv, which perrun.py writes only for a run carrying evalrun's own DONE marker. Validity is `<run_dir>/meta.json` -> `validity` (`valid`, `flags`), read fresh here and not taken from perrun.csv.

| stage | runs expected | runs DONE | valid and unflagged | flagged | flag names seen |
|---|---|---|---|---|---|
| `s12b3p695` | 40 | 40 | 40 | 0 | none |
| `s12b6p0` | 40 | 40 | 40 | 0 | none |
| `s12b10p043` | 40 | 40 | 40 | 0 | none |
| `s12t37r` | 40 | 40 | 40 | 0 | none |
| `s12f` | 40 | 40 | 40 | 0 | none |
| `s12m` | 40 | 40 | 40 | 0 | none |
| `s12l` | 40 | 40 | 40 | 0 | none |

Workload every row carries, read from each run's own meta.json: all w0. Runs from a dirty tree: none. One semindex commit per stage: yes.

No run carries a validity flag, so the breakdown by stage and by flag name is empty (printed as required even though it has nothing in it).

280 of 280 runs DONE, 280 of them valid and unflagged. Seeds used by every other line, the intersection of the valid-and-unflagged seeds over all seven stages: 40 of 40 (121 to 160)

One flagged run in any stage, `s12l` included, takes its seed out of every line below, so a reader can tell from this count alone whether lines 3 to 7 read the full 40 or fewer.

### checks/index.tsv: arms.py and parity.py's own result

`checks.sh` already ran `arms.py` on all 280 runs (`--record-dir` on the 80 decider runs) and `parity.py` on those 80, writing one line per invocation here. This reads that file; it does not rerun either script. (The defects above, if any, were read from this same file and the decider parse below.)

| tool | stage | runs | rc = 0 | last line PASS |
|---|---|---|---|---|
| arms | `s12b3p695` | 40 | 40 | 40 |
| arms | `s12b6p0` | 40 | 40 | 40 |
| arms | `s12b10p043` | 40 | 40 | 40 |
| arms | `s12t37r` | 40 | 40 | 40 |
| arms | `s12f` | 40 | 40 | 40 |
| arms | `s12m` | 40 | 40 | 40 |
| arms | `s12l` | 40 | 40 | 40 |
| parity | `s12m` | 40 | 40 | 40 |
| parity | `s12l` | 40 | 40 | 40 |

360 index lines in all (280 arms, 80 parity; 360 expected): 360 at rc 0, 360 last-line PASS.

parity.py's own caveat count (its last line's `excused_decisions`, a mismatch it classifies as an `overlap` or `unanswered` caveat rather than a defect; spec.md pass line 1 reports it with its count): excused_decisions 0 (overlap 0, unanswered 0) over 80 parity runs.

### Decider counts (`s12m`, `s12l`), from checks/parity/*.txt

Every `decider_counts` row of every node of the 80 decider runs (`engine.py`'s `decider_counts`, written at `Agent.shutdown`, `agent.py:1334-1351`), summed per run and per stage. No run is excluded on these counts (user Q132): a run where L answered slowly is exactly the run whose `late` or `unanswered` belongs to L's own result.

| stage | runs x nodes | applied | clamped_by_wait | deferred | late | orphan | overlap | unanswered |
|---|---|---|---|---|---|---|---|---|
| `s12m` | 40 x 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `s12l` | 40 x 5 | 6290 | 0 | 6290 | 0 | 0 | 0 | 0 |

Per-run sums are in results.csv (`decider_counts[field]:<seed>`); the table above is the per-stage total. `s12m` answers at once, so nothing is expected to be deferred there; every `s12m` count is 0, as expected.

### Each unanswered resolution, classified

`d = ts_ms - asked_ms` for every entry of every `decider_counts` row's `unanswered_asked` list. `d >= 1126 ms`: "the server did not answer"; `d <= 1125 ms`: "the run ended" (spec.md pass line 1; printed whatever the counts are).

entries examined: 0; "the server did not answer": 0; "the run ended": 0.


### The 1 % note

Over the 40 `s12l` runs and all their nodes: late 0 + clamped_by_wait 0 = 0, against 1 % of deferred 6290 = 62.90. **Applies: no.** (If yes, it is a candidate reason for a miss on L in pass line 5, since the replay does not model answer latency.)

### lclient.json (`s12l` only, 200 files: 40 seeds x 5 nodes)

| sends | asked | answered | errors | malformed | dropped | unreachable | lost | reconnects | outstanding_at_close |
|---|---|---|---|---|---|---|---|---|---|
| 6295 | 6290 | 6290 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

All failure counters (errors, malformed, dropped, unreachable, lost, reconnects) zero: yes.

`sends` 6295 vs `asked` 6290: 5 (seed, node) pairs differ. `ldecider.py` counts `sends` at every send-row answer (~line 147) and `asked` at every resolution actually sent to the server (~line 180); a final poll sent but not resolved before the stop gives sends = asked + 1 for that pair, which is exactly what the mismatches below show.

| seed | node | sends | asked |
|---|---|---|---|
| 123 | h3 | 41 | 40 |
| 128 | h1 | 42 | 41 |
| 139 | h2 | 40 | 39 |
| 147 | h0 | 18 | 17 |
| 147 | h1 | 39 | 38 |

`asked` total 6290 vs the L server's own `served` 6290 (RUN.txt's stop line): equal.

Run commit, from each run's own meta.json: `c31aa492c2def58067c40271bee7d87c132547d2` for every stage.

Verdict on 280 runs and 40 of 40 seeds: **pass** (`held` on a defect, `incomplete` on a missing run, a flagged run or an unread check, `fail` on a run off w0, a dirty tree or more than one commit in a stage; the last word is this script's own, spec.md defines none for those).

## Line 2: every decided interval is a value the stage allows

From checks/arms outputs (already run by checks.sh on all 280 runs, `--record-dir` on the 80 decider runs): the distinct `interval_s` values seen per stage against the allowed set, F's doubles computed by the same walk the engine uses (`advance_rule_walk`), not typed in as literals. The returned-value half (joining the logged interval to what the decider returned) was checked only where a recorder exists, the 80 decider runs; the 200 baseline runs have no recorder and arms.py reports that half as NOT CHECKED there, which this reads from the files rather than asserting.

| stage | runs read | allowed `interval_s` | values seen (count) | every value allowed | returned values checked |
|---|---|---|---|---|---|
| `s12b3p695` | 40 | 3.695 | 3.695 (11223) | yes | 0 of 40 (no recorder) |
| `s12b6p0` | 40 | 6.0 | 6.0 (7031) | yes | 0 of 40 (no recorder) |
| `s12b10p043` | 40 | 10.043 | 10.043 (4230) | yes | 0 of 40 (no recorder) |
| `s12t37r` | 40 | 3.695, 7.39, 10.043 | 3.695 (8735), 7.39 (2444), 10.043 (3285) | yes | 0 of 40 (no recorder) |
| `s12f` | 40 | 3.695, 5.5424999999999995, 8.313749999999999, 10.043 | 3.695 (9532), 5.5424999999999995 (2474), 8.313749999999999 (1886), 10.043 (1859) | yes | 0 of 40 (no recorder) |
| `s12m` | 40 | 3.695, 6.0, 10.043 | 3.695 (3758), 6.0 (3644), 10.043 (4821) | yes | 40 of 40 |
| `s12l` | 40 | 3.695, 6.0, 10.043 | 3.695 (4642), 6.0 (3138), 10.043 (4805) | yes | 40 of 40 |

Reading: **pass**: every value allowed in all seven stages, 40 of 40 runs read per stage, returned values checked on 40 of 40 runs of `s12m` and `s12l`.

## Measured values, headline and all-record scoring

Feeds lines 3, 4, 5 and 7 below: every gain, band check and baseline ratio reads the headline column of this table. 40 of 40 seeds. Delay is pooled `sum(lat4)/sum(n4)`; polls per run is the mean of `polls_sent` over the whole window. The headline scoring (records at or before t0+72 s) carries every verdict below; the all-record value and an equality check stand beside it. Two-decimal values here are `%.2f` of the binary double, so a value that sits on a 5 in the third decimal may round either way; results.csv carries six decimals.

| stage | delay s [headline] | censored [headline] | polls [headline] | delay s [all records] | censored [all records] | polls [all records] | headline = all-record |
|---|---|---|---|---|---|---|---|
| `s12b3p695` | 14.099 | 0.00000 | 256.57 | 14.099 | 0.00000 | 256.57 | yes |
| `s12b6p0` | 20.096 | 0.00000 | 159.78 | 20.096 | 0.00000 | 159.78 | yes |
| `s12b10p043` | 30.696 | 0.00458 | 96.30 | 30.696 | 0.00458 | 96.30 | yes |
| `s12t37r` | 18.288 | 0.00000 | 165.05 | 18.288 | 0.00000 | 165.05 | yes |
| `s12f` | 17.068 | 0.00000 | 181.07 | 17.068 | 0.00000 | 181.07 | yes |
| `s12m` | 17.885 | 0.00208 | 136.93 | 17.885 | 0.00208 | 136.93 | yes |
| `s12l` | 17.468 | 0.00000 | 141.38 | 17.468 | 0.00000 | 141.38 | yes |

Counters from perrun.csv over every DONE run of the seven stages, all expected to be zero. `sched_regen_diff` counts a run's record origins whose instants the committed generator does not draw again for that run's own (host, seed, k, workload), so a nonzero count would put pass line 5's prediction and measurement on two schedules; the two `missing_disc` counters count scheduled records that never reached the aggregation.

| counter | total over all DONE runs | runs with a nonzero count |
|---|---|---|
| `sched_regen_diff` | 0 | 0 of 280 |
| `head_missing_disc` | 0 | 0 of 280 |
| `all_missing_disc` | 0 | 0 of 280 |
| `exact_maxerr` | 0 | 0 of 280 |
| `exact_censor_disagree` | 0 | 0 of 280 |
| `exact_missing_in_discovery` | 0 | 0 of 280 |
| `runs_without_discovery_rows` | 0 | 0 of 280 |
| `stored_without_learn` | 0 | 0 of 280 |
| `reply_before_any_poll` | 0 | 0 of 280 |
| `neg_fetch` | 0 | 0 of 280 |

`hop_gap_outside_window` (an evidence/09 counter no pass line reads, printed for reference only): 4467 over 280 runs.

## Line 3: gains of T37r, F, M and L against the three-arm fixed frontier

The line is the three fixed arms of this cell, polls per run on the horizontal axis and delay on the vertical, piecewise linear in log-log (`predict.py.gain`, imported). Gain is `1 - delay(rule) / the line's delay at the rule's own polls per run`, computed by the same function the held-out prediction used. Measured half widths stand beside H = 5.37 points (the larger of the two single-gain widths evidence/20 measured).

Arm points of the full sample, headline scoring, sorted by polls per run: (96.30 polls, 30.696 s), (159.78 polls, 20.096 s), (256.57 polls, 14.099 s). The three arms form a falling line: yes.

Pass line 7 below (the re-measured baselines against evidence/20) found an interval clear of zero for `s12f` delay -2.24 % [-4.13, -0.38]; the other 9 of 10 baseline delay/polls intervals (five stages, both quantities) span zero. Of the three fixed arms this frontier is built from, none drifted against evidence/20 by this line's own measure. spec.md: an interval clear of zero cannot be attributed from this line alone to the code or to the testbed.

| rule | `src` version | seeds | gain % | 95 % interval % | half width pp | word | predicted word | dropped resamples | source |
|---|---|---|---|---|---|---|---|---|---|
| T37r | `d009cfb` (ticket 07) | 40 | +7.18 | [+1.77, +12.51] | 5.37 | seen | - | - | `../20/README.md:47` |
| F | `d009cfb` (ticket 07) | 40 | +4.90 | [+0.55, +9.21] | 4.33 | seen | - | - | `../20/README.md:48` |
| T37r | `c333655` | 40 | +6.76 | [+1.86, +11.37] | 4.75 | **seen** | not seen | 0 of 2000 | measured here |
| F | `c333655` | 40 | +6.73 | [+2.25, +11.15] | 4.45 | **seen** | seen | 0 of 2000 | measured here |
| M | `c333655` | 40 | +21.79 | [+18.61, +24.89] | 3.14 | **seen** | seen | 0 of 2000 | measured here |
| L | `c333655` | 40 | +21.54 | [+18.16, +24.69] | 3.26 | **seen** | seen | 0 of 2000 | measured here |

Measured half widths beside H = 5.37 pp, on 40 of 40 seeds: T37r 4.75, F 4.45, M 3.14, L 3.26.


## Line 4: M minus L

The gain difference M minus L (predict.py's sign: positive says M's gain is the larger), same resamples, against Hd = 3.80 points.

M minus L on 40 of 40 seeds: +0.25 pp [-3.58, +3.89], half width 3.74 pp, reading **not seen**, predicted `not seen`, dropped resamples 0 of 2000.

Measured half width beside Hd = 3.80 pp: 3.74.

## Line 5: did the replay predict the testbed?

The delay and the polls per run of all seven stages, 14 values, each against predict_report.txt's own +-6 % band (median x 1 -+ 0.06). 13 or more of 14 inside reads `predicted`; 11 or 12 reads `mixed`; 10 or fewer (10 included) reads `missed`. Three of the 14 (the three fixed arms' own polls) are near-tautological and excluded from the 11-value breakdown.

| stage | quantity | informative | measured | predicted median | band | inside or outside | deviation % | censored share |
|---|---|---|---|---|---|---|---|---|
| `s12b3p695` | delay s | yes | 14.099 | 13.578 | 12.763 .. 14.392 | inside | +3.84 | 0.00000 |
| `s12b3p695` | polls per run | no | 256.57 | 256.45 | 241.06 .. 271.84 | inside | +0.05 | - |
| `s12b6p0` | delay s | yes | 20.096 | 19.763 | 18.577 .. 20.949 | inside | +1.69 | 0.00000 |
| `s12b6p0` | polls per run | no | 159.78 | 159.53 | 149.95 .. 169.10 | inside | +0.15 | - |
| `s12b10p043` | delay s | yes | 30.696 | 29.575 | 27.801 .. 31.350 | inside | +3.79 | 0.00458 |
| `s12b10p043` | polls per run | no | 96.30 | 96.00 | 90.24 .. 101.76 | inside | +0.31 | - |
| `s12t37r` | delay s | yes | 18.288 | 18.231 | 17.137 .. 19.325 | inside | +0.31 | 0.00000 |
| `s12t37r` | polls per run | yes | 165.05 | 165.88 | 155.92 .. 175.83 | inside | -0.50 | - |
| `s12f` | delay s | yes | 17.068 | 16.639 | 15.641 .. 17.638 | inside | +2.58 | 0.00000 |
| `s12f` | polls per run | yes | 181.07 | 180.85 | 170.00 .. 191.70 | inside | +0.12 | - |
| `s12m` | delay s | yes | 17.885 | 17.815 | 16.746 .. 18.884 | inside | +0.39 | 0.00208 |
| `s12m` | polls per run | yes | 136.93 | 137.35 | 129.11 .. 145.59 | inside | -0.31 | - |
| `s12l` | delay s | yes | 17.468 | 17.434 | 16.388 .. 18.480 | inside | +0.19 | 0.00000 |
| `s12l` | polls per run | yes | 141.38 | 141.00 | 132.54 .. 149.46 | inside | +0.27 | - |

14 of 14 inside the band (11 of 11 informative values inside), on 40 of 40 seeds: **predicted**.

The 1 % note of pass line 1 applies to `s12l`: no (candidate reason for a miss on L, since the replay applies every L answer at its resolution and the testbed does not).

Pass line 7 below found an interval clear of zero for `s12f` delay -2.24 % [-4.13, -0.38]. spec.md: an interval clear of zero cannot be attributed from this line alone to the code or to the testbed.

## Line 6: seeds 121 to 160 nowhere on the learning side

Shown by tracing the scripts (spec.md's own citations, not re-run here):

- `../22/port.py`'s `check_seeds` refuses every seed above `MAX_SEED = 100`, and `port.Engine`'s constructor refuses a run dict whose seed is above 100.
- `heldout.HeldOutEngine` is the only door past `port.Engine`'s seed guard, and it opens only after `heldout.arm_held_out()` has run in the same process.
- `arm_held_out` is called in `predict.py --held-out-once` and in `lpredict.py --held-out-once` (parent and workers), and nowhere else.
- `../26/eval_harness.py`'s `check_allowed_seeds` refuses 121 to 160 and every seed above 100 on top of `port.check_seeds`; training read seeds 1 to 70, validation 71 to 80, and no data file of `../26/` holds a seed of 81 to 100 or 121 to 160.
- Where the tickets' own results record the per-script seed ranges: `../../tickets/10-llm-system-one.md:200` (every simulation of evidence/23 through `port.sim`; tuning 1 to 70, 71 to 80, selection 81 to 100), `../../tickets/11-ml-from-logs.md:130` (learning seeds up to 80, `port.check_seeds` above 100), `../../tickets/09-replay-labels.md:126` (seeds 1 to 100 only) and `../../tickets/13-retrain-v2.md` Acceptance 3.
- Not the first use of these seeds in a replay: evidence/20's prediction (`../20/predict.py`) simulated the five baselines on them outside `check_seeds`, baselines only (spec.md pass line 6). The `B.sim` call in `../20/predict.py` listed below is the one that simulation went through: it sits in that script's `job`, which its `main` maps over seeds 1 to 20 (its own substitution checks) and 121 to 160.

The delivered form of this line, per spec.md: every call of `arm_held_out`, every construction of `HeldOutEngine` and every construction of evidence/18's unguarded base engine (`B.Engine`, `bound.sim`) under `evidence/`, taken at commit `be732f9` (the commit the prediction ran from). `git grep -nE` run live by this script against `*.py` only (so spec.md's own prose is not counted as a hit), plus one pattern scoped to `evidence/18/bound.py` alone for its own unqualified `Engine(`/`sim(` calls; not retyped.

**`arm_held_out`**: 5 hits (1 def/class, 3 call, 1 mention).

- `docs/wayfinder/semindex-stage2/evidence/25/heldout.py:96` (def/class): `def arm_held_out():`
- `docs/wayfinder/semindex-stage2/evidence/25/heldout.py:113` (mention): `its guard for every other caller, and the door is shut unless `arm_held_out` ran:`
- `docs/wayfinder/semindex-stage2/evidence/25/lpredict.py:156` (call): `HO.arm_held_out()`
- `docs/wayfinder/semindex-stage2/evidence/25/lpredict.py:323` (call): `HO.arm_held_out()`
- `docs/wayfinder/semindex-stage2/evidence/25/predict.py:771` (call): `HO.arm_held_out()`

**`HeldOutEngine(`**: 6 hits (1 def/class, 5 call, 0 mention).

- `docs/wayfinder/semindex-stage2/evidence/25/heldout.py:105` (def/class): `class HeldOutEngine(PORT.Engine):`
- `docs/wayfinder/semindex-stage2/evidence/25/heldout.py:137` (call): `a = set(vars(HeldOutEngine(run, "B", None, None, None, 1, 1)))`
- `docs/wayfinder/semindex-stage2/evidence/25/heldout.py:150` (call): `engine = HeldOutEngine(run, "B", None, None, None, base, base)`
- `docs/wayfinder/semindex-stage2/evidence/25/predict.py:252` (call): `engine = HO.HeldOutEngine(dict(run, decider=make(kind, what)), "B", None,`
- `docs/wayfinder/semindex-stage2/evidence/25/predict.py:476` (call): `shows("HeldOutEngine on 121, not armed", lambda: HO.HeldOutEngine(`
- `docs/wayfinder/semindex-stage2/evidence/25/predict.py:479` (call): `shows("HeldOutEngine on 101", lambda: HO.HeldOutEngine(`

**`B\.Engine`**: 5 hits (1 def/class, 2 call, 2 mention).

- `docs/wayfinder/semindex-stage2/evidence/22/gate.py:31` (mention): ``pair_lag_seed=None` emits the same event dicts as evidence/18's `B.Engine`, in both`
- `docs/wayfinder/semindex-stage2/evidence/22/gate.py:32` (mention): `modes.  Check 2 runs evidence/18's job builder, which simulates with `B.Engine`, so`
- `docs/wayfinder/semindex-stage2/evidence/22/gate.py:282` (call): `want = flat(B.Engine(`
- `docs/wayfinder/semindex-stage2/evidence/22/port.py:117` (def/class): `class Engine(B.Engine):`
- `docs/wayfinder/semindex-stage2/evidence/25/heldout.py:125` (call): `B.Engine.__init__(self, run, mode, lags, sim_rng, rule)`

**`B\.sim`**: 3 hits (0 def/class, 3 call, 0 mention).

- `docs/wayfinder/semindex-stage2/evidence/20/predict.py:319` (call): `ev = B.sim(run, B.rep_rng_of(DONOR, P, seed, rep))`
- `docs/wayfinder/semindex-stage2/evidence/21/predict.py:227` (call): `events = B.sim(run, B.rep_rng_of(STREAM_LABEL, p, seed, rep))`
- `docs/wayfinder/semindex-stage2/evidence/21/predict.py:412` (call): `B.sim(RUNS[key], B.rep_rng_of(STREAM_LABEL, *key, 0))`

**bare `Engine(`/`sim(` inside evidence/18/bound.py**: 10 hits (2 def/class, 8 call, 0 mention).

- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:123` (def/class): `class Engine(O.Engine):`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:254` (def/class): `def sim(run, rep_rng, plan=None, lag_seed=None):`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:256` (call): `return Engine(run, "B", None, rep_rng, None, plan, lag_seed).go()`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:467` (call): `ev = sim(run, rep_rng_of(donor, p, seed, rep))`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:758` (call): `eng = Engine(run, "B", None, rep_rng_of(donor, p, seed, rep), None, plan,`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:856` (call): `ev_a = sim(run_for(donor_run, created, name, kind, spec, tbl),`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:923` (call): `ev = sim(run, rep_rng_of(donor, p, seed, rep))`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:1033` (call): `alt = Engine(alt_run, "A", lags, None).go()`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:1037` (call): `alt = Engine(alt_run, "B", None, random.Random(`
- `docs/wayfinder/semindex-stage2/evidence/18/bound.py:1210` (call): `sim(run, rep_rng_of(donor, p, seed, 0))`

A listing by name cannot detect a held-out seed reaching an engine through a path it does not name (spec.md).

## Line 7: the re-measured baselines against evidence/20's own testbed measurement (no pass or fail)

Paired relative difference per baseline stage, `delay(s12)/delay(s10)-1` and `polls(s12)/polls(s10)-1`, 95 % interval from the same index matrix as lines 3 and 4, the seed as the unit carrying its s10 and s12 values together. s10 values read from ../20/perrun.csv, never from the store. Computed above, before lines 3 and 5, so that an interval clear of zero could be noted beside both, as spec.md asks. 40 of 40 seeds; evidence/20's own columns are its 40-seed values.

| stage | `d009cfb` delay s / polls | `c333655` delay s / polls | censored share `d009cfb` / `c333655` | delay difference, interval, half width | polls difference, interval, half width | spans zero |
|---|---|---|---|---|---|---|
| `b3p695` | 13.783 / 256.48 | 14.099 / 256.57 | 0.00000 / 0.00000 | +2.29 % [-0.37, +5.66], 3.02 pp | +0.04 % [-0.02, +0.11], 0.06 pp | delay yes, polls yes |
| `b6p0` | 20.335 / 159.82 | 20.096 / 159.78 | 0.00000 / 0.00000 | -1.17 % [-3.24, +0.98], 2.11 pp | -0.03 % [-0.09, +0.03], 0.06 pp | delay yes, polls yes |
| `b10p043` | 30.140 / 96.42 | 30.696 / 96.30 | 0.00458 / 0.00458 | +1.84 % [-0.64, +4.31], 2.47 pp | -0.13 % [-0.39, +0.10], 0.25 pp | delay yes, polls yes |
| `t37r` | 18.343 / 165.47 | 18.288 / 165.05 | 0.00000 / 0.00000 | -0.30 % [-2.81, +2.38], 2.60 pp | -0.26 % [-0.85, +0.35], 0.60 pp | delay yes, polls yes |
| `f` | 17.460 / 180.97 | 17.068 / 181.07 | 0.00000 / 0.00000 | -2.24 % [-4.13, -0.38], 1.87 pp | +0.06 % [-0.41, +0.56], 0.49 pp | delay no, polls yes |

spec.md: an interval clear of zero cannot be attributed from this line alone to the code or to the testbed; it says only that the two versions' baselines differ by that much.
