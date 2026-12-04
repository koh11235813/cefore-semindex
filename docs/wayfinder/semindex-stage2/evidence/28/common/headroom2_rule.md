# evidence/28 headroom 2: reading rule, written before the number exists (2026-12-04)

Why: four different training signals (A1 L_v2 recipe, A2 own-trajectory DAgger, C2 soft-target CE on lookahead
costs, and L_v2/M_v2_full themselves) all land at M_v2_full's level on dev (paired differences -0.8 to -1.8,
half-width 6-7 points). Before spending more GPU time, measure whether a policy that cannot see the future
disconnect schedule has any room above M_v2_full on this replay.

Measurement: headroom.md's one-step lookahead (F continuation, 4 passes), but every forked child replaces the
seed's disconnect schedule and record-creation times with those of a different seed drawn from 1-70
("schedule-blind"). Scored on dev seeds 71-80 x all 40 streams, ticket 12 gain form. Same-row comparison:
LA_F_J4 (schedule-aware) rerun on the same 40 streams, and M_v2_full's dev rows.

Reading rule (fixed now):
- schedule-blind minus M_v2_full reads "seen" and its median is >= +7 points -> room exists; keep tuning d1.
- median < +3.80, or the interval straddles zero -> no measurable room for a state-only policy here; stop
  tuning and report to the user (beating M_v2_full would need inputs M lacks, which changes the comparison).
- in between (seen but +3.80..+7) -> room is at most marginal; report and ask before more GPU attempts.
Caveat: the children still hold the full engine state (every node's holdings and timers), more than one pair
observes, so a high number does not promise d1 can reach it; a low number is strong evidence it cannot.

## Result (2026-12-04 14:10, read against the rule above, unchanged)

`claude/headroom2/gain_headroom2.txt` (dev 71-80 x 40 streams, 400 runs each):

| decider | gain median [interval] | vs M_v2_full |
|---|---|---|
| M_v2_full | +19.67 [+13.25..+25.71] | |
| LA_blind (one-step lookahead, future schedule swapped for a seed 1-70 donor's) | +20.72 [+14.62..+26.23] | +0.06 [-7.83..+8.11], 5/40 seen |
| LA_F_J4 (same lookahead, knows the seed's schedule) | +40.01 [+35.38..+43.53] | +19.99 [+14.23..+25.61], 40/40 seen |

LA_blind - LA_F_J4 = -19.01 [-25.31..-13.39]: all of the lookahead's room over M_v2_full came from knowing the
future schedule. Rule outcome: median < +3.80 and interval straddles zero -> no measurable room for a
state-only policy on this replay; stop tuning and report. The best d1 adapter (A3, +21.06 on dev) already sits
at LA_blind's level. Limits: the lookahead is one-step with an F continuation, so it is not a proof that no
state-only policy can do better; it is the strongest state-only reference measured here, and it uses more
state than one pair observes.

## Addendum (2026-12-04 14:20): the stop reading above is suspended

Minutes after the reading above, agy's premise test A4 (`../agy/A4.md`) reported that M_v2_full's own small MLP,
retrained on the same lookahead cost rows (149,426 rows, seeds 1-70) with an expected-cost + soft-KL loss, scores
+25.97 on dev, +6.69 [+0.84..+12.40] over M_v2_full. A learned state-only policy above LA_blind means LA_blind
was not a ceiling: a one-step lookahead with an F continuation under-estimates what a policy trained on many
futures' average cost can reach. If A4a survives independent verification (reproduction in a fresh process,
leakage audit, robustness of the paired difference), the rule's premise is wrong and tuning continues with
A4a's loss carried over to d1 (C3). The rule above is kept unedited as written before either number existed.
