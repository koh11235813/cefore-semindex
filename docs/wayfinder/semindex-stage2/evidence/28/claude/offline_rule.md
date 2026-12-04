# Offline fit check: reading rule (written 2026-12-04 17:03 JST, before any offline number exists)

Why: four of five non-collapsed d1 adapters (A1, A2, C2, C3) sit at +16.5..+18.1 dev gain whatever the
loss or data, while the A4a MLP reaches +25.97 from the same rows and the same loss. A 2.5 h train+dev
chain per question is too slow to find out why. This check scores deciders on fixed lookahead rows,
without running the replay.

## Sample S
Rows from /tmp/ev28/agy/data/r1_m.jsonl.gz and r1_f.jsonl.gz (seeds 1-70, streams 4-11). A4a, A3 and C3
never trained on streams 4-11 (to be confirmed for A3 by reading its loader). A5a trained on these rows,
so A5a is not a reference here. Fixed random sample, seed 20261204, 2000 rows from each file.

## Numbers per decider
- R: mean regret of the argmax arm, costs[argmax] - min(costs), in ms.
- arm shares of the argmax; agreement with A4a's argmax; std over rows of p(short), p(mid), p(long).
- References: R_A4a (A4a ensemble), R_const = the best single fixed arm on S, oracle 0.
- Headroom captured h(x) = (R_const - R_x) / (R_const - R_A4a).

## Reading (fixed now)
1. h(d1+C3) >= 0.75: d1 fits the function on states it was not trained on. The dev gap is then a
   closed-loop or eval-path problem (own-trajectory shift, batch/padding parity), not a fit failure.
2. h(d1+C3) <= 0.50: fit failure. Which kind is decided by agy's A6 (MLP on features parsed from the
   prompt text only): A6 dev gain within 2 points of A4a means the prompt carries the information and the
   failure is optimisation; A6 in the d1 cluster (<= +19) means the prompt lacks it and the next attempt
   changes the prompt.
3. Between 0.50 and 0.75: no reading; look at agreement and the p-std before choosing.

## Result (2026-12-04 17:45 JST; chain all.done 17:34)
The chain's JSON `h` and `R_const` fields are wrong (offline_score.py put the mean cost, not the mean regret, into
R_const; found by the check agent). Recomputed from sample.json and the rows.npz files:

| decider | R (ms) | h | agree with A4a | hit oracle-best | shares s/m/l | p std s/m/l |
|---|---|---|---|---|---|---|
| A4a | 242.9 | 1.00 | 1.000 | 0.439 | .47/.12/.41 | .27/.13/.27 |
| d1 base | 284.1 | 0.09 | 0.528 | 0.283 | .85/.09/.06 | .16/.11/.11 |
| d1+A3 | 255.0 | 0.73 | 0.810 | 0.423 | .59/.10/.30 | .27/.09/.26 |
| d1+C3 | 259.0 | 0.64 | 0.743 | 0.416 | .68/.01/.32 | .28/.04/.26 |
| d1+A1 | 253.7 | 0.76 | 0.781 | 0.430 | .49/.18/.34 | .20/.08/.23 |

R_const 288.2 (always short). Headroom R_const - R_A4a is only 45 ms with a paired SE of about 6 ms, and even A4a
hits the oracle-best arm on 44% of rows (median best-vs-second gap 130 ms against pass_std near 1000 ms): one-step
lookahead labels are mostly noise per row. Reading: C3 lands in band 3 (no reading). The adapters agree with A4a on
74-81% of held-out states; C3's p(mid) barely moves (std 0.04).

## Next check: C4 pilot, distil A4a into d1 (rule written before the pilot runs)
A4a's outputs are noise-free targets, so agreement with A4a on S (held-out streams 4-11) measures directly whether
d1 can represent A4a's decision function from the prompt. Pilot: start from A3, soft cross-entropy against A4a's
ensemble softmax on the streams 0-3 rows only, ~2000 steps, checkpoints scored on S at 1000 and 2000 steps.
- agreement >= 0.92 at 2000 steps: d1 can represent it; run the full distillation and the dev eval.
- agreement <= 0.85: d1 does not fit A4a quickly from this prompt; wait for A6 (information) before more GPU.
- between: extend the pilot once (another 2000 steps) and read again.

## C4p pilot result (2026-12-04 19:49 JST)
| checkpoint | val agree w/ teacher (seeds 15,21,40,60) | S agree w/ A4a | R on S | h | shares s/m/l | p std s/m/l |
|---|---|---|---|---|---|---|
| A3 (step 0) | 0.791 | 0.810 | 255.0 | 0.73 | .59/.10/.30 | .27/.09/.26 |
| step 1000 | 0.944 | 0.948 | 243.2 | 0.99 | .48/.12/.40 | .26/.12/.26 |
| step 2000 | 0.949 | 0.962 | 243.6 | 0.99 | .48/.11/.41 | .26/.12/.26 |

Reading: agreement >= 0.92, so d1 can represent A4a's decision function from the prompt. The stall was the noisy
per-row lookahead labels, not the prompt and not capacity. Next per the rule: dev eval of step2000 (launched 19:49),
then a full distillation run if dev confirms.

## C4p dev result and finalist 1 (2026-12-04 20:14 JST)
Dev (71-80): d1_C4p +26.32 [+20.84..+32.41]; vs M_v2_full +7.11 [+1.41..+13.02] (28 seen, 0 rev); vs L_v2 +7.74 [+2.63..+13.38]
(35 seen, 0 rev); vs A3 +5.96 [+0.62..+11.83]; vs A4a +0.91 [-1.85..+3.95]. Arm shares .501/.097/.402. One pre-planned checkpoint
(step2000), no selection on dev. Meets spec section 4 on dev, so C4p step2000 is named finalist 1 of at most 3, before any 81-100
number exists. Final scoring: run_final_C4p.sh (seeds 81-100 x streams 0-39, 800 runs), scored with evidence/27 gain_d1.py's form.

## Final (seeds 81-100, 800 runs), finalist 1 = C4p step2000 (2026-12-04 21:00 JST)
d1_C4p +26.42 [+21.54..+30.61] (40/40 seen); vs M_v2_full +6.58 [+2.65..+10.95] (32 seen, 0 rev); vs L_v2 +6.80 [+3.10..+10.63]
(36 seen, 0 rev). Mean score 31,386.4 ms (M_v2_full 32,694.6, L_v2 32,785.1). Arm shares .486/.105/.409.
Spec section 4 stop predicate met (both differences >= +3.80 with intervals clear of zero; 13 attempts logged). The run stops.
The queued C4 full run was stopped before its first training step.
