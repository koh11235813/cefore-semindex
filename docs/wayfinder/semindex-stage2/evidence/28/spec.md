# evidence/28 spec: tune LiquidAI d1-2B with LoRA until it beats L_v2 and M_v2_full by a clear margin

Written 2026-12-04, before any adapter is trained and before any tuned-d1 number exists.
The user's request (2026-12-04): two tuners work at once, agy (`agy -p`, gemini-4-neon-medium) and the
main Claude session (workflows), taking turns on the one GPU; when data runs short, generate more by
running the replay again; stop when the tuned d1 is clearly better than the gemma and ML results.

## 1. Seed roles (ticket 13's split, the stricter of the two in evidence/27 README)

| seeds | role | who may read the outcome |
|---|---|---|
| 1-70 | training data: labels, DAgger rows, teacher rows, any re-run replay | both tuners |
| 71-80 | dev: every keep/revert decision and every model, epoch or prompt choice | both tuners |
| 81-100 | final: scored only for a finalist named in section 4, at most 3 finalists in the whole run | the main session only |
| 121-160 | never used: not for training, labels, selection, tuning, or scoring | nobody |

"More data" (the user's 回しなおす) means more replay runs on seeds 1-70 (more DAgger rounds, more
streams, more teacher rows). It never means a new seed range. The shared data loader
(`common/`) refuses any row whose seed is above 70, and the eval command refuses seeds above 100 and
121-160 (evidence/26 `check_allowed_seeds`, evidence/22 `port.check_seeds`).

## 2. The one measurement

- One eval command in `common/`, owned by the main session, used by both tuners unchanged. It is the
  evidence/27 `eval_d1.py` scoring path plus an `--adapter` argument. It must reproduce evidence/27's
  untuned rows byte for byte before it is used.
- Gain: ticket 12's form, as in evidence/26 `verify/gain.py` and evidence/27 `gain_d1.py`: per stream,
  the gain over the log-log line of the three fixed arms; the median over the 40 streams; bootstrap
  2000, rng 20261128. Paired differences are taken per stream, then the median.
- Dev reference rows on seeds 71-80 (400 runs each): the three fixed arms, F, M_v2_full, L_v2, and the
  untuned d1. They are generated once by the main session before the first attempt.

## 3. Attempts (both tuners)

- One hypothesis per attempt; the attempt is measured on dev (seeds 71-80) with the eval command.
- Kept if its dev gain is above the best kept dev gain so far, across both tuners. Otherwise reverted.
- One shared `decision.tsv` (outside the tree), one row per attempt: id, tuner, hypothesis, change,
  dev gain, delta, verdict, note.
- GPU: every GPU job on hpc-debian runs under `flock /tmp/ev28/gpu.lock`, so the two tuners take turns.
- Writes on hpc-debian only under `/tmp/ev28/<tuner>/`; `~/Development/semindex-learn` is read only.
  HF_HUB_OFFLINE=1; the Hugging Face token is never read.

## 4. Finalist and stop predicate

A finalist is an adapter whose dev paired difference against M_v2_full and against L_v2 both read
"seen" (interval clear of zero) with medians at least 3.80 points (ticket 12's smallest difference
the measurement can tell from noise). It is then scored once on seeds 81-100.

The run stops when a finalist on seeds 81-100 has
- paired difference against L_v2 of at least +3.80 points, interval clear of zero, and
- paired difference against M_v2_full of at least +3.80 points, interval clear of zero,
and at least 6 attempts have been logged. If 3 finalists fail, the run stops and reports.

L_v2 and M_v2_full were themselves chosen while looking at seeds 81-100 (evidence/26 README), so
their 81-100 numbers lean favourable; beating them there is the harder test, not the easier one.
