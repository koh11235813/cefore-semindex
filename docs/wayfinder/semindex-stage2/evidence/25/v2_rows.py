#!/usr/bin/env python3
"""The scoring's rows of the two retrained deciders, in the shape ../23/eval.csv has.

    python3 -B v2_rows.py v2_dry_m.csv v2_dry_l.csv > v2_rows.csv

predict.py's gate 5 and lpredict.py's check runs hold the held-out path to "the
scoring's own rows" of each decider, column by column.  For the two retrained deciders
those rows come from evidence/26's own harness, never from the scripts they check:

  seeds 81 to 100 x 40 streams  ../26/eval_m_v2_full.csv and ../26/eval_l_v2.csv, as
                                committed (reproduced row for row by ../26/verify/)
  seeds 1, 2 x streams 0, 1     v2_dry_m.csv and v2_dry_l.csv, written by the same harness
                                (../26/eval_harness.py's evaluate_decider for M,
                                ../26/eval_l_v2.py on the GPU for L); the commands are
                                in v2_rows.txt

evidence/26's csvs carry no ord_poll / ord_resched.  They are filled from sends and
reads: heldout.one_run refuses any row whose decider counters differ from the engine's
(sends == ord_poll, reads == ord_resched), and every one of the 4,020 counter-carrying
rows of ../23/eval.csv, ../23/eval_dry.csv, ../24/eval24.csv and ../24/eval24_dry.csv
has exactly that equality.  The weight
column is checked, not assumed: each row's score_ms must be its delay_ms plus the
weight times its polls, as the scoring computed it.  k is left empty because
evidence/26's rows do not record their worker count, and no check reads it.
"""
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.dirname(HERE)
WEIGHT = 104.29595912307323          # ../22/label.py WEIGHT, the scoring's ms per poll
COLUMNS = ("decider", "seed", "stream", "n4", "c4", "lat_ms", "censored_ms", "polls",
           "delay_ms", "score_ms", "score_dropped_ms", "weight_ms_per_poll", "reads",
           "sends", "ties", "n_short", "n_mid", "n_long", "ord_poll", "ord_resched", "k",
           "script_sha", "model_sha")


def sha_of(path):
    """sha256 of one file's bytes."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def combined(rels):
    """One digest over the named files, as heldout.combined joins them."""
    return hashlib.sha256("".join(sha_of(os.path.join(EVID, r)) for r in rels).encode()).hexdigest()


# Per decider: its name in the rows, the files that produced them, the digest of what
# it runs (the weight file for M; for L ../23/eval.py's model_sha, sha256 over the two
# adapter files' digests joined), and its committed rows of seeds 81 to 100.
DECIDERS = (
    ("M_v2_full", ("26/eval_harness.py", "26/m_v2_decider.py", "26/feat_v2.py"),
     sha_of(os.path.join(EVID, "26", "m_r1_full_128.npz")), "26/eval_m_v2_full.csv"),
    ("L_v2", ("26/eval_harness.py", "26/eval_l_v2.py", "23/decider.py", "23/prefill.py"),
     "5c1481bae4dc32e4c03076b53479837b8b4ca447f8ce8312befd73e1cda54c9f", "26/eval_l_v2.csv"),
)
DRY = {(1, 0), (1, 1), (2, 0), (2, 1)}
SEL = {(s, r) for s in range(81, 101) for r in range(40)}


def rows_of(path, name):
    """The rows of one evidence/26 csv for `name`, as {(seed, stream): row}."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["decider"] != name:
                raise SystemExit("%s: a row of %s, expected only %s" % (path, r["decider"], name))
            out[(int(r["seed"]), int(r["stream"]))] = r
    return out


def main(m_dry, l_dry):
    w = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for (name, code, model, sel), dry in zip(DECIDERS, (m_dry, l_dry)):
        parts = (("dry", rows_of(dry, name), DRY),
                 ("sel", rows_of(os.path.join(EVID, sel), name), SEL))
        script = combined(code)
        for label, rows, want in parts:
            if set(rows) != want:
                raise SystemExit("%s %s: keys %d, expected %d" % (name, label, len(rows), len(want)))
            for key in sorted(rows):
                r = rows[key]
                if repr(float(r["delay_ms"]) + WEIGHT * int(r["polls"])) != r["score_ms"]:
                    raise SystemExit("%s %r: score_ms is not delay_ms + %r x polls"
                                     % (name, key, WEIGHT))
                out = {c: r[c] for c in COLUMNS if c in r}
                out.update(weight_ms_per_poll=repr(WEIGHT), ord_poll=r["sends"],
                           ord_resched=r["reads"], k="", script_sha=script, model_sha=model)
                w.writerow(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
