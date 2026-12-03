"""The seven pass lines of spec.md for evidence/25, from perrun.csv here and the stored runs.

Writes results.csv (one row per reported quantity, `line,stage,metric,value,note`) and results.md
(the same numbers as prose and tables), and prints results.md on stdout, as evidence/20's ana.py
does. Every verdict word is the mechanical one spec.md defines; nothing here reads more into a
number than that.

The seven s12 stages, and which arm or rule each is:

    B3    `s12b3p695`    fixed 3.695 s, jitter 0.1
    B6    `s12b6p0`      fixed 6.0 s, jitter 0.1
    B10   `s12b10p043`   fixed 10.043 s, jitter 0.1
    T37r  `s12t37r`      rule, i_min 3.695, factor 2, i_max 10.043, reset
    F     `s12f`         the pinned F, i_min 3.695, factor 1.5, i_max 10.043, reset
    M     `s12m`         M_v2_full, the ensemble of five small neural nets (../26/)
    L     `s12l`         L_v2, gemma-4-E2B with a LoRA adapter (../26/), through lserver.py

One cell: p 0.2, workload w0, the s6 outage shape, seeds 121 to 160, 280 runs over seven stages.

WHICH FUNCTIONS THIS SCRIPT REUSES, AND WHY
  spec.md "Quantities" fixes the frontier, the gain and the bootstrap as predict.py's own
  (predict.py:499-511 here computes `gain`, which reads evidence/20's `vals` and `interp`;
  predict.py:541 draws the one index matrix with `default_rng(BOOT_SEED)`, `BOOT_SEED` and `BOOT_N`
  both predict.py's). This script imports both predict.py (this directory) and evidence/20's
  predict.py by path (`load_module` below), the same technique predict.py's own `main()` uses to
  reach evidence/20's predict.py (`P20 = HO.LBL.PR.P`: `heldout.py` plainly `import label as LBL`;
  `label.py` and evidence/21's predict.py each load the next file by path with `importlib.util`,
  two such loads deep, ending at evidence/20/predict.py). Loading that same file directly here
  gives a second, independent module object with identical code and behaviour, reached without
  running heldout.py's gates, M's pin check or the GPU-side modules, none of which this analysis
  needs. `gain`, `vals`, `interp`, `ci` and `word` are therefore called, not reimplemented: every
  gain and every interval in lines 3, 4, 5 and 7 below is the output of the same function
  `predict.py --report` used to print "Predicted values". Importing both modules needs only
  PYTHONPATH pointing at this worktree's `src`; evidence/20's predict.py additionally imports
  evidence/18's `bound` engine (for the prediction's own gates, which this script never calls) and
  `semindex.evalgen` (the worktree's own generator, which `bound.py` itself does not import), and
  the load pulls in several more modules of the package transitively. This script's own
  code imports none of them by name; `main()` checks at run time that every `semindex.*` module
  the two predict.py loads pulled in resolves under this worktree's `src` and prints the list, so
  that claim is a run-time check and not an assertion in this docstring. (evidence/20/predict.py's
  own top-level `assert os.path.realpath(G.__file__).startswith(_SRC)` already enforces this for
  its one import the moment `load_module` runs it; the check here is a second, independent
  confirmation covering every module that import pulled in, not only that one.)

  The per-run columns (`hn4`, `hlat4`, `hc4`, `n4`, `lat4`, `c4`, `polls_sent`) are evidence/09's and
  evidence/20's, carried here unchanged by perrun.py; this script computes no per-run score of its
  own, only the pooling (`vals`) and the frontier (`gain`) above.

Environment: STORE (default /home/lab_shared/semindex-eval, read-only: only meta.json is opened,
never a node's event log or its key material), RECDIR (default /home/lab_shared/t25rec-s12,
read-only). Needs no PYTHONPATH of its own beyond what importing the two predict.py files needs
(this worktree's `src`); this script's own code imports no semindex module by name (see the
paragraph above on what importing evidence/20's predict.py pulls in regardless). Also reads, all
read-only: checks/
here (arms.py and parity.py's own output, already run by checks.sh), predict_report.txt (the frozen
prediction), and RUN.txt here (an untracked draft, for the sweep's checkout line and the L server's
stop line only).
"""
import ast
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.normpath(os.path.join(HERE, *[os.pardir] * 5))
STORE = os.environ.get("STORE", "/home/lab_shared/semindex-eval")
RECDIR = os.environ.get("RECDIR", "/home/lab_shared/t25rec-s12")

P = 0.2
SEED_FIRST, SEED_LAST = 121, 160
SEEDS_WANTED = 40
WORKLOAD = "w0"
RUNS_WANTED = 280

# spec.md "Interval": the new generator seed (predict.py:112-113), one index matrix for every
# quantity below, lines 3, 4, 5 and 7 included.
BOOT_SEED = 20261128
BOOT_N = 2000

BAND = 0.06                 # spec.md pass line 5, predict.py's BAND
H_THRESHOLD = 5.37          # spec.md "Thresholds": the larger of the two single-gain widths
                             # evidence/20 measured on the testbed (../20/README.md:102)
HD_THRESHOLD = 3.80         # spec.md "Thresholds": evidence/20's F-minus-T37r half width
# spec.md pass line 1, "Each unanswered resolution is classified": d = ts_ms - asked_ms, integers.
# d <= 1125 ms: "the run ended"; d >= 1126 ms: "the server did not answer".
UNANSWERED_RUN_ENDED_MAX_MS = 1125

ARM_STAGES = ("s12b3p695", "s12b6p0", "s12b10p043")
RULE_STAGES = ("s12t37r", "s12f", "s12m", "s12l")
RULE_LABEL = {"s12t37r": "T37r", "s12f": "F", "s12m": "M", "s12l": "L"}
ALL_STAGES = list(ARM_STAGES) + list(RULE_STAGES)
DECIDER_STAGES = ("s12m", "s12l")
# The five baseline stages pass line 7 re-measures, and the s10 stage each one is paired against.
BASELINE_STAGES = ("s12b3p695", "s12b6p0", "s12b10p043", "s12t37r", "s12f")
S10_OF = {"s12b3p695": "s10b3p695", "s12b6p0": "s10b6p0", "s12b10p043": "s10b10p043",
          "s12t37r": "s10t37r", "s12f": "s10f"}
BASELINE_SHORT = {"s12b3p695": "b3p695", "s12b6p0": "b6p0", "s12b10p043": "b10p043",
                  "s12t37r": "t37r", "s12f": "f"}

# The two scorings of spec.md's "Quantities": headline is the one every verdict is read from, the
# all-record value stands beside it so a run where the two scorings part is visible (spec.md says
# they are "one number" under w0; whether they are is measured below and not assumed).
SCORINGS = (("headline", ("hn4", "hc4", "hlat4", "polls_sent")),
            ("all records", ("n4", "c4", "lat4", "polls_sent")))

# ---- evidence/20's own testbed values, restated in the same tables (spec.md pass lines 3, 7) -----
# gain %, 95 % interval lo, hi, half width pp, word (../20/README.md:47-48, spec.md lines 351-352).
EV20_GAIN = {
    "s12t37r": (+7.18, +1.77, +12.51, 5.37, "seen"),
    "s12f": (+4.90, +0.55, +9.21, 4.33, "seen"),
}
# delay s, polls per run at d009cfb (../20/README.md:58-62, spec.md lines 446-450).
EV20_BASELINE = {
    "s12b3p695": (13.783, 256.48), "s12b6p0": (20.335, 159.82), "s12b10p043": (30.140, 96.42),
    "s12t37r": (18.343, 165.47), "s12f": (17.460, 180.97),
}

# ---- "Predicted values", copied from predict_report.txt and checked against it at run time -------
# stage -> (delay s median, band lo, band hi, polls median, band lo, band hi, censored share median).
PRED_STAGE = {
    "s12b3p695": (13.578, 12.763, 14.392, 256.45, 241.06, 271.84, 0.000),
    "s12b6p0": (19.763, 18.577, 20.949, 159.53, 149.95, 169.10, 0.000),
    "s12b10p043": (29.575, 27.801, 31.350, 96.00, 90.24, 101.76, 0.003),
    "s12t37r": (18.231, 17.137, 19.325, 165.88, 155.92, 175.83, 0.000),
    "s12f": (16.639, 15.641, 17.638, 180.85, 170.00, 191.70, 0.000),
    "s12m": (17.815, 16.746, 18.884, 137.35, 129.11, 145.59, 0.001),
    "s12l": (17.434, 16.388, 18.480, 141.00, 132.54, 149.46, 0.001),
}
# rule -> (gain %, lo, hi, half width pp, seen, not seen, reversed, no line, predicted word,
# streams the predicted word is taken from, dropped resamples, resamples drawn).
PRED_GAIN = {
    "s12t37r": (+4.31, -0.46, +9.29, 4.89, 16, 24, 0, 0, "not-seen", 40, 0, 80000),
    "s12f": (+7.30, +2.88, +11.12, 4.30, 34, 6, 0, 0, "seen", 40, 0, 80000),
    "s12m": (+19.78, +16.07, +23.52, 3.64, 40, 0, 0, 0, "seen", 40, 0, 80000),
    "s12l": (+19.99, +16.23, +23.44, 3.62, 40, 0, 0, 0, "seen", 40, 0, 80000),
}
# M minus L: pp, lo, hi, half width pp, seen, not seen, reversed, no line, predicted word, streams,
# dropped resamples, resamples drawn.
PRED_ML = (+0.18, -3.07, +3.34, 3.40, 1, 39, 0, 0, "not-seen", 40, 0, 80000)


def load_module(name, path):
    """Import `path` as module `name` by file location, the technique label.py's own chain uses.

    Not a plain `import`, because the module is not on `sys.path` under its own package name: it
    is reached by path the same way `predict.py`'s own `main()` reaches evidence/20's predict.py
    (`P20 = HO.LBL.PR.P`, three importlib-by-path loads deep). Loading it directly here, once, gets
    the identical function objects without walking that whole chain or running any of its gates.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def advance_rule_walk(i_min_s, factor, i_max_s):
    """Every value a rule's interval can stand at, by `engine._advance_rule_interval`'s arithmetic.

    Mirrors evidence/20/ana.py's `rule_interval_set` (ana.py:326-342): the walk is `i_min_s`, then
    `min(interval * factor, i_max_s)` repeated until it stops moving, which is the only way the
    engine ever changes a rule's interval. Doing the multiplication here rather than writing the
    products down is what makes F's second value the IEEE double `_advance_rule_interval` actually
    produces, 5.5424999999999995, which no rounded literal equals.
    """
    seen = [float(i_min_s)]
    while True:
        nxt = min(seen[-1] * float(factor), float(i_max_s))
        if nxt in seen:
            return tuple(seen)
        seen.append(nxt)


# The allowed `interval_s` set of every stage (spec.md pass line 2's table). The three fixed arms
# and the two decider stages are literal, since spec.md restricts the decider stages to exactly
# 3.695, 6.0 and 10.043; T37r's and F's are the rule walk, F's computed and not retyped.
ALLOWED_INTERVALS = {
    "s12b3p695": (3.695,), "s12b6p0": (6.0,), "s12b10p043": (10.043,),
    "s12t37r": advance_rule_walk(3.695, 2, 10.043),
    "s12f": advance_rule_walk(3.695, 1.5, 10.043),
    "s12m": (3.695, 6.0, 10.043), "s12l": (3.695, 6.0, 10.043),
}


# ---------------------------------------------------------------------------
# predict_report.txt: the frozen prediction, checked at run time
# ---------------------------------------------------------------------------
def check_prediction(path):
    """Stop unless every predicted constant above equals the digits predict_report.txt prints.

    As evidence/20/ana.py's `check_prediction`: the constants are retyped from a frozen file, and a
    retyped number can drift from the file it came from without anything failing, so the file is
    parsed here and compared field by field before any measured number is computed. Returns the
    list of matched fields, so results.md can say how many were checked.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    got, matched = {}, []
    stage_re = re.compile(
        r"^\s+(s12\w+)\s*\|\s*([\d.]+)\s*\[\s*([\d.]+)\s*\.\.\s*([\d.]+)\]\s*[\d.]+\s*\.\.\s*"
        r"[\d.]+\s*\|\s*([\d.]+)\s*\[\s*([\d.]+)\s*\.\.\s*([\d.]+)\]\s*[\d.]+\s*\.\.\s*[\d.]+\s*"
        r"\|\s*([\d.]+)\s", re.M)
    for m in stage_re.finditer(text):
        got[("stage", m.group(1))] = tuple(float(x) for x in m.groups()[1:])
    gain_re = re.compile(
        r"^\s+(s12t37r|s12f|s12m|s12l|M minus L)\s+([+-][\d.]+)\s*(?:%|pp)\s*\["
        r"\s*([+-][\d.]+)\s*\.\.\s*([+-][\d.]+)\]\s*([\d.]+)\s*pp\s*\|\s*(\d+)\s*/\s*(\d+)\s*/"
        r"\s*(\d+)\s*/\s*(\d+)\s*\|\s*(\S+)\s*\((\d+)\s*streams\)\s*\|\s*(\d+)\s*of\s*(\d+)", re.M)
    for m in gain_re.finditer(text):
        g = m.groups()
        got[("gain", g[0])] = (float(g[1]), float(g[2]), float(g[3]), float(g[4]),
                               int(g[5]), int(g[6]), int(g[7]), int(g[8]), g[9],
                               int(g[10]), int(g[11]), int(g[12]))
    want = {("stage", s): v for s, v in PRED_STAGE.items()}
    want.update({("gain", s): v for s, v in PRED_GAIN.items()})
    want[("gain", "M minus L")] = PRED_ML
    bad = []
    for key, expect in sorted(want.items()):
        if key not in got:
            bad.append(f"{key[0]} {key[1]}: no such row found in {os.path.basename(path)}")
            continue
        if got[key] != expect:
            bad.append(f"{key[0]} {key[1]}: ana.py carries {expect}, {os.path.basename(path)} "
                       f"prints {got[key]}")
        else:
            matched.append((f"{key[0]} {key[1]}", expect))
    if bad:
        raise SystemExit("the predicted constants in ana.py no longer match predict_report.txt:\n  "
                         + "\n  ".join(bad))
    return matched


def check_s10_baselines(s10_rows):
    """Stop unless the s10 stages' own pooled headline values equal the restated testbed numbers.

    spec.md's pass line 7 table carries evidence/20's measured values as literals (EV20_BASELINE,
    EV20_GAIN above); this computes those same numbers afresh from ../20/perrun.csv with this
    script's own pooling and stops if they have drifted, exactly as `check_prediction` guards the
    held-out prediction. A mismatch here would mean this script's `mats_for`/pooling is not
    evidence/20's own definition, which pass line 7's ratio would then be computed on top of
    silently.
    """
    seeds = list(range(SEED_FIRST, SEED_LAST + 1))
    bad = []
    for s12_stage, (delay_want, polls_want) in EV20_BASELINE.items():
        s10_stage = S10_OF[s12_stage]
        m = mats_for(s10_rows, seeds, s10_stage, SCORINGS[0][1])
        delay_ms, polls, _c = P20.vals(m)
        # `round()` on a numpy float64 uses numpy's own (less exact) rounding, which can read a
        # value such as 165.47499999999999... as 165.48 where Python's own round() on the plain
        # float correctly reads it as 165.47 (decimal.Decimal confirms the stored double is below
        # the halfway point); casting to `float` first is what makes this comparison exact.
        delay_got, polls_got = round(float(delay_ms) / 1000.0, 3), round(float(polls), 2)
        if (delay_got, polls_got) != (delay_want, polls_want):
            bad.append(f"{s10_stage}: ana.py computes {(delay_got, polls_got)}, "
                       f"EV20_BASELINE carries {(delay_want, polls_want)}")
    # The two point gains spec.md's table publishes (lines 351-352), recomputed the same way
    # (relabelled under the s12 names `gain` expects, since `gain`'s ARM_STAGES global is fixed to
    # the s12 names; this feeds it s10 data under those labels purely so it can be called unchanged).
    relabelled = {"s12b3p695": mats_for(s10_rows, seeds, "s10b3p695", SCORINGS[0][1]),
                  "s12b6p0": mats_for(s10_rows, seeds, "s10b6p0", SCORINGS[0][1]),
                  "s12b10p043": mats_for(s10_rows, seeds, "s10b10p043", SCORINGS[0][1]),
                  "s12t37r": mats_for(s10_rows, seeds, "s10t37r", SCORINGS[0][1]),
                  "s12f": mats_for(s10_rows, seeds, "s10f", SCORINGS[0][1])}
    for rule in ("s12t37r", "s12f"):
        got = round(float(100 * P25.gain(relabelled, rule)), 2)
        want = EV20_GAIN[rule][0]
        if got != want:
            bad.append(f"{rule} point gain: ana.py computes {got:+.2f} %, "
                       f"EV20_GAIN carries {want:+.2f} %")
    if bad:
        raise SystemExit("ana.py's s10 baseline constants no longer match a fresh computation "
                         "from ../20/perrun.csv:\n  " + "\n  ".join(bad))


# ---------------------------------------------------------------------------
# perrun.csv, meta.json
# ---------------------------------------------------------------------------
def load_perrun(path):
    """{(stage, seed): row} for the p 0.2 rows of a perrun.csv, numeric columns as floats."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if float(r["p"]) != P:
                continue
            d = {k: (v if k in ("stage", "workload") else float(v)) for k, v in r.items()}
            out[(r["stage"], int(float(d["seed"])))] = d
    return out


def read_meta(stage, seed):
    """(valid, flags, workload, semindex commit, dirty flag) of one run, from its own meta.json.

    One read serves every per-run check pass line 1 makes: validity (`valid`, `flags`), the
    workload the run actually carries (so a row that drifted off `w0` is visible rather than
    silently pooled with the rest), and the commit it was made with (so a run from a dirty tree,
    or a seed where the checkout moved mid-sweep, is visible too). Read from STORE only.
    """
    with open(os.path.join(STORE, stage, f"p{P}", str(seed), "meta.json")) as f:
        m = json.load(f)
    v = m["validity"]
    return (bool(v["valid"]), list(v["flags"]), m["workload"],
            m["semindex_git_commit"], bool(m["semindex_git_dirty"]))


def mats_for(rows, seeds, stage, cols):
    """(len(seeds), 4) array in seed order, columns (n4, c4, lat_ms, polls) -- predict.py's order.

    `cols` names which four perrun.csv columns to read in that order (headline or all-record); the
    array this returns is exactly the shape `predict.py`'s `matrices()` builds for one stream, so
    `P25.gain` and `P20.vals` take it unchanged.
    """
    return np.array([[rows[(stage, s)][c] for c in cols] for s in seeds], float)


# 2026-12-03 review fix: predict.py's `word` returns the token `not-seen` (and predict_report.txt
# prints it, so PRED_GAIN/PRED_ML keep that token for `check_prediction`), while spec.md's "Words"
# spells the reading "not seen", as ../20/results.md printed it. Every word written to results.md
# or results.csv goes through this map; comparisons against "reversed" and "no line" are untouched.
SPEC_WORD = {"not-seen": "not seen"}


def spec_word(word):
    """`word` in spec.md's own spelling ("not seen" for predict.py's `not-seen`), else unchanged."""
    return SPEC_WORD.get(word, word)


def fmt(x, nd=3):
    """`x` to `nd` decimals, or a dash for `None` or NaN (a quantity a resample left undefined)."""
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def pct(x, nd=2):
    """`x` (a fraction) as a signed percentage to `nd` decimals, or a dash as `fmt` does."""
    return "-" if x is None or x != x else f"{100 * x:+.{nd}f}"


def signed(x, nd=2):
    """`x` with an explicit sign to `nd` decimals, or a dash as `fmt` does."""
    return "-" if x is None or x != x else f"{x:+.{nd}f}"


# ---------------------------------------------------------------------------
# checks/ (arms.py and parity.py's own output), lclient.json, RUN.txt
# ---------------------------------------------------------------------------
def read_index_tsv(path):
    """List of {tool, stage, seed, rc, last_line} from checks/index.tsv, as checks.sh wrote it."""
    out = []
    with open(path) as f:
        for line in f:
            tool, stage, seed, rc, last = line.rstrip("\n").split("\t", 4)
            out.append(dict(tool=tool, stage=stage, seed=int(seed), rc=int(rc), last=last))
    return out


def read_arms_counts(path):
    """(Counter of interval_s -> count, whether returned values were checked) from one arms.py log.

    Sums `interval_s=X count=Y` over both `kind=state_poll` and `kind=state_poll_reschedule` lines:
    spec.md pass line 2 reads "the decided value, on both send rows and reschedule rows", so a
    value is "seen" here if either kind carries it. The last line names whether the recorder made
    the returned-value half readable (`ARMS PASS (arms and returned values)`) or not
    (`... NOT CHECKED`), which is spec.md's own distinction between the 80 decider runs and the 200
    baseline runs.
    """
    hist = Counter()
    with open(path) as f:
        text = f.read()
    # 2026-12-03 review fix: `[\d.]+` skipped a value such as `nan` or `1e-05` entirely, so it
    # could never reach the allowed-set comparison; `\S+` read through `float()` makes such a value
    # a member of the histogram, where the subset test then reads "no" for it.
    for m in re.finditer(r"interval_s=(\S+) count=(\d+)", text):
        hist[float(m.group(1))] += int(m.group(2))
    checked = "arms and returned values" in text.splitlines()[-1]
    return hist, checked


def read_parity_decider_counts(path):
    """[(node, decider_counts dict)] of one parity.py log, decider_counts dicts as printed.

    `decider_counts={...}` is a Python dict literal parity.py prints with `print(...)` of the dict
    object itself (seen in the files as e.g. `applied: 19, ...`); `ast.literal_eval` reads it back
    without `eval`'s arbitrary-code risk. Each dict carries `unanswered_asked`, a list of
    `{neighbor, poll_epoch_ms, asked_ms}` (`engine.py` `decider_unanswered`, agent.py:1334-1351),
    and the row's own `ts_ms`, the stop instant pass line 1's `d = ts_ms - asked_ms` is read against.
    """
    out = []
    with open(path) as f:
        text = f.read()
    for m in re.finditer(r"node=(h\d+) decider_counts=(\{.*\})\n", text):
        out.append((m.group(1), ast.literal_eval(m.group(2))))
    # 2026-12-03 review fix: a parity file short of a node would silently lower every summed count;
    # every decider run has five agents, so anything else stops the script.
    if sorted(nd for nd, _dc in out) != [f"h{i}" for i in range(5)]:
        raise SystemExit(f"{path}: expected decider_counts for h0..h4, found "
                         f"{sorted(nd for nd, _dc in out)}")
    return out


def read_parity_excused(last_line):
    """(excused, overlap, unanswered) from parity.py's last line, its own caveat classification.

    spec.md pass line 1: "A mismatch `parity.py` classifies as an `overlap` or `unanswered` caveat is
    a caveat and is reported with its count". These are parity.py's own classification, distinct
    from the agent-side `decider_counts` `overlap`/`unanswered` columns, so they are read from
    parity's verdict line and not derived from those columns. A last line without the field stops
    the script rather than being read as zero.
    """
    m = re.search(r"excused_decisions=(\d+) \(overlap=(\d+) unanswered=(\d+)\)", last_line)
    if not m:
        raise SystemExit(f"parity last line carries no excused_decisions field: {last_line!r}")
    return tuple(int(x) for x in m.groups())


def read_lclient(path):
    """ldecider.py's `LClient.counters` dict, written at close (ldecider.py:369-372)."""
    with open(path) as f:
        return json.load(f)


def read_served(run_txt_path):
    """L server's `served` count from RUN.txt's stop line (read-only; RUN.txt is an untracked draft)."""
    with open(run_txt_path) as f:
        text = f.read()
    m = re.search(r'\{"ev":\s*"stop".*?"served":\s*(\d+)', text)
    if not m:
        raise SystemExit(f"{run_txt_path}: no L server stop line found")
    return int(m.group(1))


def git_grep(pattern, pathspec):
    """`git grep -nE PATTERN` at commit be732f9, under `pathspec` -- the commit the prediction ran from.

    spec.md pass line 6: "a listing of every call of `arm_held_out`, every construction of
    `HeldOutEngine` and every construction of evidence/18's unguarded base engine (`B.Engine`,
    `bound.sim`) under `evidence/`, taken at the commit the prediction ran from." be732f9 is that
    commit (spec.md's own history: it is commit (1) of the order, the one the user's superseding
    paragraph was written into; `PREDICT_RUN.md` records the prediction as run after it). Run
    against the commit, not the working tree, so a later edit cannot move what this line reports.
    `-E` (extended regex, GNU grep's `\\b` included) is what lets `pattern` use alternation and
    word boundaries without the backslash-heavy basic-regex spelling.
    """
    out = subprocess.run(
        ["git", "-C", WT, "grep", "-nE", pattern, "be732f9", "--", pathspec],
        capture_output=True, text=True)
    if out.returncode not in (0, 1):   # 1 is "no match", not an error
        raise SystemExit(f"git grep {pattern!r} failed: {out.stderr}")
    hits = []
    for line in out.stdout.splitlines():
        # "be732f9:path:lineno:text"
        _commit, rest = line.split(":", 1)
        path, lineno, text = rest.split(":", 2)
        hits.append((path, int(lineno), text))
    return hits


# ---------------------------------------------------------------------------
# The bootstrap: predict.py's gain/vals/interp/ci/word, called on the measured arrays
# ---------------------------------------------------------------------------
def gain_ci(mats, parts, idx, n_seeds):
    """(point, lo, hi, half width pp, word, dropped) of a gain or of M minus L, over `idx`.

    `parts` is a 1-tuple (one rule's gain) or the 2-tuple `("s12m", "s12l")` (M minus L, in that
    order -- predict.py:543-544 fixes the sign as M's gain minus L's). Mirrors predict.py's
    `print_gains` (predict.py:532, its loop :541-560) one resample at a time, but calls `P25.gain` and
    `P20.ci`/`P20.word` themselves rather than predict.py's own printing wrapper, since this script
    has one stream (the measurement) and not 40: `P20.ci`'s half width is already half the
    distance between its own two ends, which is what spec.md's "Half width" asks for from one
    experiment, with no stream-median step needed.
    """
    point = [P25.gain(mats, p) for p in parts]
    pv = None if any(x is None for x in point) else (
        point[0] if len(point) == 1 else point[0] - point[1])
    boot, dropped = [], 0
    for row in idx:
        g = [P25.gain(mats, p, row) for p in parts]
        if any(x is None for x in g):
            dropped += 1
            continue
        boot.append(g[0] if len(g) == 1 else g[0] - g[1])
    if n_seeds < SEEDS_WANTED:
        return pv, float("nan"), float("nan"), float("nan"), f"incomplete ({n_seeds} of {SEEDS_WANTED} seeds)", dropped
    if pv is None or not boot:
        return pv, float("nan"), float("nan"), float("nan"), "no line", dropped
    lo, hi, hw = P20.ci(boot)
    return pv, lo / 100.0, hi / 100.0, hw, P20.word(lo, hi), dropped


def ratio_ci(arr12, arr10, idx):
    """((delay point, lo, hi, hw), (polls point, lo, hi, hw)) of s12/s10 - 1, no resample dropped.

    Mirrors evidence/20's `boot_ratios` (predict.py:428-440 there): a ratio needs no frontier, so
    unlike `gain_ci` nothing is ever left out of it. Pooling is `P20.vals`, the same function
    `gain_ci` reads through `P25.gain`.
    """
    def one(arr, row=None):
        """(pooled delay ms, pooled polls per run) of `arr`, or of its resample `row`."""
        m = arr if row is None else arr[row]
        d, pol, _c = P20.vals(m)
        return d, pol

    d12, p12 = one(arr12)
    d10, p10 = one(arr10)
    pt_d, pt_p = d12 / d10 - 1, p12 / p10 - 1
    bd, bp = [], []
    for row in idx:
        d12r, p12r = one(arr12, row)
        d10r, p10r = one(arr10, row)
        bd.append(d12r / d10r - 1)
        bp.append(p12r / p10r - 1)
    lo_d, hi_d = np.percentile(bd, [2.5, 97.5])
    lo_p, hi_p = np.percentile(bp, [2.5, 97.5])
    return ((pt_d, lo_d, hi_d, (hi_d - lo_d) / 2), (pt_p, lo_p, hi_p, (hi_p - lo_p) / 2))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    """Run every pass line in order and write results.csv and results.md (also printed on stdout).

    Imports both predict.py modules first (see the module docstring), checks the predicted
    constants and evidence/20's own restated constants against their frozen sources, then works
    through lines 1 to 7 in spec.md's own order, appending to the two accumulators `out`
    (results.csv rows) and `L` (results.md lines) that every section below shares.
    """
    global P20, P25
    P20 = load_module("ana_predict20", os.path.join(HERE, os.pardir, "20", "predict.py"))
    P25 = load_module("ana_predict25", os.path.join(HERE, "predict.py"))
    P25.P20 = P20
    assert tuple(P25.ARM_STAGES) == ARM_STAGES, (P25.ARM_STAGES, ARM_STAGES)
    assert tuple(P25.RULE_STAGES) == RULE_STAGES, (P25.RULE_STAGES, RULE_STAGES)
    assert P25.BOOT_SEED == BOOT_SEED and P25.BOOT_N == BOOT_N, (P25.BOOT_SEED, P25.BOOT_N)
    # Every semindex module either import pulled in (evidence/20's predict.py imports both
    # evidence/18's bound.py and semindex.evalgen directly, and the load pulls in more) must be
    # this worktree's own copy. evidence/20/predict.py's own top-level assert already enforces
    # this for evalgen the moment the line above runs it; this is a second, independent check
    # covering every module that import pulled in, not only that one, and nothing this script
    # itself computes (`check_s10_baselines` included) calls any of them -- they are a side effect
    # of loading the file, not a dependency of this script's own arithmetic.
    semindex_modules = sorted(m for m in sys.modules if m.startswith("semindex"))
    stray = [m for m in semindex_modules
             if not os.path.realpath(sys.modules[m].__file__ or "").startswith(
                 os.path.realpath(os.path.join(WT, "src")) + os.sep)]
    if stray:
        raise SystemExit(f"semindex module(s) resolved outside {WT}/src: {stray}")

    matched = check_prediction(os.path.join(HERE, "predict_report.txt"))
    rows = load_perrun(os.path.join(HERE, "perrun.csv"))
    s10_rows = load_perrun(os.path.join(HERE, os.pardir, "20", "perrun.csv"))
    check_s10_baselines(s10_rows)

    out = []   # results.csv rows
    L = []     # results.md lines

    def rec(line, stage, metric, value, note=""):
        """Append one results.csv row: which pass line read this, which stage, what and why."""
        out.append(dict(line=line, stage=stage, metric=metric, value=value, note=note))

    all_stop_notes = []   # collected across lines 3, 4, 5; prepended once, at the very end

    L += ["# evidence/25 results", "",
          "Computed by ana.py from perrun.csv here, the frozen predict_report.txt, the checks/ "
          "output of arms.py and parity.py (already run by checks.sh), the stored runs' "
          "meta.json, the decider record directories' lclient.json files, and RUN.txt's L server "
          "stop line. The pass lines, the bands, the predictions and the verdict words are "
          "spec.md's; the gain, the frontier and the bootstrap are predict.py's own functions, "
          "imported and called, not reimplemented (see the module docstring). The verdicts of "
          "lines 1, 3, 4 and 5 and the line 7 table name the number of seeds they used (line 2 "
          "names runs read per stage; line 6 reads no run), and a line computed on fewer than "
          f"{SEEDS_WANTED} seeds gets the word `incomplete` in place of its verdict. Verdict words "
          "are spec.md's spelling (\"not seen\"; predict.py's own token is `not-seen`).", "",
          "One cell: p 0.2, workload w0, the s6 outage shape, seeds "
          f"{SEED_FIRST} to {SEED_LAST}, {RUNS_WANTED} runs over seven stages.", "",
          "| stage | arm or rule | setting |", "|---|---|---|",
          "| `s12b3p695` | B3 | fixed 3.695 s, jitter 0.1 |",
          "| `s12b6p0` | B6 | fixed 6.0 s, jitter 0.1 |",
          "| `s12b10p043` | B10 | fixed 10.043 s, jitter 0.1 |",
          "| `s12t37r` | T37r | rule, i_min 3.695, factor 2, i_max 10.043, reset |",
          "| `s12f` | F | the pinned F, i_min 3.695, factor 1.5, i_max 10.043, reset |",
          "| `s12m` | M | M_v2_full, through mdecider.py |",
          "| `s12l` | L | L_v2, through ldecider.py and lserver.py on hpc-debian |", "",
          f"The predicted constants carried in ana.py were checked against predict_report.txt at "
          f"run time: {len(matched)} rows of predicted numbers, every one equal to the digits that "
          "file prints. The five baseline stages' ticket 07 constants (EV20_BASELINE, EV20_GAIN) "
          "were independently recomputed from ../20/perrun.csv with this script's own pooling and "
          "matched before any line below was computed. A mismatch in either check stops the "
          "script.", "",
          "`semindex` modules importing evidence/20's predict.py pulled in (none by this script's "
          "own code; see the module docstring), each checked to resolve under this worktree's own "
          "`src`: " + ", ".join(semindex_modules) + ".", ""]
    rec(0, "", "predict_report_rows_checked", len(matched))
    rec(0, "", "semindex_modules_pulled_in", ";".join(semindex_modules))

    # =============================================================================================
    # Line 1: all 280 runs DONE and valid, and the decider's own counts
    # =============================================================================================
    L += ["## Line 1: all 280 runs DONE and valid, and the decider's own counts", ""]

    # ---- Everything "Defects" needs, computed first and printed before any other conclusion -----
    # (spec.md, `seam.md` 13.3): checks/index.tsv for an arms.py/parity.py FAIL, and every decider
    # run's own `decider_counts` for `orphan` > 0. The decider parse also fills the three
    # structures the later "Decider counts", "unanswered" and "1 % note" sections only format:
    # nothing here is parsed twice.
    idx_rows = read_index_tsv(os.path.join(HERE, "checks", "index.tsv"))
    by_tool_stage = {}
    for r in idx_rows:
        by_tool_stage.setdefault((r["tool"], r["stage"]), []).append(r)
    any_fail = [r for rs in by_tool_stage.values() for r in rs
                if "FAIL" in r["last"] or r["rc"] != 0]
    # 2026-12-03 review fix: a FAIL scan alone let a check that is missing from index.tsv, listed
    # twice, or ended without its PASS line (a truncated log) read as "no defect" and line 1 as
    # "pass". Every expected (tool, stage, seed) must appear exactly once with rc 0 and a last line
    # starting with the tool's own PASS word; anything else is an unread check. It is not a FAIL
    # (nothing says the run is wrong), but nothing says it is right either, so its stage is held
    # exactly as a defect holds it.
    all_seeds = range(SEED_FIRST, SEED_LAST + 1)
    expected_checks = ([("arms", st, sd) for st in ALL_STAGES for sd in all_seeds]
                       + [("parity", st, sd) for st in DECIDER_STAGES for sd in all_seeds])
    idx_by_key = {}
    for r in idx_rows:
        idx_by_key.setdefault((r["tool"], r["stage"], r["seed"]), []).append(r)
    unread_checks = []   # (tool, stage, seed, why)
    for key in expected_checks:
        rs = idx_by_key.get(key, [])
        if not rs:
            unread_checks.append(key + ("no line in checks/index.tsv",))
        elif len(rs) > 1:
            unread_checks.append(key + (f"{len(rs)} lines in checks/index.tsv",))
        elif not (rs[0]["rc"] != 0 or "FAIL" in rs[0]["last"]) and not rs[0]["last"].startswith(
                f"{key[0].upper()} PASS"):
            unread_checks.append(key + (f"last line is not a PASS line: {rs[0]['last']!r}",))
    for key in sorted(set(idx_by_key) - set(expected_checks)):
        unread_checks.append(key + ("not an expected (tool, stage, seed)",))

    DC_FIELDS = ("applied", "clamped_by_wait", "deferred", "late", "orphan", "overlap", "unanswered")
    decider_rows_by_run = {}   # (stage, seed) -> summed dict over its 5 nodes
    decider_stage_total = {}  # stage -> summed dict over all 40 runs
    unanswered_entries = []    # (stage, seed, node, neighbor, poll_epoch_ms, asked_ms, d)
    orphan_hits = []
    for stage in DECIDER_STAGES:
        stage_total = dict.fromkeys(DC_FIELDS, 0)
        for seed in range(SEED_FIRST, SEED_LAST + 1):
            path = os.path.join(HERE, "checks", "parity", f"{stage}_{seed}.txt")
            run_total = dict.fromkeys(DC_FIELDS, 0)
            for node, dc in read_parity_decider_counts(path):
                for k in DC_FIELDS:
                    run_total[k] += dc[k]
                    stage_total[k] += dc[k]
                for u in dc["unanswered_asked"]:
                    d = dc["ts_ms"] - u["asked_ms"]
                    unanswered_entries.append((stage, seed, node, u["neighbor"],
                                               u["poll_epoch_ms"], u["asked_ms"], d))
                if dc["orphan"] > 0:
                    orphan_hits.append((stage, seed, node, dc["orphan"]))
            decider_rows_by_run[(stage, seed)] = run_total
        decider_stage_total[stage] = stage_total

    # 2026-12-03 review fix: defects were printed as bare Python tuples; each now carries its
    # field names, so the line a reader sees first says what each number is.
    defects = [f"`orphan` = {orphan} in `{stage}` seed {seed} node {node}"
               for stage, seed, node, orphan in orphan_hits]
    stages_held = set()
    for r in any_fail:
        defects.append(f"{r['tool']}.py on `{r['stage']}` seed {r['seed']}: rc={r['rc']}, last line "
                       f"`{r['last']}`")
        stages_held.add(r["stage"])
    for stage, seed, node, orphan in orphan_hits:
        stages_held.add(stage)
    unread_notes = [f"{tool}.py on `{stage}` seed {seed}: {why}"
                    for tool, stage, seed, why in unread_checks]
    for _tool, stage, _seed, _why in unread_checks:
        if stage in ALL_STAGES:
            stages_held.add(stage)
    L += ["### Defects (reported first, before any other conclusion -- spec.md, `seam.md` 13.3)",
          "", "`orphan` above 0 in any decider run's `decider_counts`, or a FAIL (or a non-zero "
          "return code) in checks/index.tsv.", ""]
    if defects or unread_notes:
        if defects:
            L += ["**Defects found:**", ""] + [f"- {d}" for d in defects] + [""]
        if unread_notes:
            L += ["**Checks not read (missing, duplicated or without a PASS line; not a FAIL, "
                  "but their stages are held as a defect's are):**", ""]
            L += [f"- {u}" for u in unread_notes] + [""]
        L += ["Stages held: " + ", ".join(f"`{s}`" for s in sorted(stages_held)) + ".", "",
              "spec.md: \"every line that reads that stage is held with it\", so below a "
                  "quantity is held only when the stages it is computed FROM carry a defect -- a "
                  "gain against the three-arm frontier is held if any of the three arms is held or "
                  "if the rule's own stage is, and a pass line 5 or 7 row is held only for the one "
                  "stage it reads. This is one reading of that sentence; the other holds pass lines "
                  "3, 4, 5 and 7 whole whenever any stage they read is held. Which one applies "
                  "is for the user to rule on, and the readings below that are not marked HELD "
                  "stand only under the first.", ""]
    else:
        L += ["No `orphan` above 0, no `parity.py` FAIL and no `arms.py` FAIL on any run, and "
              f"every one of the {len(expected_checks)} expected checks appears once in "
              "checks/index.tsv with rc 0 and its PASS line: no defect to report, and no stage's "
              "lines are held.", ""]
    rec(1, "", "defects_found", len(defects))
    rec(1, "", "checks_unread", len(unread_checks),
        ";".join(f"{a}:{b}:{c}" for a, b, c, _w in unread_checks) or "none")

    # ---- DONE, valid, flags --------------------------------------------------------------------
    L += ["### DONE, valid, flags", "",
          "DONE means a row exists in perrun.csv, which perrun.py writes only for a run carrying "
          "evalrun's own DONE marker. Validity is `<run_dir>/meta.json` -> `validity` (`valid`, "
          "`flags`), read fresh here and not taken from perrun.csv.", "",
          "| stage | runs expected | runs DONE | valid and unflagged | flagged | flag names seen |",
          "|---|---|---|---|---|---|"]
    stage_seeds, stage_flagged = {}, {}
    done_total = ok_total = 0
    flag_counts = Counter()
    workload_mismatch, dirty_runs, commits_by_stage = [], [], {}
    for stage in ALL_STAGES:
        got = sorted(s for (st, s) in rows if st == stage)
        ok, fl = [], {}
        commits = set()
        for s in got:
            valid, flags, workload, commit, dirty = read_meta(stage, s)
            if valid and not flags:
                ok.append(s)
            else:
                fl[s] = flags or ["valid=false"]
            if workload != WORKLOAD:
                workload_mismatch.append((stage, s, workload))
            if dirty:
                dirty_runs.append((stage, s))
            commits.add(commit)
        commits_by_stage[stage] = commits
        stage_seeds[stage] = ok
        stage_flagged[stage] = fl
        done_total += len(got)
        ok_total += len(ok)
        names = Counter(f.split(":")[0] for flags in fl.values() for f in flags)
        for k, v in names.items():
            flag_counts[(stage, k)] += v
        L.append(f"| `{stage}` | {SEEDS_WANTED} | {len(got)} | {len(ok)} | {len(fl)} | "
                 + ("; ".join(f"{k} {v}" for k, v in sorted(names.items())) or "none") + " |")
        rec(1, stage, "runs_done", len(got))
        rec(1, stage, "runs_valid_unflagged", len(ok))
        rec(1, stage, "runs_flagged", len(fl))
        rec(1, stage, "flag_names", ";".join(f"{k}={v}" for k, v in sorted(names.items())) or "none")
        rec(1, stage, "semindex_git_commit", ";".join(sorted(commits)))
    L += ["", f"Workload every row carries, read from each run's own meta.json: "
              f"{'all ' + WORKLOAD if not workload_mismatch else str(len(workload_mismatch)) + ' off ' + WORKLOAD}. "
              f"Runs from a dirty tree: {len(dirty_runs) or 'none'}. One semindex commit per stage: "
              + ("yes" if all(len(c) == 1 for c in commits_by_stage.values()) else "no") + "."]
    rec(1, "", "workload_mismatches", len(workload_mismatch),
        ";".join(f"{s}:{sd}={w}" for s, sd, w in workload_mismatch) or "none")
    rec(1, "", "dirty_runs", len(dirty_runs), ";".join(f"{s}:{sd}" for s, sd in dirty_runs) or "none")
    if flag_counts:
        L += ["", "Flagged runs by stage and by flag name (breakdown printed because at least one "
                  "appeared):", "", "| stage | flag | count |", "|---|---|---|"]
        for (stage, name), count in sorted(flag_counts.items()):
            L.append(f"| `{stage}` | {name} | {count} |")
    else:
        L += ["", "No run carries a validity flag, so the breakdown by stage and by flag name is "
                  "empty (printed as required even though it has nothing in it).", ""]
    seeds = sorted(set.intersection(*[set(stage_seeds[st]) for st in ALL_STAGES])) if all(
        stage_seeds.values()) else []
    n = len(seeds)
    L += [f"{done_total} of {RUNS_WANTED} runs DONE, {ok_total} of them valid and unflagged. "
          f"Seeds used by every other line, the intersection of the valid-and-unflagged seeds over "
          f"all seven stages: {n} of {SEEDS_WANTED}"
          + (f" ({min(seeds)} to {max(seeds)})" if n and n == max(seeds) - min(seeds) + 1 else ""),
          "", "One flagged run in any stage, `s12l` included, takes its seed out of every line "
              "below, so a reader can tell from this count alone whether lines 3 to 7 read the full "
              "40 or fewer.", ""]
    rec(1, "", "runs_done_total", done_total)
    rec(1, "", "runs_valid_total", ok_total)
    rec(1, "", "seeds_used", n)

    # ---- checks/index.tsv: arms.py and parity.py's own rc and PASS/FAIL count, in full -----------
    L += ["### checks/index.tsv: arms.py and parity.py's own result", "",
          "`checks.sh` already ran `arms.py` on all 280 runs (`--record-dir` on the 80 decider "
          "runs) and `parity.py` on those 80, writing one line per invocation here. This reads "
          "that file; it does not rerun either script. (The defects above, if any, were read from "
          "this same file and the decider parse below.)", "",
          "| tool | stage | runs | rc = 0 | last line PASS |", "|---|---|---|---|---|"]
    for tool in ("arms", "parity"):
        want_stages = ALL_STAGES if tool == "arms" else DECIDER_STAGES
        for stage in want_stages:
            rs = by_tool_stage.get((tool, stage), [])
            rc0 = sum(1 for r in rs if r["rc"] == 0)
            passed = sum(1 for r in rs if "PASS" in r["last"])
            L.append(f"| {tool} | `{stage}` | {len(rs)} | {rc0} | {passed} |")
            rec(1, stage, f"checks_{tool}_runs", len(rs))
            rec(1, stage, f"checks_{tool}_rc0", rc0)
            rec(1, stage, f"checks_{tool}_pass", passed)
    n_arms_rows = sum(1 for r in idx_rows if r["tool"] == "arms")
    n_parity_rows = sum(1 for r in idx_rows if r["tool"] == "parity")
    L += ["", f"{len(idx_rows)} index lines in all ({n_arms_rows} arms, {n_parity_rows} parity; "
              f"{len(expected_checks)} expected): "
              f"{sum(1 for r in idx_rows if r['rc'] == 0)} at rc 0, "
              f"{sum(1 for r in idx_rows if 'PASS' in r['last'])} last-line PASS."]
    # parity.py's own caveat classification, summed over every parity line that reached its
    # verdict (PASS or FAIL both print it); an unread line is already listed above and adds nothing.
    excused = [0, 0, 0]
    excused_runs = []
    for r in idx_rows:
        if r["tool"] == "parity" and r["last"].startswith("PARITY "):
            e = read_parity_excused(r["last"])
            excused = [a + b for a, b in zip(excused, e)]
            if e[0]:
                excused_runs.append(f"`{r['stage']}` seed {r['seed']}: {e[0]} "
                                    f"(overlap {e[1]}, unanswered {e[2]})")
    L += ["", "parity.py's own caveat count (its last line's `excused_decisions`, a mismatch it "
              "classifies as an `overlap` or `unanswered` caveat rather than a defect; spec.md "
              "pass line 1 reports it with its count): "
              f"excused_decisions {excused[0]} (overlap {excused[1]}, unanswered {excused[2]}) "
              f"over {n_parity_rows} parity runs."]
    if excused_runs:
        L += ["", "Runs with an excused decision:", ""] + [f"- {x}" for x in excused_runs]
    rec(1, "", "parity_excused_decisions", excused[0],
        f"overlap={excused[1]};unanswered={excused[2]}")
    if any_fail:
        L += ["", "**rc != 0 or FAIL, by (tool, stage, seed):**", ""]
        for r in any_fail:
            L.append(f"- {r['tool']} `{r['stage']}` seed {r['seed']}: rc={r['rc']} {r['last']}")
    L += [""]

    # ---- decider_counts, formatted from the parse at the top of this line ------------------------
    L += ["### Decider counts (`s12m`, `s12l`), from checks/parity/*.txt", "",
          "Every `decider_counts` row of every node of the 80 decider runs (`engine.py`'s "
          "`decider_counts`, written at `Agent.shutdown`, `agent.py:1334-1351`), summed per run and "
          "per stage. No run is excluded on these counts (user Q132): a run where L answered "
          "slowly is exactly the run whose `late` or `unanswered` belongs to L's own result.", "",
          "| stage | runs x nodes | applied | clamped_by_wait | deferred | late | orphan | "
          "overlap | unanswered |", "|---|---|---|---|---|---|---|---|---|"]
    for stage in DECIDER_STAGES:
        for seed in range(SEED_FIRST, SEED_LAST + 1):
            for k in DC_FIELDS:
                rec(1, stage, f"decider_counts[{k}]:{seed}", decider_rows_by_run[(stage, seed)][k])
        stage_total = decider_stage_total[stage]
        n_runs_dc = sum(1 for (st, _s) in decider_rows_by_run if st == stage)
        L.append(f"| `{stage}` | {n_runs_dc} x 5 | "
                 + " | ".join(str(stage_total[k]) for k in DC_FIELDS) + " |")
        for k in DC_FIELDS:
            rec(1, stage, f"decider_counts_total[{k}]", stage_total[k])
    m_zero = all(v == 0 for v in decider_stage_total["s12m"].values())
    L += ["", "Per-run sums are in results.csv (`decider_counts[field]:<seed>`); the table above is "
              "the per-stage total. `s12m` answers at once, so nothing is expected to be deferred "
              "there; every `s12m` count is "
              + ("0, as expected." if m_zero else "not 0, which that expectation does not explain."),
          ""]

    # ---- unanswered classification ----------------------------------------------------------------
    server_did_not_answer = [e for e in unanswered_entries if e[6] >= UNANSWERED_RUN_ENDED_MAX_MS + 1]
    run_ended = [e for e in unanswered_entries if e[6] <= UNANSWERED_RUN_ENDED_MAX_MS]
    L += ["### Each unanswered resolution, classified", "",
          f"`d = ts_ms - asked_ms` for every entry of every `decider_counts` row's "
          f"`unanswered_asked` list. `d >= {UNANSWERED_RUN_ENDED_MAX_MS + 1} ms`: \"the server did "
          f"not answer\"; `d <= {UNANSWERED_RUN_ENDED_MAX_MS} ms`: \"the run ended\" (spec.md pass "
          "line 1; printed whatever the counts are).", "",
          f"entries examined: {len(unanswered_entries)}; "
          f"\"the server did not answer\": {len(server_did_not_answer)}; "
          f"\"the run ended\": {len(run_ended)}.", ""]
    rec(1, "", "unanswered_entries", len(unanswered_entries))
    rec(1, "", "unanswered_server_did_not_answer", len(server_did_not_answer))
    rec(1, "", "unanswered_run_ended", len(run_ended))
    # 2026-12-03 review fix: spec.md wants each such resolution "reported beside the verdicts of
    # pass lines 3 to 5", not only here; the block is built once and appended under each of them.
    sdna_block = []
    if server_did_not_answer:
        sdna_block = ["Resolutions read \"the server did not answer\" (pass line 1; run, node, "
                      "pair, d):", ""]
        for stage, seed, node, nb, pe, asked, d in server_did_not_answer:
            sdna_block.append(f"- `{stage}` seed {seed} {node} -> {nb} poll_epoch_ms={pe} d={d} ms")
        sdna_block.append("")
        L += sdna_block

    # ---- the 1 % note --------------------------------------------------------------------------
    l_late = sum(decider_rows_by_run[("s12l", s)]["late"] for s in range(SEED_FIRST, SEED_LAST + 1))
    l_clamped = sum(decider_rows_by_run[("s12l", s)]["clamped_by_wait"]
                    for s in range(SEED_FIRST, SEED_LAST + 1))
    l_deferred = sum(decider_rows_by_run[("s12l", s)]["deferred"]
                     for s in range(SEED_FIRST, SEED_LAST + 1))
    one_pct_applies = (l_late + l_clamped) > 0.01 * l_deferred if l_deferred else False
    L += ["", "### The 1 % note", "",
          f"Over the 40 `s12l` runs and all their nodes: late {l_late} + clamped_by_wait {l_clamped} "
          f"= {l_late + l_clamped}, against 1 % of deferred {l_deferred} = {0.01 * l_deferred:.2f}. "
          f"**Applies: {'yes' if one_pct_applies else 'no'}.** (If yes, it is a candidate reason for "
          "a miss on L in pass line 5, since the replay does not model answer latency.)", ""]
    rec(1, "s12l", "one_pct_note_applies", "yes" if one_pct_applies else "no",
        f"late+clamped={l_late + l_clamped}, 1% of deferred={0.01 * l_deferred:.2f}")

    # ---- lclient.json reconciliation ------------------------------------------------------------
    LC_FIELDS = ("sends", "asked", "answered", "errors", "malformed", "dropped", "unreachable",
                 "lost", "reconnects", "outstanding_at_close")
    lc_total = dict.fromkeys(LC_FIELDS, 0)
    lc_mismatch = []
    for seed in range(SEED_FIRST, SEED_LAST + 1):
        for node in range(5):
            path = os.path.join(RECDIR, "s12l", str(seed), f"h{node}.lclient.json")
            c = read_lclient(path)
            for k in LC_FIELDS:
                lc_total[k] += c[k]
            if c["sends"] != c["asked"]:
                lc_mismatch.append((seed, node, c["sends"], c["asked"]))
    served = read_served(os.path.join(HERE, "RUN.txt"))
    L += ["### lclient.json (`s12l` only, 200 files: 40 seeds x 5 nodes)", "",
          "| " + " | ".join(LC_FIELDS) + " |", "|" + "---|" * len(LC_FIELDS)]
    L.append("| " + " | ".join(str(lc_total[k]) for k in LC_FIELDS) + " |")
    for k in LC_FIELDS:
        rec(1, "s12l", f"lclient_total[{k}]", lc_total[k])
    failure_counters = ("errors", "malformed", "dropped", "unreachable", "lost", "reconnects")
    all_failures_zero = all(lc_total[k] == 0 for k in failure_counters)
    L += ["", f"All failure counters ({', '.join(failure_counters)}) zero: "
              f"{'yes' if all_failures_zero else 'no'}.", "",
          f"`sends` {lc_total['sends']} vs `asked` {lc_total['asked']}: "
          f"{len(lc_mismatch)} (seed, node) pairs differ. `ldecider.py` counts `sends` at every "
          "send-row answer (~line 147) and `asked` at every resolution actually sent to the server "
          "(~line 180); a final poll sent but not resolved before the stop gives sends = asked + 1 "
          "for that pair, which is exactly what the mismatches below show.", ""]
    if lc_mismatch:
        L += ["| seed | node | sends | asked |", "|---|---|---|---|"]
        for seed, node, sends, asked in lc_mismatch:
            L.append(f"| {seed} | h{node} | {sends} | {asked} |")
        L += [""]
    rec(1, "s12l", "lclient_sends_asked_mismatches", len(lc_mismatch),
        ";".join(f"{s}/h{nd}:{se}!={a}" for s, nd, se, a in lc_mismatch))
    L += [f"`asked` total {lc_total['asked']} vs the L server's own `served` "
          f"{served} (RUN.txt's stop line): "
          f"{'equal' if lc_total['asked'] == served else 'DIFFERENT'}.", ""]
    rec(1, "s12l", "lclient_asked_total", lc_total["asked"])
    rec(1, "s12l", "l_server_served", served)

    # 2026-12-03 review fix: spec.md's word for a defect is "held", not "fail", and an unread
    # check leaves the line "incomplete". "fail" stays only for the conditions this script adds
    # on its own (a run off w0, a dirty tree, more than one commit in a stage), which spec.md
    # gives no word for.
    if defects:
        verdict1 = "held"
    elif workload_mismatch or dirty_runs or any(len(c) != 1 for c in commits_by_stage.values()):
        verdict1 = "fail"
    elif done_total < RUNS_WANTED or ok_total < done_total or unread_checks:
        verdict1 = "incomplete"
    else:
        verdict1 = "pass"
    all_commits = sorted(set().union(*commits_by_stage.values()))
    L += ["Run commit, from each run's own meta.json: "
          + (f"`{all_commits[0]}` for every stage" if len(all_commits) == 1 else
             "; ".join(f"`{st}` {', '.join(sorted(commits_by_stage[st]))}" for st in ALL_STAGES))
          + ".", "",
          f"Verdict on {done_total} runs and {n} of {SEEDS_WANTED} seeds: **{verdict1}** "
          "(`held` on a defect, `incomplete` on a missing run, a flagged run or an unread check, "
          "`fail` on a run off w0, a dirty tree or more than one commit in a stage; the last "
          "word is this script's own, spec.md defines none for those).", ""]
    rec(1, "", "verdict", verdict1)

    # =============================================================================================
    # Line 2: every decided interval is a value the stage allows
    # =============================================================================================
    L += ["## Line 2: every decided interval is a value the stage allows", "",
          "From checks/arms outputs (already run by checks.sh on all 280 runs, `--record-dir` on "
          "the 80 decider runs): the distinct `interval_s` values seen per stage against the "
          "allowed set, F's doubles computed by the same walk the engine uses "
          "(`advance_rule_walk`), not typed in as literals. The returned-value half (joining the "
          "logged interval to what the decider returned) was checked only where a recorder exists, "
          "the 80 decider runs; the 200 baseline runs have no recorder and arms.py reports that "
          "half as NOT CHECKED there, which this reads from the files rather than asserting.", "",
          "| stage | runs read | allowed `interval_s` | values seen (count) | every value allowed "
          "| returned values checked |", "|---|---|---|---|---|---|"]
    line2_bad, line2_short = [], []
    for stage in ALL_STAGES:
        hist = Counter()
        checked_count = 0
        seed_list = sorted(s for (st, s) in rows if st == stage)
        for seed in seed_list:
            h, checked = read_arms_counts(os.path.join(HERE, "checks", "arms", f"{stage}_{seed}.txt"))
            hist.update(h)
            checked_count += checked
        allowed = ALLOWED_INTERVALS[stage]
        ok = bool(hist) and set(hist) <= set(allowed)
        ret_checked = (f"{checked_count} of {len(seed_list)}" if stage in DECIDER_STAGES
                       else f"0 of {len(seed_list)} (no recorder)")
        L.append(f"| `{stage}` | {len(seed_list)} | "
                 + ", ".join(repr(v) for v in allowed) + " | "
                 + (", ".join(f"{v!r} ({hist[v]})" for v in sorted(hist)) or "none")
                 + f" | {'yes' if ok else 'no'} | {ret_checked} |")
        rec(2, stage, "interval_s_allowed", ";".join(repr(v) for v in allowed))
        rec(2, stage, "interval_s_seen", ";".join(f"{v!r}={hist[v]}" for v in sorted(hist)))
        rec(2, stage, "interval_s_every_value_allowed", "yes" if ok else "no")
        rec(2, stage, "returned_values_checked_runs", checked_count if stage in DECIDER_STAGES else 0)
        if not ok:
            line2_bad.append(stage)
        if len(seed_list) < SEEDS_WANTED or (stage in DECIDER_STAGES
                                             and checked_count < SEEDS_WANTED):
            line2_short.append(stage)
    # 2026-12-03 review fix: line 2 printed per-stage yes/no only, so a stage read on 39 runs, or a
    # decider stage whose returned values were checked on fewer than all 40, still looked complete.
    # spec.md gives line 2 no verdict word of its own; this reading uses line 1's words.
    verdict2 = ("fail" if line2_bad else
                "incomplete" if line2_short else "pass")
    L += ["", f"Reading: **{verdict2}**"
          + (f" (a value outside the allowed set in {', '.join(f'`{s}`' for s in line2_bad)})"
             if line2_bad else
             f" (fewer than {SEEDS_WANTED} runs read, or returned values checked on fewer than "
             f"{SEEDS_WANTED}, in {', '.join(f'`{s}`' for s in line2_short)})" if line2_short else
             f": every value allowed in all seven stages, {SEEDS_WANTED} of {SEEDS_WANTED} runs "
             f"read per stage, returned values checked on {SEEDS_WANTED} of {SEEDS_WANTED} runs of "
             "`s12m` and `s12l`")
          + ".", ""]
    rec(2, "", "verdict", verdict2)

    # =============================================================================================
    # Shared measurement: pooled stats of every stage, both scorings, headline and all-record
    # (feeds lines 3, 4, 5 and 7 below)
    # =============================================================================================
    mats = {sc: {stage: mats_for(rows, seeds, stage, cols) for stage in ALL_STAGES}
            for sc, cols in SCORINGS}
    s10_mats = {stage: mats_for(s10_rows, seeds, S10_OF[stage], SCORINGS[0][1])
                for stage in BASELINE_STAGES}
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_N, n)) if n else np.zeros((0, 0), int)

    L += ["## Measured values, headline and all-record scoring", "",
          "Feeds lines 3, 4, 5 and 7 below: every gain, band check and baseline ratio reads the "
          f"headline column of this table. {n} of {SEEDS_WANTED} seeds. Delay is pooled "
          "`sum(lat4)/sum(n4)`; polls per run is the mean of `polls_sent` over the whole window. "
          "The headline scoring (records at or before t0+72 s) carries every verdict below; the "
          "all-record value and an equality check stand "
          "beside it. Two-decimal values here are `%.2f` of the binary double, so a value that "
          "sits on a 5 in the third decimal may round either way; results.csv carries six "
          "decimals.", "",
          "| stage | delay s [headline] | censored [headline] | polls [headline] | delay s "
          "[all records] | censored [all records] | polls [all records] | headline = all-record |",
          "|---|---|---|---|---|---|---|---|"]
    censored = {}   # stage -> headline censored share, read again beside every delay below
    for stage in ALL_STAGES:
        # 2026-12-03 review fix: spec.md says "no reading of the stage that holds it is written
        # until the user has ruled on it"; this table and its csv rows printed a held stage anyway.
        if stage in stages_held:
            L.append(f"| `{stage}` | HELD | HELD | HELD | HELD | HELD | HELD | held |")
            rec(99, stage, "held", "yes")
            censored[stage] = float("nan")
            continue
        dh, ph, ch = P20.vals(mats["headline"][stage])
        da, pa, ca = P20.vals(mats["all records"][stage])
        censored[stage] = ch
        equal = (round(float(dh), 6), round(float(ph), 6), round(float(ch), 6)) == (
            round(float(da), 6), round(float(pa), 6), round(float(ca), 6))
        L.append(f"| `{stage}` | {fmt(dh / 1000.0)} | {fmt(ch, 5)} | {fmt(ph, 2)} | "
                 f"{fmt(da / 1000.0)} | {fmt(ca, 5)} | {fmt(pa, 2)} | {'yes' if equal else 'no'} |")
        rec(99, stage, "delay_s[headline]", f"{dh / 1000.0:.6f}")
        rec(99, stage, "censored_share[headline]", f"{ch:.6f}")
        rec(99, stage, "polls_per_run[headline]", f"{ph:.6f}")
        rec(99, stage, "delay_s[all records]", f"{da / 1000.0:.6f}")
        rec(99, stage, "censored_share[all records]", f"{ca:.6f}")
        rec(99, stage, "polls_per_run[all records]", f"{pa:.6f}")
        rec(99, stage, "headline_equals_all_record", "yes" if equal else "no")
    L += [""]

    # 2026-12-03 review fix: evidence/20 reported these perrun.py counters and this script did
    # not. `sched_regen_diff` is what says run by run that the testbed ran the record instants the
    # prediction scored (no s12 run existed when predict.py drew it, so it rebuilt each schedule
    # from the same generator); the `missing_disc` and `exact_*` counters would deflate a run's
    # sums silently if nonzero. Totals are over every DONE run, held or not, since they describe
    # the measurement's plumbing and not a stage's reading.
    SANITY = ("sched_regen_diff", "head_missing_disc", "all_missing_disc", "exact_maxerr",
              "exact_censor_disagree", "exact_missing_in_discovery", "runs_without_discovery_rows",
              "stored_without_learn", "reply_before_any_poll", "neg_fetch")
    L += ["Counters from perrun.csv over every DONE run of the seven stages, all expected to be "
          "zero. `sched_regen_diff` counts a run's record origins whose instants the committed "
          "generator does not draw again for that run's own (host, seed, k, workload), so a "
          "nonzero count would put pass line 5's prediction and measurement on two schedules; "
          "the two `missing_disc` counters count scheduled records that never reached the "
          "aggregation.", "",
          "| counter | total over all DONE runs | runs with a nonzero count |", "|---|---|---|"]
    for c in SANITY:
        bad = sorted(k for k, r in rows.items() if r[c])
        L.append(f"| `{c}` | {sum(r[c] for r in rows.values()):.0f} | {len(bad)} of {len(rows)}"
                 + ("" if not bad else ": " + ", ".join(f"`{st}` seed {s}" for st, s in bad))
                 + " |")
        rec(0, "", f"{c}_total", f"{sum(r[c] for r in rows.values()):.0f}",
            f"{len(bad)} of {len(rows)} runs nonzero")
    hop_gap = sum(r["hop_gap_outside_window"] for r in rows.values())
    L += ["", f"`hop_gap_outside_window` (an evidence/09 counter no pass line reads, printed "
              f"for reference only): {hop_gap:.0f} over {len(rows)} runs.", ""]
    rec(0, "", "hop_gap_outside_window_total", f"{hop_gap:.0f}")

    # ---- Line 7's ratios, computed here (before lines 3 and 5) so that an interval clear of ------
    # zero can be noted beside both of them, as spec.md's pass line 7 asks ("it is reported beside
    # pass lines 3 and 5, since both read the new baselines"). The actual "## Line 7" table, after
    # line 6 below, only formats this dict; it computes nothing a second time.
    line7 = {}
    for stage in BASELINE_STAGES:
        if stage in stages_held:
            line7[stage] = None
            continue
        (d_pt, d_lo, d_hi, d_hw), (p_pt, p_lo, p_hi, p_hw) = ratio_ci(
            mats["headline"][stage], s10_mats[stage], idx)
        new_d, new_p = P20.vals(mats["headline"][stage])[0] / 1000.0, P20.vals(mats["headline"][stage])[1]
        old_cens = P20.vals(s10_mats[stage])[2]
        line7[stage] = dict(d_pt=d_pt, d_lo=d_lo, d_hi=d_hi, d_hw=d_hw, p_pt=p_pt, p_lo=p_lo,
                            p_hi=p_hi, p_hw=p_hw, new_d=new_d, new_p=new_p, old_cens=old_cens,
                            spans_d=d_lo <= 0 <= d_hi, spans_p=p_lo <= 0 <= p_hi)
    # The plain fact pass line 7 asks to be reported beside lines 3 and 5: which (stage, quantity)
    # pairs have an interval clear of zero, delay and polls both (not delay alone), with their own
    # percent and interval -- no claim here about which arm or rule that stage feeds into, since a
    # drift in a rule's own stage (`s12f`, `s12t37r`) says nothing about the three fixed arms the
    # frontier is built from, and the full-sample monotone check above already says the arms
    # themselves did not drift out of a falling line.
    drift_notes = []
    for stage in BASELINE_STAGES:
        r = line7[stage]
        # 2026-12-03 review fix: on fewer than 40 seeds line 7 reads "incomplete" (spec.md pass
        # line 1: "the baselines' included"), so it has no spans-zero reading to carry into lines
        # 3 and 5 either.
        if not r or n < SEEDS_WANTED:
            continue
        if not r["spans_d"]:
            drift_notes.append((stage, "delay", r["d_pt"], r["d_lo"], r["d_hi"]))
        if not r["spans_p"]:
            drift_notes.append((stage, "polls", r["p_pt"], r["p_lo"], r["p_hi"]))

    # =============================================================================================
    # Line 3: gains of T37r, F, M and L against the three-arm fixed frontier
    # =============================================================================================
    L += ["## Line 3: gains of T37r, F, M and L against the three-arm fixed frontier", "",
          "The line is the three fixed arms of this cell, polls per run on the horizontal axis and "
          "delay on the vertical, piecewise linear in log-log (`predict.py.gain`, imported). Gain "
          "is `1 - delay(rule) / the line's delay at the rule's own polls per run`, computed by the "
          "same function the held-out prediction used. Measured half widths stand beside "
          f"H = {H_THRESHOLD} points (the larger of the two single-gain widths evidence/20 "
          "measured).", ""]
    arm_pts_full = sorted((P20.vals(mats["headline"][a])[1], P20.vals(mats["headline"][a])[0])
                          for a in ARM_STAGES if a not in stages_held)
    monotone_full = (len(arm_pts_full) == 3
                     and all(y0 > y1 for (_x0, y0), (_x1, y1) in zip(arm_pts_full, arm_pts_full[1:])))
    arms_held = sorted(stages_held & set(ARM_STAGES))
    L += ["Arm points of the full sample, headline scoring, sorted by polls per run: "
          + ", ".join(f"({x:.2f} polls, {y / 1000.0:.3f} s)" for x, y in arm_pts_full)
          + (f"; HELD: {', '.join(arms_held)}. The falling-line check is not read while an arm "
             "is held." if arms_held else
             f". The three arms form a falling line: {'yes' if monotone_full else 'no'}."), ""]
    rec(3, "", "arms_monotone_full_sample",
        "held" if arms_held else ("yes" if monotone_full else "no"))
    if drift_notes:
        n_baseline_intervals = 2 * len(BASELINE_STAGES)
        arms_drifted = {q for s, q, _v, _lo, _hi in drift_notes if s in ARM_STAGES}
        L += ["Pass line 7 below (the re-measured baselines against evidence/20) found an "
              "interval clear of zero for "
              + "; ".join(f"`{s}` {q} {pct(v)} % [{pct(lo)}, {pct(hi)}]"
                          for s, q, v, lo, hi in drift_notes)
              + f"; the other {n_baseline_intervals - len(drift_notes)} of {n_baseline_intervals} "
              "baseline delay/polls intervals (five stages, both quantities) span zero. Of the "
              "three fixed arms this frontier is built from, "
              + (f"{', '.join(sorted(arms_drifted))} also drifted" if arms_drifted
                 else "none drifted against evidence/20 by this line's own measure")
              + ". spec.md: an interval clear of zero cannot be attributed from this line alone "
              "to the code or to the testbed.", ""]
    stop_notes = []
    if not monotone_full and not arms_held:
        stop_notes.append("pass line 3: the three fixed arms do not form a falling line in the "
                          "full sample, so no gain is computed and every rule reads `no line`. "
                          "spec.md: \"this stops the reading at this step until the user has "
                          "decided what the measuring stick is.\"")
    L += ["| rule | `src` version | seeds | gain % | 95 % interval % | half width pp | word | "
          "predicted word | dropped resamples | source |", "|---|---|---|---|---|---|---|---|---|---|"]
    ev20_src = {"s12t37r": "`../20/README.md:47`", "s12f": "`../20/README.md:48`"}
    for rule in EV20_GAIN:
        g = EV20_GAIN[rule]
        L.append(f"| {RULE_LABEL[rule]} | `d009cfb` (ticket 07) | 40 | {g[0]:+.2f} | "
                 f"[{g[1]:+.2f}, {g[2]:+.2f}] | {g[3]:.2f} | {g[4]} | - | - | {ev20_src[rule]} |")
    gains = {}
    for rule in RULE_STAGES:
        blockers = stages_held & (set(ARM_STAGES) | {rule})
        if blockers:
            L.append(f"| {RULE_LABEL[rule]} | `c333655` | {n} | HELD | HELD | HELD | HELD | - | "
                     f"held: {', '.join(sorted(blockers))} held | measured here |")
            rec(3, rule, "gain_held_by", ",".join(sorted(blockers)))
            gains[rule] = (None, float("nan"), float("nan"), float("nan"), "held", 0)
            continue
        pv, lo, hi, hw, word, dropped = gain_ci(mats["headline"], (rule,), idx, n)
        gains[rule] = (pv, lo, hi, hw, word, dropped)
        pg = PRED_GAIN[rule]
        L.append(f"| {RULE_LABEL[rule]} | `c333655` | {n} | {pct(pv)} | [{pct(lo)}, {pct(hi)}] | "
                 f"{fmt(hw, 2)} | **{spec_word(word)}** | {spec_word(pg[8])} | {dropped} of "
                 f"{BOOT_N} | measured here |")
        rec(3, rule, "gain_pct", "" if pv is None else f"{100 * pv:.6f}")
        rec(3, rule, "gain_lo_pct", f"{100 * lo:.6f}" if lo == lo else "")
        rec(3, rule, "gain_hi_pct", f"{100 * hi:.6f}" if hi == hi else "")
        rec(3, rule, "gain_half_width_pp", f"{hw:.4f}" if hw == hw else "")
        rec(3, rule, "gain_word", spec_word(word))
        rec(3, rule, "gain_predicted_word", spec_word(pg[8]))
        rec(3, rule, "gain_dropped_resamples", dropped)
        if word == "reversed" and pg[8] != "reversed":
            stop_notes.append(f"pass line 3: {RULE_LABEL[rule]} reads **reversed**, predicted "
                              f"`{pg[8]}`. Investigated before any other line's conclusion "
                              "(spec.md, carried from ../20/spec.md:309-311).")
        # 2026-12-03 review fix: when the arms are not monotone every rule reads "no line" for
        # that reason, already stated once above; this per-rule cause applies only otherwise.
        if word == "no line" and monotone_full:
            stop_notes.append(f"pass line 3: {RULE_LABEL[rule]}'s own polls per run fall outside "
                              "the three arms in the full sample, so it reads `no line`. spec.md: "
                              "\"this stops the reading at this step.\"")
    L += ["", f"Measured half widths beside H = {H_THRESHOLD} pp, on {n} of {SEEDS_WANTED} seeds: "
          + ", ".join(f"{RULE_LABEL[r]} {fmt(gains[r][3], 2)}" for r in RULE_STAGES) + ".", ""]
    L += sdna_block
    all_stop_notes += stop_notes
    L += [""]

    # =============================================================================================
    # Line 4: M minus L
    # =============================================================================================
    L += ["## Line 4: M minus L", "",
          "The gain difference M minus L (predict.py's sign: positive says M's gain is the "
          f"larger), same resamples, against Hd = {HD_THRESHOLD:.2f} points.", ""]
    ml_blockers = stages_held & (set(ARM_STAGES) | {"s12m", "s12l"})
    if ml_blockers:
        L += [f"M minus L: HELD -- held stage(s) {', '.join(sorted(ml_blockers))}.", ""]
        rec(4, "", "m_minus_l_held_by", ",".join(sorted(ml_blockers)))
    else:
        pv, lo, hi, hw, word, dropped = gain_ci(mats["headline"], ("s12m", "s12l"), idx, n)
        L += [f"M minus L on {n} of {SEEDS_WANTED} seeds: {pct(pv)} pp [{pct(lo)}, {pct(hi)}], "
              f"half width {fmt(hw, 2)} pp, reading **{spec_word(word)}**, predicted "
              f"`{spec_word(PRED_ML[8])}`, dropped resamples {dropped} of {BOOT_N}.", "",
              f"Measured half width beside Hd = {HD_THRESHOLD:.2f} pp: {fmt(hw, 2)}.", ""]
        rec(4, "", "m_minus_l_pp", "" if pv is None else f"{100 * pv:.6f}")
        rec(4, "", "m_minus_l_lo_pp", f"{100 * lo:.6f}" if lo == lo else "")
        rec(4, "", "m_minus_l_hi_pp", f"{100 * hi:.6f}" if hi == hi else "")
        rec(4, "", "m_minus_l_half_width_pp", f"{hw:.4f}" if hw == hw else "")
        rec(4, "", "m_minus_l_word", spec_word(word))
        rec(4, "", "m_minus_l_predicted_word", spec_word(PRED_ML[8]))
        rec(4, "", "m_minus_l_dropped_resamples", dropped)
        if word == "reversed" and PRED_ML[8] != "reversed":
            all_stop_notes.append(f"pass line 4: M minus L reads **reversed**, predicted "
                                  f"`{PRED_ML[8]}`.")
        if word == "no line":
            all_stop_notes.append("pass line 4: M minus L reads `no line` (M's or L's own gain "
                                  "is undefined in the full sample).")
    L += sdna_block

    # =============================================================================================
    # Line 5: did the replay predict the testbed?
    # =============================================================================================
    L += ["## Line 5: did the replay predict the testbed?", "",
          "The delay and the polls per run of all seven stages, 14 values, each against predict_"
          f"report.txt's own +-{100 * BAND:.0f} % band (median x 1 -+ {BAND}). 13 or more of 14 "
          "inside reads `predicted`; 11 or 12 reads `mixed`; 10 or fewer (10 included) reads "
          "`missed`. Three of the 14 (the three fixed arms' own polls) are near-tautological and "
          "excluded from the 11-value breakdown.", "",
          "| stage | quantity | informative | measured | predicted median | band | inside or "
          "outside | deviation % | censored share |", "|---|---|---|---|---|---|---|---|---|"]
    inside = inside_info = 0
    total_values = total_informative = 0
    outside_list = []
    for stage in ALL_STAGES:
        if stage in stages_held:
            L.append(f"| `{stage}` | delay s | yes | HELD | - | - | held | - | - |")
            L.append(f"| `{stage}` | polls per run | "
                     f"{'no' if stage in ARM_STAGES else 'yes'} | HELD | - | - | held | - | - |")
            rec(5, stage, "held_by", stage)
            continue
        dh, ph, _c = P20.vals(mats["headline"][stage])
        p = PRED_STAGE[stage]
        for metric, value, mid, lo_b, hi_b, nd, info, cens in (
            ("delay s", dh / 1000.0, p[0], p[1], p[2], 3, True, fmt(censored[stage], 5)),
            ("polls per run", ph, p[3], p[4], p[5], 2, stage not in ARM_STAGES, "-"),
        ):
            total_values += 1
            total_informative += info
            word = "inside" if lo_b <= value <= hi_b else "outside"
            inside += word == "inside"
            inside_info += info and word == "inside"
            dev = 100 * (value / mid - 1) if mid else float("nan")
            if word == "outside":
                outside_list.append((stage, metric, value, mid, dev, lo_b, hi_b))
            L.append(f"| `{stage}` | {metric} | {'yes' if info else 'no'} | {fmt(value, nd)} | "
                     f"{fmt(mid, nd)} | {fmt(lo_b, nd)} .. {fmt(hi_b, nd)} | {word} | "
                     f"{signed(dev)} | {cens} |")
            rec(5, stage, f"{metric}_measured", f"{value:.6f}")
            rec(5, stage, f"{metric}_band", word, f"{lo_b} .. {hi_b}")
            rec(5, stage, f"{metric}_deviation_pct", f"{dev:.4f}")
    n_informative = total_informative
    # The 13/11/10 bounds are fixed for 14 values (spec.md); a held stage removes two of them and
    # is reported as a caveat on the verdict rather than by rescaling the bounds, which spec.md
    # never defines for fewer than 14.
    if n < SEEDS_WANTED:
        verdict5 = f"incomplete ({n} of {SEEDS_WANTED} seeds)"
    elif total_values < 14:
        verdict5 = f"incomplete ({total_values} of 14 values, {len(stages_held)} stage(s) held)"
    elif inside >= 13:
        verdict5 = "predicted"
    elif inside >= 11:
        verdict5 = "mixed"
    else:
        verdict5 = "missed"
    L += ["", f"{inside} of {total_values} inside the band ({inside_info} of {n_informative} informative "
              f"values inside), on {n} of {SEEDS_WANTED} seeds: **{verdict5}**.", ""] + sdna_block
    rec(5, "", "inside_count", inside)
    rec(5, "", "inside_informative_count", inside_info)
    rec(5, "", "verdict", verdict5)
    if outside_list:
        L += ["Values outside the band:", ""]
        # 2026-12-03 review fix: spec.md asks "how far outside and in which direction", which is
        # the distance past the band's edge, printed beside the deviation from the median.
        for stage, metric, value, mid, dev, lo_b, hi_b in outside_list:
            edge, past = (hi_b, "above") if value > hi_b else (lo_b, "below")
            L.append(f"- `{stage}` {metric}: measured {value:.3f}, predicted {mid:.3f}, "
                     f"deviation {dev:+.2f} %; {past} the band by {abs(value - edge):.3f} "
                     f"({100 * abs(value / edge - 1):.2f} % of the edge {edge})")
        L += [""]
    L += [f"The 1 % note of pass line 1 applies to `s12l`: "
          f"{'yes' if one_pct_applies else 'no'} (candidate reason for a miss on L, since the "
          "replay applies every L answer at its resolution and the testbed does not).", ""]
    if drift_notes:
        L += ["Pass line 7 below found an interval clear of zero for "
              + "; ".join(f"`{s}` {q} {pct(v)} % [{pct(lo)}, {pct(hi)}]"
                          for s, q, v, lo, hi in drift_notes)
              + ". spec.md: an interval clear of zero cannot be attributed from this line alone "
              "to the code or to the testbed.", ""]
    if verdict5 == "missed":
        all_stop_notes.append("pass line 5 reads **missed**: evidence/16's procedure (comparing "
                              "decision sequences around timeouts between the testbed log and "
                              "the replay) is triggered and is not run by this script.")

    # =============================================================================================
    # Line 6: seeds 121 to 160 nowhere on the learning side
    # =============================================================================================
    L += ["## Line 6: seeds 121 to 160 nowhere on the learning side", "",
          "Shown by tracing the scripts (spec.md's own citations, not re-run here):", "",
          "- `../22/port.py`'s `check_seeds` refuses every seed above `MAX_SEED = 100`, and "
          "`port.Engine`'s constructor refuses a run dict whose seed is above 100.",
          "- `heldout.HeldOutEngine` is the only door past `port.Engine`'s seed guard, and it opens "
          "only after `heldout.arm_held_out()` has run in the same process.",
          "- `arm_held_out` is called in `predict.py --held-out-once` and in `lpredict.py "
          "--held-out-once` (parent and workers), and nowhere else.",
          "- `../26/eval_harness.py`'s `check_allowed_seeds` refuses 121 to 160 and every seed "
          "above 100 on top of `port.check_seeds`; training read seeds 1 to 70, validation 71 to "
          "80, and no data file of `../26/` holds a seed of 81 to 100 or 121 to 160.",
          "- Where the tickets' own results record the per-script seed ranges: "
          "`../../tickets/10-llm-system-one.md:200` (every simulation of evidence/23 through "
          "`port.sim`; tuning 1 to 70, 71 to 80, selection 81 to 100), "
          "`../../tickets/11-ml-from-logs.md:130` (learning seeds up to 80, `port.check_seeds` "
          "above 100), `../../tickets/09-replay-labels.md:126` (seeds 1 to 100 only) and "
          "`../../tickets/13-retrain-v2.md` Acceptance 3.",
          "- Not the first use of these seeds in a replay: evidence/20's prediction "
          "(`../20/predict.py`) simulated the five baselines on them outside `check_seeds`, "
          "baselines only (spec.md pass line 6). The `B.sim` call in `../20/predict.py` listed "
          "below is the one that simulation went through: it sits in that script's `job`, which "
          "its `main` maps over seeds 1 to 20 (its own substitution checks) and 121 to 160.", "",
          "The delivered form of this line, per spec.md: every call of `arm_held_out`, every "
          "construction of `HeldOutEngine` and every construction of evidence/18's unguarded base "
          "engine (`B.Engine`, `bound.sim`) under `evidence/`, taken at commit `be732f9` (the "
          "commit the prediction ran from). `git grep -nE` run live by this script against `*.py` "
          "only (so spec.md's own prose is not counted as a hit), plus one pattern scoped to "
          "`evidence/18/bound.py` alone for its own unqualified `Engine(`/`sim(` calls; not "
          "retyped.", ""]
    GREP_PATTERNS = (
        ("`arm_held_out`", "arm_held_out", "docs/wayfinder/semindex-stage2/evidence/*.py"),
        ("`HeldOutEngine(`", r"HeldOutEngine\(", "docs/wayfinder/semindex-stage2/evidence/*.py"),
        # `B` is the alias every file gives evidence/18's module (`import bound as B`, checked by
        # hand at commit be732f9: no other alias exists), so `B\.Engine\b` catches a direct call
        # (`B.Engine(`), the base-class init call `heldout.py` makes from inside `HeldOutEngine`
        # (`B.Engine.__init__(`), and `port.py`'s own `class Engine(B.Engine):`.
        (r"`B\.Engine`", r"B\.Engine\b", "docs/wayfinder/semindex-stage2/evidence/*.py"),
        (r"`B\.sim`", r"B\.sim\b", "docs/wayfinder/semindex-stage2/evidence/*.py"),
        # The two calls above never fire inside evidence/18 itself, since `bound.py` calls its own
        # `Engine` and `sim` unqualified; scoped to that one file, a bare `Engine(`/`sim(` there is
        # the same unguarded engine, not some other function sharing the name by accident.
        (r"bare `Engine(`/`sim(` inside evidence/18/bound.py",
         r"\b(Engine|sim)\(", "docs/wayfinder/semindex-stage2/evidence/18/bound.py"),
    )
    for label, pattern, pathspec in GREP_PATTERNS:
        hits = git_grep(pattern, pathspec)
        defs = [(p, ln, t) for p, ln, t in hits if re.search(r"^\s*(def|class)\s", t)]
        # A "call" is the matched name, optionally followed by one more `.attribute` (as
        # `B.Engine.__init__(` is), reaching an opening paren before anything else; a bare
        # `\b`-ended pattern carries no paren of its own, so this is what tells an actual call
        # apart from a backtick-quoted mention in a docstring or a comment, such as `gate.py`'s
        # "evidence/18's `B.Engine`, in both modes".
        call_re = re.compile(pattern if pattern.endswith(r"\(") else pattern + r"(\.\w+)*\(")
        calls = [(p, ln, t) for p, ln, t in hits
                 if (p, ln, t) not in defs and call_re.search(t)]
        mentions = [(p, ln, t) for p, ln, t in hits if (p, ln, t) not in defs and (p, ln, t) not in calls]
        L += [f"**{label}**: {len(hits)} hits ({len(defs)} def/class, {len(calls)} call, "
              f"{len(mentions)} mention).", ""]
        for p, ln, t in hits:
            kind = ("def/class" if (p, ln, t) in defs else
                    "call" if (p, ln, t) in calls else "mention")
            L.append(f"- `{p}:{ln}` ({kind}): `{t.strip()}`")
        L += [""]
        rec(6, "", f"git_grep_hits[{label}]", len(hits))
    L += ["A listing by name cannot detect a held-out seed reaching an engine through a path it "
          "does not name (spec.md).", ""]

    # =============================================================================================
    # Line 7: the re-measured baselines against evidence/20's own testbed measurement
    # =============================================================================================
    L += ["## Line 7: the re-measured baselines against evidence/20's own testbed measurement "
          "(no pass or fail)", "",
          "Paired relative difference per baseline stage, `delay(s12)/delay(s10)-1` and "
          "`polls(s12)/polls(s10)-1`, 95 % interval from the same index matrix as lines 3 and 4, "
          "the seed as the unit carrying its s10 and s12 values together. s10 values read from "
          "../20/perrun.csv, never from the store. Computed above, before lines 3 and 5, so that "
          "an interval clear of zero could be noted beside both, as spec.md asks. "
          f"{n} of {SEEDS_WANTED} seeds; evidence/20's own columns are its 40-seed values.", "",
          "| stage | `d009cfb` delay s / polls | `c333655` delay s / polls | censored share "
          "`d009cfb` / `c333655` | delay difference, interval, half width | polls difference, "
          "interval, half width | spans zero |", "|---|---|---|---|---|---|---|"]
    for stage in BASELINE_STAGES:
        short = BASELINE_SHORT[stage]
        old_d, old_p = EV20_BASELINE[stage]
        r = line7[stage]
        if r is None:
            L.append(f"| `{short}` | {old_d:.3f} / {old_p:.2f} | HELD | HELD | HELD | HELD | "
                     "held |")
            rec(7, stage, "held_by", stage)
            continue
        L.append(f"| `{short}` | {old_d:.3f} / {old_p:.2f} | {r['new_d']:.3f} / {r['new_p']:.2f} | "
                 f"{fmt(r['old_cens'], 5)} / {fmt(censored[stage], 5)} | {pct(r['d_pt'])} % "
                 f"[{pct(r['d_lo'])}, {pct(r['d_hi'])}], {fmt(100 * r['d_hw'], 2)} pp | "
                 f"{pct(r['p_pt'])} % [{pct(r['p_lo'])}, {pct(r['p_hi'])}], "
                 f"{fmt(100 * r['p_hw'], 2)} pp | "
                 + (f"delay {'yes' if r['spans_d'] else 'no'}, polls "
                    f"{'yes' if r['spans_p'] else 'no'} |" if n >= SEEDS_WANTED else
                    f"incomplete ({n} of {SEEDS_WANTED} seeds) |"))
        rec(7, stage, "censored_share_s10", f"{r['old_cens']:.6f}")
        rec(7, stage, "delay_ratio_pct", f"{100 * r['d_pt']:.6f}")
        rec(7, stage, "delay_ratio_lo_pct", f"{100 * r['d_lo']:.6f}")
        rec(7, stage, "delay_ratio_hi_pct", f"{100 * r['d_hi']:.6f}")
        rec(7, stage, "delay_ratio_half_width_pp", f"{100 * r['d_hw']:.4f}")
        rec(7, stage, "polls_ratio_pct", f"{100 * r['p_pt']:.6f}")
        rec(7, stage, "polls_ratio_lo_pct", f"{100 * r['p_lo']:.6f}")
        rec(7, stage, "polls_ratio_hi_pct", f"{100 * r['p_hi']:.6f}")
        rec(7, stage, "polls_ratio_half_width_pp", f"{100 * r['p_hw']:.4f}")
        full = n >= SEEDS_WANTED
        rec(7, stage, "delay_spans_zero", ("yes" if r["spans_d"] else "no") if full else "incomplete")
        rec(7, stage, "polls_spans_zero", ("yes" if r["spans_p"] else "no") if full else "incomplete")
    L += ["", "spec.md: an interval clear of zero cannot be attributed from this line alone to "
              "the code or to the testbed; it says only that the two versions' baselines differ "
              "by that much."]

    # 2026-12-03 review fix: a defect did not stop the run, and when another STOP note existed the
    # block landed ahead of the defect list. spec.md (and `seam.md` 13.3) wants defects "written
    # first, before any other conclusion", so they open the STOP block, unread checks after them.
    head_notes = ([f"defect: {d}" for d in defects] + [f"check not read: {u}" for u in unread_notes])
    if head_notes:
        head_notes.append("stages held until the user has ruled on the above: "
                          + ", ".join(f"`{s}`" for s in sorted(stages_held)) + ".")
    if head_notes or all_stop_notes:
        L = ["# STOP", ""] + [f"- {x}" for x in head_notes + all_stop_notes] + [""] + L

    # ---- write out ---------------------------------------------------------------------------
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["line", "stage", "metric", "value", "note"])
        w.writeheader()
        w.writerows(out)
    text = "\n".join(L) + "\n"
    with open(os.path.join(HERE, "results.md"), "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
