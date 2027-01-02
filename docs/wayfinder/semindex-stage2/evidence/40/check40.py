"""evidence/40: whether a store holds exactly the runs spec.md asks for, each one countable.

    python3 -B check40.py /home/lab_shared/ev40-runs             the sweep's 480 runs
    python3 -B check40.py --smoke /home/lab_shared/ev40-smoke    the smoke's 4

Prints one line per problem, then a summary, and exits 1 if there is any problem. spec.md counts
a run only if evalvalid passed it with no flag, it ran on ReCefore a54da93 with neither tree
changed, and share_watch.sh sampled it with no gap over 2 s and never tried to build a share (no
applied or failed line). main40.sh skips a DONE run when started again and leaves the first try
of a redone run in its log, so the store is checked as a whole instead: before scoring and after
every redo.
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "34"))
from stalls34 import MAX_GAP_S, longest_gap  # noqa: E402  evidence/34's stall rule, unchanged

RECEFORE_COMMIT = "a54da931d9a5d5bd04c2a033a7e1eca05fb5b81c"
# The cells and seeds of spec.md's sweep, and of its smoke.
SWEEP = {
    (fam, arm): range(321, 381)
    for fam in ("p00", "u10", "e10", "g10")
    for arm in ("fn", "dn")
}
SMOKE = {(fam, arm): range(71, 72) for fam in ("p00", "e10") for arm in ("fn", "dn")}


def stage(fam, arm):
    """main40.sh's stage name for one cell."""
    return f"s40{fam}{arm}k0100"


def run_dir(store, fam, arm, seed):
    """Where evalrun keeps one run: no outage under p0, the outage families under p0.2."""
    p = "p0" if fam == "p00" else "p0.2"
    return os.path.join(store, stage(fam, arm), p, str(seed))


def share_tsv(store, fam, arm, seed):
    """Where main40.sh has share_watch.sh write one run's samples."""
    return os.path.join(store, "_share", f"{stage(fam, arm)}_seed{seed}.tsv")


def meta_problems(meta):
    """What in one run's meta.json keeps spec.md from counting it."""
    bad = []
    v = meta.get("validity") or {}
    if v.get("valid") is not True or v.get("flags"):
        bad.append(f"valid {v.get('valid')} flags {v.get('flags')}")
    if meta.get("recefore_git_commit") != RECEFORE_COMMIT:
        bad.append(f"ReCefore at {meta.get('recefore_git_commit')}")
    for tree in ("semindex", "recefore"):
        if meta.get(f"{tree}_git_dirty") is not False:
            bad.append(f"{tree}_git_dirty {meta.get(f'{tree}_git_dirty')}")
    return bad


def share_problems(path):
    """What in one run's share_watch.sh samples keeps spec.md from counting it."""
    if not os.path.exists(path):
        return ["no share_watch.sh samples"]
    bad = []
    gap = longest_gap(path)
    if gap > MAX_GAP_S:
        bad.append(f"stalled, longest gap {gap:.1f} s")
    # Mode none writes no applied or failed line; one means share_watch.sh ran in another mode, so
    # the run is not the fn or dn arm spec.md counts.
    with open(path) as f:
        built = sum(line.split("\t")[1] in ("applied", "failed") for line in f)
    if built:
        bad.append(f"share_watch.sh tried to build a share on {built} ports")
    return bad


def extras(store, design):
    """Run directories and sample files in the store that the design does not hold."""
    runs = {
        run_dir(store, *cell, seed) for cell, seeds in design.items() for seed in seeds
    }
    tsvs = {
        share_tsv(store, *cell, seed)
        for cell, seeds in design.items()
        for seed in seeds
    }
    found = set()
    for st in sorted(os.listdir(store)):
        if not st.startswith("s40"):
            continue
        for p in os.listdir(os.path.join(store, st)):
            for seed in os.listdir(os.path.join(store, st, p)):
                found.add(os.path.join(store, st, p, seed))
    share = os.path.join(store, "_share")
    if os.path.isdir(share):
        found |= {os.path.join(share, f) for f in os.listdir(share)}
    return sorted(found - runs - tsvs)


def problems(store, design):
    """(problem lines, count of semindex commits the runs record) for one store."""
    out, commits = [], Counter()
    for (fam, arm), seeds in design.items():
        for seed in seeds:
            d = run_dir(store, fam, arm, seed)
            if not os.path.exists(os.path.join(d, "DONE")):
                out.append(f"{d}: not run")
                continue
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
            commits[meta.get("semindex_git_commit")] += 1
            out += [f"{d}: {b}" for b in meta_problems(meta)]
            tsv = share_tsv(store, fam, arm, seed)
            out += [f"{tsv}: {b}" for b in share_problems(tsv)]
    out += [f"{x}: not in spec.md's design" for x in extras(store, design)]
    return out, commits


def main():
    """Print every problem in the store and a summary; exit 1 if there is any problem."""
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument(
        "--smoke", action="store_true", help="the smoke's 4 runs, not the sweep's 480"
    )
    a = ap.parse_args()
    design = SMOKE if a.smoke else SWEEP
    bad, commits = problems(a.store, design)
    for line in bad:
        print(line)
    runs = sum(len(seeds) for seeds in design.values())
    made = ", ".join(f"{c} x{n}" for c, n in sorted(commits.items(), key=str))
    print(
        f"check40: {runs} runs in the design, {len(bad)} problems; semindex commits: {made}"
    )
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
