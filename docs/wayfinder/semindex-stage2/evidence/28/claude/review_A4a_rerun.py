#!/usr/bin/env python3
"""Rescore one M_v2-format .npz on dev 71-80 x streams 0-39, the way common/dev_cpu.py scores M_v2_full.

Why a separate file: the review of agy's A4a must load A4a.npz through exactly the frozen
evidence/26 path (eval_harness.evaluate_decider + m_v2_decider.make_mv2_factory) in a fresh
process, without A4_train_eval.py's extra sys.path entries or its in-process training state.
The import/env block below is a copy of dev_cpu.py's so the two cannot differ in module resolution.
"""
import argparse
import os
import sys
import time

ROOT = os.environ.get("ROOT", "/tmp/ev28")
REPO = os.path.realpath(os.path.join(ROOT, "repo"))
os.environ.setdefault("SEMINDEX_REPO", REPO)
if "STORE" not in os.environ and os.path.isdir(os.path.join(ROOT, "store")):
    os.environ["STORE"] = os.path.join(ROOT, "store")

EV26 = os.path.join(REPO, "docs/wayfinder/semindex-stage2/evidence/26")
if EV26 not in sys.path:
    sys.path.insert(0, EV26)

import eval_harness as EH  # noqa: E402
from m_v2_decider import make_mv2_factory  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--name", required=True, help="decider column value, must match the CSV compared against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    seeds = EH.check_allowed_seeds(list(range(71, 81)), "review_A4a_rerun")
    streams = list(range(40))
    t0 = time.time()
    rows = EH.evaluate_decider(args.name, make_mv2_factory(args.npz), seeds, streams, n_workers=args.workers)
    EH.write_eval_csv(args.out, rows)
    s = EH.summarize_rows(rows)
    print(f"[{args.name}] {len(rows)} runs in {time.time() - t0:.1f}s: "
          f"score={s['mean_score_ms']:.3f} -> {args.out}  modules: {EH.__file__} {sys.modules['m_v2_decider'].__file__}")


if __name__ == "__main__":
    main()
