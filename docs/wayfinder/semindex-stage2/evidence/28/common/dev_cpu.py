#!/usr/bin/env python3
"""CPU-only dev reference rows for evidence/28: the three fixed arms, F, and M_v2_full.

Uses evidence/26's eval_harness.py and m_v2_decider.py exactly as they stand (the
`evaluate_decider`/`make_const_*`/`make_f` functions, and `make_mv2_factory` with the
m_r1_full_128.npz weights that produced evidence/26's eval_m_v2_full.csv) -- only the seed
range and output location change, per evidence/28/spec.md section 2 ("exactly those code
paths with only the seed range changed").

No GPU involved and no `flock`, so this may run alongside a GPU job.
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


def parse_range(s):
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="71-80")
    ap.add_argument("--streams", default="0-39")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mv2-npz",
                     default=os.path.join(ROOT, "common/m_r1_full_128.npz"),
                     help="weights for M_v2_full (evidence/26's m_r1_full_128.npz)")
    args = ap.parse_args()

    seeds = EH.check_allowed_seeds(parse_range(args.seeds), "dev_cpu")
    streams = parse_range(args.streams)
    os.makedirs(args.out_dir, exist_ok=True)

    jobs = [
        ("const3.695", EH.make_const_3695),
        ("const6.000", EH.make_const_6000),
        ("const10.043", EH.make_const_10043),
        ("F", EH.make_f),
        ("M_v2_full", make_mv2_factory(args.mv2_npz)),
    ]
    for name, factory in jobs:
        t0 = time.time()
        rows = EH.evaluate_decider(name, factory, seeds, streams, n_workers=args.workers)
        out_path = os.path.join(args.out_dir, name + ".csv")
        EH.write_eval_csv(out_path, rows)
        s = EH.summarize_rows(rows)
        print(f"[{name}] {len(rows)} runs in {time.time() - t0:.1f}s: "
              f"score={s['mean_score_ms']:.3f} -> {out_path}")


if __name__ == "__main__":
    main()
