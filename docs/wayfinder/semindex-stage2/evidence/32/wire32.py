"""evidence/32: whole-network wire bytes per run, joined with app-level bytes and ok rates.

evidence/31's wire31.py over evidence/32's stages: it is loaded from ../31 and run unchanged
except for the stage list, so the windowing, the wire arithmetic, the query_ana ok rates and
traffic31's app bytes are exactly evidence/31's. Run with `PYTHONPATH=<checkout>/src`:

    python3 -B wire32.py --store /home/lab_shared/ev32-runs --p 0.2 --seeds 181-200 \\
        --deadline-s 20 30 --zone zone1 --out /home/lab_shared/ev32-ana/wire
    python3 -B wire32.py --selftest [--selftest-tsv <a wire_watch.sh file>]

The CSVs keep wire31's columns; for evidence/32 the "arm" column holds the family label
(u10, e10, g10, e20) and "bw" the kbps label (k010, k030, k100). Stages with no run under
--store (stage 2 or 3 not run yet) come out as rows with n_runs 0.

Every evidence/32 stage name has 14 characters, so the group name is 27 characters for
seeds 181-200 (26 for the dev seeds 71-80) in every cell: L_REF is set to the group length
of the seeds scored, which makes wire_name_offset_hi_per_h0 0 by construction.
"""

from __future__ import annotations

import importlib.util
import os
import sys

FAMILIES = ("u10", "e10", "g10")
PERIODS = (("1p0", 1.0), ("1p5", 1.5), ("2p0", 2.0), ("3p0", 3.0))
BWS = ("k010", "k030", "k100")


def stages() -> list[tuple[str, str, float, str]]:
    """(stage, family, period_s, bw) for the 40 stages of main32.sh, stage 1, 2, then 3."""
    out = [(f"s32{fam}t{p}{bw}", fam, period, bw) for fam in FAMILIES for bw in BWS for p, period in PERIODS]
    out += [(f"s32e20t{p}k100", "e20", period, "k100") for p, period in PERIODS]
    return out


def _load_wire31():
    """Import evidence/31's wire31.py by path; it loads its own siblings relative to itself."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "31", "wire31.py")
    spec = importlib.util.spec_from_file_location("ev31_wire31", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    """Entry point: wire31's self-test, or wire31's scoring pass over evidence/32's stages."""
    w31 = _load_wire31()
    args = w31.parse_args(argv)
    if args.selftest:
        return w31.selftest(args.selftest_tsv)
    w31.stages = stages
    seed = int(args.seeds[0].split("-")[0].split(",")[0])
    w31.L_REF = len(f"{stages()[0][0]}_p020_seed{seed}")
    return w31.run(args)


if __name__ == "__main__":
    sys.exit(main())
