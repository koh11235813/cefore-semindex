"""evidence/33: whole-network wire bytes per run, joined with app-level bytes and ok rates.

evidence/31's wire31.py over evidence/33's stages: it is loaded from ../31 and run unchanged
except for the stage list, so the windowing, the wire arithmetic, the query_ana ok rates and
traffic31's app bytes are exactly evidence/31's. Run with `PYTHONPATH=<checkout>/src`:

    python3 -B wire33.py --store /home/lab_shared/ev33-runs --p 0.2 --seeds 201-240 \\
        --deadline-s 20 30 --zone zone1 --out /home/lab_shared/ev33-ana/wire
    python3 -B wire33.py --pilot --store /home/lab_shared/ev33-pilot --p 0.2 --seeds 71-80 \\
        --deadline-s 20 30 --zone zone1 --out /home/lab_shared/ev33-ana/pilot
    python3 -B wire33.py --selftest [--selftest-tsv <a wire_watch.sh file>]

The CSVs keep wire31's columns; the "arm" column holds the family label (u10, e10) and "bw" is
k100. Every stage name has 14 characters, so L_REF is set to the group length of the seeds scored
and wire_name_offset_hi_per_h0 is 0 by construction.
"""

from __future__ import annotations

import importlib.util
import os
import sys

FAMILIES = ("u10", "e10")
PERIODS = tuple((f"{p // 10}p{p % 10}", p / 10) for p in range(5, 15))  # ("0p5", 0.5) ... ("1p4", 1.4)
PILOT = (("s33u10t1p0k100", "u10", 1.0), ("s33u10r1p0k100", "u10r", 1.0), ("s33u10t1p1k100", "u10", 1.1))


def stages() -> list[tuple[str, str, float, str]]:
    """(stage, family, period_s, bw) for the 20 production stages of main33.sh, family then period."""
    return [(f"s33{fam}t{p}k100", fam, period, "k100") for fam in FAMILIES for p, period in PERIODS]


def pilot_stages() -> list[tuple[str, str, float, str]]:
    """(stage, label, period_s, bw) for the 3 pilot stages; the replicate's label is u10r."""
    return [(stage, label, period, "k100") for stage, label, period in PILOT]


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
    """Entry point: wire31's self-test, or wire31's scoring pass over evidence/33's stages."""
    argv = list(sys.argv[1:] if argv is None else argv)
    use_pilot = "--pilot" in argv
    if use_pilot:
        argv.remove("--pilot")
    w31 = _load_wire31()
    args = w31.parse_args(argv)
    if args.selftest:
        return w31.selftest(args.selftest_tsv)
    w31.stages = pilot_stages if use_pilot else stages
    seed = int(args.seeds[0].split("-")[0].split(",")[0])
    w31.L_REF = len(f"{w31.stages()[0][0]}_p020_seed{seed}")
    return w31.run(args)


if __name__ == "__main__":
    sys.exit(main())
