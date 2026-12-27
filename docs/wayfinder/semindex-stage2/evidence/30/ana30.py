"""evidence/30: score the 26 new interval-sensitivity arms together with the 8 evidence/29 arms.

Reuses evidence/29/query_ana.py verbatim for per-run scoring, window bytes, Wilson/bootstrap
intervals (BOOT_N = 2000, BOOT_SEED = 20261208) and Kaplan-Meier latency quantiles, so every
definition matches evidence/29 exactly.

Run with `PYTHONPATH=<checkout>/src`:

    python3 ana30.py \
        --ev29-store /home/lab_shared/ev29-runs \
        --ev30-store /home/lab_shared/ev30-runs \
        --p 0.2 --seeds 161-180 --deadline-s 20 30 --zone zone1 \
        --out /home/lab_shared/ev30-ana
    python3 ana30.py --selftest

Outputs in --out:
- runs.csv, records.csv, summary.csv, latency.csv (exact query_ana.py schema over all 68 stages)
- comparison.csv (summary.csv enriched with arm metadata: source, family, bw, period_s / rule params)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from semindex import evalagg


def _load_query_ana():
    """Import evidence/29/query_ana.py without duplicating any scoring code."""
    here = os.path.dirname(os.path.abspath(__file__))
    ev29_path = os.path.normpath(os.path.join(here, "..", "29", "query_ana.py"))
    spec = importlib.util.spec_from_file_location("ev29_query_ana", ev29_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {ev29_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qa = _load_query_ana()

BANDWIDTHS: tuple[tuple[str, str], ...] = (
    ("nobw", "no limit"),
    ("bw0p1", "100 kbps"),
)

# Exact grid strings matching main30.sh.
RULE_IMINS: tuple[tuple[str, float], ...] = (
    ("2p0", 2.0),
    ("2p7", 2.7),
    ("3p695", 3.695),
)
RULE_FACTORS: tuple[tuple[str, float], ...] = (
    ("1p25", 1.25),
    ("1p5", 1.5),
    ("2", 2.0),
    ("3", 3.0),
)
RULE_IMAXS: tuple[tuple[str, float], ...] = (
    ("6p0", 6.0),
    ("10p043", 10.043),
)


@dataclass(frozen=True)
class ArmSpec:
    arm: str
    source: str  # "ev29" or "ev30"
    prefix: str  # "s29" or "s30"
    family: str  # "full", "diff_fixed", "rule_reset"
    label: str
    period_s: float | None = None
    i_min_s: float | None = None
    factor: float | None = None
    i_max_s: float | None = None

    def stage(self, bw: str) -> str:
        return f"{self.prefix}{self.arm}_{bw}"


def build_arm_catalog() -> list[ArmSpec]:
    """Return the 34 arms in canonical comparison order: 3 full, 7 fixed diff, 24 rule_reset."""
    arms: list[ArmSpec] = [
        # Full-index sync (ev29, 3 periods)
        ArmSpec("full3p695", "ev29", "s29", "full", "full 3.695 s", period_s=3.695),
        ArmSpec("full6p0", "ev29", "s29", "full", "full 6.0 s", period_s=6.0),
        ArmSpec("full10p043", "ev29", "s29", "full", "full 10.043 s", period_s=10.043),
        # Fixed-period diff sync (ev29 3 + ev30 4 = 7 periods, sorted ascending)
        ArmSpec("b2p0", "ev30", "s30", "diff_fixed", "diff 2.0 s", period_s=2.0),
        ArmSpec("b2p7", "ev30", "s30", "diff_fixed", "diff 2.7 s", period_s=2.7),
        ArmSpec("b3p695", "ev29", "s29", "diff_fixed", "diff 3.695 s", period_s=3.695),
        ArmSpec("b5p0", "ev30", "s30", "diff_fixed", "diff 5.0 s", period_s=5.0),
        ArmSpec("b6p0", "ev29", "s29", "diff_fixed", "diff 6.0 s", period_s=6.0),
        ArmSpec("b7p4", "ev30", "s30", "diff_fixed", "diff 7.4 s", period_s=7.4),
        ArmSpec("b10p043", "ev29", "s29", "diff_fixed", "diff 10.043 s", period_s=10.043),
    ]
    # Reset-on-timeout poll-rule grid (24 points: 2 from ev29 + 22 from ev30)
    for max_s, imax in RULE_IMAXS:
        for min_s, imin in RULE_IMINS:
            for fac_s, fac in RULE_FACTORS:
                if min_s == "3p695" and max_s == "10p043" and fac_s == "2":
                    arms.append(
                        ArmSpec(
                            "t37r", "ev29", "s29", "rule_reset",
                            "T37r (3.695, x2, 10.043)",
                            i_min_s=imin, factor=fac, i_max_s=imax,
                        )
                    )
                elif min_s == "3p695" and max_s == "10p043" and fac_s == "1p5":
                    arms.append(
                        ArmSpec(
                            "f", "ev29", "s29", "rule_reset",
                            "F (3.695, x1.5, 10.043)",
                            i_min_s=imin, factor=fac, i_max_s=imax,
                        )
                    )
                else:
                    arm = f"r_{min_s}_f{fac_s}_m{max_s}"
                    arms.append(
                        ArmSpec(
                            arm, "ev30", "s30", "rule_reset",
                            f"rule ({imin:g}, x{fac:g}, {imax:g})",
                            i_min_s=imin, factor=fac, i_max_s=imax,
                        )
                    )
    return arms


ARMS: tuple[ArmSpec, ...] = tuple(build_arm_catalog())

COMPARISON_FIELDS = [
    "stage", "arm", "source", "family", "label", "bw", "bw_label",
    "period_s", "i_min_s", "factor", "i_max_s",
    *[c for c in qa.SUMMARY_FIELDS if c != "stage"],
]


def _stage_meta_map() -> dict[str, tuple[ArmSpec, str, str]]:
    out: dict[str, tuple[ArmSpec, str, str]] = {}
    for arm in ARMS:
        for bw, bw_label in BANDWIDTHS:
            out[arm.stage(bw)] = (arm, bw, bw_label)
    return out


def enrich_summary(summary_rows: list[dict]) -> list[dict]:
    """Attach parsed arm metadata columns to query_ana summary rows."""
    meta = _stage_meta_map()
    enriched = []
    for row in summary_rows:
        arm, bw, bw_label = meta[row["stage"]]
        enriched.append({
            "stage": row["stage"],
            "arm": arm.arm,
            "source": arm.source,
            "family": arm.family,
            "label": arm.label,
            "bw": bw,
            "bw_label": bw_label,
            "period_s": arm.period_s,
            "i_min_s": arm.i_min_s,
            "factor": arm.factor,
            "i_max_s": arm.i_max_s,
            **{k: v for k, v in row.items() if k != "stage"},
        })
    return enriched


def score_stores(
    ev29_store: str,
    ev30_store: str,
    p: float,
    seeds: list[int],
    deadlines: list[float],
    attr_filter: dict[str, str],
    *,
    drop_empty: bool = False,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    """Score all 68 stages across ev29_store and ev30_store using evidence/29 query_ana."""
    runs_rows: list[dict] = []
    record_rows: list[dict] = []
    stage_runs: dict[str, list[tuple[dict, dict]]] = {}
    seed_set = set(seeds)

    for arm in ARMS:
        store = ev29_store if arm.source == "ev29" else ev30_store
        for bw, _ in BANDWIDTHS:
            stage = arm.stage(bw)
            entries: list[tuple[dict, dict]] = []
            if store and os.path.isdir(store):
                for ref in evalagg.discover_runs(store, stage):
                    if ref.p != p or ref.seed not in seed_set:
                        continue
                    base = {"stage": stage, "p": ref.p, "seed": ref.seed}
                    try:
                        fields, scored = qa.analyze_one(ref, attr_filter, deadlines)
                    except qa.RunSkip as exc:
                        runs_rows.append({**base, "skip_reason": str(exc)})
                        continue
                    entries.append((fields, scored))
                    run_cols = {
                        **base,
                        **fields,
                        "n_h0_created_window": scored["n_h0_created_window"],
                        "n_all_created_window": scored["n_all_created_window"],
                        "control_bytes_sent_window": scored["control_bytes_sent_window"],
                        "bytes_per_h0_record": qa._ratio(
                            scored["control_bytes_sent_window"], scored["n_h0_created_window"]
                        ),
                        "bytes_per_record": qa._ratio(
                            scored["control_bytes_sent_window"], scored["n_all_created_window"]
                        ),
                    }
                    for d in deadlines:
                        runs_rows.append({**run_cols, "deadline_s": d, **scored["per_deadline"][d]})
                    record_rows.extend({**base, **r} for r in scored["records"])
            if entries or not drop_empty:
                stage_runs[stage] = entries

    summary, latency = qa.summarize(stage_runs, deadlines, seeds)
    comparison = enrich_summary(summary)
    return runs_rows, record_rows, summary, latency, comparison


def run(args: argparse.Namespace) -> int:
    attr_filter = {key: getattr(args, key) for key in qa.ATTR_KEYS if getattr(args, key) is not None}
    if not attr_filter:
        print("ana30: give at least one of --zone, --disaster, --media", file=sys.stderr)
        return 2
    seeds = qa.parse_seeds(args.seeds)
    deadlines = sorted(args.deadline_s)
    os.makedirs(args.out, exist_ok=True)
    runs_rows, record_rows, summary, latency, comparison = score_stores(
        args.ev29_store,
        args.ev30_store,
        args.p,
        seeds,
        deadlines,
        attr_filter,
        drop_empty=args.drop_empty,
    )
    for name, fields, rows in (
        ("runs.csv", qa.RUNS_FIELDS, runs_rows),
        ("records.csv", qa.RECORDS_FIELDS, record_rows),
        ("summary.csv", qa.SUMMARY_FIELDS, summary),
        ("latency.csv", qa.LATENCY_FIELDS, latency),
        ("comparison.csv", COMPARISON_FIELDS, comparison),
    ):
        evalagg._write_csv(os.path.join(args.out, name), fields, rows)

    skipped = [r for r in runs_rows if r.get("skip_reason")]
    n_scored = sum(1 for r in runs_rows if not r.get("skip_reason")) // max(len(deadlines), 1)
    incomplete = [
        (r["stage"], r["n_runs"])
        for r in summary
        if r["deadline_s"] == deadlines[0] and r["n_runs"] != len(seeds)
    ]
    print(
        f"ana30: {n_scored} runs scored across {len(summary) // max(len(deadlines), 1)} stages, "
        f"{len(skipped)} skipped, {len(incomplete)} stages incomplete (expected {len(seeds)} seeds)",
        file=sys.stderr,
    )
    for r in skipped:
        print(f"  skipped {r['stage']} p{r['p']:g} seed {r['seed']}: {r['skip_reason']}", file=sys.stderr)
    return 0


def selftest() -> int:
    # 1. Verify evidence/29 query_ana selftest passes untouched.
    assert qa.selftest() == 0

    # 2. Verify catalog counts: 8 ev29 + 26 ev30 = 34 arms (3 full, 7 diff_fixed, 24 rule_reset).
    assert len(ARMS) == 34, len(ARMS)
    ev29_arms = [a for a in ARMS if a.source == "ev29"]
    ev30_arms = [a for a in ARMS if a.source == "ev30"]
    assert len(ev29_arms) == 8, len(ev29_arms)
    assert len(ev30_arms) == 26, len(ev30_arms)
    assert sum(1 for a in ARMS if a.family == "full") == 3
    assert sum(1 for a in ARMS if a.family == "diff_fixed") == 7
    assert sum(1 for a in ARMS if a.family == "rule_reset") == 24
    # Every (i_min_s, factor, i_max_s) grid cell appears exactly once.
    grid = {(a.i_min_s, a.factor, a.i_max_s) for a in ARMS if a.family == "rule_reset"}
    assert len(grid) == 24, len(grid)

    # 3. Cross-check all 52 ev30 stage names against main30.sh --print 161.
    here = os.path.dirname(os.path.abspath(__file__))
    main30 = os.path.join(here, "main30.sh")
    out = subprocess.check_output(["bash", main30, "--print", "161"], text=True)
    printed_stages = []
    for line in out.splitlines():
        if not line.startswith("env "):
            continue
        toks = line.split()
        printed_stages.append(toks[toks.index("--stage") + 1])
    expected_ev30 = [a.stage(bw) for a in ev30_arms for bw, _ in BANDWIDTHS]
    assert set(printed_stages) == set(expected_ev30), (
        set(printed_stages) ^ set(expected_ev30)
    )
    assert len(printed_stages) == 52

    # 4. Synthetic enrichment & CSV write check.
    with tempfile.TemporaryDirectory() as td:
        runs_rows, record_rows, summary, latency, comp = score_stores(
            td, td, 0.2, [161, 162], [20.0, 30.0], {"zone": "zone1"}, drop_empty=False
        )
        assert len(summary) == 68 * 2
        assert len(comp) == 68 * 2
        assert comp[0]["arm"] == "full3p695" and comp[0]["source"] == "ev29"
    print("ana30 selftest: ok")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true", help="verify arm catalog, main30.sh parity, and query_ana")
    parser.add_argument("--ev29-store", help="evidence/29 evalrun store root")
    parser.add_argument("--ev30-store", help="evidence/30 evalrun store root")
    parser.add_argument("--p", type=float, default=0.2, help="disconnect rate directory (default 0.2)")
    parser.add_argument("--seeds", nargs="+", default=["161-180"], help="seeds or ranges (default 161-180)")
    parser.add_argument("--deadline-s", type=float, nargs="+", default=[20.0, 30.0], help="deadlines D in seconds")
    for key in qa.ATTR_KEYS:
        parser.add_argument(f"--{key}", help=f"filter: records whose {key} equals this")
    parser.add_argument("--out", help="output directory for CSVs")
    parser.add_argument("--drop-empty", action="store_true", help="omit stages with 0 runs (for mid-sweep checks)")
    args = parser.parse_args(argv)
    if not args.selftest:
        missing = [o for o in ("ev29_store", "ev30_store", "out") if getattr(args, o) is None]
        if missing:
            parser.error("missing " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return selftest() if args.selftest else run(args)


if __name__ == "__main__":
    sys.exit(main())
