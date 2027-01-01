"""Tests for evidence/39's verdicts: the t interval, the decision words and the completeness check."""

import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ana39  # noqa: E402

c38 = ana39.c38


def t_cdf(x, df, steps=20000):
    """Student t distribution function by Simpson's rule on its density, for checking constants."""
    k = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(
        df * math.pi
    )
    h = x / steps
    f = [k * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(steps + 1)]
    return 0.5 + h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))


def cells_for(counts_by_cell):
    """Loaded-style cells in which every seed of spec.md's design carries the given counts."""
    cells = {}
    for (fam, arm), seeds in ana39.DESIGN.items():
        for D in (20, 30):
            counts = counts_by_cell.get((fam, arm), counts_by_cell["default"])
            per = {k: np.zeros(len(ana39.SEEDS)) for k in counts}
            for seed in seeds:
                for k, v in counts.items():
                    per[k][ana39.SEEDS.index(seed)] = v
            cells[fam, arm, c38.KBIT, D] = per
    return cells


def test_the_t_points_are_student_t_quantiles():
    """T975 holds the 97.5 % points of Student's t for 39 and 19 degrees of freedom."""
    for df, t in ana39.T975.items():
        assert abs(t_cdf(t, df) - 0.975) < 1e-5


def test_the_t_interval_is_centred_on_the_point_and_widened_for_few_seeds():
    """The t interval is the point plus or minus t times the resample spread scaled by sqrt(n/(n-1))."""
    b = np.array([0.0, 0.2] * 1000)
    (_, _), (lo, hi) = ana39.intervals(0.1, b, 20)
    half = 2.09302 * b.std(ddof=1) * math.sqrt(20 / 19)
    assert (lo, hi) == pytest.approx((0.1 - half, 0.1 + half))


def test_a_lower_end_passes_only_when_both_intervals_clear_it():
    """spec.md passes a lower end only if the percentile and the t interval both lie above it."""
    assert ana39.above([(0.01, 0.2), (0.02, 0.3)])
    assert not ana39.above([(0.01, 0.2), (-0.01, 0.3)])
    assert ana39.below([(-0.2, -0.01), (-0.3, -0.02)], 0.0)
    assert not ana39.above([(-0.12, 0.0), (-0.09, 0.0)], ana39.MARGIN)


def test_counts_missing_a_seed_of_the_design_are_named():
    """A cell of spec.md's design with no targets on some seed is reported, so no zeros get counted."""
    counts = {
        "default": {
            "n": 20,
            "found": 16,
            "ok": 10,
            "unreached": 6,
            "path_up": 4,
            "no_path": 2,
            "left5": 12,
            "got5": 8,
        }
    }
    cells = cells_for(counts)
    assert ana39.missing(cells) == []
    cells["g10", "dn", c38.KBIT, 30]["n"][ana39.SEEDS.index(300)] = 0
    del cells["e20", "fs", c38.KBIT, 20]
    gone = ana39.missing(cells)
    assert "g10 dn D=30 seed 300" in gone
    assert "e20 fs D=20 seed 281" in gone
    assert len(gone) == 1 + len(ana39.E20_SEEDS)


def test_the_verdicts_follow_spec_md():
    """Equal counts everywhere: no squeeze gap, no share effect, no discovery loss, as spec.md words it."""
    counts = {
        "default": {
            "n": 20,
            "found": 16,
            "ok": 10,
            "unreached": 6,
            "path_up": 4,
            "no_path": 2,
            "left5": 12,
            "got5": 8,
        }
    }
    lines = ana39.verdicts(cells_for(counts))
    assert (
        lines[-2]
        == "ANSWER K: evidence/38's differences were not confirmed on these seeds"
    )
    assert lines[-1] == (
        "ANSWER E: e20 squeeze not shown, share not shown to restore, discovery loss not large; "
        "the paper's claim is not shown under e20"
    )


def test_seedcounts38_counts_the_given_seeds_in_the_layout_ana39_loads(tmp_path):
    """seedcounts38 --seeds 281-320 counts evidence/39's records, and ana39 loads them per seed."""
    run = tmp_path / "store" / "s39p00fnk0100" / "p0" / "281"
    run.mkdir(parents=True)
    (run / "x.experiment.json").write_text(json.dumps({"events": []}))
    records = tmp_path / "records.csv"
    head = [
        "match",
        "seed",
        "stage",
        "p",
        "created_s",
        "stored_latency_s",
        "fetched_latency_s",
    ]
    with open(records, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerow(
            ["True", 281, "s39p00fnk0100", 0, 10, 5, 8]
        )  # found, then fetched in 3 s
        w.writerow(["True", 281, "s39p00fnk0100", 0, 20, 12, 25])  # fetched after 20 s
        w.writerow(["True", 281, "s39p00fnk0100", 0, 30, "", ""])  # never found
        w.writerow(["True", 241, "s39p00fnk0100", 0, 10, 5, 8])  # not one of the seeds
        w.writerow(["False", 281, "s39p00fnk0100", 0, 10, 5, 8])  # not a target
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(here, "..", "38", "seedcounts38.py"),
            "--store",
            str(tmp_path / "store"),
            "--records",
            str(records),
            "--seeds",
            "281-320",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (tmp_path / "seedcounts.csv").write_text(out)
    cells = c38.load(tmp_path / "seedcounts.csv")
    d20, d30 = (cells["p00", "fn", 100, D] for D in (20, 30))
    got = {k: int(d20[k][0]) for k in d20}
    assert got == {
        "n": 3,
        "found": 2,
        "ok": 1,
        "unreached": 1,
        "path_up": 1,
        "no_path": 0,
        "left5": 2,
        "got5": 1,
    }
    assert (int(d30["ok"][0]), int(d30["unreached"][0])) == (2, 0)
    assert all(int(d20["n"][i]) == 0 for i in range(1, len(ana39.SEEDS)))
