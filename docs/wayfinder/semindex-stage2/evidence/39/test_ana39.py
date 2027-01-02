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


def cells_from(counts_of, at_30=None):
    """Loaded-style cells whose counts on each seed of spec.md's design are counts_of(fam, arm, seed).

    at_30, when given, takes the place of counts_of at D = 30 s.
    """
    cells = {}
    for (fam, arm), seeds in ana39.DESIGN.items():
        for D, of in ((20, counts_of), (30, at_30 or counts_of)):
            per = {k: np.zeros(len(ana39.SEEDS)) for k in of(fam, arm, seeds[0])}
            for seed in seeds:
                for k, v in of(fam, arm, seed).items():
                    per[k][ana39.SEEDS.index(seed)] = v
            cells[fam, arm, c38.KBIT, D] = per
    return cells


def word(line):
    """The verdict word after a line's last arrow."""
    return line.rsplit(" -> ", 1)[1]


def counts(found, ok, path_up, no_path, n=20):
    """One seed's counts from its found, ok and the two kinds of miss; unreached is their sum."""
    assert found == ok + path_up + no_path
    return {
        "n": n,
        "found": found,
        "ok": ok,
        "unreached": path_up + no_path,
        "path_up": path_up,
        "no_path": no_path,
        "left5": found,
        "got5": ok,
    }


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
        "ANSWER E: E1 does not pass, E2 does not pass, discovery loss not large; "
        "the paper's claim is not shown under e20, and e20 is not called a squeeze"
    )


K_SQUEEZE = "ANSWER K: the squeeze is larger under exponential and lognormal outages than with none"
K_NO_SQUEEZE = (
    "ANSWER K: fn - dn unreached is larger under exponential and lognormal outages than with "
    "none, but a rise while the path was up is not shown, so it is not called a squeeze"
)


@pytest.mark.parametrize(
    ("e10_rise", "g10_rise", "answer"),
    [
        (4, 4, K_SQUEEZE),
        (4, 0, K_NO_SQUEEZE),
        (0, 4, K_NO_SQUEEZE),
        (0, 0, K_NO_SQUEEZE),
    ],
)
def test_k_is_called_a_squeeze_only_when_both_path_up_parts_rise(
    e10_rise, g10_rise, answer
):
    """K1 and K2 pass on unreached either way; only a path_up rise under both shapes makes it a squeeze."""

    def counts_of(fam, arm, seed):
        """fn misses 6-8 more under e10 and g10, the rise of them while the path was up."""
        if arm == "fn" and fam in ("e10", "g10"):
            rise = e10_rise if fam == "e10" else g10_rise
            extra = 6 + seed % 3
            return counts(16, 14 - extra, 2 + rise, extra - rise)
        return counts(16, 14, 2, 0)

    lines = ana39.verdicts(cells_from(counts_of))
    assert [word(x) for x in lines[:4]] == [
        "passes",
        "passes",
        "above 0" if e10_rise else "not above 0",
        "above 0" if g10_rise else "not above 0",
    ]
    assert lines[-2] == answer


def test_k_and_its_path_up_parts_are_read_at_20_s_against_no_outage_over_all_40_seeds():
    """The gap sits only at D = 20 s, only against p00 (u10 matches e10 and g10) and on seeds 301-320."""

    def counts_of(fam, arm, seed):
        """fn misses 8 more under e10, g10 and u10 on seeds 301-320, 4 of them while the path was up."""
        if arm == "fn" and fam in ("e10", "g10", "u10") and seed > 300:
            return counts(16, 6, 6, 4)
        return counts(16, 14, 2, 0)

    lines = ana39.verdicts(
        cells_from(counts_of, at_30=lambda fam, arm, seed: counts(16, 14, 2, 0))
    )
    assert [word(x) for x in lines[:4]] == ["passes", "passes", "above 0", "above 0"]
    assert lines[-2] == K_SQUEEZE


def test_a_path_up_part_above_0_on_the_percentile_interval_alone_is_not_a_rise():
    """spec.md asks both intervals: here the percentile lower end lies above 0 and the t one below."""
    up = dict.fromkeys(range(281, 321), 0) | {282: 5, 300: 1, 303: 4, 308: 3}

    def counts_of(fam, arm, seed):
        """fn misses 6-8 more under e10 and g10; on four seeds a few of them came while the path was up."""
        if arm == "fn" and fam in ("e10", "g10"):
            extra = 6 + seed % 3
            return counts(16, 14 - extra, 2 + up[seed], extra - up[seed])
        return counts(16, 14, 2, 0)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana39.squeeze_gap(cells, "e10", "path_up")[1]
    assert plo > 0 > tlo
    lines = ana39.verdicts(cells)
    assert [word(x) for x in lines[:4]] == [
        "passes",
        "passes",
        "not above 0",
        "not above 0",
    ]
    assert lines[-2] == K_NO_SQUEEZE


def test_a_k_gap_above_0_on_the_percentile_interval_alone_does_not_pass():
    """The same spread on unreached itself: percentile lower end above 0, t one below, so no pass."""
    up = dict.fromkeys(range(281, 321), 0) | {282: 5, 300: 1, 303: 4, 308: 3}

    def counts_of(fam, arm, seed):
        """fn misses a few more under e10 and g10 on four seeds, all while the path was up."""
        if arm == "fn" and fam in ("e10", "g10"):
            return counts(16, 14 - up[seed], 2 + up[seed], 0)
        return counts(16, 14, 2, 0)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana39.squeeze_gap(cells, "e10")[1]
    assert plo > 0 > tlo
    lines = ana39.verdicts(cells)
    assert [word(x) for x in lines[:2]] == ["does not pass", "does not pass"]
    assert (
        lines[-2]
        == "ANSWER K: evidence/38's differences were not confirmed on these seeds"
    )


SKEWED = (292, 298, 318)


def test_a_k_gap_above_0_on_the_t_interval_alone_does_not_pass():
    """The mirror case: three seeds far the other way skew the resamples, so the t lower end lies
    above 0 and the percentile one below, and K1 does not pass."""

    def counts_of(fam, arm, seed):
        """n 40; fn misses 1 more with no path under e10 (5 fewer on three seeds) and 4 more under g10."""
        if arm == "dn":
            return counts(36, 34, 2, 0, n=40)
        more = {"e10": -5 if seed in SKEWED else 1, "g10": 4}.get(fam, 0)
        return counts(36, 8 - more, 14, 14 + more, n=40)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana39.squeeze_gap(cells, "e10")[1]
    assert plo < 0 < tlo
    lines = ana39.verdicts(cells)
    assert [word(x) for x in lines[:2]] == ["does not pass", "passes"]
    assert lines[-2] == (
        "ANSWER K: only K2 (g10) passed; the two shapes are not confirmed together"
    )


def test_a_path_up_part_above_0_on_the_t_interval_alone_is_not_a_rise():
    """The same skew in e10's path_up part while unreached rises by 4 on every seed: K1 and K2
    pass, but K is not called a squeeze."""

    def counts_of(fam, arm, seed):
        """n 40; fn misses 4 more under e10 and g10, under e10 with 1 more of all misses while the
        path was up (5 fewer on three seeds)."""
        if arm == "dn":
            return counts(36, 34, 2, 0, n=40)
        if fam == "e10":
            more = -5 if seed in SKEWED else 1
            return counts(36, 4, 14 + more, 18 - more, n=40)
        if fam == "g10":
            return counts(36, 4, 18, 14, n=40)
        return counts(36, 8, 14, 14, n=40)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana39.squeeze_gap(cells, "e10", "path_up")[1]
    assert plo < 0 < tlo
    lines = ana39.verdicts(cells)
    assert [word(x) for x in lines[:4]] == [
        "passes",
        "passes",
        "not above 0",
        "above 0",
    ]
    assert lines[-2] == K_NO_SQUEEZE


@pytest.mark.parametrize(
    ("shape", "words", "answer"),
    [
        (
            "e10",
            ["passes", "does not pass"],
            "ANSWER K: only K1 (e10) passed; the two shapes are not confirmed together",
        ),
        (
            "g10",
            ["does not pass", "passes"],
            "ANSWER K: only K2 (g10) passed; the two shapes are not confirmed together",
        ),
    ],
)
def test_one_shape_passing_alone_is_not_written_as_both(shape, words, answer):
    """A lone pass names its shape and keeps the two shapes apart, whatever path_up does."""

    def counts_of(fam, arm, seed):
        """fn misses 8 more under one shape only, 4 of them while the path was up."""
        if arm == "fn" and fam == shape:
            return counts(16, 6, 6, 4)
        return counts(16, 14, 2, 0)

    lines = ana39.verdicts(cells_from(counts_of))
    assert [word(x) for x in lines[:2]] == words
    assert lines[-2] == answer


def e20_counts(fn, fs, dn=None):
    """counts_of with e20's fn, fs and dn counts from these, and 16 found, 14 ok elsewhere."""

    def counts_of(fam, arm, seed):
        """One seed's counts for one cell."""
        if fam == "e20" and arm == "fn":
            return fn(seed)
        if fam == "e20" and arm == "fs":
            return fs(seed)
        if fam == "e20" and arm == "dn" and dn is not None:
            return dn(seed)
        return counts(16, 14, 2, 0)

    return counts_of


def fs_finding(found):
    """fs's counts when it finds found(seed) names and gets all but one of their bodies."""
    return lambda seed: counts(found(seed), found(seed) - 1, 1, 0)


def squeezed(seed):
    """fn's counts under e20 when it misses 6 more than dn, 4 of them while the path was up."""
    return counts(16, 8, 6, 2)


NOT_SHOWN = "the paper's claim is not shown under e20, and e20 is not called a squeeze"


@pytest.mark.parametrize(
    ("fn", "fs", "dn", "words", "answer"),
    [
        (
            squeezed,
            fs_finding(lambda seed: 16),
            None,
            ["passes", "passes", "not large"],
            "ANSWER E: E1 passes, E2 passes, discovery loss not large; "
            "the paper's claim holds under e20",
        ),
        (
            squeezed,
            fs_finding(lambda seed: 12 + seed % 2),
            None,
            ["passes", "passes", "large"],
            "ANSWER E: E1 passes, E2 passes, discovery loss large; "
            "the paper's claim holds under e20, written with its loss of discovery beside it",
        ),
        (
            squeezed,
            fs_finding(lambda seed: 13 + 2 * (seed % 2)),
            None,
            ["passes", "passes", "undecided"],
            "ANSWER E: E1 passes, E2 passes, discovery loss undecided; the paper's claim holds "
            "under e20, written with its loss of discovery undecided and its interval",
        ),
        (
            squeezed,
            squeezed,
            None,
            ["passes", "does not pass", "not large"],
            "ANSWER E: E1 passes, E2 does not pass, discovery loss not large; "
            + NOT_SHOWN,
        ),
        (
            lambda seed: counts(16, 14, 2, 0),
            lambda seed: counts(16, 16, 0, 0),
            None,
            ["does not pass", "passes", "not large"],
            "ANSWER E: E1 does not pass, E2 passes, discovery loss not large; "
            + NOT_SHOWN,
        ),
        (
            lambda seed: counts(16, 8, 2, 6),
            fs_finding(lambda seed: 16),
            None,
            ["does not pass", "passes", "not large"],
            "ANSWER E: E1 does not pass, E2 passes, discovery loss not large; "
            + NOT_SHOWN,
        ),
        (
            lambda seed: counts(16, 12, 4, 0),
            fs_finding(lambda seed: 16),
            lambda seed: counts(16, 12, 2, 2),
            ["does not pass", "passes", "not large"],
            "ANSWER E: E1 does not pass, E2 passes, discovery loss not large; "
            + NOT_SHOWN,
        ),
        (
            squeezed,
            lambda seed: counts(18, 10, 6, 2),
            None,
            ["passes", "does not pass", "not large"],
            "ANSWER E: E1 passes, E2 does not pass, discovery loss not large; "
            + NOT_SHOWN,
        ),
        (
            squeezed,
            lambda seed: counts(15, 8, 5, 2),
            None,
            ["passes", "does not pass", "not large"],
            "ANSWER E: E1 passes, E2 does not pass, discovery loss not large; "
            + NOT_SHOWN,
        ),
    ],
)
def test_e_is_read_as_evidence_34_reads_v1_to_v3(fn, fs, dn, words, answer):
    """E1 and E2 each need both their quantities; the claim needs E1 and E2, and a large or
    undecided loss of discovery is written beside it."""
    lines = ana39.verdicts(cells_from(e20_counts(fn, fs, dn)))
    assert lines[6] == f"E1 both lower ends above 0 -> {words[0]}"
    assert lines[9] == (
        f"E2 ok lower end above 0, unreached upper end below 0 -> {words[1]}"
    )
    assert word(lines[10]) == words[2]
    assert lines[-1] == answer


def test_e1_above_0_on_the_percentile_interval_alone_does_not_pass():
    """fn - dn unreached and path_up under e20 clear 0 on the percentile interval only, so E1
    does not pass."""
    up = [int(x) for x in "0 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 4 0 0 1".split()]
    cells = cells_from(
        e20_counts(
            lambda seed: counts(16, 14 - up[seed - 281], 2 + up[seed - 281], 0),
            fs_finding(lambda seed: 16),
        )
    )
    (plo, _), (tlo, _) = ana39.e20(cells, ("fn", "dn"), "path_up")[1]
    assert plo > 0 > tlo
    assert ana39.verdicts(cells)[6] == "E1 both lower ends above 0 -> does not pass"


def test_e2_above_0_on_the_percentile_interval_alone_does_not_pass():
    """fs - fn ok under e20 clears 0, and unreached stays below it, on the percentile interval
    only, so E2 does not pass."""
    gain = [int(x) for x in "0 0 0 0 0 0 4 0 0 2 0 0 0 0 1 0 0 0 2 0".split()]
    cells = cells_from(
        e20_counts(
            squeezed,
            lambda seed: counts(16, 8 + gain[seed - 281], 6 - gain[seed - 281], 2),
        )
    )
    (plo, _), (tlo, _) = ana39.e20(cells, ("fs", "fn"), "ok")[1]
    assert plo > 0 > tlo
    assert ana39.verdicts(cells)[9] == (
        "E2 ok lower end above 0, unreached upper end below 0 -> does not pass"
    )


def test_e_is_read_at_20_s():
    """At D = 30 s every e20 arm is alike, so only a reading at D = 20 s passes E1 and E2."""
    lines = ana39.verdicts(
        cells_from(
            e20_counts(squeezed, fs_finding(lambda seed: 16)),
            at_30=lambda fam, arm, seed: counts(16, 14, 2, 0),
        )
    )
    assert lines[-1] == (
        "ANSWER E: E1 passes, E2 passes, discovery loss not large; "
        "the paper's claim holds under e20"
    )


def test_a_loss_of_discovery_clear_of_the_margin_on_the_percentile_interval_alone_is_undecided():
    """spec.md decides E3 on both intervals: here only the percentile lower end lies above -0.10."""
    found = [
        int(x)
        for x in "14 14 13 14 14 15 14 14 16 13 15 14 14 14 16 16 14 15 14 15".split()
    ]
    cells = cells_from(e20_counts(squeezed, fs_finding(lambda seed: found[seed - 281])))
    (plo, _), (tlo, _) = ana39.e20(cells, ("fs", "fn"), "found")[1]
    assert plo > ana39.MARGIN > tlo
    assert ana39.verdicts(cells)[-1] == (
        "ANSWER E: E1 passes, E2 passes, discovery loss undecided; the paper's claim holds "
        "under e20, written with its loss of discovery undecided and its interval"
    )


def test_a_loss_of_discovery_beyond_the_margin_on_the_percentile_interval_alone_is_undecided():
    """The other side of -0.10: only the percentile upper end lies below it, so the loss is not
    called large."""
    found = [
        int(x)
        for x in "15 14 14 13 13 15 15 14 13 13 14 12 14 14 14 14 14 13 12 12".split()
    ]
    cells = cells_from(e20_counts(squeezed, fs_finding(lambda seed: found[seed - 281])))
    (_, phi), (_, thi) = ana39.e20(cells, ("fs", "fn"), "found")[1]
    assert phi < ana39.MARGIN < thi
    assert ana39.verdicts(cells)[-1] == (
        "ANSWER E: E1 passes, E2 passes, discovery loss undecided; the paper's claim holds "
        "under e20, written with its loss of discovery undecided and its interval"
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
