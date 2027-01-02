"""Tests for evidence/40's verdicts: the t interval, the decision words and the completeness check."""

import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ana40  # noqa: E402

c38 = ana40.c38
HERE = os.path.dirname(os.path.abspath(__file__))
COUNTS = ("n", "found", "ok", "unreached", "path_up", "no_path", "left5", "got5")


def t_cdf(x, df, steps=20000):
    """Student t distribution function by Simpson's rule on its density, for checking constants."""
    k = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(
        df * math.pi
    )
    h = x / steps
    f = [k * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(steps + 1)]
    return 0.5 + h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))


def cells_from(counts_of, at_20=None):
    """Loaded-style cells whose counts on each seed of spec.md's design are counts_of(fam, arm, seed).

    at_20, when given, takes the place of counts_of at D = 20 s.
    """
    cells = {}
    for (fam, arm), seeds in ana40.DESIGN.items():
        for d, of in ((20, at_20 or counts_of), (30, counts_of)):
            per = {k: np.zeros(len(ana40.SEEDS)) for k in COUNTS}
            for seed in seeds:
                for k, v in of(fam, arm, seed).items():
                    per[k][ana40.SEEDS.index(seed)] = v
            cells[fam, arm, c38.KBIT, d] = per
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


def even(fam, arm, seed):
    """The same counts in every cell: no squeeze, and no gap between conditions."""
    return counts(16, 14, 2, 0)


def test_the_t_point_is_a_student_t_quantile():
    """T975 holds the 97.5 % point of Student's t for 59 degrees of freedom."""
    for df, t in ana40.T975.items():
        assert abs(t_cdf(t, df) - 0.975) < 1e-5


def test_the_t_interval_is_centred_on_the_point_and_widened_for_few_seeds():
    """The t interval is the point plus or minus t times the resample spread scaled by
    sqrt(n/(n-1)), centred on the point even where the resamples centre elsewhere."""
    b = np.array([0.0, 0.2] * 1000)
    (_, _), (lo, hi) = ana40.intervals(0.13, b, 60)
    half = 2.00100 * b.std(ddof=1) * math.sqrt(60 / 59)
    assert (lo, hi) == pytest.approx((0.13 - half, 0.13 + half))


def test_a_lower_end_passes_only_when_both_intervals_clear_it():
    """spec.md passes a lower end only if the percentile and the t interval both lie above it."""
    assert ana40.above([(0.01, 0.2), (0.02, 0.3)])
    assert not ana40.above([(0.01, 0.2), (-0.01, 0.3)])
    assert not ana40.above([(-0.01, 0.2), (0.01, 0.3)])
    assert not ana40.above([(0.0, 0.2), (0.01, 0.3)])


def test_counts_missing_a_seed_of_the_design_are_named():
    """A cell of spec.md's design with no targets on some seed is reported, so no zeros get counted."""
    cells = cells_from(even)
    assert ana40.missing(cells) == []
    cells["g10", "dn", c38.KBIT, 30]["n"][ana40.SEEDS.index(380)] = 0
    del cells["p00", "fn", c38.KBIT, 20]
    gone = ana40.missing(cells)
    assert gone[0] == "p00 fn D=20 seed 321"
    assert "p00 fn D=20 seed 380" in gone
    assert "g10 dn D=30 seed 380" in gone
    assert len(gone) == 1 + len(ana40.SEEDS)


def test_equal_counts_everywhere_confirm_nothing():
    """No gap between conditions: no verdict passes, no path_up part rises, as spec.md words it."""
    lines = ana40.verdicts(cells_from(even))
    assert [word(x) for x in lines[:6]] == ["does not pass"] * 3 + ["not above 0"] * 3
    assert lines[-1] == (
        "ANSWER L: evidence/38's and 39's differences at 30 s were not confirmed on these seeds"
    )


SQUEEZE = "ANSWER L: at 30 s the squeeze is larger under all three outage shapes than with none"


def not_together(where):
    """spec.md's sentence when L1-L3 pass but a path_up part does not rise under every shape."""
    return (
        "ANSWER L: at 30 s fn - dn unreached is larger under all three outage shapes than with "
        f"none, but a rise while the path was up is shown {where}, so the three are not called "
        "a squeeze together and no shape is called a squeeze on its own"
    )


def rising(rise):
    """counts_of in which fn misses 6-8 more under the shapes in rise, rise[fam] of them while
    the path was up, and no more elsewhere."""

    def counts_of(fam, arm, seed):
        """One seed's counts for one cell."""
        if arm == "fn" and fam in rise:
            extra = 6 + seed % 3
            return counts(16, 14 - extra, 2 + rise[fam], extra - rise[fam])
        return counts(16, 14, 2, 0)

    return counts_of


@pytest.mark.parametrize(
    ("rise", "answer"),
    [
        ({"u10": 4, "e10": 4, "g10": 4}, SQUEEZE),
        ({"u10": 4, "e10": 0, "g10": 4}, not_together("only under u10, g10")),
        ({"u10": 0, "e10": 4, "g10": 0}, not_together("only under e10")),
        ({"u10": 0, "e10": 0, "g10": 0}, not_together("under none of them")),
    ],
)
def test_all_three_are_called_a_squeeze_only_when_every_path_up_part_rises(
    rise, answer
):
    """L1-L3 pass on unreached either way; only a path_up rise under all three makes it a squeeze."""
    lines = ana40.verdicts(cells_from(rising(rise)))
    assert [word(x) for x in lines[:6]] == ["passes"] * 3 + [
        "above 0" if rise[fam] else "not above 0" for fam in ("u10", "e10", "g10")
    ]
    assert lines[-1] == answer


@pytest.mark.parametrize(
    ("rise", "words", "answer"),
    [
        (
            {"e10": 4},
            ["does not pass", "passes", "does not pass"],
            "ANSWER L: only L2 (e10) passed; the three shapes are not confirmed together and no "
            "shape is called a squeeze on its own; a rise while the path was up is shown under: e10",
        ),
        (
            {"u10": 4, "g10": 0},
            ["passes", "does not pass", "passes"],
            "ANSWER L: only L1 (u10), L3 (g10) passed; the three shapes are not confirmed "
            "together and no shape is called a squeeze on its own; a rise while the path was up "
            "is shown under: u10",
        ),
        (
            {"u10": 0, "e10": 0},
            ["passes", "passes", "does not pass"],
            "ANSWER L: only L1 (u10), L2 (e10) passed; the three shapes are not confirmed "
            "together and no shape is called a squeeze on its own; a rise while the path was up "
            "is shown under: none",
        ),
    ],
)
def test_some_shapes_passing_are_not_written_as_all_three(rise, words, answer):
    """Passes are named shape by shape; none is called a squeeze on its own, and path_up rises are only listed."""
    lines = ana40.verdicts(cells_from(rising(rise)))
    assert [word(x) for x in lines[:3]] == words
    assert lines[-1] == answer


def test_the_verdicts_are_read_at_30_s():
    """The gap sits only at D = 20 s: nothing passes. The same gap only at D = 30 s: all pass."""
    gap = rising({"u10": 4, "e10": 4, "g10": 4})
    at_20_only = ana40.verdicts(cells_from(even, at_20=gap))
    assert at_20_only[-1] == (
        "ANSWER L: evidence/38's and 39's differences at 30 s were not confirmed on these seeds"
    )
    assert ana40.verdicts(cells_from(gap, at_20=even))[-1] == SQUEEZE


def test_the_verdicts_are_read_against_no_outage_over_all_60_seeds():
    """fn misses more under every shape on seeds 351-380 only; every shape is compared with p00,
    and the gap is averaged over all 60 seeds: 0.40 on half of them reads 0.20."""

    def counts_of(fam, arm, seed):
        """fn misses 8 more under u10, e10 and g10 on the last 30 seeds, 4 of them while the path was up."""
        if arm == "fn" and fam != "p00" and seed > 350:
            return counts(16, 6, 6, 4)
        return counts(16, 14, 2, 0)

    lines = ana40.verdicts(cells_from(counts_of))
    assert [word(x) for x in lines[:6]] == ["passes"] * 3 + ["above 0"] * 3
    assert lines[0] == (
        "L1 S30(u10) - S30(p00): +0.200, percentile [+0.153, +0.253], t [+0.148, +0.252] "
        "-> passes"
    )
    assert lines[-1] == SQUEEZE


# Four seeds whose extra misses make a lower end that clears 0 on the percentile interval only.
SPARSE = dict.fromkeys(range(321, 381), 0) | {322: 2, 334: 1, 341: 5, 349: 2}
# Four seeds far the other way, which skew the resamples: the lower end clears 0 on the t interval only.
SKEWED = (354, 356, 359, 377)


def test_an_l_gap_above_0_on_the_percentile_interval_alone_does_not_pass():
    """fn misses a few more under u10 on four seeds only, all while the path was up, so L1 does
    not pass; e10 and g10 pass and rise."""
    plain = rising({"e10": 4, "g10": 4})

    def counts_of(fam, arm, seed):
        """One seed's counts for one cell."""
        if arm == "fn" and fam == "u10":
            return counts(16, 14 - SPARSE[seed], 2 + SPARSE[seed], 0)
        return plain(fam, arm, seed)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana40.squeeze_gap(cells, "u10")[1]
    assert plo > 0 > tlo
    lines = ana40.verdicts(cells)
    assert [word(x) for x in lines[:3]] == ["does not pass", "passes", "passes"]
    assert lines[-1] == (
        "ANSWER L: only L2 (e10), L3 (g10) passed; the three shapes are not confirmed "
        "together and no shape is called a squeeze on its own; a rise while the path was up "
        "is shown under: e10, g10"
    )


def test_an_l_gap_above_0_on_the_t_interval_alone_does_not_pass():
    """n 40; fn misses 1 more with no path under u10 (6 fewer on four seeds) and 4 more under
    e10 and g10, so only L1 fails, and no path_up part rises."""

    def counts_of(fam, arm, seed):
        """One seed's counts for one cell."""
        if arm == "dn":
            return counts(36, 34, 2, 0, n=40)
        more = {"u10": -6 if seed in SKEWED else 1, "e10": 4, "g10": 4}.get(fam, 0)
        return counts(36, 8 - more, 14, 14 + more, n=40)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana40.squeeze_gap(cells, "u10")[1]
    assert plo < 0 < tlo
    lines = ana40.verdicts(cells)
    assert [word(x) for x in lines[:6]] == ["does not pass", "passes", "passes"] + [
        "not above 0"
    ] * 3
    assert lines[-1] == (
        "ANSWER L: only L2 (e10), L3 (g10) passed; the three shapes are not confirmed "
        "together and no shape is called a squeeze on its own; a rise while the path was up "
        "is shown under: none"
    )


def test_a_path_up_part_above_0_on_the_percentile_interval_alone_is_not_a_rise():
    """fn misses 6-8 more under every shape; under u10 a few of them came while the path was up
    on four seeds only, so u10's path_up part does not rise."""

    def counts_of(fam, arm, seed):
        """One seed's counts for one cell."""
        if arm == "fn" and fam != "p00":
            extra = 6 + seed % 3
            up = SPARSE[seed] if fam == "u10" else 4
            return counts(16, 14 - extra, 2 + up, extra - up)
        return counts(16, 14, 2, 0)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana40.squeeze_gap(cells, "u10", "path_up")[1]
    assert plo > 0 > tlo
    lines = ana40.verdicts(cells)
    assert [word(x) for x in lines[:6]] == ["passes"] * 3 + [
        "not above 0",
        "above 0",
        "above 0",
    ]
    assert lines[-1] == not_together("only under e10, g10")


def test_a_path_up_part_above_0_on_the_t_interval_alone_is_not_a_rise():
    """n 40; fn misses 4 more under every shape; under u10 1 more of all misses came while the
    path was up (6 fewer on four seeds), so u10's path_up part does not rise."""

    def counts_of(fam, arm, seed):
        """One seed's counts for one cell."""
        if arm == "dn":
            return counts(36, 34, 2, 0, n=40)
        if fam == "u10":
            more = -6 if seed in SKEWED else 1
            return counts(36, 4, 14 + more, 18 - more, n=40)
        if fam in ("e10", "g10"):
            return counts(36, 4, 18, 14, n=40)
        return counts(36, 8, 14, 14, n=40)

    cells = cells_from(counts_of)
    (plo, _), (tlo, _) = ana40.squeeze_gap(cells, "u10", "path_up")[1]
    assert plo < 0 < tlo
    lines = ana40.verdicts(cells)
    assert [word(x) for x in lines[:6]] == ["passes"] * 3 + [
        "not above 0",
        "above 0",
        "above 0",
    ]
    assert lines[-1] == not_together("only under e10, g10")


def test_a_shape_that_does_not_pass_is_not_listed_with_its_path_up_rise():
    """Under u10 fn misses 5 more while the path was up and 6 fewer with no path, so u10's
    path_up part rises but L1 does not pass: only shapes that pass are listed with a rise."""

    def counts_of(fam, arm, seed):
        """8 misses everywhere, 2 of them while the path was up, but for fn under the shapes."""
        if arm == "fn" and fam == "u10":
            return counts(16, 9, 7, 0)
        if arm == "fn" and fam in ("e10", "g10"):
            extra = 6 + seed % 3
            return counts(16, 8 - extra, 6, 2 + extra)
        return counts(16, 8, 2, 6)

    lines = ana40.verdicts(cells_from(counts_of))
    assert [word(x) for x in lines[:6]] == ["does not pass", "passes", "passes"] + [
        "above 0"
    ] * 3
    assert lines[-1] == (
        "ANSWER L: only L2 (e10), L3 (g10) passed; the three shapes are not confirmed "
        "together and no shape is called a squeeze on its own; a rise while the path was up "
        "is shown under: e10, g10"
    )


def test_each_verdict_line_shows_its_point_then_the_percentile_then_the_t_interval():
    """The printed numbers are the ones decided on, each under its own label. u10's path_up part
    is not its unreached gap here, and its two lower ends lie on either side of 0, so a swap, a
    wrong end or the other quantity's numbers would show."""

    def counts_of(fam, arm, seed):
        """fn misses 6-8 more under every shape, under u10 only a few of them while the path was up."""
        if arm == "fn" and fam != "p00":
            extra = 6 + seed % 3
            up = SPARSE[seed] if fam == "u10" else 4
            return counts(16, 14 - extra, 2 + up, extra - up)
        return counts(16, 14, 2, 0)

    lines = ana40.verdicts(cells_from(counts_of))
    assert lines[0] == (
        "L1 S30(u10) - S30(p00): +0.350, percentile [+0.340, +0.361], t [+0.339, +0.361] "
        "-> passes"
    )
    assert lines[3] == (
        "L1 path_up part, u10 - p00: +0.008, percentile [+0.002, +0.020], "
        "t [-0.002, +0.018] -> not above 0"
    )


def write_seedcounts(path, counts_of, drop=()):
    """A seedcounts.csv in seedcounts38.py's layout for spec.md's design, without the rows in drop."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["family", "arm", "kbit", "deadline_s", "seed", *COUNTS])
        for (fam, arm), seeds in ana40.DESIGN.items():
            for d in (20, 30):
                for seed in seeds:
                    if (fam, arm, d, seed) not in drop:
                        c = counts_of(fam, arm, seed)
                        w.writerow([fam, arm, 100, d, seed, *(c[k] for k in COUNTS)])


def test_the_command_prints_the_verdicts_and_writes_every_descriptive_row(tmp_path):
    """Complete counts: seven verdict lines, and fn - dn per condition and per pair of conditions
    for every quantity at both deadlines."""
    write_seedcounts(
        tmp_path / "seedcounts.csv", rising({"u10": 4, "e10": 4, "g10": 4})
    )
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(HERE, "ana40.py"),
            str(tmp_path / "seedcounts.csv"),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0
    lines = done.stdout.splitlines()
    assert len(lines) == 7
    assert lines[-1] == SQUEEZE
    with open(tmp_path / "contrasts40.csv") as f:
        got = list(csv.reader(f))
    assert got[0] == [
        "seeds",
        "deadline_s",
        "quantity",
        "arms",
        "conditions",
        "diff",
        "lo",
        "hi",
        "t_lo",
        "t_hi",
    ]
    keys = [(r[1], r[2], r[4]) for r in got[1:]]
    conditions = [*ana40.CONDS, *("-".join(p) for p in c38.PAIRS)]
    assert keys == [
        (str(d), q, c) for d in (20, 30) for q in c38.RATIO for c in conditions
    ]
    assert {(r[0], r[3]) for r in got[1:]} == {("321-380", "fn-dn")}
    assert ["321-380", "30", "unreached", "fn-dn", "u10-p00", "+0.3500"] == got[
        keys.index(("30", "unreached", "u10-p00")) + 1
    ][:6]


def test_each_descriptive_row_is_read_at_its_own_deadline_quantity_and_condition():
    """fn - dn under u10 grows only at 30 s, by 0.35 in unreached and 0.20 in path_up: every
    row shows its own deadline, quantity and condition, the percentile interval before the t one."""
    gap = rising({"u10": 4, "e10": 4, "g10": 4})
    got = {(r[1], r[2], r[4]): r[5:] for r in ana40.rows(cells_from(gap, at_20=even))}
    zero = ["+0.0000"] * 5
    assert got[30, "unreached", "u10"] == [
        "+0.3500",
        "+0.3400",
        "+0.3608",
        "+0.3394",
        "+0.3606",
    ]
    assert got[30, "ok", "u10"] == [
        "-0.3500",
        "-0.3608",
        "-0.3400",
        "-0.3606",
        "-0.3394",
    ]
    assert got[30, "path_up", "u10"] == ["+0.2000"] * 5
    assert got[30, "path_up", "u10-p00"] == ["+0.2000"] * 5
    assert got[30, "unreached", "p00"] == zero
    assert got[20, "unreached", "u10"] == zero
    assert got[20, "unreached", "u10-p00"] == zero


def test_the_command_refuses_counts_that_miss_a_seed(tmp_path):
    """One missing row stops the command before any verdict is printed or any file written."""
    write_seedcounts(tmp_path / "seedcounts.csv", even, drop={("e10", "dn", 30, 350)})
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(HERE, "ana40.py"),
            str(tmp_path / "seedcounts.csv"),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert done.stdout == ""
    assert done.stderr == "counts missing for 1 cells and seeds: e10 dn D=30 seed 350\n"
    assert not (tmp_path / "contrasts40.csv").exists()


def test_seedcounts38_counts_the_given_seeds_in_the_layout_ana40_loads(tmp_path):
    """seedcounts38 --seeds 321-380 counts evidence/40's records, and ana40 loads them per seed."""
    run = tmp_path / "store" / "s40p00fnk0100" / "p0" / "321"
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
            ["True", 321, "s40p00fnk0100", 0, 10, 5, 8]
        )  # found, then fetched in 3 s
        w.writerow(["True", 321, "s40p00fnk0100", 0, 20, 12, 25])  # fetched after 20 s
        w.writerow(["True", 321, "s40p00fnk0100", 0, 30, "", ""])  # never found
        w.writerow(["True", 281, "s40p00fnk0100", 0, 10, 5, 8])  # not one of the seeds
        w.writerow(["False", 321, "s40p00fnk0100", 0, 10, 5, 8])  # not a target
    out = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(HERE, "..", "38", "seedcounts38.py"),
            "--store",
            str(tmp_path / "store"),
            "--records",
            str(records),
            "--seeds",
            "321-380",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (tmp_path / "seedcounts.csv").write_text(out)
    cells = c38.load(tmp_path / "seedcounts.csv")
    d20, d30 = (cells["p00", "fn", 100, d] for d in (20, 30))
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
    assert all(int(d20["n"][i]) == 0 for i in range(1, len(ana40.SEEDS)))
