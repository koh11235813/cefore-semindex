"""evidence/38's contrasts on counts small enough to work out by hand.

python3 -m pytest -q test_contrast38.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "34"))
import ana34  # noqa: E402
import contrast38 as c38  # noqa: E402


def flat(per_cell):
    """Cells in which every seed has the same counts, so that every resample equals the point value."""
    return {
        key: {k: np.full(len(c38.SEEDS), float(v)) for k, v in counts.items()}
        for key, counts in per_cell.items()
    }


def test_the_seed_draws_are_evidence_34s():
    """contrast38 resamples seeds exactly as ana34 does, so its intervals can match evidence/34's."""
    assert (c38.draws(20) == ana34.draws()).all()


def test_a_difference_between_conditions_subtracts_the_arm_differences():
    """A difference between conditions is one condition's arm difference minus the other's."""
    # fn - dn of unreached is 3/10 - 1/10 = 0.2 under e10 and 3/20 - 1/20 = 0.1 under p00.
    cells = flat(
        {
            ("e10", "fn", 100, 20): {"n": 10, "unreached": 3},
            ("e10", "dn", 100, 20): {"n": 10, "unreached": 1},
            ("p00", "fn", 100, 20): {"n": 20, "unreached": 3},
            ("p00", "dn", 100, 20): {"n": 20, "unreached": 1},
        }
    )
    pt, b = c38.did(cells, ("e10", "p00"), ("fn", "dn"), "unreached", 20, c38.SEEDS)
    assert round(pt, 12) == 0.1
    assert np.allclose(b, 0.1)


def test_the_check_passes_written_values_and_names_a_wrong_one(tmp_path):
    """The check passes values equal to evidence/34's files and names the one row that differs."""
    cells = flat(
        {
            ("u10", "fn", 100, 20): {"n": 10, "ok": 5},
            ("u10", "dn", 100, 20): {"n": 10, "ok": 6},
        }
    )
    for sub, n in (("", 200), ("mininet", 100), ("hpc", 100)):
        d = tmp_path / sub
        d.mkdir(exist_ok=True)
        (d / "cells.csv").write_text(
            "family,arm,kbit,deadline_s,n_targets,quantity,rate,lo,hi\n"
            f"u10,fn,100,20,{n},ok,0.5000,0.5000,0.5000\n"
        )
        (d / "pairs.csv").write_text(
            "family,kbit,deadline_s,pair,quantity,diff,lo,hi\n"
            "u10,100,20,fn-dn,ok,-0.1000,-0.1000,-0.1000\n"
        )
    assert c38.check(cells, str(tmp_path)) == (6, [])
    (tmp_path / "hpc" / "pairs.csv").write_text(
        "family,kbit,deadline_s,pair,quantity,diff,lo,hi\n"
        "u10,100,20,fn-dn,ok,-0.1001,-0.1000,-0.1000\n"
    )
    assert c38.check(cells, str(tmp_path)) == (
        6,
        [
            "hpc/pairs.csv ('u10', 100, 20, 'fn-dn') ok: "
            "['-0.1000', '-0.1000', '-0.1000'] != ['-0.1001', '-0.1000', '-0.1000']"
        ],
    )


def test_the_reading_names_the_side_of_zero():
    """An interval above 0 reads larger, below 0 smaller, and one across 0 not shown."""
    assert c38.reading(0.01, 0.2) == "larger"
    assert c38.reading(-0.2, -0.01) == "smaller"
    assert c38.reading(-0.01, 0.2) == "not shown"


def test_the_answer_lists_only_the_pairs_whose_interval_leaves_zero():
    """The answer names only the pairs read larger or smaller, and says so when there is none."""
    words = dict.fromkeys(c38.PAIRS, "not shown")
    words["e10", "p00"] = "larger"
    words["g10", "u10"] = "smaller"
    assert c38.answer("squeeze", words) == [
        "ANSWER squeeze, outage against none: e10 larger",
        "ANSWER squeeze, between outage shapes: g10-u10 smaller",
    ]
    assert c38.answer("squeeze", dict.fromkeys(c38.PAIRS, "not shown")) == [
        "ANSWER squeeze, outage against none: no difference shown",
        "ANSWER squeeze, between outage shapes: no difference shown",
    ]


def test_only_the_pairs_spec_md_corrects_carry_bonferroni_bounds():
    """Only the twelve rows spec.md corrects (S and R, D = 20 s, seeds 241-260) carry Bonferroni bounds."""
    counts = {"n": 10, "found": 8, "ok": 5, "unreached": 3, "path_up": 2, "no_path": 1}
    cells = flat(
        {
            (fam, arm, 100, D): {**counts, "left5": 6, "got5": 4}
            for fam in c38.CONDS
            for arm in ("fn", "fs", "dn")
            for D in (20, 30)
        }
    )
    adjusted = [r[:5] for r in c38.rows(cells) if r[8] is not None]
    assert sorted(adjusted) == sorted(
        ["241-260", 20, q, arms, "-".join(pair)]
        for arms, q in (("fn-dn", "unreached"), ("fs-fn", "ok"))
        for pair in c38.PAIRS
    )
