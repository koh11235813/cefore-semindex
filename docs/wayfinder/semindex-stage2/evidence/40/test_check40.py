"""Tests for evidence/40's store check: which runs spec.md may count, and what else the store holds."""

import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check40  # noqa: E402


def make_run(store, fam, arm, seed=71, gap=1.0, **meta):
    """One smoke-style run in a fake store: DONE, meta.json and share_watch.sh samples."""
    d = check40.run_dir(str(store), fam, arm, seed)
    os.makedirs(d)
    record = {
        "validity": {"valid": True, "flags": []},
        "semindex_git_commit": "c0ffee",
        "semindex_git_dirty": False,
        "recefore_git_commit": check40.RECEFORE_COMMIT,
        "recefore_git_dirty": False,
        **meta,
    }
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(record, f)
    open(os.path.join(d, "DONE"), "w").close()
    tsv = check40.share_tsv(str(store), fam, arm, seed)
    os.makedirs(os.path.dirname(tsv), exist_ok=True)
    with open(tsv, "w") as f:
        for t in (100.0, 101.0, 101.0 + gap):
            f.write(f"{t}\ttc\t-\ts1-eth1\t5:1\t0\t0\t0\t0\n")
    return d, tsv


def smoke_store(store):
    """The smoke's four runs, each countable."""
    return {
        (fam, arm): make_run(store, fam, arm)
        for fam in ("p00", "e10")
        for arm in ("fn", "dn")
    }


def test_the_designs_hold_spec_mds_runs():
    """The sweep is the 8 cells over seeds 321-380, 480 runs; the smoke is p00 and e10 on seed 71."""
    assert set(check40.SWEEP) == {
        (fam, arm) for fam in ("p00", "u10", "e10", "g10") for arm in ("fn", "dn")
    }
    assert {tuple(s) for s in check40.SWEEP.values()} == {tuple(range(321, 381))}
    assert sum(len(s) for s in check40.SWEEP.values()) == 480
    assert check40.SMOKE == {
        ("p00", "fn"): range(71, 72),
        ("p00", "dn"): range(71, 72),
        ("e10", "fn"): range(71, 72),
        ("e10", "dn"): range(71, 72),
    }


def test_runs_sit_where_evalrun_and_main40_put_them(tmp_path):
    """p00 under p0 and the outage families under p0.2, with main40.sh's 13-character stage names."""
    assert check40.run_dir("/s", "p00", "fn", 321) == "/s/s40p00fnk0100/p0/321"
    assert check40.run_dir("/s", "g10", "dn", 380) == "/s/s40g10dnk0100/p0.2/380"
    assert (
        check40.share_tsv("/s", "u10", "fn", 333)
        == "/s/_share/s40u10fnk0100_seed333.tsv"
    )


def test_a_smoke_store_with_four_countable_runs_has_no_problem(tmp_path):
    """Valid, unchanged trees and no stall: nothing to report."""
    smoke_store(tmp_path)
    assert check40.problems(str(tmp_path), check40.SMOKE) == ([], {"c0ffee": 4})


def test_every_rule_spec_md_counts_a_run_by_is_checked(tmp_path):
    """A flagged, moved or dirty run and a stall are each reported by name."""
    pf, pf_tsv = make_run(
        tmp_path,
        "p00",
        "fn",
        gap=3.0,
        validity={"valid": False, "flags": ["link_event_late:s1-s2"]},
    )
    pd, _ = make_run(tmp_path, "p00", "dn", recefore_git_commit="deadbee")
    ef, _ = make_run(tmp_path, "e10", "fn", semindex_git_dirty=True)
    ed, _ = make_run(
        tmp_path,
        "e10",
        "dn",
        validity={"valid": True, "flags": ["late"]},
        recefore_git_dirty="error: fatal: detected dubious ownership",
    )
    bad, _ = check40.problems(str(tmp_path), check40.SMOKE)
    assert bad == [
        f"{pf}: valid False flags ['link_event_late:s1-s2']",
        f"{pf_tsv}: stalled, longest gap 3.0 s",
        f"{pd}: ReCefore at deadbee",
        f"{ef}: semindex_git_dirty True",
        f"{ed}: valid True flags ['late']",
        f"{ed}: recefore_git_dirty error: fatal: detected dubious ownership",
    ]


def test_a_gap_of_exactly_2_s_is_not_a_stall(tmp_path):
    """evidence/34's rule rejects a gap over 2 s, not one of 2 s."""
    make_run(tmp_path, "p00", "fn", gap=2.0)
    make_run(tmp_path, "p00", "dn", gap=2.1)
    make_run(tmp_path, "e10", "fn")
    make_run(tmp_path, "e10", "dn")
    bad, _ = check40.problems(str(tmp_path), check40.SMOKE)
    assert bad == [
        f"{check40.share_tsv(str(tmp_path), 'p00', 'dn', 71)}: stalled, longest gap 2.1 s"
    ]


def test_missing_and_extra_runs_and_samples_are_reported(tmp_path):
    """A run not yet DONE, a run without samples, and a run or sample file outside the design."""
    runs = smoke_store(tmp_path)
    pd, _ = runs["p00", "dn"]
    os.remove(os.path.join(pd, "DONE"))
    _, ef_tsv = runs["e10", "fn"]
    os.remove(ef_tsv)
    extra, extra_tsv = make_run(tmp_path, "u10", "fn")
    bad, _ = check40.problems(str(tmp_path), check40.SMOKE)
    assert bad == [
        f"{pd}: not run",
        f"{ef_tsv}: no share_watch.sh samples",
        f"{extra_tsv}: not in spec.md's design",
        f"{extra}: not in spec.md's design",
    ]


def test_the_command_exits_1_with_a_summary_when_a_problem_remains(tmp_path):
    """The summary counts the design and the problems, and names the commits the runs were made at."""
    make_run(tmp_path, "p00", "fn")
    make_run(tmp_path, "p00", "dn")
    make_run(tmp_path, "e10", "fn", semindex_git_commit="beef")
    here = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(here, "check40.py"),
            "--smoke",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    ed = check40.run_dir(str(tmp_path), "e10", "dn", 71)
    assert done.returncode == 1
    assert done.stdout.splitlines() == [
        f"{ed}: not run",
        "check40: 4 runs in the design, 1 problems; semindex commits: beef x1, c0ffee x2",
    ]


def test_the_command_exits_0_on_a_clean_smoke_store(tmp_path):
    """No problem: only the summary, and exit 0."""
    smoke_store(tmp_path)
    here = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(here, "check40.py"),
            "--smoke",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0
    assert done.stdout == (
        "check40: 4 runs in the design, 0 problems; semindex commits: c0ffee x4\n"
    )


def test_a_run_counts_only_at_the_recefore_commit_main40_refuses_to_run_without():
    """check40's full hash is the one evidence/39's runs recorded, and main40.sh's short one is its prefix."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "main40.sh")) as f:
        short = next(
            x.split("=", 1)[1].strip() for x in f if x.startswith("RECEFORE_COMMIT=")
        )
    assert (short, check40.RECEFORE_COMMIT) == (
        "a54da93",
        "a54da931d9a5d5bd04c2a033a7e1eca05fb5b81c",
    )


@pytest.mark.parametrize("word", ["applied", "failed"])
def test_a_run_whose_samples_show_a_share_is_reported(tmp_path, word):
    """Mode none builds nothing, so a port share_watch.sh tried to build a share on, whether the
    try was applied or failed, marks a run that is neither fn nor dn as spec.md runs them."""
    smoke_store(tmp_path)
    tsv = check40.share_tsv(str(tmp_path), "e10", "dn", 71)
    with open(tsv, "a") as f:
        f.write(f"101.5\t{word}\t-\ts1-eth1\n")
    bad, _ = check40.problems(str(tmp_path), check40.SMOKE)
    assert bad == [f"{tsv}: share_watch.sh tried to build a share on 1 ports"]
