"""Tests for evidence/39's store check: which runs spec.md may count, and what else the store holds."""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check39  # noqa: E402


def make_run(store, arm, seed=71, ports=16, failed=0, gap=1.0, **meta):
    """One smoke-style e20 run in a fake store: DONE, meta.json and share_watch.sh samples."""
    d = check39.run_dir(str(store), "e20", arm, seed)
    os.makedirs(d)
    record = {
        "validity": {"valid": True, "flags": []},
        "semindex_git_commit": "c0ffee",
        "semindex_git_dirty": False,
        "recefore_git_commit": check39.RECEFORE_COMMIT,
        "recefore_git_dirty": False,
        **meta,
    }
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(record, f)
    open(os.path.join(d, "DONE"), "w").close()
    tsv = check39.share_tsv(str(store), "e20", arm, seed)
    os.makedirs(os.path.dirname(tsv), exist_ok=True)
    with open(tsv, "w") as f:
        for i in range(ports if arm == "fs" else 0):
            word = "failed" if i < failed else "applied"
            f.write(f"100.0\t{word}\t-\ts1-eth{i}\n")
        for t in (100.0, 101.0, 101.0 + gap):
            f.write(f"{t}\ttc\t-\ts1-eth1\t5:1\t0\t0\t0\t0\n")
    return d, tsv


def test_a_smoke_store_with_three_countable_runs_has_no_problem(tmp_path):
    """Valid, unchanged trees, no stall and fs on 16 ports: nothing to report."""
    for arm in ("fn", "fs", "dn"):
        make_run(tmp_path, arm)
    assert check39.problems(str(tmp_path), check39.SMOKE) == ([], {"c0ffee": 3})


def test_every_rule_spec_md_counts_a_run_by_is_checked(tmp_path):
    """A flagged, moved or dirty run, a stall and a half-built share are each reported by name."""
    fn, fn_tsv = make_run(
        tmp_path,
        "fn",
        gap=3.0,
        validity={"valid": False, "flags": ["link_event_late:s1-s2"]},
    )
    fs, fs_tsv = make_run(tmp_path, "fs", failed=1, recefore_git_commit="deadbee")
    dn, dn_tsv = make_run(
        tmp_path, "dn", semindex_git_dirty=True, recefore_git_dirty=True
    )
    bad, _ = check39.problems(str(tmp_path), check39.SMOKE)
    assert bad == [
        f"{fn}: valid False flags ['link_event_late:s1-s2']",
        f"{fn_tsv}: stalled, longest gap 3.0 s",
        f"{fs}: ReCefore at deadbee",
        f"{fs_tsv}: share built on 15 ports, 1 failed",
        f"{dn}: semindex_git_dirty True",
        f"{dn}: recefore_git_dirty True",
    ]


def test_a_share_missing_a_port_and_an_undetermined_tree_are_reported(tmp_path):
    """share_watch.sh writes no line for a port it never reached, and evalrun records an
    "error: ..." string when git cannot tell whether a tree is clean."""
    make_run(tmp_path, "fn")
    _, fs_tsv = make_run(tmp_path, "fs", ports=15)
    dn, _ = make_run(
        tmp_path, "dn", recefore_git_dirty="error: fatal: detected dubious ownership"
    )
    bad, _ = check39.problems(str(tmp_path), check39.SMOKE)
    assert bad == [
        f"{fs_tsv}: share built on 15 ports, 0 failed",
        f"{dn}: recefore_git_dirty error: fatal: detected dubious ownership",
    ]


def test_missing_and_extra_runs_and_samples_are_reported(tmp_path):
    """A run not yet DONE, a run without samples, and a run or sample file outside the design."""
    make_run(tmp_path, "fn")
    fs, _ = make_run(tmp_path, "fs")
    os.remove(os.path.join(fs, "DONE"))
    _, dn_tsv = make_run(tmp_path, "dn")
    os.remove(dn_tsv)
    extra, extra_tsv = make_run(tmp_path, "fn", seed=72)
    bad, _ = check39.problems(str(tmp_path), check39.SMOKE)
    assert bad == [
        f"{fs}: not run",
        f"{dn_tsv}: no share_watch.sh samples",
        f"{extra_tsv}: not in spec.md's design",
        f"{extra}: not in spec.md's design",
    ]


def test_the_command_exits_1_with_a_summary_when_a_problem_remains(tmp_path):
    """The summary counts the design and the problems, and names the commits the runs were made at."""
    for arm in ("fn", "fs"):
        make_run(tmp_path, arm)
    here = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(here, "check39.py"),
            "--smoke",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    dn = check39.run_dir(str(tmp_path), "e20", "dn", 71)
    assert done.returncode == 1
    assert done.stdout.splitlines() == [
        f"{dn}: not run",
        "check39: 3 runs in the design, 1 problems; semindex commits: c0ffee x2",
    ]
