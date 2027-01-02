"""Tests for main40.sh's dry run: which evalrun commands the sweep and the smoke would start."""

import os
import shlex
import subprocess

import pytest

MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main40.sh")
MAIN39 = os.path.join(os.path.dirname(MAIN), "..", "39", "main39.sh")


def printed(*args):
    """(exit code, evalrun commands as word lists, stderr) of main40.sh --print with these args."""
    done = subprocess.run(
        ["bash", MAIN, "--print", *args], capture_output=True, text=True
    )
    cmds = [shlex.split(x) for x in done.stdout.splitlines() if x.startswith("'env'")]
    return done.returncode, cmds, done.stderr


def flag(cmd, name, n=1):
    """The n words after a flag in one command."""
    i = cmd.index(name)
    return cmd[i + 1 : i + 1 + n]


def test_the_sweep_prints_480_commands_over_seeds_321_to_380():
    """Seeds outer; per seed p00, e10, g10, u10, each with fn then dn, in one store."""
    rc, cmds, _ = printed()
    assert rc == 0
    assert len(cmds) == 480
    seeds = [int(flag(c, "--seeds")[0]) for c in cmds]
    assert seeds == [s for s in range(321, 381) for _ in range(8)]
    stages = [flag(c, "--stage")[0] for c in cmds[:8]]
    assert stages == [
        f"s40{fam}{arm}k0100"
        for fam in ("p00", "e10", "g10", "u10")
        for arm in ("fn", "dn")
    ]
    assert {flag(c, "--store")[0] for c in cmds} == {"/home/lab_shared/ev40-runs"}


def test_each_cell_gets_its_outage_and_arm_flags():
    """evidence/34's outage flags per family; only fn asks for full replication."""
    _, cmds, _ = printed("321")
    by_stage = {flag(c, "--stage")[0]: c for c in cmds}
    assert len(by_stage) == 8
    for stage, cmd in by_stage.items():
        assert ("--sync-mode" in cmd) == (stage[6:8] == "fn")
        assert flag(cmd, "--bw-mbps") == ["0.1"]
        assert flag(cmd, "--body-bytes") == ["512"]
    assert flag(by_stage["s40p00fnk0100"], "--p") == ["0.0"]
    assert flag(by_stage["s40u10dnk0100"], "--disconnect-duration-s", 2) == ["8", "12"]
    e10 = by_stage["s40e10fnk0100"]
    assert flag(e10, "--disconnect-down") == ["exponential"]
    assert flag(e10, "--disconnect-mean-s") == ["10"]
    g10 = by_stage["s40g10dnk0100"]
    assert flag(g10, "--disconnect-down") == ["lognormal"]
    assert flag(g10, "--disconnect-lognormal-sigma") == ["1.5"]


def test_the_smoke_prints_the_4_commands_of_seed_71():
    """p00 and e10, fn and dn, on the dev seed, in the smoke's own store."""
    rc, cmds, _ = printed("smoke")
    assert rc == 0
    assert [(flag(c, "--stage")[0], flag(c, "--seeds")[0]) for c in cmds] == [
        ("s40p00fnk0100", "71"),
        ("s40p00dnk0100", "71"),
        ("s40e10fnk0100", "71"),
        ("s40e10dnk0100", "71"),
    ]
    assert {flag(c, "--store")[0] for c in cmds} == {"/home/lab_shared/ev40-smoke"}


@pytest.mark.parametrize(
    "seed", ["70", "81", "281", "300", "310", "319", "320", "381", "390", "3210"]
)
def test_a_seed_outside_the_allowed_ranges_is_refused(seed):
    """Only the dev seeds 71-80 and spec.md's 321-380 may run, so a spent seed is never reused."""
    rc, cmds, err = printed(seed)
    assert (rc, cmds) == (2, [])
    assert err == (
        f"REFUSING: seed {seed} is not in the allowed seeds (71-80, 321-380).\n"
    )


@pytest.mark.parametrize("seed", ["71", "80", "321", "329", "330", "379", "380"])
def test_a_seed_inside_the_allowed_ranges_is_printed(seed):
    """The edges of both ranges pass."""
    rc, cmds, _ = printed(seed)
    assert (rc, len(cmds)) == (0, 8)


def test_each_cell_is_evidence_39s_command_but_for_its_stage_store_checkout_and_seed():
    """Seed 321's 8 commands are main39.sh's for seed 281 word for word once the stage prefix,
    the store, the checkout and the seed are put back: RUN.txt's comparison, not left to the eye."""
    _, ours, _ = printed("321")
    done = subprocess.run(
        ["bash", MAIN39, "--print", "281"], capture_output=True, text=True
    )
    theirs = [shlex.split(x) for x in done.stdout.splitlines() if x.startswith("'env'")]
    moved = {
        "/home/lab_shared/ev39-runs": "/home/lab_shared/ev40-runs",
        "PYTHONPATH=/home/lab_shared/wt/semindex-ev39run/src": (
            "PYTHONPATH=/home/lab_shared/wt/semindex-ev40run/src"
        ),
        "281": "321",
    }
    renamed = [
        [moved.get(w, "s40" + w[3:] if w.startswith("s39") else w) for w in cmd]
        for cmd in theirs
        if not flag(cmd, "--stage")[0].startswith("s39e20")
    ]
    assert len(ours) == 8
    assert ours == renamed
