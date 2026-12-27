"""Tests for the semindex.evalgen stage-1 evaluation-run generator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from semindex import evalgen, gen, schema
from semindex.agent import load_config, validate_config
from semindex.gen import ExperimentError, parse_experiment


# -- build_experiment: shape --------------------------------------------------


def test_build_experiment_has_the_fixed_five_host_line_topology():
    """Build experiment has the fixed five host line topology."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    assert raw["hosts"] == 5
    assert raw["links"] == [[0, 1], [1, 2], [2, 3], [3, 4]]
    assert raw["agents"] == [0, 1, 2, 3, 4]
    assert raw["publisher"]["host"] == 0
    # 2026-10-23 review r2 (major): the submitted "duration" is the window's
    # end (WINDOW_END_S, 130) plus a pure post-window teardown cushion
    # (TEARDOWN_MARGIN_S, 5) -- 135. See RECEFORE_DURATION_S's comment in
    # evalgen.py.
    assert raw["duration"] == 135
    assert raw["stop_at_s"] == 130.0
    assert raw["counters_snapshot_at_s"] == [10.0]


def test_build_experiment_puts_30_records_on_h0_and_h4_only():
    """Build experiment puts 30 records on h0 and h4 only."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    assert set(raw["schedule"].keys()) == {"0", "4"}
    assert len(raw["schedule"]["0"]) == 30
    assert len(raw["schedule"]["4"]) == 30


def test_build_experiment_probes_from_h2_only():
    """Build experiment probes from h2 only."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    assert set(raw["probes"].keys()) == {"2"}


def test_build_experiment_output_is_a_valid_gen_experiment_description():
    """gen.parse_experiment must accept evalgen's own output -- the whole point of reusing gen."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    spec = parse_experiment(raw)  # raises ExperimentError if the shape is wrong
    assert spec.hosts == 5


# -- record schedule -----------------------------------------------------


def test_record_schedule_is_2s_apart_starting_at_the_startup_margin():
    """Record schedule is 2s apart starting at the startup margin."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    at_s_values = [entry["at_s"] for entry in raw["schedule"]["0"]]
    assert at_s_values[0] == evalgen.RECORD_START_S
    assert at_s_values == [evalgen.RECORD_START_S + i * 2.0 for i in range(30)]
    # Every record must land inside [WINDOW_START_S, WINDOW_END_S) --
    # nothing measured may fall in the lead-in or past the window's close.
    assert evalgen.WINDOW_START_S <= at_s_values[0]
    assert at_s_values[-1] < evalgen.WINDOW_END_S


def test_record_schedule_attrs_are_within_the_fixed_vocabulary():
    """Record schedule attrs are within the fixed vocabulary."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    for entry in raw["schedule"]["0"] + raw["schedule"]["4"]:
        assert entry["zone"] in schema.ZONES
        assert entry["disaster"] in schema.DISASTERS
        assert entry["media"] in schema.MEDIA


# -- probe schedule --------------------------------------------------------


def test_probe_schedule_is_10s_apart_and_inside_the_run():
    """Probe schedule is 10s apart and inside the run."""
    raw = evalgen.build_experiment(0.2, 7, "s1", "/out")
    at_s_values = [entry["at_s"] for entry in raw["probes"]["2"]]
    assert at_s_values[0] == evalgen.PROBE_START_S
    for a, b in zip(at_s_values, at_s_values[1:]):
        assert b - a == evalgen.PROBE_INTERVAL_S
    assert all(evalgen.WINDOW_START_S <= at_s < evalgen.WINDOW_END_S for at_s in at_s_values)


# -- determinism -----------------------------------------------------------


def test_build_experiment_is_identical_for_the_same_p_seed_stage_outdir():
    """Build experiment is identical for the same p seed stage outdir."""
    raw1 = evalgen.build_experiment(0.2, 7, "s1", "/out")
    raw2 = evalgen.build_experiment(0.2, 7, "s1", "/out")
    assert json.dumps(raw1, sort_keys=True) == json.dumps(raw2, sort_keys=True)


def test_build_experiment_differs_for_a_different_seed():
    """Build experiment differs for a different seed."""
    raw1 = evalgen.build_experiment(0.2, 7, "s1", "/out")
    raw2 = evalgen.build_experiment(0.2, 8, "s1", "/out")
    assert json.dumps(raw1["schedule"], sort_keys=True) != json.dumps(raw2["schedule"], sort_keys=True)
    assert json.dumps(raw1["events"], sort_keys=True) != json.dumps(raw2["events"], sort_keys=True)


def test_build_experiment_differs_for_a_different_p():
    """Build experiment differs for a different p."""
    raw1 = evalgen.build_experiment(0.2, 7, "s1", "/out")
    raw2 = evalgen.build_experiment(0.3, 7, "s1", "/out")
    assert json.dumps(raw1["events"], sort_keys=True) != json.dumps(raw2["events"], sort_keys=True)


def test_record_and_probe_schedules_are_the_same_regardless_of_p_at_the_same_seed():
    """2026-10-23 review r1 (finding 3, minor): only link_down/link_up events may change
    with p at a fixed seed -- record attrs and probe zones must not. Before the fix, p was
    part of every derived random stream's hash, so seed=7's h0 first record was zone1 at
    p=0.2 but zone5 at p=0.3: a comparison meant to isolate the disconnect rate alone also
    silently changed the simulated load."""
    raw1 = evalgen.build_experiment(0.2, 7, "s1", "/out")
    raw2 = evalgen.build_experiment(0.3, 7, "s1", "/out")
    assert json.dumps(raw1["schedule"], sort_keys=True) == json.dumps(raw2["schedule"], sort_keys=True)
    assert json.dumps(raw1["probes"], sort_keys=True) == json.dumps(raw2["probes"], sort_keys=True)


def test_generate_run_writes_byte_identical_files_on_a_second_call(tmp_path: Path):
    """2026-10-23: proves "same (p, seed) => byte-identical output" against the actual files
    on disk, not just the in-memory dict -- generating into the same outdir twice must leave
    every written file's bytes unchanged."""
    outdir = tmp_path / "run"
    written = evalgen.generate_run(0.2, 7, "s1", str(outdir))
    before = {path: Path(path).read_bytes() for path in written}

    written_again = evalgen.generate_run(0.2, 7, "s1", str(outdir))
    assert written_again == written
    after = {path: Path(path).read_bytes() for path in written_again}
    assert before == after


def test_cli_output_is_byte_identical_across_separate_processes(tmp_path: Path):
    """The in-process test above can't catch a determinism bug tied to Python's own
    per-process string-hash randomization (PYTHONHASHSEED) -- exactly the hazard
    `_record_schedule`'s own docstring guards against by drawing from `sorted(schema.ZONES)`
    rather than the frozenset or a plain `list()` of it. Running the CLI as two separate
    interpreter processes (each with its own, independently-randomized hash seed) is what
    actually exercises that guard."""
    outdir = tmp_path / "run"
    cmd = [
        sys.executable,
        "-m",
        "semindex.evalgen",
        "--p",
        "0.2",
        "--seed",
        "7",
        "--stage",
        "s1",
        "--out",
        str(outdir),
    ]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src")}

    result1 = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30)
    assert result1.returncode == 0, result1.stderr
    before = {path: Path(path).read_bytes() for path in result1.stdout.splitlines()}

    result2 = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30)
    assert result2.returncode == 0, result2.stderr
    after = {path: Path(path).read_bytes() for path in result2.stdout.splitlines()}

    assert before == after


# -- disconnect probability: must be a finite value in [0, 1] ----------------
#
# 2026-10-23 review r1 (finding 4, minor): build_experiment used to accept
# any float for p. p=-0.1/NaN silently drew "never down" (`rng.random() < p`
# is False for every draw) and p=1.1/+inf silently drew "always down" (True
# for every draw) -- a typo'd p produced a normal-looking, fully-valid
# experiment whose condition label did not match its actual behavior.


@pytest.mark.parametrize("bad_p", [-0.1, 1.1, float("nan"), float("inf"), float("-inf")])
def test_build_experiment_rejects_p_outside_zero_one(bad_p: float):
    """An out-of-range or non-finite p must raise, not silently clamp.

    Exact-match, not `match=` substring (CLAUDE.md: mutation testing shows
    substring asserts let mutants through) -- this also pins the exact
    `{p!r}` rendering for nan/inf/-inf, not just that *some* message came back.
    """
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(bad_p, 7, "s1", "/out")
    assert str(excinfo.value) == f"p must be a finite number in [0, 1], got {bad_p!r}"


@pytest.mark.parametrize("good_p", [0.0, 0.2, 1.0])
def test_build_experiment_accepts_p_inside_zero_one(good_p: float):
    """The boundary values 0.0 and 1.0, and an ordinary mid-range p, must still be accepted."""
    evalgen.build_experiment(good_p, 7, "s1", "/out")


# -- disconnect schedule: p = 0 ----------------------------------------------


def test_p_zero_produces_zero_link_events():
    """Build experiment at p=0 produces zero link events."""
    raw = evalgen.build_experiment(0.0, 7, "s1", "/out")
    assert raw["events"] == []


# -- disconnect schedule: shape and ordering ----------------------------------


def _down_intervals(events: list[dict], nodes: list[int]) -> list[tuple[float, float | None]]:
    """Pair up one link's link_down/link_up events, in the order they appear, as (down_at, up_at).

    The last pair's `up_at` is None when that link_down has no matching
    link_up -- still down when the measurement window closed (2026-10-23
    review r2: the generator no longer forces a closing link_up at the
    window's end, so this is a valid, expected shape, not an error).
    """
    link_events = [e for e in events if e["nodes"] == nodes]
    intervals: list[tuple[float, float | None]] = []
    i = 0
    while i < len(link_events):
        assert link_events[i]["type"] == "link_down"
        if i + 1 < len(link_events):
            assert link_events[i + 1]["type"] == "link_up"
            intervals.append((link_events[i]["at"], link_events[i + 1]["at"]))
            i += 2
        else:
            intervals.append((link_events[i]["at"], None))
            i += 1
    return intervals


def test_link_events_are_sorted_by_at():
    """Link events are sorted by at."""
    raw = evalgen.build_experiment(0.3, 7, "s1", "/out")
    at_values = [e["at"] for e in raw["events"]]
    assert at_values == sorted(at_values)


def test_every_link_up_follows_its_link_down_and_stays_inside_the_window():
    """Every link up follows its link down, and both ends of any interval stay inside the window.

    2026-10-23 review r2 (major): a link still down in the last drawn slot
    is left open (up_at is None) rather than force-closed at the window's
    end -- see `_down_intervals`'s own comment.
    """
    raw = evalgen.build_experiment(0.3, 7, "s1", "/out")
    for a, b in evalgen.LINKS:
        for down_at, up_at in _down_intervals(raw["events"], [a, b]):
            assert evalgen.WINDOW_START_S <= down_at < evalgen.WINDOW_END_S
            if up_at is not None:
                assert down_at < up_at <= evalgen.WINDOW_END_S


def test_link_events_stay_inside_the_measured_window_with_teardown_margin_to_spare():
    """Link events stay inside the measured window, with a teardown margin to spare.

    2026-10-23 review r2 (major): disconnect slots are drawn over the FULL
    measurement window (DISCONNECT_WINDOW_S, all NUM_SLOTS=24 of them) --
    no event, even at p=0.4's worst case, ever lands outside
    [WINDOW_START_S, WINDOW_END_S]. The teardown cushion this run still
    needs comes entirely from the submitted "duration" being
    TEARDOWN_MARGIN_S past WINDOW_END_S, not from shrinking the window p
    is drawn over.
    """
    raw = evalgen.build_experiment(0.4, 11, "s1", "/out")
    for e in raw["events"]:
        assert evalgen.WINDOW_START_S <= e["at"] <= evalgen.WINDOW_END_S
    assert raw["duration"] == evalgen.RECEFORE_DURATION_S
    assert evalgen.RECEFORE_DURATION_S == evalgen.WINDOW_END_S + evalgen.TEARDOWN_MARGIN_S


# -- disconnect schedule: statistical bounds ----------------------------------
#
# Each link/slot draw is an independent Bernoulli(p) (evalgen._link_events'
# own docstring). Over `NUM_SEEDS` independent seeds, `len(LINKS)` links and
# `evalgen.NUM_SLOTS` slots per link, the observed down-fraction is the mean
# of NUM_SEEDS * len(LINKS) * NUM_SLOTS i.i.d. Bernoulli(p) trials. Its
# standard error is sqrt(p*(1-p)/n); the worst case over the tested p values
# (p=0.4, variance 0.24) with n = 150 * 4 * 24 = 14400 gives SE ~= 0.0041. The
# tolerance below (0.03) is about 7 SE, so a correct implementation fails
# this bound with negligible probability while a broken one (e.g. a biased
# or constant-probability draw) is still caught.
#
# 2026-10-23 review r2 (major): an open interval's down time is counted up
# to WINDOW_END_S, not just up to a matching link_up that may not exist --
# the window the fraction is computed over (denominator, DISCONNECT_WINDOW_S)
# and the window the generator actually draws disconnects over must be the
# same 120s span, or this statistic would silently stop catching the bias a
# mismatch between the two produces.
NUM_SEEDS = 150


@pytest.mark.parametrize("p", [0.1, 0.2, 0.3, 0.4])
def test_mean_down_fraction_over_many_seeds_approaches_p(p: float):
    """Mean down fraction over many seeds approaches p."""
    total_down_s = 0.0
    total_possible_s = 0.0
    for seed in range(NUM_SEEDS):
        raw = evalgen.build_experiment(p, seed, "stat", "/out")
        for a, b in evalgen.LINKS:
            for down_at, up_at in _down_intervals(raw["events"], [a, b]):
                end_at = evalgen.WINDOW_END_S if up_at is None else up_at
                total_down_s += end_at - down_at
            total_possible_s += evalgen.DISCONNECT_WINDOW_S
    observed_fraction = total_down_s / total_possible_s
    assert abs(observed_fraction - p) < 0.03


# -- attrs: uniform-ish over many draws ---------------------------------------
#
# Same statistical reasoning as above: aggregating RECORD_COUNT=30 draws over
# NUM_SEEDS=150 seeds gives n=4500 i.i.d. draws per vocabulary; for zone
# (5 values, p=0.2 each) the worst-case SE is sqrt(0.2*0.8/4500) ~= 0.006, so
# a 0.05 tolerance is about 8 SE.


@pytest.mark.parametrize(
    ("field", "vocabulary"),
    [("zone", schema.ZONES), ("disaster", schema.DISASTERS), ("media", schema.MEDIA)],
)
def test_attr_draws_are_uniform_ish_across_many_seeds(field: str, vocabulary: frozenset[str]):
    """Attr draws are uniform ish across many seeds."""
    counts = {value: 0 for value in vocabulary}
    total = 0
    for seed in range(NUM_SEEDS):
        raw = evalgen.build_experiment(0.2, seed, "stat", "/out")
        for entry in raw["schedule"]["0"]:
            counts[entry[field]] += 1
            total += 1
    expected_fraction = 1.0 / len(vocabulary)
    for value, count in counts.items():
        assert abs(count / total - expected_fraction) < 0.05


# -- generate_run: files on disk ----------------------------------------------


def test_generate_run_writes_the_experiment_description_and_gens_own_files(tmp_path: Path):
    """Generate run writes the experiment description and gens own files."""
    outdir = tmp_path / "run"
    written = evalgen.generate_run(0.2, 7, "s1", str(outdir))

    name = "s1_p020_seed7"
    experiment_path = outdir / f"{name}.experiment.json"
    yaml_path = outdir / f"{name}.yaml"
    h0_path = outdir / name / "h0.json"
    assert str(experiment_path) in written
    assert str(yaml_path) in written
    assert str(h0_path) in written

    raw = json.loads(experiment_path.read_text(encoding="utf-8"))
    assert raw["name"] == name

    h0_config = json.loads(h0_path.read_text(encoding="utf-8"))
    assert h0_config["node"] == "h0"


# -- generate_run: rejected input must leave no trace on disk ----------------
#
# 2026-10-23 review r1 (finding 1, major): generate_run used to write
# `<outdir>/<name>.experiment.json` BEFORE gen.write_experiment's internal
# `gen.parse_experiment(raw)` call validated `raw["name"]`. A `stage` that
# makes `name` escape `outdir` (a relative "../" or an absolute path) was
# still rejected in the end, but only after that escaping write had already
# landed on disk. These two tests reproduce each shape and prove nothing is
# written once generate_run validates first.


def test_generate_run_writes_nothing_for_a_stage_that_escapes_outdir(tmp_path: Path):
    """A stage containing '..' must not write even the escaping file before raising.

    Exact-match, not `match=` substring (CLAUDE.md: mutation testing shows
    substring asserts let mutants through).
    """
    outdir = tmp_path / "run"
    escaped_path = tmp_path / "escaped_p020_seed7.experiment.json"

    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.2, 7, "../escaped", str(outdir))
    assert str(excinfo.value) == "name must not be a path: '../escaped_p020_seed7'"

    assert not escaped_path.exists()
    assert not outdir.exists()


def test_generate_run_writes_nothing_for_an_absolute_stage(tmp_path: Path):
    """An absolute-path stage must be rejected before any write is attempted.

    Before the fix this reached `open("/abs_p0.2_seed7.experiment.json", "w")`
    (os.path.join discards its first argument once the second is absolute) --
    a PermissionError in this sandbox, but a write to an attacker/typo
    -controlled absolute path anywhere writable. The fix must raise
    ExperimentError instead, before that open() is ever reached.
    """
    outdir = tmp_path / "run"

    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.2, 7, "/abs", str(outdir))
    assert str(excinfo.value) == "name must not be a path: '/abs_p020_seed7'"

    assert not outdir.exists()


# -- CLI -----------------------------------------------------------------


def test_main_exits_0_and_prints_every_written_path(tmp_path: Path, capsys):
    """Main exits 0 and prints every written path."""
    outdir = tmp_path / "run"
    rc = evalgen.main(["--p", "0.2", "--seed", "7", "--stage", "s1", "--out", str(outdir)])
    assert rc == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert str(outdir / "s1_p020_seed7.yaml") in lines


def test_main_exits_1_and_prints_the_error_on_a_stage_that_escapes_the_outdir(tmp_path: Path, capsys):
    """main()'s error path: a stage label becomes part of `name`, so one containing a path
    separator reaches gen.parse_experiment's existing path-escape check (test_gen.py's own
    ".. /escaped" case) -- evalgen must surface that ExperimentError the same way gen.main does,
    not let it propagate as an uncaught exception."""
    rc = evalgen.main(["--p", "0.2", "--seed", "7", "--stage", "../escaped", "--out", str(tmp_path / "run")])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.err == "semindex.evalgen: name must not be a path: '../escaped_p020_seed7'\n"


# -- ReCefore validator: the generated YAML must pass ReCefore's own config validator ---

_RECEFORE_VENV_PYTHON = "/home/lab_shared/cefore-emu-sslab/.venv/bin/python3"
_RECEFORE_SRC = "/home/lab_shared/cefore-emu-sslab/src"


def test_generated_yaml_passes_recefore_config_validator(tmp_path: Path):
    """Generated yaml passes ReCefore config validator.

    Runs ReCefore's own loader+validator, in ReCefore's own venv, against a
    freshly generated run's YAML -- read-only (no sudo, no mininet):
    automates the check that would otherwise be a one-off manual step.
    """
    if not os.path.exists(_RECEFORE_VENV_PYTHON):
        pytest.skip(f"ReCefore venv not found at {_RECEFORE_VENV_PYTHON}")
    outdir = tmp_path / "run"
    written = evalgen.generate_run(0.2, 7, "s1", str(outdir))
    yaml_path = [p for p in written if p.endswith(".yaml")][0]

    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from core.config.loader import load_config\n"
        "from core.config.validator import validate_config\n"
        "cfg = load_config(%r)\n"
        "errors = validate_config(cfg)\n"
        "print(errors)\n"
    ) % (_RECEFORE_SRC, yaml_path)

    result = subprocess.run(
        [_RECEFORE_VENV_PYTHON, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# -- stage 2 (stage-2 map "生成器と集計"): k records per time, choices, fixed-width names --


def _normalized_digest(raw: dict) -> str:
    """SHA-256 of everything a run's generation produces -- the experiment description,
    the ReCefore config and every agent config -- with the run name/group and this
    checkout's own src path replaced by placeholders, so only the content is compared."""
    files = gen.generate(parse_experiment(raw), "/cfg")
    blob = json.dumps(
        {"experiment": raw, "recefore": files.recefore_config, "agents": files.agent_configs}, sort_keys=True
    )
    return hashlib.sha256(blob.replace(raw["name"], "NAME").replace(gen.SEMINDEX_SRC_DIR, "SRC").encode()).hexdigest()


# Computed with stage 1's evalgen/gen (commit 8616a8f, before k/choices/the
# fixed-width name existed) by the same normalization as _normalized_digest.
_STAGE1_DIGESTS = {
    0.0: "de1b1195fc46adc3ac13e96af7e73dd1d59621ecdc302e66c361334b2d72a4a2",
    0.2: "25505067381c026d80e353fa4f1b9e572dab083a6fe6c0cc6ba2c5c9e6edb95f",
    0.4: "36cbf3f382a83df7f30052abd380608269822fa24d739efee6b39a27fd641525",
}


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_k_1_without_choices_reproduces_stage_1_apart_from_the_name(p: float):
    """k = 1 and no choices give stage 1's schedule, probes, events, ReCefore config and
    agent configs byte for byte, except the run name/group."""
    assert _normalized_digest(evalgen.build_experiment(p, 7, "s1", "/out")) == _STAGE1_DIGESTS[p]


def test_name_and_group_have_the_same_length_for_every_p():
    """The five evaluated p values give names of one length (stage 1's p = 0 name was
    two characters shorter, which showed up in its control bytes)."""
    names = [evalgen.build_experiment(p, 7, "s2", "/out")["group"] for p in (0.0, 0.1, 0.2, 0.3, 0.4)]
    assert names == ["s2_p000_seed7", "s2_p010_seed7", "s2_p020_seed7", "s2_p030_seed7", "s2_p040_seed7"]
    assert len({len(n) for n in names}) == 1


def test_a_p_that_is_not_a_whole_percent_is_rejected():
    """Two p values must never share a run label, so a p finer than 0.01 is refused."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.125, 7, "s2", "/out")
    assert str(excinfo.value) == "p must be a whole percent (a multiple of 0.01), got 0.125"


@pytest.mark.parametrize("bad_k", [0, -1, 1.5, True])
def test_a_k_below_1_or_not_an_int_is_rejected(bad_k):
    """k counts records per generation time: an integer >= 1."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", k=bad_k)
    assert str(excinfo.value) == f"k must be an integer >= 1, got {bad_k!r}"


def test_k_4_puts_4_records_at_each_of_the_30_generation_times():
    """Each origin gets RECORD_COUNT generation times with 4 entries each, in time order,
    attrs drawn per record; the schedule does not depend on p."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", k=4)
    for host in evalgen.RECORD_ORIGIN_HOSTS:
        entries = raw["schedule"][str(host)]
        at_s = [e["at_s"] for e in entries]
        expected_times = [evalgen.RECORD_START_S + i * evalgen.RECORD_INTERVAL_S for i in range(evalgen.RECORD_COUNT)]
        assert at_s == [t for t in expected_times for _ in range(4)]
    assert raw["schedule"] == evalgen.build_experiment(0.4, 7, "s2", "/out", k=4)["schedule"]
    # Per-record draws, not one draw copied 4 times: some batch has differing attrs.
    h0 = raw["schedule"]["0"]
    batches = [h0[i : i + 4] for i in range(0, len(h0), 4)]
    assert any(len({(e["zone"], e["disaster"], e["media"]) for e in batch}) > 1 for batch in batches)


def test_choices_reach_every_agent_config_with_the_run_seed():
    """Given choices, every agent config carries them and the run seed (the agents'
    choice rng needs both); without them neither key is written."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", state_poll_interval_choices_s=[1.0, 2.0, 4.0])
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1", "h2", "h3", "h4"]
    for config in configs.values():
        assert config["seed"] == 7
        assert config["state_poll_interval_choices_s"] == [1.0, 2.0, 4.0]
    plain = gen.generate(parse_experiment(evalgen.build_experiment(0.2, 7, "s2", "/out")), "/cfg").agent_configs
    for config in plain.values():
        assert "seed" not in config
        assert "state_poll_interval_choices_s" not in config


def test_cli_passes_k_and_interval_choices_through(tmp_path: Path):
    """--k and --interval-choices reach the written experiment and agent configs."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0.4", "--seed", "3", "--stage", "s2", "--out", str(outdir), "--k", "2", "--interval-choices", "0.5"]
    )
    assert rc == 0
    raw = json.loads((outdir / "s2_p040_seed3.experiment.json").read_text(encoding="utf-8"))
    assert len(raw["schedule"]["0"]) == 2 * evalgen.RECORD_COUNT
    h2 = json.loads((outdir / "s2_p040_seed3" / "h2.json").read_text(encoding="utf-8"))
    assert h2["seed"] == 3
    assert h2["state_poll_interval_choices_s"] == [0.5]


def test_gen_rejects_non_list_choices():
    """semindex.gen only checks the shape; the agent owns the policy's own rules."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    raw["state_poll_interval_choices_s"] = 2.0
    with pytest.raises(ExperimentError) as excinfo:
        parse_experiment(raw)
    assert str(excinfo.value) == "state_poll_interval_choices_s must be a list of numbers"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_a_non_finite_or_non_positive_choice_is_rejected_before_anything_is_written(tmp_path: Path, bad: float):
    """A NaN/infinite interval would stop an agent's polling for good, so generation
    refuses it (and a zero or negative one) before writing any file."""
    outdir = tmp_path / "run"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.2, 7, "s2", str(outdir), state_poll_interval_choices_s=[1.0, bad])
    assert str(excinfo.value) == "state_poll_interval_choices_s[1] must be a finite number > 0"
    assert not outdir.exists()


def test_cli_rejects_a_nan_interval_choice(tmp_path: Path, capsys):
    """--interval-choices nan fails with exit 1 and the exact diagnostic."""
    rc = evalgen.main(["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", str(tmp_path / "run"), "--interval-choices", "nan"])
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: state_poll_interval_choices_s[0] must be a finite number > 0\n"


# -- choices-mode jitter j and irrational choice values (stage-2 map "選択肢の間隔のゆらぎ") --

_E_CHOICES = [0.5 * math.e**n for n in range(4)]  # 0.5, 1.359.., 3.694.., 10.04..


def test_choices_without_j_write_the_default_0_1_into_every_agent_config():
    """Choices but no j: every agent config carries j = 0.1 explicitly."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", state_poll_interval_choices_s=[0.5])
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert {c["state_poll_choice_jitter_frac"] for c in configs.values()} == {0.1}


def test_an_explicit_j_of_0_reaches_every_agent_config():
    """j = 0 (no jitter) is written as given, not replaced by the default."""
    raw = evalgen.build_experiment(
        0.2, 7, "s2", "/out", state_poll_interval_choices_s=[0.5], state_poll_choice_jitter_frac=0.0
    )
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert {c["state_poll_choice_jitter_frac"] for c in configs.values()} == {0.0}


def test_no_choices_writes_no_j():
    """Without choices there is no j anywhere (stage 1's agent config is unchanged)."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    assert "state_poll_choice_jitter_frac" not in raw
    for config in gen.generate(parse_experiment(raw), "/cfg").agent_configs.values():
        assert "state_poll_choice_jitter_frac" not in config


@pytest.mark.parametrize(
    ("choices", "j", "message"),
    [
        (None, 0.1, "state_poll_choice_jitter_frac requires state_poll_interval_choices_s"),
        ([0.5], 1.0, "state_poll_choice_jitter_frac must be a finite number in [0, 1)"),
        ([0.5], -0.1, "state_poll_choice_jitter_frac must be a finite number in [0, 1)"),
        ([0.5], float("nan"), "state_poll_choice_jitter_frac must be a finite number in [0, 1)"),
    ],
)
def test_a_bad_j_is_rejected_at_generation(choices, j, message):
    """j is checked at generation, with the exact diagnostic."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", state_poll_interval_choices_s=choices, state_poll_choice_jitter_frac=j)
    assert str(excinfo.value) == message


def test_irrational_choice_values_round_trip_through_the_written_files(tmp_path: Path):
    """0.5 * e**n choices survive the CLI's float parsing, the experiment JSON and the
    agent configs exactly, so the run stores the very values its agents used."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0", "--seed", "1", "--stage", "s2", "--out", str(outdir), "--interval-choices"]
        + [repr(v) for v in _E_CHOICES]
        + ["--choice-jitter", "0.05"]
    )
    assert rc == 0
    raw = json.loads((outdir / "s2_p000_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["state_poll_interval_choices_s"] == _E_CHOICES
    h0 = json.loads((outdir / "s2_p000_seed1" / "h0.json").read_text(encoding="utf-8"))
    assert h0["state_poll_interval_choices_s"] == _E_CHOICES
    assert h0["state_poll_choice_jitter_frac"] == 0.05


# -- per-neighbor in-flight cap (agent key max_in_flight_per_neighbor) --


def test_no_max_in_flight_writes_nothing():
    """Not given: no key in the experiment or any agent config, so the agents keep
    their own default cap (8) and the files stay what they were before the key."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    assert "max_in_flight_per_neighbor" not in raw
    for config in gen.generate(parse_experiment(raw), "/cfg").agent_configs.values():
        assert "max_in_flight_per_neighbor" not in config


def test_a_given_max_in_flight_reaches_every_agent_config():
    """A given cap is written, as given, into every agent config (with or without choices)."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", max_in_flight_per_neighbor=32)
    assert raw["max_in_flight_per_neighbor"] == 32
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert {c["max_in_flight_per_neighbor"] for c in configs.values()} == {32}


@pytest.mark.parametrize("value", [True, False, 1.5, 8.0, 0, -1])
def test_a_bad_max_in_flight_is_rejected_at_generation(value):
    """Bool, float, 0 and negatives are refused with the exact diagnostic."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", max_in_flight_per_neighbor=value)
    assert str(excinfo.value) == "max_in_flight_per_neighbor must be an integer >= 1"


def test_gen_rejects_a_bad_max_in_flight_in_an_experiment_description():
    """semindex.gen checks the key itself too, for a description not made by evalgen."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    raw["max_in_flight_per_neighbor"] = 0
    with pytest.raises(ExperimentError) as excinfo:
        parse_experiment(raw)
    assert str(excinfo.value) == "max_in_flight_per_neighbor must be an integer >= 1"


def test_cli_max_in_flight_reaches_the_written_agent_configs(tmp_path: Path):
    """--max-in-flight goes through the CLI into the experiment JSON and every agent config."""
    outdir = tmp_path / "run"
    rc = evalgen.main(["--p", "0", "--seed", "1", "--stage", "s2", "--out", str(outdir), "--max-in-flight", "32"])
    assert rc == 0
    raw = json.loads((outdir / "s2_p000_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["max_in_flight_per_neighbor"] == 32
    for host in evalgen.AGENTS:
        config = json.loads((outdir / "s2_p000_seed1" / f"h{host}.json").read_text(encoding="utf-8"))
        assert config["max_in_flight_per_neighbor"] == 32


def test_cli_rejects_a_zero_max_in_flight(tmp_path: Path, capsys):
    """--max-in-flight 0 exits 1 with the exact diagnostic."""
    rc = evalgen.main(["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", str(tmp_path / "run"), "--max-in-flight", "0"])
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: max_in_flight_per_neighbor must be an integer >= 1\n"


# -- index.db PRAGMA synchronous (agent key store_synchronous) --


def test_no_store_synchronous_writes_nothing():
    """Not given: no key in the experiment or any agent config, so the files stay what
    they were before the key (the agents then use their own default, NORMAL)."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    assert "store_synchronous" not in raw
    for config in gen.generate(parse_experiment(raw), "/cfg").agent_configs.values():
        assert "store_synchronous" not in config


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_an_explicit_none_store_synchronous_still_reproduces_stage_1(p: float):
    """Passing None is the same as not passing it: stage 1's files, byte for byte."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", store_synchronous=None)
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


@pytest.mark.parametrize("value", ["FULL", "NORMAL", "OFF"])
def test_a_given_store_synchronous_reaches_every_agent_config(value):
    """A given mode is written, as given, into the experiment and every agent config."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", store_synchronous=value)
    assert raw["store_synchronous"] == value
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert {c["store_synchronous"] for c in configs.values()} == {value}


@pytest.mark.parametrize("value", ["normal", "Full", "EXTRA", "", 1, True, False])
def test_a_bad_store_synchronous_is_rejected_at_generation(value):
    """Anything but the three exact names is refused with the exact diagnostic."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", store_synchronous=value)
    assert str(excinfo.value) == "store_synchronous must be one of ['FULL', 'NORMAL', 'OFF']"


def test_validate_settings_rejects_a_bad_store_synchronous():
    """The up-front sweep check refuses it too, before any run is generated."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, None, store_synchronous="normal")
    assert str(excinfo.value) == "store_synchronous must be one of ['FULL', 'NORMAL', 'OFF']"


def test_gen_rejects_a_bad_store_synchronous_in_an_experiment_description():
    """semindex.gen checks the key itself too, for a description not made by evalgen."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    raw["store_synchronous"] = "normal"
    with pytest.raises(ExperimentError) as excinfo:
        parse_experiment(raw)
    assert str(excinfo.value) == "store_synchronous must be one of ['FULL', 'NORMAL', 'OFF']"


def test_cli_store_synchronous_reaches_the_written_agent_configs(tmp_path: Path):
    """--store-synchronous goes through the CLI into the experiment JSON and every agent
    config, and each written config loads as an agent config carrying that mode."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0", "--seed", "1", "--stage", "s2", "--out", str(outdir), "--store-synchronous", "FULL"]
    )
    assert rc == 0
    raw = json.loads((outdir / "s2_p000_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["store_synchronous"] == "FULL"
    for host in evalgen.AGENTS:
        path = outdir / "s2_p000_seed1" / f"h{host}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["store_synchronous"] == "FULL"
        assert load_config(str(path), t0_ms=0).store_synchronous == "FULL"


def test_cli_without_store_synchronous_writes_configs_that_load_as_normal(tmp_path: Path):
    """Without the flag no agent config carries the key, and each loads with the agents'
    default mode, NORMAL."""
    outdir = tmp_path / "run"
    assert evalgen.main(["--p", "0", "--seed", "1", "--stage", "s2", "--out", str(outdir)]) == 0
    for host in evalgen.AGENTS:
        path = outdir / "s2_p000_seed1" / f"h{host}.json"
        assert "store_synchronous" not in json.loads(path.read_text(encoding="utf-8"))
        assert load_config(str(path), t0_ms=0).store_synchronous == "NORMAL"


def test_resolve_store_synchronous_gives_normal_when_not_set_and_the_given_mode_otherwise():
    """The mode a run's agents use: NORMAL for None, any given name unchanged."""
    assert evalgen.resolve_store_synchronous(None) == "NORMAL"
    assert [evalgen.resolve_store_synchronous(m) for m in ("FULL", "NORMAL", "OFF")] == ["FULL", "NORMAL", "OFF"]


def test_cli_refuses_a_lower_case_store_synchronous(tmp_path: Path):
    """argparse's choices refuse "normal" (usage error, exit 2) before anything is written."""
    outdir = tmp_path / "run"
    with pytest.raises(SystemExit) as excinfo:
        evalgen.main(["--p", "0", "--seed", "1", "--stage", "s2", "--out", str(outdir), "--store-synchronous", "normal"])
    assert excinfo.value.code == 2
    assert not outdir.exists()


# -- failure-reactive poll table (agent key state_poll_policy, 2026-11-03) --

_SHORTEN = {"intervals_s": [10.043, 3.695], "jitter_frac": [0.1, 0.1]}
_WAIT_5S = {"intervals_s": [10.043, 5.0], "jitter_frac": [0.1, 0.0]}


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_an_explicit_none_poll_policy_still_reproduces_stage_1(p: float):
    """Passing None is the same as not passing it: stage 1's files, byte for byte."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", state_poll_policy=None)
    assert "state_poll_policy" not in raw
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


@pytest.mark.parametrize("policy", [_SHORTEN, _WAIT_5S])
def test_a_given_poll_policy_reaches_every_agent_config_with_the_run_seed(policy):
    """A given table is written, as given, into the experiment and, with the run seed,
    every agent config; no choices or j are written beside it."""
    raw = evalgen.build_experiment(0.2, 7, "s5", "/out", state_poll_policy=policy)
    assert raw["state_poll_policy"] == policy
    assert "state_poll_interval_choices_s" not in raw
    assert "state_poll_choice_jitter_frac" not in raw
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1", "h2", "h3", "h4"]
    for config in configs.values():
        assert config["seed"] == 7
        assert config["state_poll_policy"] == policy


@pytest.mark.parametrize(
    ("choices", "j", "message"),
    [
        ([0.5], None, "state_poll_policy cannot be combined with state_poll_interval_choices_s"),
        ([0.5], 0.1, "state_poll_policy cannot be combined with state_poll_interval_choices_s"),
        (None, 0.1, "state_poll_policy cannot be combined with state_poll_choice_jitter_frac"),
    ],
)
def test_validate_settings_rejects_a_poll_policy_with_choices_or_j(choices, j, message):
    """The up-front sweep check refuses the combination, with the exact diagnostic."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, choices, j, state_poll_policy=_SHORTEN)
    assert str(excinfo.value) == message


def test_a_bad_poll_policy_is_rejected_before_anything_is_written(tmp_path: Path):
    """A table semindex.gen would refuse fails generation before any file is written."""
    outdir = tmp_path / "run"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(
            0.2, 7, "s5", str(outdir), state_poll_policy={"intervals_s": [10.043, 0.0], "jitter_frac": [0.1, 0.1]}
        )
    assert str(excinfo.value) == "state_poll_policy.intervals_s[1] must be a finite number > 0"
    assert not outdir.exists()


def test_parse_poll_policy_arg_reads_a_json_object_and_refuses_invalid_json():
    """The CLI string is parsed as JSON as is (its shape is semindex.gen's to check)."""
    assert evalgen.parse_poll_policy_arg(json.dumps(_WAIT_5S)) == _WAIT_5S
    assert evalgen.parse_poll_policy_arg(None) is None
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.parse_poll_policy_arg("{intervals_s: [1]}")
    assert str(excinfo.value) == "--poll-policy must be valid JSON"


def test_cli_poll_policy_reaches_the_written_agent_configs(tmp_path: Path):
    """--poll-policy goes through the CLI into the experiment JSON and every agent config,
    and each written config loads as an agent config carrying that table."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0", "--seed", "1", "--stage", "s5", "--out", str(outdir), "--poll-policy", json.dumps(_SHORTEN)]
    )
    assert rc == 0
    raw = json.loads((outdir / "s5_p000_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["state_poll_policy"] == _SHORTEN
    for host in evalgen.AGENTS:
        path = outdir / "s5_p000_seed1" / f"h{host}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["state_poll_policy"] == _SHORTEN
        policy = load_config(str(path), t0_ms=0).sync_overrides["state_poll_policy"]
        assert (policy.intervals_s, policy.jitter_frac) == ((10.043, 3.695), (0.1, 0.1))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--interval-choices", "0.5"], "state_poll_policy cannot be combined with state_poll_interval_choices_s"),
        (["--choice-jitter", "0.1"], "state_poll_policy cannot be combined with state_poll_choice_jitter_frac"),
    ],
)
def test_cli_rejects_a_poll_policy_with_choices_or_j(tmp_path: Path, capsys, extra, message):
    """--poll-policy with --interval-choices or --choice-jitter exits 1 with the exact
    diagnostic, before anything is written."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0", "--seed", "1", "--stage", "s5", "--out", str(outdir), "--poll-policy", json.dumps(_SHORTEN)]
        + extra
    )
    assert rc == 1
    assert capsys.readouterr().err == f"semindex.evalgen: {message}\n"
    assert not outdir.exists()


def test_cli_rejects_a_poll_policy_that_is_not_json(tmp_path: Path, capsys):
    """A --poll-policy string that is not JSON exits 1 with the exact diagnostic."""
    outdir = tmp_path / "run"
    rc = evalgen.main(["--p", "0", "--seed", "1", "--stage", "s5", "--out", str(outdir), "--poll-policy", "[10,"])
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: --poll-policy must be valid JSON\n"
    assert not outdir.exists()


# -- the outage shape (disconnect_duration_s, stage-2 map "ほかの切断の形", 2026-11-11) --

_DURATION = (8.0, 12.0)


def _outage_events(seed: int, p: float, nodes: list[int], duration=_DURATION) -> list[dict]:
    """One link's outage-shape events, straight from the per-link function with the
    run's own rng stream (cheap enough for the many-window statistics below)."""
    a, b = nodes
    return evalgen._outage_link_events(evalgen._rng_for(seed, f"outage:{a}:{b}"), p, *duration, nodes)


def _down_time_s(events: list[dict]) -> float:
    """Seconds one link spends down inside the window, an open outage counted to WINDOW_END_S."""
    return sum(
        (evalgen.WINDOW_END_S if up_at is None else up_at) - down_at
        for down_at, up_at in _down_intervals(events, events[0]["nodes"] if events else [])
    )


class _ScriptedRng:
    """A stand-in for random.Random whose random() returns a fixed script of uniforms."""

    def __init__(self, draws: list[float]):
        self._draws = list(draws)

    def random(self) -> float:
        return self._draws.pop(0)


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_an_explicit_none_disconnect_duration_still_reproduces_stage_1(p: float):
    """Passing None is the slot model: stage 1's files, byte for byte (main's output for
    these (p, seed) pairs, pinned by _STAGE1_DIGESTS)."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", disconnect_duration_s=None)
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


def test_a_disconnect_duration_changes_only_the_events_and_writes_no_key():
    """The range swaps the slot model's events for the outage shape's and touches nothing
    else: same records, probes, settings and keys as the slot model's experiment."""
    slot = evalgen.build_experiment(0.4, 7, "s6", "/out")
    outage = evalgen.build_experiment(0.4, 7, "s6", "/out", disconnect_duration_s=_DURATION)
    assert outage["events"] != slot["events"]
    assert {key: v for key, v in outage.items() if key != "events"} == {key: v for key, v in slot.items() if key != "events"}
    # Off the 5 s grid: the slot model's times are all WINDOW_START_S + 5 s multiples.
    assert any((e["at"] - evalgen.WINDOW_START_S) % 5 != 0 for e in outage["events"])
    parse_experiment(outage)


def test_the_outage_shape_with_p_zero_has_no_events():
    """p = 0 means no down time: no events at all."""
    assert evalgen.build_experiment(0.0, 7, "s6", "/out", disconnect_duration_s=_DURATION)["events"] == []


def test_the_outage_shape_rejects_p_of_one():
    """p is the down-time fraction there, and the mean up period is 0 at p = 1."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(1.0, 7, "s6", "/out", disconnect_duration_s=_DURATION)
    assert str(excinfo.value) == "p must be < 1 with disconnect_duration_s (the down-time fraction), got 1.0"


@pytest.mark.parametrize(
    "bad",
    [
        (0.0, 12.0),
        (-1.0, 12.0),
        (12.0, 8.0),
        (8.0, float("inf")),
        (float("nan"), 12.0),
        (8.0,),
        (8.0, 10.0, 12.0),
        (True, 12.0),
        ("8", 12.0),
        8.0,
    ],
)
def test_the_outage_shape_rejects_a_bad_range(bad):
    """LO and HI must be two finite numbers with 0 < LO <= HI; the message names the value."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_duration_s=bad)
    assert str(excinfo.value) == (
        f"disconnect_duration_s must be two finite numbers lo, hi with 0 < lo <= hi, got {bad!r}"
    )


def test_the_outage_shape_accepts_lo_equal_to_hi():
    """A fixed down period (LO = HI) is a valid range."""
    raw = evalgen.build_experiment(0.4, 7, "s6", "/out", disconnect_duration_s=(10.0, 10.0))
    parse_experiment(raw)


@pytest.mark.parametrize("p", [0.2, 0.4, 0.5, 0.6])
def test_outage_events_alternate_stay_in_the_window_and_last_lo_to_hi(p: float):
    """Per link: strict down/up alternation starting with a down, every up gap > 0, every
    event inside [WINDOW_START_S, WINDOW_END_S), and every outage that neither starts at
    WINDOW_START_S (cut by the window's start) nor stays open (cut by its end) lasts
    within [LO, HI], or longer than HI only when it is a merge of two (> 2 LO)."""
    lo, hi = _DURATION
    for seed in range(200):
        raw = evalgen.build_experiment(p, seed, "s6", "/out", disconnect_duration_s=_DURATION)
        at_values = [e["at"] for e in raw["events"]]
        assert at_values == sorted(at_values)
        for a, b in evalgen.LINKS:
            events = [e for e in raw["events"] if e["nodes"] == [a, b]]
            assert [e["type"] for e in events] == ["link_down", "link_up"] * (len(events) // 2) + (
                ["link_down"] if len(events) % 2 else []
            )
            for e in events:
                assert evalgen.WINDOW_START_S <= e["at"] < evalgen.WINDOW_END_S
                assert e["at"] == round(e["at"], 3)
            intervals = _down_intervals(raw["events"], [a, b])
            for (_, up_at), (next_down_at, _) in zip(intervals, intervals[1:]):
                assert next_down_at > up_at
            for down_at, up_at in intervals:
                if up_at is None or down_at == evalgen.WINDOW_START_S:
                    continue
                length = round(up_at - down_at, 3)
                # Each rounded end moves by at most 0.5 ms, so a length by at most 1 ms.
                assert lo - 0.001 <= length <= hi + 0.001 or length > 2 * lo


# 2026-11-11: the stationary start is the trap this shape's statistics exist for.
# An always-up start falls short of p by about p(1-p)*E[R]/120 (E[R] = 5.067 s,
# the mean residual of a length-biased [8, 12] outage): 0.0068 at p 0.2 and
# 0.010 at p 0.4-0.6 -- small, because the exponential up periods are
# memoryless, so the only difference is the start-down branch. Measured over
# these OUTAGE_SEEDS * 4 = 20 000 (seed, link) windows it gives 0.1923 at
# p 0.2 (deviation -0.0077), against -0.0009 for the stationary start. The
# per-window down fraction has an SD of about 0.10 (0.09-0.11 across the four
# p), so the mean's SE is about 0.0007; the 0.004 tolerance is ~5.5 SE, while
# the always-up start lands ~5 SE beyond it at p 0.2 and further at higher p.
# (150 seeds, the slot model's count, would give SE ~0.004 and could not tell
# the two starts apart.)
OUTAGE_SEEDS = 5000


@pytest.mark.parametrize("p", [0.2, 0.4, 0.5, 0.6])
def test_outage_mean_down_fraction_over_many_windows_approaches_p(p: float):
    """The outage shape's mean down fraction over the 120 s window is p, open outages
    counted to WINDOW_END_S (the same window the fraction is drawn over)."""
    total_down_s = 0.0
    windows = 0
    for seed in range(OUTAGE_SEEDS):
        for a, b in evalgen.LINKS:
            total_down_s += _down_time_s(_outage_events(seed, p, [a, b]))
            windows += 1
    observed_fraction = total_down_s / (windows * evalgen.DISCONNECT_WINDOW_S)
    assert abs(observed_fraction - p) < 0.004


@pytest.mark.parametrize("p", [0.2, 0.4, 0.5, 0.6])
def test_outage_share_of_windows_starting_down_is_p(p: float):
    """A share p of (seed, link) windows starts with a link_down at WINDOW_START_S. Over
    20 000 windows the share's SE is at most 0.0035, so 0.015 is ~4 SE; an always-up
    start gives 0."""
    starting_down = 0
    windows = 0
    for seed in range(OUTAGE_SEEDS):
        for a, b in evalgen.LINKS:
            events = _outage_events(seed, p, [a, b])
            starting_down += bool(events) and events[0]["at"] == evalgen.WINDOW_START_S
            windows += 1
    assert abs(starting_down / windows - p) < 0.015


def test_a_sub_millisecond_up_gap_merges_two_outages_into_one():
    """An up gap that rounds to 0 ms joins its two outages (the one merge there is);
    a 1 ms gap is kept, so the merge is no floor on up time."""
    p = 0.5  # mean up period E[D] = 10 s, so an up draw u gives -10 * log(1 - u) s
    lo, hi = _DURATION

    def events_for(first_up_s: float, gap_s: float) -> list[dict]:
        # Start up (state draw 0.99 >= p), then an up period, one 10 s outage
        # (down draw 0.5), the crafted gap, a second 10 s outage, then a long up.
        draws = [0.99, 0.0, 0.0, 1 - math.exp(-first_up_s / 10), 0.5, 1 - math.exp(-gap_s / 10), 0.5, 0.999999]
        return evalgen._outage_link_events(_ScriptedRng(draws), p, lo, hi, [0, 1])

    merged = events_for(5.0, 0.0004)
    assert [(e["type"], e["at"]) for e in merged] == [("link_down", 15.0), ("link_up", 35.0)]
    kept = events_for(5.0, 0.001)
    assert [(e["type"], e["at"]) for e in kept] == [
        ("link_down", 15.0),
        ("link_up", 25.0),
        ("link_down", 25.001),
        ("link_up", 35.001),
    ]


def test_a_start_residual_that_rounds_to_zero_is_no_outage():
    """A start-down residual shorter than 0.5 ms emits nothing for it (a link_down and a
    link_up at one `at` would leave the link up and break evalvalid's matching)."""
    draws = [0.0, 0.0, 1e-6, 1 - math.exp(-5.0 / 10), 0.5, 0.999999]
    events = evalgen._outage_link_events(_ScriptedRng(draws), 0.5, 8.0, 12.0, [0, 1])
    assert [(e["type"], e["at"]) for e in events] == [("link_down", 15.0), ("link_up", 25.0)]


def test_the_outage_shape_reads_the_same_uniforms_at_every_p():
    """The draw order is fixed: at two p values the same seed consumes the same uniforms
    in the same positions, and the start draws are four whatever the start state."""
    class Recording:
        def __init__(self, rng):
            self.rng, self.seen = rng, []

        def random(self):
            self.seen.append(self.rng.random())
            return self.seen[-1]

    runs = {}
    for p in (0.2, 0.6):
        rng = Recording(evalgen._rng_for(7, "outage:0:1"))
        evalgen._outage_link_events(rng, p, *_DURATION, [0, 1])
        runs[p] = rng.seen
    shorter, longer = sorted(runs.values(), key=len)
    assert longer[: len(shorter)] == shorter
    # Four start draws whatever the start state, then two per cycle: an even count
    # at both p, so no state read a different number of start uniforms.
    assert [len(seen) % 2 for seen in runs.values()] == [0, 0]
    assert len(shorter) >= 6


def test_the_outage_shape_and_the_slot_model_use_unrelated_streams():
    """The outage shape draws each link from the purpose "outage:{a}:{b}", never the slot model's
    "link:{a}:{b}": the generated events equal a replay of `_outage_link_events` on the outage
    stream and differ from one on the slot stream.

    2026-11-11 review nit: comparing the two purpose strings' seeds alone never ran the
    generator, so a regression that drew the outage shape from the slot stream would have passed.
    """
    p, seed = 0.4, 7
    events = evalgen.build_experiment(p, seed, "s6", "/out", disconnect_duration_s=_DURATION)["events"]
    lo, hi = _DURATION
    for a, b in evalgen.LINKS:
        got = [e for e in events if e["nodes"] == [a, b]]
        on_outage = evalgen._outage_link_events(evalgen._rng_for(seed, f"outage:{a}:{b}"), p, lo, hi, [a, b])
        on_slot = evalgen._outage_link_events(evalgen._rng_for(seed, f"link:{a}:{b}"), p, lo, hi, [a, b])
        assert got == on_outage
        assert got != on_slot


def test_the_outage_shape_asserts_no_link_gets_two_events_at_one_at(monkeypatch):
    """The generator's own guard: should the per-link function ever emit two events of one
    link at one `at`, generation stops instead of writing that schedule."""
    def twin(rng, p, lo, hi, nodes):
        return [{"at": 20.0, "type": "link_down", "nodes": nodes}, {"at": 20.0, "type": "link_up", "nodes": nodes}]

    monkeypatch.setattr(evalgen, "_outage_link_events", twin)
    with pytest.raises(AssertionError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_duration_s=_DURATION)
    assert str(excinfo.value) == "two events of one link share an `at`"


def test_cli_disconnect_duration_writes_the_description_to_any_outdir_without_running(tmp_path: Path):
    """The standalone CLI writes the experiment description (its events the outage shape's)
    plus gen's files into an arbitrary --out and nothing else: the later replay reads
    these files, no ReCefore run is involved."""
    outdir = tmp_path / "any" / "where"
    rc = evalgen.main(
        ["--p", "0.4", "--seed", "7", "--stage", "s6", "--out", str(outdir), "--disconnect-duration-s", "8", "12"]
    )
    assert rc == 0
    raw = json.loads((outdir / "s6_p040_seed7.experiment.json").read_text(encoding="utf-8"))
    assert raw["events"] == evalgen.build_experiment(0.4, 7, "s6", str(outdir), disconnect_duration_s=_DURATION)["events"]
    assert sorted(path.name for path in outdir.iterdir()) == [
        "s6_p040_seed7",
        "s6_p040_seed7.experiment.json",
        "s6_p040_seed7.yaml",
    ]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--p", "1"], "p must be < 1 with disconnect_duration_s (the down-time fraction), got 1.0"),
        (
            ["--p", "0.2", "--disconnect-duration-s", "12", "8"],
            "disconnect_duration_s must be two finite numbers lo, hi with 0 < lo <= hi, got (12.0, 8.0)",
        ),
    ],
)
def test_cli_refuses_p_one_or_a_bad_range_before_anything_is_written(tmp_path: Path, capsys, extra, message):
    """Exit 1 with the exact diagnostic and nothing written."""
    outdir = tmp_path / "run"
    argv = ["--seed", "1", "--stage", "s6", "--out", str(outdir)] + extra
    if "--disconnect-duration-s" not in extra:
        argv += ["--disconnect-duration-s", "8", "12"]
    assert evalgen.main(argv) == 1
    assert capsys.readouterr().err == f"semindex.evalgen: {message}\n"
    assert not outdir.exists()


def test_outage_event_times_survive_recefores_own_yaml_loader(tmp_path: Path):
    """ReCefore's loader reads the generated YAML's millisecond `at`s back as exactly the
    experiment's floats (evalvalid matches results rows by `scheduled_at ==`), and its
    validator accepts them."""
    if not os.path.exists(_RECEFORE_VENV_PYTHON):
        pytest.skip(f"ReCefore venv not found at {_RECEFORE_VENV_PYTHON}")
    written = evalgen.generate_run(0.5, 7, "s6", str(tmp_path / "run"), disconnect_duration_s=_DURATION)
    raw = json.loads(Path(written[0]).read_text(encoding="utf-8"))
    yaml_path = [p for p in written if p.endswith(".yaml")][0]
    script = (
        "import sys, json; sys.path.insert(0, %r)\n"
        "from core.config.loader import load_config\n"
        "from core.config.validator import validate_config\n"
        "cfg = load_config(%r)\n"
        "print(json.dumps({'errors': validate_config(cfg), 'at': [repr(e['at']) for e in cfg['events']]}))\n"
    ) % (_RECEFORE_SRC, yaml_path)
    result = subprocess.run([_RECEFORE_VENV_PYTHON, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    loaded = json.loads(result.stdout)
    assert loaded["errors"] == []
    assert any(e["at"] != round(e["at"]) for e in raw["events"])
    assert loaded["at"][1:] == [repr(e["at"]) for e in raw["events"]]  # [0] is gen's seed put


# -- per-neighbor poll rule (agent key state_poll_rule, 2026-11-18) ---------

_T37 = {"i_min_s": 3.695, "factor": 2.0, "i_max_s": 10.043, "jitter_frac": 0.1, "on_timeout": "keep"}
_T37R = {**_T37, "on_timeout": "reset"}


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_an_explicit_none_poll_rule_still_reproduces_stage_1(p: float):
    """Passing None is the same as not passing it: stage 1's files, byte for byte."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", state_poll_rule=None)
    assert "state_poll_rule" not in raw
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


@pytest.mark.parametrize("rule", [_T37, _T37R])
def test_a_given_poll_rule_reaches_every_agent_config_with_the_run_seed(rule):
    """A given rule is written, as given, into the experiment and, with the run seed,
    every agent config; no table, choices or j are written beside it."""
    raw = evalgen.build_experiment(0.4, 7, "s7t37", "/out", state_poll_rule=rule)
    assert raw["state_poll_rule"] == rule
    assert "state_poll_policy" not in raw
    assert "state_poll_interval_choices_s" not in raw
    assert "state_poll_choice_jitter_frac" not in raw
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1", "h2", "h3", "h4"]
    for config in configs.values():
        assert config["seed"] == 7
        assert config["state_poll_rule"] == rule


@pytest.mark.parametrize(
    ("policy", "choices", "j", "message"),
    [
        (_SHORTEN, None, None, "state_poll_rule cannot be combined with state_poll_policy"),
        (None, [0.5], None, "state_poll_rule cannot be combined with state_poll_interval_choices_s"),
        (None, [0.5], 0.1, "state_poll_rule cannot be combined with state_poll_interval_choices_s"),
        (None, None, 0.1, "state_poll_rule cannot be combined with state_poll_choice_jitter_frac"),
    ],
)
def test_validate_settings_rejects_a_poll_rule_with_the_table_choices_or_j(policy, choices, j, message):
    """The up-front sweep check refuses the combination, with the exact diagnostic."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, choices, j, state_poll_policy=policy, state_poll_rule=_T37R)
    assert str(excinfo.value) == message


def test_a_bad_poll_rule_is_rejected_before_anything_is_written(tmp_path: Path):
    """A rule semindex.gen would refuse fails generation before any file is written."""
    outdir = tmp_path / "run"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.4, 7, "s7t37", str(outdir), state_poll_rule={**_T37R, "factor": 0.5})
    assert str(excinfo.value) == "state_poll_rule.factor must be a finite number >= 1"
    assert not outdir.exists()


def test_parse_poll_rule_arg_reads_a_json_object_and_refuses_invalid_json():
    """The CLI string is parsed as JSON as is (its shape is semindex.gen's to check)."""
    assert evalgen.parse_poll_rule_arg(json.dumps(_T37R)) == _T37R
    assert evalgen.parse_poll_rule_arg(None) is None
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.parse_poll_rule_arg("{i_min_s: 1}")
    assert str(excinfo.value) == "--poll-rule must be valid JSON"


def test_cli_poll_rule_reaches_the_written_agent_configs(tmp_path: Path):
    """--poll-rule goes through the CLI into the experiment JSON and every agent config,
    and each written config loads as an agent config carrying that rule."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0", "--seed", "1", "--stage", "s7t37r", "--out", str(outdir), "--poll-rule", json.dumps(_T37R)]
    )
    assert rc == 0
    raw = json.loads((outdir / "s7t37r_p000_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["state_poll_rule"] == _T37R
    for host in evalgen.AGENTS:
        path = outdir / "s7t37r_p000_seed1" / f"h{host}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["state_poll_rule"] == _T37R
        rule = load_config(str(path), t0_ms=0).sync_overrides["state_poll_rule"]
        assert (rule.i_min_s, rule.factor, rule.i_max_s, rule.jitter_frac, rule.on_timeout) == (
            3.695,
            2.0,
            10.043,
            0.1,
            "reset",
        )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--poll-policy", json.dumps(_SHORTEN)], "state_poll_rule cannot be combined with state_poll_policy"),
        (["--interval-choices", "0.5"], "state_poll_rule cannot be combined with state_poll_interval_choices_s"),
        (["--choice-jitter", "0.1"], "state_poll_rule cannot be combined with state_poll_choice_jitter_frac"),
    ],
)
def test_cli_rejects_a_poll_rule_with_the_table_choices_or_j(tmp_path: Path, capsys, extra, message):
    """--poll-rule with --poll-policy, --interval-choices or --choice-jitter exits 1 with
    the exact diagnostic, before anything is written."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0", "--seed", "1", "--stage", "s7t37r", "--out", str(outdir), "--poll-rule", json.dumps(_T37R)]
        + extra
    )
    assert rc == 1
    assert capsys.readouterr().err == f"semindex.evalgen: {message}\n"
    assert not outdir.exists()


def test_cli_rejects_a_poll_rule_that_is_not_json(tmp_path: Path, capsys):
    """A --poll-rule string that is not JSON exits 1 with the exact diagnostic."""
    outdir = tmp_path / "run"
    rc = evalgen.main(["--p", "0", "--seed", "1", "--stage", "s7t37r", "--out", str(outdir), "--poll-rule", "{3,"])
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: --poll-rule must be valid JSON\n"
    assert not outdir.exists()


# -- the on/off workloads (--workload w0|wo|wv, 2026-11-19) -----------------
#
# Every expectation below is written out here by hand -- the tick instants,
# the half-open block end, the 110 s cut, the k records per tick -- and never
# compared against the generator's own output, because the prediction that
# scores these runs reads the creation times out of the generated
# experiment.json: a mistake in the tick code would otherwise be a mistake in
# the prediction too, and the two would agree with each other.


def _hand_wo_ticks(seed: int, origin: str) -> list[float]:
    """The WO tick instants of one origin, drawn here rather than read from evalgen.

    The seed string, the draw order (first ON start, then nothing else) and the
    block arithmetic are spelled out so this test fails if any of them moves.
    `p` is deliberately absent from the string, as it is from every other record
    draw (evalgen._derive_seed, 2026-10-23 finding 3).
    """
    rng = random.Random(f"ev19:WO:{seed}:{origin}")
    start = rng.uniform(13.0, 33.0)
    ticks: list[float] = []
    block = start
    while block <= 110.0:
        j = 0
        while 2.0 * j < 20.0:  # [b, b+20) is half open: 10 ticks, the last 18 s in
            at_s = block + 2.0 * j
            if at_s > 110.0:
                return ticks
            ticks.append(round(at_s, 3))
            j += 1
        block += 40.0  # 20 s ON then 20 s OFF
    return ticks


def _hand_wv_ticks(seed: int, origin: str) -> list[float]:
    """The WV tick instants of one origin, drawn here rather than read from evalgen.

    The ON and OFF lengths come off the same per-origin stream as the first ON
    start, in order and ON first, each clipped to [4, 60] s.
    """
    rng = random.Random(f"ev19:WV:{seed}:{origin}")
    start = rng.uniform(13.0, 33.0)
    lengths = [min(max(rng.expovariate(1.0 / 20.0), 4.0), 60.0) for _ in range(2 * int(110.0 / 4.0) + 4)]
    ticks: list[float] = []
    block = start
    on = True
    for length in lengths:
        if block > 110.0:
            break
        if on:
            j = 0
            while 2.0 * j < length:
                at_s = block + 2.0 * j
                if at_s > 110.0:
                    return ticks
                ticks.append(round(at_s, 3))
                j += 1
        block += length
        on = not on
    return ticks


_HAND_TICKS = {"wo": _hand_wo_ticks, "wv": _hand_wv_ticks}


def _ticks_of(raw: dict, host: int, k: int) -> list[float]:
    """One origin's distinct tick instants, asserting every tick carries exactly k
    entries that share its `at_s` and that the entries stay in time order."""
    at_s = [entry["at_s"] for entry in raw["schedule"][str(host)]]
    assert at_s == sorted(at_s)  # seq is the entry index plus one, so seq order is time order
    assert len(at_s) % k == 0
    batches = [at_s[i : i + k] for i in range(0, len(at_s), k)]
    for batch in batches:
        assert batch == [batch[0]] * k
    ticks = [batch[0] for batch in batches]
    assert len(set(ticks)) == len(ticks)
    return ticks


def test_workload_w0_generates_the_same_bytes_as_leaving_the_knob_out(tmp_path: Path):
    """`--workload w0` is today's load: every generated file is byte-identical to the
    one generated without the knob. This is what makes a run of the default workload the
    same run as every run made before the knob existed.

    Both sides of this comparison are the new generator, so it pins the two code paths
    to each other and nothing more: a change that moved the default load itself would
    move both and still pass here. What pins the default load to the runs already
    measured is `test_workload_w0_still_reproduces_stage_1`'s frozen digests, below.
    """
    outdir = tmp_path / "run"
    without = evalgen.generate_run(0.4, 7, "s9w0", str(outdir), k=4)
    before = {path: Path(path).read_bytes() for path in without}
    with_knob = evalgen.generate_run(0.4, 7, "s9w0", str(outdir), k=4, workload="w0")
    assert with_knob == without
    assert {path: Path(path).read_bytes() for path in with_knob} == before


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_workload_w0_still_reproduces_stage_1(p: float):
    """The same control one step stronger: with k = 1 and no choices, `workload="w0"`
    reproduces stage 1's experiment, ReCefore config and agent configs byte for byte."""
    assert _normalized_digest(evalgen.build_experiment(p, 7, "s1", "/out", workload="w0")) == _STAGE1_DIGESTS[p]


@pytest.mark.parametrize("workload", ["wo", "wv"])
def test_an_on_off_workload_ticks_every_2s_inside_a_block_and_stops_at_110s(workload: str):
    """Tick shape, against hand-written numbers: the first ON starts in [13, 33] s, ticks
    are 2.0 s apart inside an ON block (the spacing evalvalid's 1.5 s slack is set below),
    a gap between blocks is wider than that and never narrower, nothing is scheduled above
    110.0 s, and every `at_s` is a whole millisecond."""
    raw = evalgen.build_experiment(0.4, 7, "s9", "/out", k=4, workload=workload)
    for host in (0, 4):
        ticks = _ticks_of(raw, host, 4)
        assert 13.0 <= ticks[0] <= 33.0
        assert ticks[-1] <= 110.0
        for at_s in ticks:
            assert round(at_s, 3) == at_s
        gaps = [round(b - a, 6) for a, b in zip(ticks, ticks[1:])]
        # Inside a block the step is exactly 2.0, so the narrowest gap of the whole
        # schedule is 2.0: a wider intra-block step (2.5, say) would raise this minimum,
        # a narrower one would lower it, and either would break evalvalid's 1.5 s slack.
        assert min(gaps) == 2.0
        # Every other gap crosses a block boundary, which is at least one OFF length
        # (>= WV_LO_S = 4.0 s, and 20.0 s for WO) wide. So nothing lands in (2.0, 4.0):
        # an off-grid tick inside a block would.
        assert all(gap == 2.0 or gap >= 4.0 for gap in gaps)
        assert max(gaps) >= 4.0  # the OFF stretches are there


def test_wo_blocks_are_half_open_20s_ons_40s_apart():
    """A WO ON block is [b, b+20): 10 ticks, the last 18 s into the block, and the instant
    the block ends carries no tick. The next block starts 40 s later (20 s ON, 20 s OFF).
    Only a block cut short by the 110 s end has fewer than 10 ticks."""
    raw = evalgen.build_experiment(0.4, 7, "s9wo", "/out", k=4, workload="wo")
    ticks = _ticks_of(raw, 0, 4)
    start = ticks[0]
    blocks: list[list[float]] = []
    for at_s in ticks:
        if not blocks or round(at_s - blocks[-1][-1], 6) > 2.0:
            blocks.append([])
        blocks[-1].append(at_s)
    for i, block in enumerate(blocks):
        assert block == [round(start + 40.0 * i + 2.0 * j, 3) for j in range(len(block))]
        assert len(block) == 10 or (i == len(blocks) - 1 and len(block) < 10)
        assert round(block[-1] - block[0], 6) <= 18.0  # 18 s, not 20 s: the end of the block is OFF


@pytest.mark.parametrize("workload", ["wo", "wv"])
@pytest.mark.parametrize("host", [0, 4])
@pytest.mark.parametrize("seed", [11, 6])
def test_the_tick_instants_are_the_ones_the_documented_seed_string_draws(workload: str, host: int, seed: int):
    """The whole definition in one assertion: `random.Random(f"ev19:{NAME}:{seed}:{origin}")`
    with NAME WO/WV and origin h0/h4, the first ON start drawn before any block length, and
    (WV) the lengths drawn in order with ON first.

    Two seeds, because the clips are what the second one is for: seed 11 draws no WV length
    above WV_HI_S inside the window, so it cannot tell a 60 s upper clip from a 70 s one.
    Seed 6's h4 does (31 ticks clipped, 35 unclipped), so this test fails if either end of
    [WV_LO_S, WV_HI_S] moves.
    """
    raw = evalgen.build_experiment(0.4, seed, "s9", "/out", k=4, workload=workload)
    assert _ticks_of(raw, host, 4) == _HAND_TICKS[workload](seed, f"h{host}")


@pytest.mark.parametrize("workload", ["wo", "wv"])
def test_each_seed_and_each_origin_draws_its_own_stream(workload: str):
    """The origin is in the seed string, so h0 and h4 switch on and off independently;
    the seed is, so two seeds are two different loads."""
    raw = evalgen.build_experiment(0.4, 11, "s9", "/out", k=4, workload=workload)
    other = evalgen.build_experiment(0.4, 12, "s9", "/out", k=4, workload=workload)
    assert _ticks_of(raw, 0, 4) != _ticks_of(raw, 4, 4)
    assert _ticks_of(raw, 0, 4) != _ticks_of(other, 0, 4)


@pytest.mark.parametrize("workload", ["w0", "wo", "wv"])
def test_the_schedule_is_the_same_at_one_seed_whatever_p_is(workload: str):
    """`p` is not in the workload's seed string, so the 2026-10-23 rule -- the same seed
    draws the same records whatever p is -- holds for the new loads too. Without it, a
    comparison meant to isolate the disconnect rate would also change the load."""
    raw1 = evalgen.build_experiment(0.2, 7, "s9", "/out", k=4, workload=workload)
    raw2 = evalgen.build_experiment(0.4, 7, "s9", "/out", k=4, workload=workload)
    assert json.dumps(raw1["schedule"], sort_keys=True) == json.dumps(raw2["schedule"], sort_keys=True)


def test_an_unknown_workload_is_refused_once_at_the_sweep_head():
    """validate_settings is what a sweep calls before its first run, so a misspelt load
    fails once there instead of failing every (p, seed) the same way."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(4, None, workload="w1")
    assert str(excinfo.value) == "workload must be one of w0, wo, wv, got 'w1'"


def test_an_unknown_workload_is_refused_before_anything_is_written(tmp_path: Path):
    """The same check on the per-run path: nothing is generated for a bad name."""
    outdir = tmp_path / "run"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.4, 7, "s9", str(outdir), k=4, workload="WO")
    assert str(excinfo.value) == "workload must be one of w0, wo, wv, got 'WO'"
    assert not outdir.exists()


def test_cli_workload_reaches_the_written_schedule(tmp_path: Path):
    """--workload wo writes the on/off schedule; the flag's choices refuse any other name."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0.4", "--seed", "11", "--stage", "s9wo", "--out", str(outdir), "--k", "4", "--workload", "wo"]
    )
    assert rc == 0
    raw = json.loads((outdir / "s9wo_p040_seed11.experiment.json").read_text(encoding="utf-8"))
    assert _ticks_of(raw, 0, 4) == _hand_wo_ticks(11, "h0")
    with pytest.raises(SystemExit):
        evalgen.parse_args(["--p", "0.4", "--seed", "1", "--stage", "s9", "--out", str(outdir), "--workload", "w1"])


# -- re-deciding the choices draw (agent key state_poll_choice_redecide, 2026-11-22) --

# The sweep this knob was added for: the three arms, j = 0.1, k = 4, the outage
# disconnect shape and the default load.
_REDECIDE_SETTINGS = dict(
    k=4,
    state_poll_interval_choices_s=[3.695, 6.0, 10.043],
    state_poll_choice_jitter_frac=0.1,
    store_synchronous="NORMAL",
    workload="w0",
    disconnect_duration_s=(8.0, 12.0),
)
# Computed with the same normalization as _normalized_digest on commit d009cfb,
# before this knob existed, for seed 7 and `_REDECIDE_SETTINGS`. The knob off must
# reproduce these: a stage already collected must not need re-running because this
# code changed what it generates.
_CHOICES_DIGESTS_BEFORE_THE_KNOB = {
    0.2: "9d92188f6539876f2c8c0c270783bbeb3153be9723373acb3b8744e7c9121c25",
    0.4: "06624b50dc50a532f218fcd5ef4c8e4e6861f0d2bca398faaaaa3d2c1ca2fec7",
}


@pytest.mark.parametrize("p", sorted(_CHOICES_DIGESTS_BEFORE_THE_KNOB))
@pytest.mark.parametrize("redecide", [None, False])
def test_the_redecide_knob_off_generates_the_bytes_it_did_before_the_key(p: float, redecide):
    """Not passing it, and passing it as false, both generate exactly what this module
    generated before the key existed -- experiment, ReCefore config and every agent
    config -- for the settings the uniform-draw sweep uses."""
    raw = evalgen.build_experiment(p, 7, "s11a", "/out", state_poll_choice_redecide=redecide, **_REDECIDE_SETTINGS)
    assert "state_poll_choice_redecide" not in raw
    assert _normalized_digest(raw) == _CHOICES_DIGESTS_BEFORE_THE_KNOB[p]


def test_a_given_redecide_knob_reaches_every_agent_config():
    """True is written into the experiment and into every agent config, beside the
    choices and the run seed the re-decision draws from."""
    raw = evalgen.build_experiment(0.2, 7, "s11a", "/out", state_poll_choice_redecide=True, **_REDECIDE_SETTINGS)
    assert raw["state_poll_choice_redecide"] is True
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1", "h2", "h3", "h4"]
    for config in configs.values():
        assert config["seed"] == 7
        assert config["state_poll_choice_redecide"] is True
        assert config["state_poll_interval_choices_s"] == [3.695, 6.0, 10.043]


@pytest.mark.parametrize("redecide", [True, False])
def test_validate_settings_rejects_the_redecide_knob_without_choices(redecide):
    """The up-front sweep check refuses the knob without the choices it draws from, so
    a misspelt sweep fails once here instead of at every (p, seed) run of it."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, None, state_poll_choice_redecide=redecide)
    assert str(excinfo.value) == "state_poll_choice_redecide requires state_poll_interval_choices_s"


def test_the_redecide_knob_without_choices_is_rejected_before_anything_is_written(tmp_path: Path):
    """The refusal comes before any file is written, like every other bad setting."""
    outdir = tmp_path / "run"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.2, 7, "s11a", str(outdir), state_poll_choice_redecide=True)
    assert str(excinfo.value) == "state_poll_choice_redecide requires state_poll_interval_choices_s"
    assert not outdir.exists()


def test_cli_choice_redecide_reaches_the_written_agent_configs(tmp_path: Path):
    """--choice-redecide goes through the CLI into the experiment JSON and every agent
    config, and each written config loads as an agent config with the knob on."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        [
            "--p", "0.2", "--seed", "1", "--stage", "s11a", "--out", str(outdir),
            "--interval-choices", "3.695", "6.0", "10.043",
            "--choice-jitter", "0.1",
            "--choice-redecide",
        ]
    )
    assert rc == 0
    raw = json.loads((outdir / "s11a_p020_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["state_poll_choice_redecide"] is True
    for host in evalgen.AGENTS:
        path = outdir / "s11a_p020_seed1" / f"h{host}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["state_poll_choice_redecide"] is True
        assert load_config(str(path), t0_ms=0).sync_overrides["state_poll_choice_redecide"] is True


def test_cli_without_choice_redecide_writes_no_key(tmp_path: Path):
    """Omitting the flag leaves the key out entirely rather than writing false: the
    flag's own default is None, not False, for exactly that reason."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        [
            "--p", "0.2", "--seed", "1", "--stage", "s11a", "--out", str(outdir),
            "--interval-choices", "3.695", "6.0", "10.043",
        ]
    )
    assert rc == 0
    raw = json.loads((outdir / "s11a_p020_seed1.experiment.json").read_text(encoding="utf-8"))
    assert "state_poll_choice_redecide" not in raw
    for host in evalgen.AGENTS:
        path = outdir / "s11a_p020_seed1" / f"h{host}.json"
        assert "state_poll_choice_redecide" not in json.loads(path.read_text(encoding="utf-8"))


def test_cli_rejects_choice_redecide_without_interval_choices(tmp_path: Path, capsys):
    """--choice-redecide alone exits 1 with the exact diagnostic, before anything is written."""
    outdir = tmp_path / "run"
    rc = evalgen.main(["--p", "0.2", "--seed", "1", "--stage", "s11a", "--out", str(outdir), "--choice-redecide"])
    assert rc == 1
    assert capsys.readouterr().err == (
        "semindex.evalgen: state_poll_choice_redecide requires state_poll_interval_choices_s\n"
    )
    assert not outdir.exists()


# -- state_poll_decider (external decider object, 2026-11-27) ---------------

_DECIDER = {"path": "/abs/decider.py", "sha256": "0" * 64, "factory": "build", "args": {}}
_DECIDER_CHOICES = [3.695, 6.0, 10.043]
_DECIDER_SETTINGS = dict(
    state_poll_interval_choices_s=_DECIDER_CHOICES,
    state_poll_choice_jitter_frac=0.1,
    state_poll_choice_redecide=True,
)


def test_a_given_state_poll_decider_reaches_every_agent_config():
    """The decider's own spec dict is written into the experiment and into every
    agent config, beside the choices and the redecide knob; the run seed is also
    carried, for the choice-jitter stream it draws from (decider mode never draws
    from the choice stream itself)."""
    raw = evalgen.build_experiment(0.2, 7, "s12a", "/out", state_poll_decider=_DECIDER, **_DECIDER_SETTINGS)
    assert raw["state_poll_decider"] == _DECIDER
    configs = gen.generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == [f"h{h}" for h in evalgen.AGENTS]
    for config in configs.values():
        assert config["seed"] == 7
        assert config["state_poll_decider"] == _DECIDER
        assert config["state_poll_interval_choices_s"] == _DECIDER_CHOICES
        assert config["state_poll_choice_redecide"] is True


def test_build_experiment_without_a_state_poll_decider_writes_no_key():
    """Absent, no key is written, so an existing choices+redecide run's agent configs
    stay byte for byte."""
    raw = evalgen.build_experiment(0.2, 7, "s12a", "/out", **_DECIDER_SETTINGS)
    assert "state_poll_decider" not in raw
    for config in gen.generate(parse_experiment(raw), "/cfg").agent_configs.values():
        assert "state_poll_decider" not in config


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"state_poll_policy": _SHORTEN}, "state_poll_decider cannot be combined with state_poll_policy"),
        ({"state_poll_rule": _T37R}, "state_poll_decider cannot be combined with state_poll_rule"),
    ],
)
def test_validate_settings_rejects_the_decider_with_the_table_or_the_rule(extra, message):
    """The up-front sweep check refuses a decider beside the table or the rule as the
    combination, not as "nothing to pick from"."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, None, state_poll_decider=_DECIDER, **extra)
    assert str(excinfo.value) == message


@pytest.mark.parametrize(
    ("choices", "redecide", "message"),
    [
        (None, None, "state_poll_decider requires state_poll_interval_choices_s"),
        (_DECIDER_CHOICES, None, "state_poll_decider requires state_poll_choice_redecide"),
        (_DECIDER_CHOICES, False, "state_poll_decider requires state_poll_choice_redecide"),
    ],
)
def test_validate_settings_rejects_the_decider_without_choices_or_redecide(choices, redecide, message):
    """The up-front sweep check refuses the decider without the choices and the
    redecide knob it rides, present and true."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(
            1, choices, state_poll_choice_redecide=redecide, state_poll_decider=_DECIDER
        )
    assert str(excinfo.value) == message


def test_validate_settings_rejects_a_decider_whose_choices_cannot_clear_the_bound():
    """The up-front sweep check refuses a choice set too small for the port's own bound,
    so a misconfigured sweep fails once here instead of at every run of it."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(
            1, [2.0], state_poll_choice_redecide=True, state_poll_decider=_DECIDER
        )
    assert str(excinfo.value) == (
        "state_poll_decider requires min(state_poll_interval_choices_s) * "
        "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms"
    )


def test_validate_settings_rejects_a_decider_whose_choices_clear_the_bound_unjittered_but_not_with_jitter():
    """The same bound, but only once state_poll_choice_jitter_frac is actually
    applied (2.2 * 0.9 * 1000 = 1980, not > 2100) does it fail -- unjittered (2.2 *
    1000 = 2200) it would clear: catches a check that drops the
    (1 - state_poll_choice_jitter_frac) factor instead of multiplying by it."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(
            1, [2.2], 0.1, state_poll_choice_redecide=True, state_poll_decider=_DECIDER
        )
    assert str(excinfo.value) == (
        "state_poll_decider requires min(state_poll_interval_choices_s) * "
        "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms"
    )


def test_the_decider_without_choices_is_rejected_before_anything_is_written(tmp_path: Path):
    """The refusal comes before any file is written, like every other bad setting."""
    outdir = tmp_path / "run"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.generate_run(0.2, 7, "s12a", str(outdir), state_poll_decider=_DECIDER)
    assert str(excinfo.value) == "state_poll_decider requires state_poll_interval_choices_s"
    assert not outdir.exists()


def test_parse_poll_decider_arg_reads_a_json_object_and_refuses_invalid_json():
    """The CLI string is parsed as JSON as is (its shape is semindex.gen's to check)."""
    assert evalgen.parse_poll_decider_arg(json.dumps(_DECIDER)) == _DECIDER
    assert evalgen.parse_poll_decider_arg(None) is None
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.parse_poll_decider_arg("{path: 1}")
    assert str(excinfo.value) == "--poll-decider must be valid JSON"


def test_cli_poll_decider_reaches_the_written_agent_configs(tmp_path: Path):
    """--poll-decider goes through the CLI into the experiment JSON and every agent
    config, and each written config loads as an agent config carrying that spec."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        [
            "--p", "0.2", "--seed", "1", "--stage", "s12a", "--out", str(outdir),
            "--interval-choices", "3.695", "6.0", "10.043",
            "--choice-jitter", "0.1",
            "--choice-redecide",
            "--poll-decider", json.dumps(_DECIDER),
        ]
    )
    assert rc == 0
    raw = json.loads((outdir / "s12a_p020_seed1.experiment.json").read_text(encoding="utf-8"))
    assert raw["state_poll_decider"] == _DECIDER
    for host in evalgen.AGENTS:
        path = outdir / "s12a_p020_seed1" / f"h{host}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["state_poll_decider"] == _DECIDER
        assert load_config(str(path), t0_ms=0).sync_overrides["state_poll_decider"] == _DECIDER


def test_cli_without_poll_decider_writes_no_key(tmp_path: Path):
    """Omitting the flag leaves the key out entirely."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        [
            "--p", "0.2", "--seed", "1", "--stage", "s12a", "--out", str(outdir),
            "--interval-choices", "3.695", "6.0", "10.043",
            "--choice-redecide",
        ]
    )
    assert rc == 0
    raw = json.loads((outdir / "s12a_p020_seed1.experiment.json").read_text(encoding="utf-8"))
    assert "state_poll_decider" not in raw
    for host in evalgen.AGENTS:
        path = outdir / "s12a_p020_seed1" / f"h{host}.json"
        assert "state_poll_decider" not in json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--poll-policy", json.dumps(_SHORTEN)], "state_poll_decider cannot be combined with state_poll_policy"),
        (["--poll-rule", json.dumps(_T37R)], "state_poll_decider cannot be combined with state_poll_rule"),
    ],
)
def test_cli_rejects_a_poll_decider_with_the_table_or_the_rule(tmp_path: Path, capsys, extra, message):
    """--poll-decider with --poll-policy or --poll-rule exits 1 with the exact
    diagnostic, before anything is written."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0.2", "--seed", "1", "--stage", "s12a", "--out", str(outdir), "--poll-decider", json.dumps(_DECIDER)]
        + extra
    )
    assert rc == 1
    assert capsys.readouterr().err == f"semindex.evalgen: {message}\n"
    assert not outdir.exists()


def test_cli_rejects_a_poll_decider_that_is_not_json(tmp_path: Path, capsys):
    """A --poll-decider string that is not JSON exits 1 with the exact diagnostic."""
    outdir = tmp_path / "run"
    rc = evalgen.main(
        ["--p", "0.2", "--seed", "1", "--stage", "s12a", "--out", str(outdir), "--poll-decider", "{3,"]
    )
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: --poll-decider must be valid JSON\n"
    assert not outdir.exists()


# -- link rate (--bw-mbps): one bw_set per link at at = 0 --


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_an_explicit_none_bw_mbps_still_reproduces_stage_1(p: float):
    """Passing None schedules no bw_set: stage 1's files, byte for byte (main's output for
    these (p, seed) pairs, pinned by _STAGE1_DIGESTS)."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", bw_mbps=None)
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


def test_no_bw_mbps_schedules_no_bw_set_and_writes_no_key():
    """Not given: no bw key anywhere and no bw_set among the events."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out")
    assert not [key for key in raw if "bw" in key]
    assert [e for e in raw["events"] if e["type"] == "bw_set"] == []


def test_a_bw_mbps_prepends_one_bw_set_per_link_and_changes_nothing_else():
    """The rate adds one bw_set per link at at = 0 ahead of the link events, and leaves
    every other key of the experiment and every agent config as they are without it."""
    plain = evalgen.build_experiment(0.2, 7, "s2", "/out")
    limited = evalgen.build_experiment(0.2, 7, "s2", "/out", bw_mbps=2.5)
    assert limited["events"] == [
        {"at": 0, "type": "bw_set", "nodes": [0, 1], "bandwidth": 2.5},
        {"at": 0, "type": "bw_set", "nodes": [1, 2], "bandwidth": 2.5},
        {"at": 0, "type": "bw_set", "nodes": [2, 3], "bandwidth": 2.5},
        {"at": 0, "type": "bw_set", "nodes": [3, 4], "bandwidth": 2.5},
    ] + plain["events"]
    assert {key: v for key, v in limited.items() if key != "events"} == {
        key: v for key, v in plain.items() if key != "events"
    }
    plain_files = gen.generate(parse_experiment(plain), "/cfg")
    limited_files = gen.generate(parse_experiment(limited), "/cfg")
    assert limited_files.agent_configs == plain_files.agent_configs
    assert limited_files.recefore_config["events"][1:5] == limited["events"][:4]


@pytest.mark.parametrize(
    "bad",
    [0.0, -1.0, float("nan"), float("inf"), 1000.5],
)
def test_a_bad_bw_mbps_is_rejected_by_validate_settings_and_build_experiment(bad: float):
    """A rate that is not finite, not positive or above Mininet's 1000 Mbps range is refused
    up front, with the same rule the bw_set events are checked against."""
    message = "bw_mbps must be a finite number >= 0.001 and <= 1000"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, None, bw_mbps=bad)
    assert str(excinfo.value) == message
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", bw_mbps=bad)
    assert str(excinfo.value) == message


def test_cli_passes_bw_mbps_through_to_generate_run(monkeypatch, capsys):
    """--bw-mbps reaches generate_run as a float; without it generate_run gets None."""
    seen = []

    def fake_generate_run(*args, **kwargs):
        seen.append(kwargs["bw_mbps"])
        return []

    monkeypatch.setattr(evalgen, "generate_run", fake_generate_run)
    base = ["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", "/unused"]
    assert evalgen.main(base + ["--bw-mbps", "10"]) == 0
    assert evalgen.main(base) == 0
    assert seen == [10.0, None]


def test_cli_rejects_a_nan_bw_mbps(capsys):
    """--bw-mbps nan exits 1 with the exact diagnostic, before anything is written."""
    rc = evalgen.main(["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", "/nonexistent/run", "--bw-mbps", "nan"])
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: bw_mbps must be a finite number >= 0.001 and <= 1000\n"


def test_a_bw_mbps_recefore_config_passes_recefore_config_validator():
    """The generated ReCefore config with bw_set events passes ReCefore's own validator.

    Built in memory and handed over as JSON on stdin (no files written), checked
    in ReCefore's own venv -- read-only, no sudo, no Mininet.
    """
    if not os.path.exists(_RECEFORE_VENV_PYTHON):
        pytest.skip(f"ReCefore venv not found at {_RECEFORE_VENV_PYTHON}")
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", bw_mbps=10.0)
    config = gen.generate(parse_experiment(raw), "/cfg").recefore_config
    assert sum(1 for e in config["events"] if e["type"] == "bw_set") == len(evalgen.LINKS)
    script = (
        "import json, sys; sys.path.insert(0, %r)\n"
        "from core.config.validator import validate_config\n"
        "print(validate_config(json.load(sys.stdin)))\n"
    ) % (_RECEFORE_SRC,)
    result = subprocess.run(
        [_RECEFORE_VENV_PYTHON, "-c", script],
        input=json.dumps(config),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# -- sync mode (--sync-mode full, ADR 0006) --


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
@pytest.mark.parametrize("sync_mode", [None, "diff"])
def test_no_full_sync_mode_still_reproduces_stage_1(p: float, sync_mode):
    """None or "diff" writes nothing: stage 1's files, byte for byte (pinned by _STAGE1_DIGESTS)."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", sync_mode=sync_mode)
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


def test_full_sync_mode_adds_only_its_key_to_the_experiment_and_every_agent_config():
    """"full" adds the one top-level key, and each agent config gains exactly that key."""
    plain = evalgen.build_experiment(0.2, 7, "s2", "/out", state_poll_interval_choices_s=[2.0, 5.0])
    full = evalgen.build_experiment(
        0.2, 7, "s2", "/out", state_poll_interval_choices_s=[2.0, 5.0], sync_mode="full"
    )
    assert full == {**plain, "sync_mode": "full"}
    plain_configs = gen.generate(parse_experiment(plain), "/cfg").agent_configs
    full_configs = gen.generate(parse_experiment(full), "/cfg").agent_configs
    assert full_configs == {node: {**config, "sync_mode": "full"} for node, config in plain_configs.items()}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sync_mode": "all"}, 'sync_mode must be "diff" or "full"'),
        (
            {"sync_mode": "full", "state_poll_policy": {"intervals_s": [2.0], "jitter_frac": [0.1]}},
            "sync_mode full cannot be combined with state_poll_policy",
        ),
        (
            {"sync_mode": "full", "state_poll_interval_choices_s": [2.0], "state_poll_choice_redecide": True},
            "sync_mode full cannot be combined with state_poll_choice_redecide",
        ),
    ],
)
def test_a_bad_sync_mode_is_rejected_by_validate_settings_and_build_experiment(kwargs: dict, message: str):
    """Refused up front, with gen's (and the agent's) exact message."""
    choices = kwargs.pop("state_poll_interval_choices_s", None)
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, choices, **kwargs)
    assert str(excinfo.value) == message
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", state_poll_interval_choices_s=choices, **kwargs)
    assert str(excinfo.value) == message


def test_cli_passes_sync_mode_through_to_generate_run(monkeypatch):
    """--sync-mode full reaches generate_run; without it generate_run gets None."""
    seen = []

    def fake_generate_run(*args, **kwargs):
        seen.append(kwargs["sync_mode"])
        return []

    monkeypatch.setattr(evalgen, "generate_run", fake_generate_run)
    base = ["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", "/unused"]
    assert evalgen.main(base + ["--sync-mode", "full"]) == 0
    assert evalgen.main(base) == 0
    assert seen == ["full", None]


# -- per-record bodies (--body-bytes) and the query (--query-filter/--query-host), 2026-12-08 --


@pytest.mark.parametrize("p", sorted(_STAGE1_DIGESTS))
def test_no_body_bytes_and_no_query_still_reproduce_stage_1(p: float):
    """Explicit Nones write nothing: stage 1's files, byte for byte (pinned by _STAGE1_DIGESTS)."""
    raw = evalgen.build_experiment(p, 7, "s1", "/out", body_bytes=None, query_filter=None, query_host=None)
    assert _normalized_digest(raw) == _STAGE1_DIGESTS[p]


def test_body_bytes_adds_only_its_key_and_renames_only_h0s_records():
    """--body-bytes adds the one top-level key; only h0's records change, each to its own
    body name, and h4's keep their unpublished placeholder."""
    plain = evalgen.build_experiment(0.2, 7, "s2", "/out")
    bodies = evalgen.build_experiment(0.2, 7, "s2", "/out", body_bytes=512)
    assert bodies == {**plain, "body_bytes": 512}
    plain_files = gen.generate(parse_experiment(plain), "/cfg")
    body_files = gen.generate(parse_experiment(bodies), "/cfg")
    h0 = body_files.agent_configs["h0"]["schedule"]
    assert [e["content_name"] for e in h0] == [f"ccnx:/content/h0/r{seq}" for seq in range(1, evalgen.RECORD_COUNT + 1)]
    assert [{k: v for k, v in e.items() if k != "content_name"} for e in h0] == [
        {k: v for k, v in e.items() if k != "content_name"} for e in plain_files.agent_configs["h0"]["schedule"]
    ]
    for node in ("h1", "h2", "h3", "h4"):
        assert body_files.agent_configs[node] == plain_files.agent_configs[node]
    assert [put["at_s"] for put in body_files.body_publisher_config["puts"]] == [e["at_s"] for e in h0]


def test_a_query_filter_adds_the_query_on_h4_against_h0_by_default():
    """--query-filter without --query-host puts the query on h4 against origin h0; --query-host moves it."""
    plain = evalgen.build_experiment(0.2, 7, "s2", "/out", body_bytes=64)
    queried = evalgen.build_experiment(0.2, 7, "s2", "/out", body_bytes=64, query_filter={"zone": "zone1"})
    assert queried == {**plain, "query": {"host": 4, "origin": 0, "filter": {"zone": "zone1"}}}
    moved = evalgen.build_experiment(0.2, 7, "s2", "/out", body_bytes=64, query_filter={}, query_host=3)
    assert moved["query"] == {"host": 3, "origin": 0, "filter": {}}
    files = gen.generate(parse_experiment(queried), "/cfg")
    assert (files.agent_configs["h4"]["query_origin"], files.agent_configs["h4"]["query_filter"]) == (
        "h0",
        {"zone": "zone1"},
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"body_bytes": 0}, "body_bytes must be in range [1, 131072]"),
        ({"body_bytes": 131073}, "body_bytes must be in range [1, 131072]"),
        ({"query_host": 4}, "query_host requires query_filter"),
        ({"query_filter": {"zone": "nowhere"}}, f"query.filter.zone must be one of {sorted(schema.ZONES)}"),
        ({"query_filter": {}, "query_host": 2}, "query.host must not run probes"),
        ({"query_filter": {}, "query_host": 0}, "query.origin must differ from query.host"),
        ({"query_filter": {}, "query_host": 5}, "query.host must be in range [0, 5)"),
        ({"query_filter": {"zone": "zone1"}}, "query requires body_bytes"),
    ],
)
def test_bad_body_or_query_settings_are_rejected_up_front(kwargs: dict, message: str):
    """validate_settings and build_experiment refuse each bad setting with the same message."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, None, **kwargs)
    assert str(excinfo.value) == message
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", **kwargs)
    assert str(excinfo.value) == message


def test_cli_passes_body_and_query_settings_through_to_generate_run(monkeypatch):
    """--body-bytes, --query-filter (parsed JSON) and --query-host reach generate_run;
    without them, all three are None."""
    seen = []

    def fake_generate_run(*args, **kwargs):
        seen.append((kwargs["body_bytes"], kwargs["query_filter"], kwargs["query_host"]))
        return []

    monkeypatch.setattr(evalgen, "generate_run", fake_generate_run)
    base = ["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", "/unused"]
    assert evalgen.main(base + ["--body-bytes", "64", "--query-filter", '{"zone": "zone1"}', "--query-host", "3"]) == 0
    assert evalgen.main(base) == 0
    assert seen == [(64, {"zone": "zone1"}, 3), (None, None, None)]


def test_cli_rejects_a_query_filter_that_is_not_json(capsys):
    """Invalid JSON exits 1 with a message naming the flag."""
    rc = evalgen.main(["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", "/nonexistent/run", "--query-filter", "{"])
    assert rc == 1
    assert capsys.readouterr().err == "semindex.evalgen: --query-filter must be valid JSON\n"


@pytest.mark.parametrize("text", ["null", "[]", '"zone1"'])
def test_cli_rejects_a_query_filter_that_is_json_but_not_an_object(capsys, text: str):
    """`null` exits 1 instead of running with no query; other non-objects keep gen's own message."""
    rc = evalgen.main(
        ["--p", "0.2", "--seed", "7", "--stage", "s2", "--out", "/nonexistent/run", "--body-bytes", "64",
         "--query-filter", text]
    )  # fmt: skip
    assert rc == 1
    expected = "--query-filter must be a JSON object" if text == "null" else "query.filter must be an object"
    assert capsys.readouterr().err == f"semindex.evalgen: {expected}\n"


def test_a_body_and_query_recefore_config_passes_recefore_config_validator():
    """The ReCefore config with the body publisher's host app and prefix route passes
    ReCefore's own validator (in memory, JSON on stdin, no files written)."""
    if not os.path.exists(_RECEFORE_VENV_PYTHON):
        pytest.skip(f"ReCefore venv not found at {_RECEFORE_VENV_PYTHON}")
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", body_bytes=512, query_filter={"zone": "zone1"})
    config = gen.generate(parse_experiment(raw), "/cfg").recefore_config
    assert len(config["host_apps"]) == 2
    script = (
        "import json, sys; sys.path.insert(0, %r)\n"
        "from core.config.validator import validate_config\n"
        "print(validate_config(json.load(sys.stdin)))\n"
    ) % (_RECEFORE_SRC,)
    result = subprocess.run(
        [_RECEFORE_VENV_PYTHON, "-c", script],
        input=json.dumps(config),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# -- other down-length families (disconnect_down, evidence/32, 2026-12-19) --

_EXP10 = {"family": "exponential", "mean_s": 10.0}
_EXP20 = {"family": "exponential", "mean_s": 20.0}
_LOGN10 = {"family": "lognormal", "mean_s": 10.0, "sigma": 1.5}
_LOGN10_MU = math.log(10.0) - 1.5**2 / 2


def _frozen_uniform_outage_events(rng, p: float, lo: float, hi: float, nodes: list[int]) -> list[dict]:
    """`_outage_link_events` as committed on 2026-11-11 (evidence/29 to /31 ran on it), copied
    verbatim so a change to the uniform path cannot pass by changing its reference too."""
    mean_up_s = (lo + hi) / 2 * (1 - p) / p
    u_state, u_length, u_fraction, u_up = rng.random(), rng.random(), rng.random(), rng.random()
    downs: list[tuple[float, float]] = []
    t = evalgen.WINDOW_START_S
    if u_state < p:
        residual_s = u_fraction * math.sqrt(lo * lo + u_length * (hi * hi - lo * lo))
        downs.append((t, t + residual_s))
        t += residual_s
    t += -mean_up_s * math.log(1 - u_up)
    while t < evalgen.WINDOW_END_S:
        down_s = lo + rng.random() * (hi - lo)
        up_s = -mean_up_s * math.log(1 - rng.random())
        downs.append((t, t + down_s))
        t += down_s + up_s
    merged: list[list[float]] = []
    for start, end in downs:
        start_r, end_r = round(start, 3), round(end, 3)
        if end_r <= start_r:
            continue
        if merged and start_r <= merged[-1][1]:
            merged[-1][1] = end_r
            continue
        merged.append([start_r, end_r])
    events: list[dict] = []
    for start_r, end_r in merged:
        if start_r >= evalgen.WINDOW_END_S:
            break
        events.append({"at": start_r, "type": "link_down", "nodes": list(nodes)})
        if end_r < evalgen.WINDOW_END_S:
            events.append({"at": end_r, "type": "link_up", "nodes": list(nodes)})
    return events


def _family_events(seed: int, p: float, nodes: list[int], down: dict) -> list[dict]:
    """One link's events under `down`'s family, from the run's own per-link outage stream."""
    a, b = nodes
    return evalgen._outage_family_link_events(evalgen._rng_for(seed, f"outage:{a}:{b}"), p, down, nodes)


@pytest.mark.parametrize("p", [0.2, 0.4])
def test_the_uniform_range_still_generates_the_events_of_the_2026_11_11_code(p: float):
    """With the range, every link's events over 500 seeds equal the frozen 2026-11-11 function's,
    and the run's events are those links' events: adding the families moved no uniform run."""
    for seed in range(500):
        events = evalgen.build_experiment(p, seed, "s6", "/out", disconnect_duration_s=_DURATION)["events"]
        expected = []
        for a, b in evalgen.LINKS:
            expected += _frozen_uniform_outage_events(evalgen._rng_for(seed, f"outage:{a}:{b}"), p, *_DURATION, [a, b])
        expected.sort(key=lambda e: (e["at"], e["nodes"][0], e["nodes"][1], e["type"]))
        assert events == expected


def test_the_evidence_31_cells_still_draw_the_same_events_byte_for_byte():
    """The events of evidence/31's 100 kbps cell for seeds 161-200, hashed from the code before
    the families existed (digest taken 2026-12-19 on 1b97edf)."""
    digest = hashlib.sha256()
    for seed in range(161, 201):
        raw = evalgen.build_experiment(
            0.2, seed, "s31b1p5_bw0p1", "/out", k=4, workload="wv", disconnect_duration_s=(8.0, 12.0),
            bw_mbps=0.1, body_bytes=512, query_filter={"zone": "zone1"},
        )  # fmt: skip
        digest.update(json.dumps(raw["events"], sort_keys=True).encode())
    assert digest.hexdigest() == "fd16aeb13874cc85e88c63a05d8da94bf10cc34f72767cd44b33368abb905dfc"


@pytest.mark.parametrize("down", [_EXP10, _LOGN10])
def test_a_family_changes_only_the_events_and_writes_no_key(down: dict):
    """A family swaps the range's events for its own and touches nothing else, and the
    description still parses."""
    uniform = evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_duration_s=_DURATION)
    family = evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_down=down)
    assert family["events"] != uniform["events"]
    assert {key: v for key, v in family.items() if key != "events"} == {
        key: v for key, v in uniform.items() if key != "events"
    }
    parse_experiment(family)


@pytest.mark.parametrize("down", [_EXP10, _LOGN10])
def test_a_family_with_p_zero_has_no_events(down: dict):
    """p = 0 means no down time, whatever the family."""
    assert evalgen.build_experiment(0.0, 7, "s6", "/out", disconnect_down=down)["events"] == []


def test_a_family_draws_each_link_from_the_outage_stream():
    """Each link's events in the run equal `_outage_family_link_events` on "outage:{a}:{b}"."""
    events = evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_down=_LOGN10)["events"]
    for a, b in evalgen.LINKS:
        assert [e for e in events if e["nodes"] == [a, b]] == _family_events(7, 0.2, [a, b], _LOGN10)


def test_the_family_inverse_cdfs_increase_in_u_and_hit_their_quantiles():
    """Both inverse CDFs increase in u (one uniform is one quantile in every family), the
    exponential's median is mean * ln 2 and the lognormal's exp(mu), and u = 0 (which
    rng.random() can return) gives a finite, non-negative length."""
    grid = [i / 1000 for i in range(1000)]
    for down in (_EXP10, _LOGN10):
        lengths = [evalgen._family_down_s(down, u) for u in grid]
        assert all(x < y for x, y in zip(lengths[1:], lengths[2:]))
        assert 0 <= lengths[0] < lengths[1]
    assert evalgen._family_down_s(_EXP10, 0.5) == pytest.approx(10 * math.log(2), rel=1e-12)
    assert evalgen._family_down_s(_LOGN10, 0.5) == pytest.approx(math.exp(_LOGN10_MU), rel=1e-12)


# 200 000 draws per family. Exponential mean 10: the sample mean's SE is 10/sqrt(2e5) =
# 0.022, so 0.1 is ~4.5 SE. Lognormal: log L is normal(mu, 1.5), so its mean's SE is
# 1.5/sqrt(2e5) = 0.0034 (0.015 is ~4.5 SE) and its SD is within 0.01 (~4.5 SE of
# 1.5/sqrt(4e5) = 0.0024). The lognormal's own mean converges slowly (CV 2.87, SE 0.064,
# and a skewed sampling distribution), so it gets a looser 0.5 (~8 SE).
FAMILY_DRAWS = 200_000


def test_the_families_have_their_means_and_shape():
    """Down lengths drawn through each inverse CDF have mean 10; the lognormal's logs have
    mean mu = ln 10 - sigma^2 / 2 and SD sigma."""
    rng = random.Random(20261219)
    exp_draws = [evalgen._family_down_s(_EXP10, rng.random()) for _ in range(FAMILY_DRAWS)]
    assert abs(sum(exp_draws) / FAMILY_DRAWS - 10.0) < 0.1
    logn_draws = [evalgen._family_down_s(_LOGN10, rng.random()) for _ in range(FAMILY_DRAWS)]
    logs = [math.log(x) for x in logn_draws]
    log_mean = sum(logs) / FAMILY_DRAWS
    log_sd = math.sqrt(sum((x - log_mean) ** 2 for x in logs) / (FAMILY_DRAWS - 1))
    assert abs(log_mean - _LOGN10_MU) < 0.015
    assert abs(log_sd - 1.5) < 0.01
    assert abs(sum(logn_draws) / FAMILY_DRAWS - 10.0) < 0.5


def _phi(x: float) -> float:
    """The standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _equilibrium_survival(down: dict, x: float) -> float:
    """P(residual > x) of an outage an observer lands in, from the equilibrium density
    (1 - F(y)) / mean integrated in closed form (not from the length-biased construction
    the generator uses)."""
    if down["family"] == "exponential":
        return math.exp(-x / down["mean_s"])
    mu, sigma = _LOGN10_MU, down["sigma"]
    return _phi((mu + sigma**2 - math.log(x)) / sigma) - x / down["mean_s"] * _phi((mu - math.log(x)) / sigma)


def test_the_equilibrium_survival_reference_matches_the_plans_numbers():
    """The reference itself: P(R > 20 s) is e^-2 for the exponential and 0.388 for the
    lognormal (evidence/32 plan, section 5)."""
    assert _equilibrium_survival(_EXP10, 20.0) == pytest.approx(math.exp(-2))
    assert round(_equilibrium_survival(_LOGN10, 20.0), 3) == 0.388


# 100 000 residual draws: a survival share's SE is at most sqrt(0.25/1e5) = 0.0016, so
# 0.008 is ~5 SE. The residual of the always-up start's mistake (a fresh outage instead of
# its rest) is far off at these x: for the lognormal, a fresh outage exceeds 20 s with
# probability 0.11 against 0.39 for the rest of one.
RESIDUAL_DRAWS = 100_000


@pytest.mark.parametrize("down", [_EXP10, _LOGN10])
@pytest.mark.parametrize("x", [1.0, 5.0, 20.0, 60.0])
def test_the_start_residual_follows_the_equilibrium_distribution(down: dict, x: float):
    """The stationary start's residual, drawn from two uniforms, exceeds x as often as the
    closed-form equilibrium survival says."""
    rng = random.Random(20261219)
    exceed = sum(
        evalgen._family_residual_s(down, rng.random(), rng.random()) > x for _ in range(RESIDUAL_DRAWS)
    )
    assert abs(exceed / RESIDUAL_DRAWS - _equilibrium_survival(down, x)) < 0.008


# 2026-12-19: per-window down fraction over OUTAGE_SEEDS * 4 = 20 000 (seed, link) windows
# at p 0.2, measured SD per window: exponential 10 s 0.141, exponential 20 s 0.191,
# lognormal 0.212 -> SE of the mean 0.0010, 0.0014, 0.0015. Tolerances are ~4 SE. An
# always-up start would fall short by about p(1-p) E[min(R, 120)] / 120: 0.013 for the
# exponential 10 s, more for the others, so these tolerances tell the two starts apart.
_FAMILY_FRACTION_TOLERANCE = [(_EXP10, 0.004), (_EXP20, 0.0055), (_LOGN10, 0.006)]


@pytest.mark.parametrize(("down", "tolerance"), _FAMILY_FRACTION_TOLERANCE)
def test_a_familys_mean_down_fraction_over_many_windows_approaches_p(down: dict, tolerance: float):
    """The family's mean down fraction over the 120 s window is p = 0.2, open outages
    counted to WINDOW_END_S."""
    total_down_s = 0.0
    windows = 0
    for seed in range(OUTAGE_SEEDS):
        for a, b in evalgen.LINKS:
            total_down_s += _down_time_s(_family_events(seed, 0.2, [a, b], down))
            windows += 1
    assert abs(total_down_s / (windows * evalgen.DISCONNECT_WINDOW_S) - 0.2) < tolerance


@pytest.mark.parametrize("down", [_EXP10, _LOGN10])
def test_a_family_starts_down_in_the_same_windows_as_the_range(down: dict):
    """The start state is the same uniform compared with p in every family, so over 20 000
    windows the windows starting with a link_down at WINDOW_START_S are those of the range
    (but for a residual that rounds to 0 ms, which emits nothing), and their share is p
    within 0.015 (~4 SE)."""
    starting_down = mismatched = windows = 0
    for seed in range(OUTAGE_SEEDS):
        for a, b in evalgen.LINKS:
            family = _family_events(seed, 0.2, [a, b], down)
            uniform = _outage_events(seed, 0.2, [a, b])
            family_down = bool(family) and family[0]["at"] == evalgen.WINDOW_START_S
            uniform_down = bool(uniform) and uniform[0]["at"] == evalgen.WINDOW_START_S
            starting_down += family_down
            mismatched += family_down != uniform_down
            windows += 1
    assert mismatched <= windows * 0.0005
    assert abs(starting_down / windows - 0.2) < 0.015


class _RecordingRng:
    """Wraps an rng and keeps every uniform it hands out."""

    def __init__(self, rng):
        self.rng, self.seen = rng, []

    def random(self) -> float:
        """The wrapped rng's next uniform, recorded."""
        self.seen.append(self.rng.random())
        return self.seen[-1]


def test_the_families_read_the_ranges_uniforms_in_the_same_positions():
    """Common random numbers: for one seed and link the range and both families read one
    uniform stream, each a prefix of the longest, four start draws then two per cycle."""
    for seed in range(50):
        runs = []
        for draw in (
            lambda rng: evalgen._outage_link_events(rng, 0.2, *_DURATION, [0, 1]),
            lambda rng: evalgen._outage_family_link_events(rng, 0.2, _EXP10, [0, 1]),
            lambda rng: evalgen._outage_family_link_events(rng, 0.2, _LOGN10, [0, 1]),
        ):
            rng = _RecordingRng(evalgen._rng_for(seed, "outage:0:1"))
            draw(rng)
            runs.append(rng.seen)
        longest = max(runs, key=len)
        assert all(seen == longest[: len(seen)] for seen in runs)
        # >= 4, not 6: a long lognormal start residual can fill the window, leaving no cycle.
        assert all(len(seen) % 2 == 0 and len(seen) >= 4 for seen in runs)
    assert len(longest) >= 6


def test_a_window_that_starts_up_has_its_first_outage_at_one_time_in_every_family():
    """The first up period is the same uniform and the same mean, so a window that starts up
    has its first link_down at the same `at` under the range and both families."""
    compared = 0
    for seed in range(200):
        for a, b in evalgen.LINKS:
            uniform = _outage_events(seed, 0.2, [a, b])
            if not uniform or uniform[0]["at"] == evalgen.WINDOW_START_S:
                continue
            for down in (_EXP10, _LOGN10):
                assert _family_events(seed, 0.2, [a, b], down)[0]["at"] == uniform[0]["at"]
            compared += 1
    assert compared > 400


def test_one_cycle_uniform_becomes_each_familys_quantile():
    """Scripted draws: start up, a 5 s up period, then one cycle whose down uniform 0.7
    gives each family's inverse CDF at 0.7 (rounded to ms) as the outage's length."""
    p = 0.5  # mean up period = mean down, 10 s
    draws = [0.99, 0.0, 0.0, 1 - math.exp(-5.0 / 10), 0.7, 0.999999]
    for down in (_EXP10, _LOGN10):
        events = evalgen._outage_family_link_events(_ScriptedRng(draws), p, down, [0, 1])
        expected_up = round(15.0 + evalgen._family_down_s(down, 0.7), 3)
        assert [(e["type"], e["at"]) for e in events] == [("link_down", 15.0), ("link_up", expected_up)]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("exponential", "disconnect_down must be an object with family one of ['exponential', 'lognormal'], got 'exponential'"),
        ({"family": "uniform", "mean_s": 10.0},
         "disconnect_down must be an object with family one of ['exponential', 'lognormal'], "
         "got {'family': 'uniform', 'mean_s': 10.0}"),
        ({"mean_s": 10.0}, "disconnect_down must be an object with family one of ['exponential', 'lognormal'], got {'mean_s': 10.0}"),
        ({"family": "exponential", "mean_s": 10.0, "sigma": 1.5},
         "disconnect_down for exponential takes exactly ['family', 'mean_s'], "
         "got {'family': 'exponential', 'mean_s': 10.0, 'sigma': 1.5}"),
        ({"family": "lognormal", "mean_s": 10.0},
         "disconnect_down for lognormal takes exactly ['family', 'mean_s', 'sigma'], "
         "got {'family': 'lognormal', 'mean_s': 10.0}"),
        ({"family": "exponential"}, "disconnect_down for exponential takes exactly ['family', 'mean_s'], got {'family': 'exponential'}"),
        ({"family": "exponential", "mean_s": 0.0}, "disconnect_down mean_s must be a finite number > 0, got 0.0"),
        ({"family": "exponential", "mean_s": -1.0}, "disconnect_down mean_s must be a finite number > 0, got -1.0"),
        ({"family": "exponential", "mean_s": float("inf")}, "disconnect_down mean_s must be a finite number > 0, got inf"),
        ({"family": "exponential", "mean_s": float("nan")}, "disconnect_down mean_s must be a finite number > 0, got nan"),
        ({"family": "exponential", "mean_s": True}, "disconnect_down mean_s must be a finite number > 0, got True"),
        ({"family": "exponential", "mean_s": "10"}, "disconnect_down mean_s must be a finite number > 0, got '10'"),
        ({"family": "exponential", "mean_s": None}, "disconnect_down mean_s must be a finite number > 0, got None"),
        ({"family": "lognormal", "mean_s": 10.0, "sigma": 0.0}, "disconnect_down sigma must be a finite number > 0, got 0.0"),
        ({"family": "lognormal", "mean_s": 10.0, "sigma": float("nan")},
         "disconnect_down sigma must be a finite number > 0, got nan"),
    ],
)  # fmt: skip
def test_a_bad_family_spec_is_refused(bad, message: str):
    """The spec must be one of the two families with exactly its keys, each a finite number > 0;
    the message names what is wrong."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_down=bad)
    assert str(excinfo.value) == message


def test_a_family_is_refused_with_the_range_or_with_p_one():
    """The family and the range are two answers to one question, and p is a down-time fraction."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s6", "/out", disconnect_duration_s=_DURATION, disconnect_down=_EXP10)
    assert str(excinfo.value) == "disconnect_down cannot be combined with disconnect_duration_s"
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(1.0, 7, "s6", "/out", disconnect_down=_EXP10)
    assert str(excinfo.value) == "p must be < 1 with disconnect_down (the down-time fraction), got 1.0"


def test_the_family_flags_parse_into_the_spec():
    """The three flags become the kwarg's dict, sigma only when given, and None when none is given."""
    assert evalgen.parse_disconnect_down_args(None, None, None) is None
    assert evalgen.parse_disconnect_down_args("exponential", 10.0, None) == _EXP10
    assert evalgen.parse_disconnect_down_args("lognormal", 10.0, 1.5) == _LOGN10
    assert evalgen.parse_disconnect_down_args("lognormal", None, None) == {"family": "lognormal", "mean_s": None}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--disconnect-mean-s", "10"], "--disconnect-mean-s and --disconnect-lognormal-sigma need --disconnect-down"),
        (["--disconnect-down", "lognormal", "--disconnect-mean-s", "10"],
         "disconnect_down for lognormal takes exactly ['family', 'mean_s', 'sigma'], "
         "got {'family': 'lognormal', 'mean_s': 10.0}"),
        (["--disconnect-down", "exponential", "--disconnect-mean-s", "10", "--disconnect-duration-s", "8", "12"],
         "disconnect_down cannot be combined with disconnect_duration_s"),
    ],
)  # fmt: skip
def test_cli_refuses_bad_family_flags_before_anything_is_written(tmp_path: Path, capsys, extra, message):
    """Exit 1 with the exact diagnostic and nothing written."""
    outdir = tmp_path / "run"
    assert evalgen.main(["--p", "0.2", "--seed", "1", "--stage", "s6", "--out", str(outdir)] + extra) == 1
    assert capsys.readouterr().err == f"semindex.evalgen: {message}\n"
    assert not outdir.exists()


def test_a_chunk_window_reaches_the_query_host_and_no_probes_empties_h2s():
    """body_chunk_window lands only in h4's agent config; probes=False leaves h2 without
    probes; neither changes anything else, and both leave no trace when not given."""
    query = {"body_bytes": 4096, "query_filter": {"zone": "zone1"}}
    plain = evalgen.build_experiment(0.2, 7, "s2", "/out", **query)
    changed = evalgen.build_experiment(0.2, 7, "s2", "/out", **query, body_chunk_window=4, probes=False)
    assert changed == {**plain, "body_chunk_window": 4, "probes": {}}
    before = gen.generate(parse_experiment(plain), "/cfg").agent_configs
    after = gen.generate(parse_experiment(changed), "/cfg").agent_configs
    assert after["h4"] == {**before["h4"], "body_chunk_window": 4}
    assert after["h2"] == {**before["h2"], "probes": []}
    assert all(after[h] == before[h] for h in ("h0", "h1", "h3"))
    assert validate_config({**after["h4"], "cefore_conf_dir": "/c", "state_dir": "/s"}).body_chunk_window == 4


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"body_chunk_window": 0}, "body_chunk_window must be in range [1, 64]"),
        ({"body_chunk_window": 65}, "body_chunk_window must be in range [1, 64]"),
        ({"body_chunk_window": 4}, "body_chunk_window requires query"),
    ],
)
def test_a_bad_chunk_window_is_rejected_up_front(kwargs: dict, message: str):
    """validate_settings and build_experiment refuse each bad window with the same message."""
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.validate_settings(1, None, **kwargs)
    assert str(excinfo.value) == message
    with pytest.raises(ExperimentError) as excinfo:
        evalgen.build_experiment(0.2, 7, "s2", "/out", **kwargs)
    assert str(excinfo.value) == message
