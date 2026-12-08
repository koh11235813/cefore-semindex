"""Tests for the semindex.gen experiment generator."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from semindex import gen, schema
from semindex.agent import load_config, validate_config
from semindex.gen import (
    ExperimentError,
    generate,
    main,
    parse_experiment,
    write_experiment,
)


def _minimal_raw(**overrides) -> dict:
    """A minimal valid experiment description, for tests that only need a baseline to mutate."""
    raw = {
        "name": "mini",
        "num": 1,
        "seed": 1,
        "group": "g",
        "hosts": 3,
        "links": [[0, 1], [1, 2]],
        "duration": 10,
        "output_dir": "logs/mini",
        "agents": [0, 1],
        "publisher": {
            "host": 0,
            "uri": "ccnx:/content/h0/body",
            "file": "./sample-putfile",
            "expiry": 3000,
            "cache_time": 3000,
        },
    }
    raw.update(overrides)
    return raw


# -- parse_experiment: shape and required/unknown keys -----------------------


def test_parse_experiment_accepts_the_minimal_raw():
    """Parse experiment accepts the minimal raw."""
    spec = parse_experiment(_minimal_raw())
    assert spec.name == "mini"
    assert spec.agents == (0, 1)
    assert spec.schedule == {}
    assert spec.probes == {}
    assert spec.fault == {}
    assert spec.events == ()


def test_parse_experiment_rejects_an_unknown_top_level_key():
    """Parse experiment rejects an unknown top level key."""
    raw = _minimal_raw()
    raw["bogus"] = 1
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "unknown experiment key: 'bogus'"


def test_parse_experiment_rejects_a_missing_required_key():
    """Parse experiment rejects a missing required key."""
    raw = _minimal_raw()
    del raw["hosts"]
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "missing required experiment key: 'hosts'"


def test_parse_experiment_rejects_hosts_below_three():
    """Parse experiment rejects hosts below three."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(hosts=2, links=[[0, 1]], agents=[0, 1]))
    assert str(exc_info.value) == "hosts must be >= 3"


def test_parse_experiment_rejects_an_absolute_path_as_name():
    """2026-10-22 fix: `name` becomes a path component verbatim in
    write_experiment, with no sanitizing there -- an absolute path must be rejected before it
    reaches that point."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(name="/etc/passwd"))
    assert str(exc_info.value) == "name must not be a path: '/etc/passwd'"


def test_parse_experiment_rejects_a_name_containing_a_path_separator():
    """2026-10-22 fix: a name like "../escaped" would otherwise let
    write_experiment write <outdir>/escaped.yaml and <outdir>/escaped/<node>.json outside the
    requested outdir."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(name="../escaped"))
    assert str(exc_info.value) == "name must not be a path: '../escaped'"


def test_parse_experiment_rejects_dot_as_name():
    """Parse experiment rejects dot as name."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(name="."))
    assert str(exc_info.value) == "name must not be a path: '.'"


def test_parse_experiment_rejects_dotdot_as_name():
    """Parse experiment rejects dotdot as name."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(name=".."))
    assert str(exc_info.value) == "name must not be a path: '..'"


def test_parse_experiment_rejects_a_non_positive_duration():
    """Parse experiment rejects a non positive duration."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(duration=0))
    assert str(exc_info.value) == "duration must be > 0"


def test_parse_experiment_rejects_a_float_duration():
    """ReCefore's own `duration` option is declared type int; a whole-numbered float still fails it."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(duration=10.0))
    assert str(exc_info.value) == "duration must be an integer"


# -- links ---------------------------------------------------------------


def test_parse_experiment_rejects_a_self_link():
    """Parse experiment rejects a self link."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(links=[[0, 0], [0, 1]]))
    assert str(exc_info.value) == "links[0] must not link a host to itself"


def test_parse_experiment_rejects_an_out_of_range_link_host():
    """Parse experiment rejects an out of range link host."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(links=[[0, 3]]))
    assert str(exc_info.value) == "links[0][1] must be in range [0, 3)"


# -- agents ----------------------------------------------------------------


def test_parse_experiment_rejects_duplicate_agents():
    """Parse experiment rejects duplicate agents."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(agents=[0, 0, 1]))
    assert str(exc_info.value) == "agents must not contain duplicates"


def test_parse_experiment_sorts_agents():
    """Parse experiment sorts agents."""
    spec = parse_experiment(_minimal_raw(agents=[1, 0]))
    assert spec.agents == (0, 1)


# -- publisher ---------------------------------------------------------------


def test_parse_experiment_rejects_publisher_missing_a_key():
    """Parse experiment rejects publisher missing a key."""
    raw = _minimal_raw()
    del raw["publisher"]["file"]
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "publisher missing required key: 'file'"


def test_parse_experiment_rejects_an_out_of_range_publisher_host():
    """Parse experiment rejects an out of range publisher host."""
    raw = _minimal_raw()
    raw["publisher"]["host"] = 9
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "publisher.host must be in range [0, 3)"


# -- schedule ----------------------------------------------------------------


def test_parse_experiment_rejects_schedule_content_name_as_an_input_key():
    """Schedule entries never carry content_name: gen derives it, so two files can't disagree about it."""
    raw = _minimal_raw(
        schedule={"0": [{"at_s": 3, "content_name": "x", "zone": "zone1", "disaster": "flood", "media": "image"}]}
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "schedule['0'][0] has unknown key: 'content_name'"


def test_parse_experiment_rejects_schedule_for_a_host_not_in_agents():
    """Parse experiment rejects schedule for a host not in agents."""
    raw = _minimal_raw(
        schedule={"2": [{"at_s": 3, "zone": "zone1", "disaster": "flood", "media": "image"}]}
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "schedule['2'] names a host that is not in agents"


def test_parse_experiment_rejects_an_invalid_zone():
    """Parse experiment rejects an invalid zone."""
    raw = _minimal_raw(
        schedule={"0": [{"at_s": 3, "zone": "zoneX", "disaster": "flood", "media": "image"}]}
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == f"schedule['0'][0].zone must be one of {sorted(schema.ZONES)}"


def test_parse_experiment_rejects_a_schedule_entry_below_the_startup_margin():
    """Parse experiment rejects a schedule entry below the startup margin."""
    raw = _minimal_raw(
        schedule={"0": [{"at_s": 1, "zone": "zone1", "disaster": "flood", "media": "image"}]}
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "earliest schedule at_s (1.0) is below the 3.0s startup margin (no host_apps readiness hook)"


# -- probes --------------------------------------------------------------


def test_parse_experiment_rejects_probes_for_a_host_not_in_agents():
    """Parse experiment rejects probes for a host not in agents."""
    raw = _minimal_raw(probes={"2": [{"at_s": 5}]})
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "probes['2'] names a host that is not in agents"


def test_parse_experiment_accepts_a_probe_with_no_attrs_filter():
    """Parse experiment accepts a probe with no attrs filter."""
    spec = parse_experiment(_minimal_raw(probes={"1": [{"at_s": 5}]}))
    probe = spec.probes[1][0]
    assert (probe.zone, probe.disaster, probe.media) == (None, None, None)


# -- fault -----------------------------------------------------------------


def test_parse_experiment_rejects_fault_seq_below_one():
    """Parse experiment rejects fault seq below one."""
    raw = _minimal_raw(fault={"0": {"drop_rec": [{"origin": "h0", "seq": 0, "times": 1}]}})
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "fault['0'].drop_rec[0].seq must be >= 1"


def test_parse_experiment_rejects_fault_for_a_host_not_in_agents():
    """Parse experiment rejects fault for a host not in agents."""
    raw = _minimal_raw(fault={"2": {"drop_rec": [{"origin": "h0", "seq": 1, "times": 1}]}})
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "fault['2'] names a host that is not in agents"


# -- events ------------------------------------------------------------------


def test_parse_experiment_rejects_an_unknown_event_type():
    """Parse experiment rejects an unknown event type."""
    raw = _minimal_raw(events=[{"at": 5, "type": "host_down", "host": 0}])
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "events[0].type must be one of ['bw_set', 'host_app_restart', 'link_down', 'link_up']"


def test_parse_experiment_rejects_a_link_event_missing_nodes():
    """Parse experiment rejects a link event missing nodes."""
    raw = _minimal_raw(events=[{"at": 5, "type": "link_down"}])
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "events[0] missing required key: 'nodes'"


def test_parse_experiment_rejects_a_restart_event_with_non_positive_downtime():
    """Parse experiment rejects a restart event with non positive downtime."""
    raw = _minimal_raw(events=[{"at": 5, "type": "host_app_restart", "host": 0, "downtime_s": 0}])
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "events[0].downtime_s must be > 0"


def test_parse_experiment_accepts_a_restart_event():
    """Parse experiment accepts a restart event."""
    spec = parse_experiment(
        _minimal_raw(events=[{"at": 5, "type": "host_app_restart", "host": 0, "downtime_s": 2}])
    )
    assert len(spec.events) == 1
    event = spec.events[0]
    assert (event.at, event.type, event.fields) == (5.0, "host_app_restart", {"host": 0, "downtime_s": 2})


def test_parse_experiment_accepts_a_bw_set_event_on_a_link_in_either_order():
    """A bw_set naming both ends of a link is kept as given, whichever end comes first."""
    spec = parse_experiment(
        _minimal_raw(
            events=[
                {"at": 0, "type": "bw_set", "nodes": [0, 1], "bandwidth": 10},
                {"at": 0, "type": "bw_set", "nodes": [2, 1], "bandwidth": 0.5},
            ]
        )
    )
    assert [(e.at, e.type, e.fields) for e in spec.events] == [
        (0.0, "bw_set", {"nodes": [0, 1], "bandwidth": 10}),
        (0.0, "bw_set", {"nodes": [2, 1], "bandwidth": 0.5}),
    ]


@pytest.mark.parametrize(
    "event, message",
    [
        ({"nodes": [0, 1]}, "events[0] missing required key: 'bandwidth'"),
        ({"bandwidth": 10}, "events[0] missing required key: 'nodes'"),
        ({"nodes": [0], "bandwidth": 10}, "events[0].nodes must be a 2-element list"),
        ({"nodes": [0, 3], "bandwidth": 10}, "events[0].nodes[1] must be in range [0, 3)"),
        ({"nodes": [0, 2], "bandwidth": 10}, "events[0].nodes must be the two ends of one of links"),
        ({"nodes": [1, 1], "bandwidth": 10}, "events[0].nodes must be the two ends of one of links"),
        ({"nodes": [0, 1], "bandwidth": "10"}, "events[0].bandwidth must be a number"),
        ({"nodes": [0, 1], "bandwidth": True}, "events[0].bandwidth must be a number"),
        ({"nodes": [0, 1], "bandwidth": 0}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
        ({"nodes": [0, 1], "bandwidth": -1}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
        ({"nodes": [0, 1], "bandwidth": float("nan")}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
        ({"nodes": [0, 1], "bandwidth": float("inf")}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
        ({"nodes": [0, 1], "bandwidth": 1000.5}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
        ({"nodes": [0, 1], "bandwidth": 0.0009}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
        ({"nodes": [0, 1], "bandwidth": 1e-7}, "events[0].bandwidth must be a finite number >= 0.001 and <= 1000"),
    ],
)
def test_parse_experiment_rejects_a_bad_bw_set_event(event, message):
    """A bw_set must name the two ends of one link and a finite rate in [0.001, 1000] Mbps."""
    raw = _minimal_raw(events=[{"at": 0, "type": "bw_set", **event}])
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == message


def test_parse_experiment_accepts_the_largest_rate_mininet_applies():
    """1000 Mbps is the top of Mininet's supported range, so it is accepted."""
    spec = parse_experiment(_minimal_raw(events=[{"at": 0, "type": "bw_set", "nodes": [0, 1], "bandwidth": 1000}]))
    assert spec.events[0].fields["bandwidth"] == 1000


def test_parse_experiment_accepts_the_smallest_rate_mininet_renders_closely():
    """0.001 Mbps, the floor, is accepted: Mininet's six-decimal rate still renders it exactly."""
    spec = parse_experiment(_minimal_raw(events=[{"at": 0, "type": "bw_set", "nodes": [0, 1], "bandwidth": 0.001}]))
    assert spec.events[0].fields["bandwidth"] == 0.001


def test_generate_passes_a_bw_set_event_through_after_the_put():
    """The bw_set reaches the ReCefore events list unchanged, right after the publisher's put."""
    spec = parse_experiment(_minimal_raw(events=[{"at": 0, "type": "bw_set", "nodes": [1, 2], "bandwidth": 2.5}]))
    events = generate(spec, "/abs/out/mini").recefore_config["events"]
    assert [e["type"] for e in events] == ["put", "bw_set"]
    assert events[1] == {"at": 0.0, "type": "bw_set", "nodes": [1, 2], "bandwidth": 2.5}


# -- generate(): the full "must always emit" shape ---------------------------


def _three_host_line_spec():
    """A 3-host line (h0-h1-h2) with one agent host (h1) kept idle-free and one record on h0."""
    raw = _minimal_raw(
        name="g1",
        num=42,
        seed=7,
        group="demo",
        hosts=3,
        links=[[0, 1], [1, 2]],
        agents=[0, 1, 2],
        schedule={"0": [{"at_s": 3, "zone": "zone1", "disaster": "flood", "media": "image"}]},
        probes={"2": [{"at_s": 9, "zone": "zone1"}]},
        events=[{"at": 6, "type": "link_down", "nodes": [0, 1]}],
    )
    return parse_experiment(raw)


def test_generate_recefore_config_has_every_required_shape():
    """Generate recefore config has every required shape."""
    spec = _three_host_line_spec()
    generated = generate(spec, "/abs/out/g1")
    cfg = generated.recefore_config

    assert cfg["k"] == 1
    assert cfg["hosts"] == 3
    assert cfg["num"] == 42
    assert cfg["seed"] == 7
    assert cfg["no_cli"] is True
    assert cfg["results_json"] == "results.json"
    assert cfg["publisher_host"] == 0
    assert cfg["links"] == [[0, 1], [1, 2]]
    assert cfg["debug"] == {"artifacts": ["node_dirs"]}
    assert cfg["warmup_gets"] == [{"host": 0, "uri": "ccnx:/content/h0/body"}]
    assert cfg["prefix_routes"] == {
        "ccnx:/semidx/demo/h0": 0,
        "ccnx:/semidx/demo/h1": 1,
        "ccnx:/semidx/demo/h2": 2,
    }

    # The publisher's put is always first and always at t=0; the passthrough
    # event (link_down) follows it, unmodified except for the envelope keys.
    assert cfg["events"][0] == {
        "at": 0,
        "type": "put",
        "host": 0,
        "uri": "ccnx:/content/h0/body",
        "file": "./sample-putfile",
        "expiry": 3000,
        "cache_time": 3000,
    }
    assert cfg["events"][1] == {"at": 6.0, "type": "link_down", "nodes": [0, 1]}
    assert len(cfg["events"]) == 2

    assert cfg["host_apps"] == [
        {
            "hosts": [0, 1, 2],
            "argv": [
                "/home/lab_shared/cefore-semindex/.venv/bin/python3",
                "-m",
                "semindex.agent",
                "--config",
                "/abs/out/g1/{node}.json",
                "--node",
                "{node}",
                "--t0-ms",
                "{t0_ms}",
                "--cefore-conf-dir",
                "{cefore_conf_dir}",
                "--state-dir",
                "{node_dir}/semindex",
            ],
            "env": {"PYTHONPATH": gen.SEMINDEX_SRC_DIR},
            "log": "{node_dir}/semindex_agent.log",
        }
    ]


def test_host_apps_pythonpath_points_at_the_generating_package_src():
    """The agent is launched against the same src/ tree as the generator that wrote its config."""
    import semindex

    assert gen.SEMINDEX_SRC_DIR == os.path.dirname(os.path.dirname(os.path.abspath(semindex.__file__)))


def test_generate_agent_configs_fill_in_content_name_and_derive_neighbors():
    """Generate agent configs fill in content name and derive neighbors."""
    spec = _three_host_line_spec()
    generated = generate(spec, "/abs/out/g1")

    h0 = generated.agent_configs["h0"]
    assert h0["node"] == "h0"
    assert h0["neighbors"] == ["h1"]
    # h0 is the publisher: its own record names exactly the body it put.
    assert h0["schedule"] == [
        {"at_s": 3.0, "content_name": "ccnx:/content/h0/body", "zone": "zone1", "disaster": "flood", "media": "image"}
    ]
    assert h0["probes"] == []
    assert "fault" not in h0
    assert "stop_at_s" not in h0
    assert "counters_snapshot_at_s" not in h0

    h1 = generated.agent_configs["h1"]
    assert h1["neighbors"] == ["h0", "h2"]
    assert h1["schedule"] == []

    h2 = generated.agent_configs["h2"]
    assert h2["neighbors"] == ["h1"]
    assert h2["probes"] == [{"at_s": 9.0, "zone": "zone1"}]


def test_generate_non_publisher_record_content_name_is_per_node_and_distinct_from_the_publisher():
    """Generate non publisher record content name is per node and distinct from the publisher."""
    raw = _minimal_raw(
        hosts=3,
        links=[[0, 1], [1, 2]],
        agents=[0, 1],
        schedule={"1": [{"at_s": 3, "zone": "zone2", "disaster": "fire", "media": "sensor"}]},
    )
    spec = parse_experiment(raw)
    generated = generate(spec, "/abs/out/mini")
    assert generated.agent_configs["h1"]["schedule"][0]["content_name"] == "ccnx:/content/h1/body"


def test_generate_excludes_a_non_agent_host_from_neighbors():
    """A host on the link graph that is not in `agents` (an idle router) is never a sync neighbor."""
    raw = _minimal_raw(hosts=3, links=[[0, 1], [1, 2]], agents=[0, 1])
    spec = parse_experiment(raw)
    generated = generate(spec, "/abs/out/mini")
    assert generated.agent_configs["h1"]["neighbors"] == ["h0"]


def test_generate_carries_stop_at_s_and_counters_snapshot_at_s_into_every_agent_config():
    """Generate carries stop at s and counters snapshot at s into every agent config."""
    raw = _minimal_raw(hosts=3, links=[[0, 1], [1, 2]], agents=[0, 1], stop_at_s=130, counters_snapshot_at_s=[10])
    spec = parse_experiment(raw)
    generated = generate(spec, "/abs/out/mini")
    for node in ("h0", "h1"):
        assert generated.agent_configs[node]["stop_at_s"] == 130
        assert generated.agent_configs[node]["counters_snapshot_at_s"] == [10]


def test_parse_experiment_accepts_a_float_stop_at_s_and_an_empty_counters_snapshot_at_s():
    """Boundary values for the two new optional keys: a float stop_at_s, an empty snapshot list."""
    spec = parse_experiment(_minimal_raw(stop_at_s=130.0, counters_snapshot_at_s=[]))
    assert spec.stop_at_s == 130.0
    assert spec.counters_snapshot_at_s == ()


def test_parse_experiment_rejects_a_non_numeric_stop_at_s():
    """A non-numeric stop_at_s must raise, not be silently coerced.

    Exact-match, not `match=` substring (CLAUDE.md: mutation testing shows
    substring asserts let mutants through).
    """
    with pytest.raises(ExperimentError) as excinfo:
        parse_experiment(_minimal_raw(stop_at_s="130"))
    assert str(excinfo.value) == "stop_at_s must be a number"


def test_parse_experiment_rejects_a_non_list_counters_snapshot_at_s():
    """A non-list counters_snapshot_at_s must raise, not be silently wrapped.

    Exact-match, not `match=` substring (CLAUDE.md: mutation testing shows
    substring asserts let mutants through).
    """
    with pytest.raises(ExperimentError) as excinfo:
        parse_experiment(_minimal_raw(counters_snapshot_at_s=10))
    assert str(excinfo.value) == "counters_snapshot_at_s must be a list of numbers"


def test_generate_carries_fault_drop_rec_into_the_right_agent_config():
    """Generate carries fault drop rec into the right agent config."""
    raw = _minimal_raw(
        hosts=3,
        links=[[0, 1], [1, 2]],
        agents=[0, 1],
        fault={"0": {"drop_rec": [{"origin": "h0", "seq": 3, "times": 2}]}},
    )
    spec = parse_experiment(raw)
    generated = generate(spec, "/abs/out/mini")
    assert generated.agent_configs["h0"]["fault"] == {"drop_rec": [{"origin": "h0", "seq": 3, "times": 2}]}
    assert "fault" not in generated.agent_configs["h1"]


# -- write_experiment(): files on disk ----------------------------------------


def test_write_experiment_writes_a_yaml_that_is_valid_json_and_matching_node_configs(tmp_path: Path):
    """Write experiment writes a yaml that is valid json and matching node configs."""
    experiment_path = tmp_path / "exp.json"
    experiment_path.write_text(json.dumps(_minimal_raw()), encoding="utf-8")
    outdir = tmp_path / "out"

    written = write_experiment(str(experiment_path), str(outdir))

    yaml_path = outdir / "mini.yaml"
    assert str(yaml_path) in written
    text = yaml_path.read_text(encoding="utf-8")
    assert text.startswith("# Generated by semindex.gen")
    body = text.split("\n", 1)[1]
    cfg = json.loads(body)  # valid YAML-as-JSON: this must parse as plain JSON too
    assert cfg["k"] == 1

    h0_path = outdir / "mini" / "h0.json"
    assert str(h0_path) in written
    h0_config = json.loads(h0_path.read_text(encoding="utf-8"))
    assert h0_config["node"] == "h0"
    assert h0_config["neighbors"] == ["h1"]


def test_write_experiment_bakes_the_absolute_node_config_dir_into_host_apps_argv(tmp_path: Path):
    """Write experiment bakes the absolute node config dir into host apps argv."""
    experiment_path = tmp_path / "exp.json"
    experiment_path.write_text(json.dumps(_minimal_raw()), encoding="utf-8")
    outdir = tmp_path / "out"

    write_experiment(str(experiment_path), str(outdir))

    cfg = json.loads((outdir / "mini.yaml").read_text(encoding="utf-8").split("\n", 1)[1])
    argv = cfg["host_apps"][0]["argv"]
    config_flag_idx = argv.index("--config")
    assert argv[config_flag_idx + 1] == str((outdir / "mini" / "{node}.json").resolve())


# -- CLI -----------------------------------------------------------------


def test_main_exits_1_and_prints_the_error_on_an_invalid_experiment(tmp_path, capsys):
    """Main exits 1 and prints the error on an invalid experiment."""
    raw = _minimal_raw()
    del raw["hosts"]
    experiment_path = tmp_path / "bad.json"
    experiment_path.write_text(json.dumps(raw), encoding="utf-8")

    rc = main([str(experiment_path), str(tmp_path / "out")])

    assert rc == 1
    captured = capsys.readouterr()
    assert captured.err == "semindex.gen: missing required experiment key: 'hosts'\n"


def test_main_exits_0_and_prints_every_written_path(tmp_path, capsys):
    """Main exits 0 and prints every written path."""
    experiment_path = tmp_path / "exp.json"
    experiment_path.write_text(json.dumps(_minimal_raw()), encoding="utf-8")
    outdir = tmp_path / "out"

    rc = main([str(experiment_path), str(outdir)])

    assert rc == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert str(outdir / "mini.yaml") in lines
    assert str(outdir / "mini" / "h0.json") in lines
    assert str(outdir / "mini" / "h1.json") in lines


# -- state_poll_policy (agent key, 2026-11-03) -------------------------------

_POLICY = {"intervals_s": [10.043, 3.695], "jitter_frac": [0.1, 0.1]}


def test_a_state_poll_policy_reaches_every_agent_config_with_the_seed():
    """Given a policy, every agent config carries it and the run seed (its jitter rng needs both)."""
    configs = generate(parse_experiment(_minimal_raw(seed=9, state_poll_policy=_POLICY)), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1"]
    for config in configs.values():
        assert config["seed"] == 9
        assert config["state_poll_policy"] == _POLICY


def test_no_state_poll_policy_writes_neither_it_nor_the_seed():
    """Absent, neither key is written, so an existing experiment's agent configs stay byte for byte."""
    for config in generate(parse_experiment(_minimal_raw()), "/cfg").agent_configs.values():
        assert "state_poll_policy" not in config
        assert "seed" not in config


def test_a_written_state_poll_policy_passes_the_agents_own_validation(tmp_path: Path):
    """The written agent config loads, so gen's rules are no looser than the agent's."""
    experiment = tmp_path / "exp.json"
    experiment.write_text(json.dumps(_minimal_raw(state_poll_policy=_POLICY)), encoding="utf-8")
    write_experiment(str(experiment), str(tmp_path / "out"))
    config = load_config(str(tmp_path / "out" / "mini" / "h0.json"))
    assert config.sync_overrides["state_poll_policy"].intervals_s == (10.043, 3.695)


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ([10.0], "state_poll_policy must be an object with keys intervals_s and jitter_frac"),
        ({"intervals_s": [10.0]}, "state_poll_policy must be an object with keys intervals_s and jitter_frac"),
        (
            {"intervals_s": [10.0], "jitter_frac": [0.1], "x": 1},
            "state_poll_policy must be an object with keys intervals_s and jitter_frac",
        ),
        ({"intervals_s": 10.0, "jitter_frac": [0.1]}, "state_poll_policy.intervals_s must be a list of 1 to 4 numbers"),
        ({"intervals_s": [], "jitter_frac": []}, "state_poll_policy.intervals_s must be a list of 1 to 4 numbers"),
        (
            {"intervals_s": [1.0] * 5, "jitter_frac": [0.1] * 5},
            "state_poll_policy.intervals_s must be a list of 1 to 4 numbers",
        ),
        ({"intervals_s": [1.0, "2"], "jitter_frac": [0.1, 0.1]}, "state_poll_policy.intervals_s[1] must be a number"),
        ({"intervals_s": [1.0, True], "jitter_frac": [0.1, 0.1]}, "state_poll_policy.intervals_s[1] must be a number"),
        (
            {"intervals_s": [1.0, 0.0], "jitter_frac": [0.1, 0.1]},
            "state_poll_policy.intervals_s[1] must be a finite number > 0",
        ),
        (
            {"intervals_s": [-1.0], "jitter_frac": [0.1]},
            "state_poll_policy.intervals_s[0] must be a finite number > 0",
        ),
        (
            {"intervals_s": [float("nan")], "jitter_frac": [0.1]},
            "state_poll_policy.intervals_s[0] must be a finite number > 0",
        ),
        (
            {"intervals_s": [float("inf")], "jitter_frac": [0.1]},
            "state_poll_policy.intervals_s[0] must be a finite number > 0",
        ),
        (
            {"intervals_s": [1.0, 2.0], "jitter_frac": [0.1]},
            "state_poll_policy.jitter_frac must be a list as long as state_poll_policy.intervals_s",
        ),
        (
            {"intervals_s": [1.0], "jitter_frac": 0.1},
            "state_poll_policy.jitter_frac must be a list as long as state_poll_policy.intervals_s",
        ),
        ({"intervals_s": [1.0], "jitter_frac": [None]}, "state_poll_policy.jitter_frac[0] must be a number"),
        (
            {"intervals_s": [1.0, 2.0], "jitter_frac": [0.1, 1.0]},
            "state_poll_policy.jitter_frac[1] must be a finite number in [0, 1)",
        ),
        (
            {"intervals_s": [1.0], "jitter_frac": [-0.1]},
            "state_poll_policy.jitter_frac[0] must be a finite number in [0, 1)",
        ),
        (
            {"intervals_s": [1.0], "jitter_frac": [float("nan")]},
            "state_poll_policy.jitter_frac[0] must be a finite number in [0, 1)",
        ),
    ],
)
def test_parse_experiment_rejects_a_bad_state_poll_policy(policy, message):
    """Each of the agent's rules is refused at generation, with the exact diagnostic."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(state_poll_policy=policy))
    assert str(exc_info.value) == message


def test_parse_experiment_accepts_a_four_row_policy_with_zero_jitter():
    """Four rows (0/1/2/3+ timeouts) and j = 0 are the edges the agent accepts."""
    policy = {"intervals_s": [10.043, 5.0, 5.0, 5], "jitter_frac": [0.1, 0.0, 0, 0.0]}
    spec = parse_experiment(_minimal_raw(state_poll_policy=policy))
    assert spec.state_poll_policy == {"intervals_s": [10.043, 5.0, 5.0, 5.0], "jitter_frac": [0.1, 0.0, 0.0, 0.0]}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            {"state_poll_interval_choices_s": [1.0]},
            "state_poll_policy cannot be combined with state_poll_interval_choices_s",
        ),
        (
            {"state_poll_interval_choices_s": [1.0], "state_poll_choice_jitter_frac": 0.1},
            "state_poll_policy cannot be combined with state_poll_interval_choices_s",
        ),
        # Not "requires state_poll_interval_choices_s": the policy is checked first, as in the agent.
        ({"state_poll_choice_jitter_frac": 0.1}, "state_poll_policy cannot be combined with state_poll_choice_jitter_frac"),
    ],
)
def test_parse_experiment_rejects_a_state_poll_policy_with_the_choices_keys(extra, message):
    """The policy ignores the choices, so combining them is refused with the agent's own message."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(state_poll_policy=_POLICY, **extra))
    assert str(exc_info.value) == message


# -- state_poll_rule (agent key, 2026-11-18) --------------------------------

_RULE = {"i_min_s": 3.695, "factor": 2.0, "i_max_s": 10.043, "jitter_frac": 0.1, "on_timeout": "reset"}


def test_a_state_poll_rule_reaches_every_agent_config_with_the_seed():
    """Given a rule, every agent config carries it and the run seed (its jitter rng needs both)."""
    configs = generate(parse_experiment(_minimal_raw(seed=9, state_poll_rule=_RULE)), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1"]
    for config in configs.values():
        assert config["seed"] == 9
        assert config["state_poll_rule"] == _RULE


def test_no_state_poll_rule_writes_neither_it_nor_the_seed():
    """Absent, neither key is written, so an existing experiment's agent configs stay byte for byte."""
    for config in generate(parse_experiment(_minimal_raw()), "/cfg").agent_configs.values():
        assert "state_poll_rule" not in config
        assert "seed" not in config


def test_a_written_state_poll_rule_passes_the_agents_own_validation(tmp_path: Path):
    """The written agent config loads, so gen's rules are no looser than the agent's."""
    experiment = tmp_path / "exp.json"
    experiment.write_text(json.dumps(_minimal_raw(state_poll_rule=_RULE)), encoding="utf-8")
    write_experiment(str(experiment), str(tmp_path / "out"))
    config = load_config(str(tmp_path / "out" / "mini" / "h0.json"))
    rule = config.sync_overrides["state_poll_rule"]
    assert (rule.i_min_s, rule.factor, rule.i_max_s, rule.on_timeout) == (3.695, 2.0, 10.043, "reset")


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ([3.695], "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout"),
        (
            {k: v for k, v in _RULE.items() if k != "on_timeout"},
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout",
        ),
        (
            {**_RULE, "x": 1},
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout",
        ),
        ({**_RULE, "i_min_s": "3.695"}, "state_poll_rule.i_min_s must be a number"),
        ({**_RULE, "i_min_s": True}, "state_poll_rule.i_min_s must be a number"),
        ({**_RULE, "i_min_s": 0.0}, "state_poll_rule.i_min_s must be a finite number > 0"),
        ({**_RULE, "i_min_s": -1.0}, "state_poll_rule.i_min_s must be a finite number > 0"),
        ({**_RULE, "i_min_s": float("nan")}, "state_poll_rule.i_min_s must be a finite number > 0"),
        ({**_RULE, "i_min_s": float("inf")}, "state_poll_rule.i_min_s must be a finite number > 0"),
        ({**_RULE, "factor": None}, "state_poll_rule.factor must be a number"),
        ({**_RULE, "factor": 0.5}, "state_poll_rule.factor must be a finite number >= 1"),
        ({**_RULE, "factor": 0.0}, "state_poll_rule.factor must be a finite number >= 1"),
        ({**_RULE, "factor": float("nan")}, "state_poll_rule.factor must be a finite number >= 1"),
        ({**_RULE, "factor": float("inf")}, "state_poll_rule.factor must be a finite number >= 1"),
        ({**_RULE, "i_max_s": "10"}, "state_poll_rule.i_max_s must be a number"),
        (
            {**_RULE, "i_max_s": 3.0},
            "state_poll_rule.i_max_s must be a finite number >= state_poll_rule.i_min_s",
        ),
        (
            {**_RULE, "i_max_s": float("inf")},
            "state_poll_rule.i_max_s must be a finite number >= state_poll_rule.i_min_s",
        ),
        (
            {**_RULE, "i_max_s": float("nan")},
            "state_poll_rule.i_max_s must be a finite number >= state_poll_rule.i_min_s",
        ),
        ({**_RULE, "jitter_frac": None}, "state_poll_rule.jitter_frac must be a number"),
        ({**_RULE, "jitter_frac": 1.0}, "state_poll_rule.jitter_frac must be a finite number in [0, 1)"),
        ({**_RULE, "jitter_frac": -0.1}, "state_poll_rule.jitter_frac must be a finite number in [0, 1)"),
        ({**_RULE, "jitter_frac": float("nan")}, "state_poll_rule.jitter_frac must be a finite number in [0, 1)"),
        ({**_RULE, "on_timeout": "grow"}, 'state_poll_rule.on_timeout must be "keep" or "reset"'),
        ({**_RULE, "on_timeout": None}, 'state_poll_rule.on_timeout must be "keep" or "reset"'),
    ],
)
def test_parse_experiment_rejects_a_bad_state_poll_rule(rule, message):
    """Each of the agent's rules is refused at generation, with the exact diagnostic."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(state_poll_rule=rule))
    assert str(exc_info.value) == message


def test_parse_experiment_accepts_the_rules_edges_as_ints():
    """factor 1, i_max_s equal to i_min_s, j = 0 and "keep" are the edges the agent accepts,
    and whole numbers given as ints come back as floats."""
    rule = {"i_min_s": 4, "factor": 1, "i_max_s": 4, "jitter_frac": 0, "on_timeout": "keep"}
    spec = parse_experiment(_minimal_raw(state_poll_rule=rule))
    assert spec.state_poll_rule == {
        "i_min_s": 4.0,
        "factor": 1.0,
        "i_max_s": 4.0,
        "jitter_frac": 0.0,
        "on_timeout": "keep",
    }


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"state_poll_policy": _POLICY}, "state_poll_rule cannot be combined with state_poll_policy"),
        (
            {"state_poll_interval_choices_s": [1.0]},
            "state_poll_rule cannot be combined with state_poll_interval_choices_s",
        ),
        # Not "requires state_poll_interval_choices_s": the rule is checked first, as in the agent.
        ({"state_poll_choice_jitter_frac": 0.1}, "state_poll_rule cannot be combined with state_poll_choice_jitter_frac"),
    ],
)
def test_parse_experiment_rejects_a_state_poll_rule_with_the_table_or_the_choices_keys(extra, message):
    """The rule ignores the table and the choices, so combining them is refused."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(state_poll_rule=_RULE, **extra))
    assert str(exc_info.value) == message


# -- state_poll_choice_redecide (agent key, 2026-11-22) ----------------------


def test_the_redecide_knob_reaches_every_agent_config_with_the_choices_and_the_seed():
    """Given true beside choices, every agent config carries the knob, the choices and
    the run seed (the re-decision draws from the same seeded choice stream)."""
    raw = _minimal_raw(seed=9, state_poll_interval_choices_s=[1.0, 2.0], state_poll_choice_redecide=True)
    configs = generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1"]
    for config in configs.values():
        assert config["seed"] == 9
        assert config["state_poll_interval_choices_s"] == [1.0, 2.0]
        assert config["state_poll_choice_redecide"] is True


def test_the_redecide_knob_off_writes_no_key_at_all():
    """Absent, and spelled out as false, both write nothing, so an existing choices
    experiment's agent configs stay byte for byte what they were before the key."""
    for extra in ({}, {"state_poll_choice_redecide": False}):
        raw = _minimal_raw(seed=9, state_poll_interval_choices_s=[1.0, 2.0], **extra)
        for config in generate(parse_experiment(raw), "/cfg").agent_configs.values():
            assert "state_poll_choice_redecide" not in config


def test_a_written_redecide_knob_passes_the_agents_own_validation(tmp_path: Path):
    """The written agent config loads, so gen's rules are no looser than the agent's."""
    experiment = tmp_path / "exp.json"
    raw = _minimal_raw(seed=9, state_poll_interval_choices_s=[1.0, 2.0], state_poll_choice_redecide=True)
    experiment.write_text(json.dumps(raw), encoding="utf-8")
    write_experiment(str(experiment), str(tmp_path / "out"))
    config = load_config(str(tmp_path / "out" / "mini" / "h0.json"))
    assert config.sync_overrides["state_poll_choice_redecide"] is True


@pytest.mark.parametrize("extra", [{}, {"state_poll_policy": _POLICY}, {"state_poll_rule": _RULE}])
def test_parse_experiment_rejects_the_redecide_knob_without_choices(extra: dict):
    """The knob draws from the choices stream, so without the choices there is nothing
    to re-draw and it is refused rather than silently ignored. Beside a table or a
    rule the same message stands: neither of those has any choices to re-draw either,
    and their own combination lists stay exactly the keys they already named."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(seed=9, state_poll_choice_redecide=True, **extra))
    assert str(exc_info.value) == "state_poll_choice_redecide requires state_poll_interval_choices_s"


@pytest.mark.parametrize("value", [1, 0, "true", [], {}])
def test_parse_experiment_rejects_a_non_boolean_redecide_knob(value):
    """Only a real boolean: 1 or "true" would turn the re-decision on through Python's
    truthiness from a value this key never promised to read."""
    raw = _minimal_raw(seed=9, state_poll_interval_choices_s=[1.0, 2.0], state_poll_choice_redecide=value)
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == "state_poll_choice_redecide must be a boolean"


# -- state_poll_decider (agent key, 2026-11-27) ------------------------------

_DECIDER = {"path": "/abs/decider.py", "sha256": "0" * 64, "factory": "build", "args": {}}
_DECIDER_CHOICES = [3.695, 6.0, 10.043]


def test_a_state_poll_decider_reaches_every_agent_config():
    """Given a decider beside the choices and redecide, every agent config carries the
    decider, the choices, redecide and the run seed."""
    raw = _minimal_raw(
        seed=9,
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_redecide=True,
        state_poll_decider=_DECIDER,
    )
    configs = generate(parse_experiment(raw), "/cfg").agent_configs
    assert sorted(configs) == ["h0", "h1"]
    for config in configs.values():
        assert config["seed"] == 9
        assert config["state_poll_interval_choices_s"] == _DECIDER_CHOICES
        assert config["state_poll_choice_redecide"] is True
        assert config["state_poll_decider"] == _DECIDER


def test_no_state_poll_decider_writes_no_key_at_all():
    """Absent, no key is written, so an existing choices+redecide experiment's agent
    configs stay byte for byte."""
    raw = _minimal_raw(
        seed=9, state_poll_interval_choices_s=_DECIDER_CHOICES, state_poll_choice_redecide=True
    )
    for config in generate(parse_experiment(raw), "/cfg").agent_configs.values():
        assert "state_poll_decider" not in config


def test_a_written_state_poll_decider_passes_the_agents_own_validation(tmp_path: Path):
    """The written agent config loads, so gen's rules are no looser than the agent's."""
    experiment = tmp_path / "exp.json"
    raw = _minimal_raw(
        seed=9,
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_redecide=True,
        state_poll_decider=_DECIDER,
    )
    experiment.write_text(json.dumps(raw), encoding="utf-8")
    write_experiment(str(experiment), str(tmp_path / "out"))
    config = load_config(str(tmp_path / "out" / "mini" / "h0.json"))
    assert config.sync_overrides["state_poll_decider"] == _DECIDER


@pytest.mark.parametrize(
    ("decider", "message"),
    [
        ([1], "state_poll_decider must be an object with keys path, sha256, factory and args"),
        (
            {k: v for k, v in _DECIDER.items() if k != "args"},
            "state_poll_decider must be an object with keys path, sha256, factory and args",
        ),
        (
            {**_DECIDER, "extra": 1},
            "state_poll_decider must be an object with keys path, sha256, factory and args",
        ),
        ({**_DECIDER, "path": "relative/decider.py"}, "state_poll_decider.path must be a non-empty absolute path"),
        ({**_DECIDER, "path": ""}, "state_poll_decider.path must be a non-empty absolute path"),
        ({**_DECIDER, "path": 7}, "state_poll_decider.path must be a non-empty absolute path"),
        ({**_DECIDER, "sha256": "0" * 63}, "state_poll_decider.sha256 must be 64 lower-case hex characters"),
        ({**_DECIDER, "sha256": "F" * 64}, "state_poll_decider.sha256 must be 64 lower-case hex characters"),
        ({**_DECIDER, "factory": "not an identifier"}, "state_poll_decider.factory must be a Python identifier"),
        ({**_DECIDER, "factory": "1bad"}, "state_poll_decider.factory must be a Python identifier"),
        ({**_DECIDER, "args": [1]}, "state_poll_decider.args must be an object"),
    ],
)
def test_parse_experiment_rejects_a_bad_state_poll_decider(decider, message):
    """Each of the agent's shape rules is refused at generation, with the exact diagnostic."""
    raw = _minimal_raw(
        seed=9, state_poll_interval_choices_s=_DECIDER_CHOICES, state_poll_choice_redecide=True, state_poll_decider=decider
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == message


def test_parse_experiment_rejects_a_state_poll_decider_whose_choices_cannot_clear_the_bound():
    """A choice set too small for the port's own bound is refused at generation, not
    after a full run."""
    raw = _minimal_raw(
        seed=9, state_poll_interval_choices_s=[2.0], state_poll_choice_redecide=True, state_poll_decider=_DECIDER
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == (
        "state_poll_decider requires min(state_poll_interval_choices_s) * "
        "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms"
    )


def test_parse_experiment_rejects_a_state_poll_decider_whose_choices_clear_the_bound_unjittered_but_not_with_jitter():
    """A choice set that clears the port's own bound with no jitter (2.2 * 1000 =
    2200 > 2100) but not once state_poll_choice_jitter_frac is applied (2.2 * 0.9 *
    1000 = 1980, not > 2100) is refused too: catches a check that drops the
    (1 - state_poll_choice_jitter_frac) factor instead of multiplying by it."""
    raw = _minimal_raw(
        seed=9,
        state_poll_interval_choices_s=[2.2],
        state_poll_choice_jitter_frac=0.1,
        state_poll_choice_redecide=True,
        state_poll_decider=_DECIDER,
    )
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == (
        "state_poll_decider requires min(state_poll_interval_choices_s) * "
        "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms"
    )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"state_poll_policy": _POLICY}, "state_poll_decider cannot be combined with state_poll_policy"),
        ({"state_poll_rule": _RULE}, "state_poll_decider cannot be combined with state_poll_rule"),
    ],
)
def test_parse_experiment_rejects_a_state_poll_decider_with_the_table_or_the_rule(extra, message):
    """A decider beside the table or the rule is refused as the combination, not as
    "nothing to pick from" -- have_policy/have_rule are checked before have_choices."""
    raw = _minimal_raw(seed=9, state_poll_decider=_DECIDER, **extra)
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == message


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({}, "state_poll_decider requires state_poll_interval_choices_s"),
        (
            {"state_poll_interval_choices_s": _DECIDER_CHOICES},
            "state_poll_decider requires state_poll_choice_redecide",
        ),
        (
            {"state_poll_interval_choices_s": _DECIDER_CHOICES, "state_poll_choice_redecide": False},
            "state_poll_decider requires state_poll_choice_redecide",
        ),
    ],
)
def test_parse_experiment_rejects_a_state_poll_decider_without_choices_or_redecide(extra, message):
    """The decider rides the choices and the redecide knob, present and true; absent
    or false, both are refused rather than silently ignored."""
    raw = _minimal_raw(seed=9, state_poll_decider=_DECIDER, **extra)
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(raw)
    assert str(exc_info.value) == message


# -- sync_mode (2026-12-08, ADR 0006) --


def test_sync_mode_full_reaches_every_agent_config_and_diff_writes_nothing():
    """"full" is written into each agent config, and the result loads as a full-mode agent;
    "diff" or no key leaves every agent config exactly as without it."""
    plain = generate(parse_experiment(_minimal_raw()), "/cfg").agent_configs
    diff = generate(parse_experiment(_minimal_raw(sync_mode="diff")), "/cfg").agent_configs
    full = generate(parse_experiment(_minimal_raw(sync_mode="full")), "/cfg").agent_configs
    assert diff == plain
    assert full == {node: {**config, "sync_mode": "full"} for node, config in plain.items()}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sync_mode": "partial"}, 'sync_mode must be "diff" or "full"'),
        ({"sync_mode": 1}, 'sync_mode must be "diff" or "full"'),
        (
            {"sync_mode": "full", "state_poll_policy": {"intervals_s": [2.0], "jitter_frac": [0.1]}},
            "sync_mode full cannot be combined with state_poll_policy",
        ),
        (
            {
                "sync_mode": "full",
                "state_poll_rule": {"i_min_s": 1.0, "factor": 2.0, "i_max_s": 4.0, "jitter_frac": 0.1, "on_timeout": "keep"},
            },
            "sync_mode full cannot be combined with state_poll_rule",
        ),
        (
            {"sync_mode": "full", "state_poll_interval_choices_s": [2.0], "state_poll_choice_redecide": True},
            "sync_mode full cannot be combined with state_poll_choice_redecide",
        ),
    ],
)
def test_parse_experiment_rejects_a_bad_sync_mode(overrides: dict, message: str):
    """The agent's own rule, refused at generation with the agent's exact message."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(**overrides))
    assert str(exc_info.value) == message


def test_parse_experiment_rejects_a_fault_beside_full_sync_mode():
    """A drop_rec fault never fires in full mode, where no node sends a record Interest."""
    fault = {"1": {"drop_rec": [{"origin": "h0", "seq": 1, "times": 1}]}}
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(sync_mode="full", fault=fault))
    assert str(exc_info.value) == "sync_mode full cannot be combined with fault"
    assert parse_experiment(_minimal_raw(sync_mode="diff", fault=fault)).sync_mode == "diff"
    assert parse_experiment(_minimal_raw(sync_mode="full", fault={"1": {"drop_rec": []}})).sync_mode == "full"


def test_a_generated_full_sync_mode_config_validates_as_a_full_mode_agent():
    """The agent accepts what gen writes for full mode."""
    configs = generate(parse_experiment(_minimal_raw(sync_mode="full")), "/cfg").agent_configs
    assert validate_config(configs["h0"]).sync_overrides["sync_mode"] == "full"


# -- per-record bodies (body_bytes) and the query (2026-12-08, ADR 0007) --


def _bodies_raw(**overrides) -> dict:
    """A minimal experiment whose publisher h0 has three records, two sharing one at_s."""
    schedule = {
        "0": [
            {"at_s": 7.0, "zone": "zone1", "disaster": "flood", "media": "image"},
            {"at_s": 5.0, "zone": "zone2", "disaster": "fire", "media": "video"},
            {"at_s": 5.0, "zone": "zone3", "disaster": "fire", "media": "video"},
        ],
        "1": [{"at_s": 5.0, "zone": "zone1", "disaster": "flood", "media": "image"}],
    }
    return _minimal_raw(schedule=schedule, body_bytes=100, **overrides)


def test_creation_seqs_rank_by_at_s_keeping_schedule_order_within_a_tie():
    """The seq of each entry, in the entries' own order: at_s order, ties in list order."""
    assert gen.creation_seqs([7.0, 5.0, 5.0, 6.0]) == [4, 1, 2, 3]
    assert gen.creation_seqs([]) == []


def test_body_bytes_gives_each_publisher_record_its_own_name_by_seq():
    """With body_bytes, the publisher's records name ccnx:/content/h0/r<seq>, seq being the
    one the agent assigns; another host's records keep their placeholder name."""
    files = generate(parse_experiment(_bodies_raw()), "/cfg/mini")
    assert [e["content_name"] for e in files.agent_configs["h0"]["schedule"]] == [
        "ccnx:/content/h0/r3",
        "ccnx:/content/h0/r1",
        "ccnx:/content/h0/r2",
    ]
    assert [e["content_name"] for e in files.agent_configs["h1"]["schedule"]] == ["ccnx:/content/h1/body"]


def test_body_bytes_names_match_the_seqs_a_real_agent_creates(tmp_path: Path):
    """The name each record carries is the one the agent's own record of that seq holds,
    so a body put under that name is the body the record points at."""
    from semindex.agent import build_agent

    from test_cefpyco_transport import _FakeClock, _FakeHandle

    config_raw = generate(parse_experiment(_bodies_raw()), "/cfg/mini").agent_configs["h0"]
    config_raw.update(cefore_conf_dir=str(tmp_path / "c"), state_dir=str(tmp_path / "s"), t0_ms=0)
    agent = build_agent(validate_config(config_raw), _FakeHandle(), clock=_FakeClock(10.0))
    agent.step()
    stored = [schema.decode(agent._store.get_record("h0", seq)) for seq in (1, 2, 3)]
    assert [(r.seq, r.content_name, r.zone) for r in stored] == [
        (1, "ccnx:/content/h0/r1", "zone2"),
        (2, "ccnx:/content/h0/r2", "zone3"),
        (3, "ccnx:/content/h0/r3", "zone1"),
    ]


def test_body_bytes_adds_a_prefix_route_and_a_body_publisher_host_app():
    """The bodies get one prefix route to the publisher and their own host app on it;
    the seed put and the agents' host app stay as they are without bodies."""
    plain = generate(parse_experiment(_minimal_raw(schedule=_bodies_raw()["schedule"])), "/cfg/mini")
    bodies = generate(parse_experiment(_bodies_raw()), "/cfg/mini")
    assert bodies.recefore_config["prefix_routes"] == {
        **plain.recefore_config["prefix_routes"],
        "ccnx:/content/h0": 0,
    }
    assert bodies.recefore_config["events"] == plain.recefore_config["events"]
    assert bodies.recefore_config["host_apps"][0] == plain.recefore_config["host_apps"][0]
    assert bodies.recefore_config["host_apps"][1:] == [
        {
            "hosts": [0],
            "argv": [
                gen.SEMINDEX_VENV_PYTHON,
                "-m",
                "semindex.bodypub",
                "--config",
                "/cfg/mini/h0.bodies.json",
                "--t0-ms",
                "{t0_ms}",
                "--cefore-conf-dir",
                "{cefore_conf_dir}",
                "--out",
                "{node_dir}/semindex/body_puts.jsonl",
            ],
            "env": {"PYTHONPATH": gen.SEMINDEX_SRC_DIR},
            "log": "{node_dir}/semindex_bodypub.log",
        }
    ]
    assert plain.body_publisher_config is None


def test_body_publisher_config_lists_one_put_per_record_in_seq_order():
    """One put per publisher record, at its at_s under its record's name, in seq order,
    with the seed put's expiry and cache time."""
    files = generate(parse_experiment(_bodies_raw()), "/cfg/mini")
    assert files.body_publisher_config == {
        "file": "/cfg/mini/body.bin",
        "expiry": 3000.0,
        "cache_time": 3000.0,
        "puts": [
            {"at_s": 5.0, "uri": "ccnx:/content/h0/r1"},
            {"at_s": 5.0, "uri": "ccnx:/content/h0/r2"},
            {"at_s": 7.0, "uri": "ccnx:/content/h0/r3"},
        ],
    }


def test_write_experiment_writes_the_body_publisher_config_and_an_n_byte_body(tmp_path: Path):
    """With body_bytes, write_experiment also writes <name>/h0.bodies.json and the body file
    of exactly body_bytes bytes; without it, neither."""
    experiment_path = tmp_path / "exp.json"
    experiment_path.write_text(json.dumps(_bodies_raw()))
    written = write_experiment(str(experiment_path), str(tmp_path / "out"))
    config_dir = tmp_path / "out" / "mini"
    assert written[-2:] == [str(config_dir / "h0.bodies.json"), str(config_dir / "body.bin")]
    assert json.loads((config_dir / "h0.bodies.json").read_text())["file"] == str(config_dir / "body.bin")
    assert (config_dir / "body.bin").read_bytes() == gen.body_content(100)
    assert len(gen.body_content(100)) == 100

    experiment_path.write_text(json.dumps(_minimal_raw()))
    written = write_experiment(str(experiment_path), str(tmp_path / "plain"))
    assert sorted(os.listdir(tmp_path / "plain" / "mini")) == ["h0.json", "h1.json"]


@pytest.mark.parametrize(
    "value, message",
    [
        (0, "body_bytes must be in range [1, 1024]"),
        (1025, "body_bytes must be in range [1, 1024]"),
        (10.0, "body_bytes must be an integer"),
        (True, "body_bytes must be an integer"),
    ],
)
def test_parse_experiment_rejects_a_bad_body_bytes(value, message):
    """body_bytes must be an integer that fits one cefputfile default block."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(body_bytes=value))
    assert str(exc_info.value) == message


def test_parse_experiment_accepts_body_bytes_at_both_ends():
    """1 and 1024 are both accepted."""
    assert parse_experiment(_minimal_raw(body_bytes=1)).body_bytes == 1
    assert parse_experiment(_minimal_raw(body_bytes=1024)).body_bytes == 1024


def test_a_query_reaches_only_the_query_hosts_agent_config():
    """The query host's config gains query_origin and query_filter; no other config changes."""
    plain = generate(parse_experiment(_minimal_raw(agents=[0, 1, 2], body_bytes=100)), "/cfg/mini")
    queried = generate(
        parse_experiment(
            _minimal_raw(
                agents=[0, 1, 2], body_bytes=100, query={"host": 2, "origin": 0, "filter": {"zone": "zone1"}}
            )
        ),
        "/cfg/mini",
    )
    assert queried.agent_configs["h2"] == {
        **plain.agent_configs["h2"],
        "query_origin": "h0",
        "query_filter": {"zone": "zone1"},
    }
    assert queried.agent_configs["h0"] == plain.agent_configs["h0"]
    assert queried.agent_configs["h1"] == plain.agent_configs["h1"]
    assert queried.recefore_config == plain.recefore_config
    validate_config(
        {**queried.agent_configs["h2"], "cefore_conf_dir": "/c", "state_dir": "/s"}
    )  # the agent accepts what the generator wrote


@pytest.mark.parametrize(
    "query, message",
    [
        ([], "query must be an object"),
        ({"host": 1, "origin": 0, "filter": {}, "x": 1}, "query has unknown key: 'x'"),
        ({"host": 1, "origin": 0}, "query missing required key: 'filter'"),
        ({"host": 3, "origin": 0, "filter": {}}, "query.host must be in range [0, 3)"),
        ({"host": 2, "origin": 0, "filter": {}}, "query.host names a host that is not in agents"),
        ({"host": 1, "origin": 2, "filter": {}}, "query.origin names a host that is not in agents"),
        ({"host": 1, "origin": 1, "filter": {}}, "query.origin must differ from query.host"),
        ({"host": 1, "origin": 0, "filter": []}, "query.filter must be an object"),
        ({"host": 1, "origin": 0, "filter": {"color": "red"}}, "query.filter has unknown key: 'color'"),
        (
            {"host": 1, "origin": 0, "filter": {"zone": "zone99"}},
            f"query.filter.zone must be one of {sorted(schema.ZONES)}",
        ),
    ],
)
def test_parse_experiment_rejects_a_bad_query(query, message):
    """Each malformed query is refused with its own exact message."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(query=query))
    assert str(exc_info.value) == message


def test_parse_experiment_rejects_a_well_formed_query_without_body_bytes():
    """Without per-record bodies every fetch would be of the one seed body, so the query is refused."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(_minimal_raw(query={"host": 1, "origin": 0, "filter": {"zone": "zone1"}}))
    assert str(exc_info.value) == "query requires body_bytes"


def test_parse_experiment_rejects_a_query_on_a_probe_host():
    """The query host must not also run probes: the two would share the agent's one fetch."""
    with pytest.raises(ExperimentError) as exc_info:
        parse_experiment(
            _minimal_raw(probes={"1": [{"at_s": 5.0}]}, query={"host": 1, "origin": 0, "filter": {}})
        )
    assert str(exc_info.value) == "query.host must not run probes"
