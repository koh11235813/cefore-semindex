"""Tests for the semindex.agent module: config validation and the agent loop."""

from __future__ import annotations

import hashlib
import json
import random
import signal
import sqlite3
import sys
from pathlib import Path

import pytest

from semindex import evalagg, evalgen, gen, holder_state, names, schema, snapshot
from semindex.agent import (
    ConfigError,
    ScheduledProbe,
    _poll_choice_jitter_rng,
    _poll_choice_rng,
    _poll_jitter_rng,
    build_agent,
    build_sync_config,
    install_signal_handlers,
    load_config,
    validate_config,
)
from semindex.decider import DECIDER_MODULE_NAME
from semindex.engine import StatePollPolicy, StatePollRule
from semindex.store import OriginProgress, Store

from test_cefpyco_transport import _FakeClock, _FakeHandle, _FakePacket


def _minimal_raw() -> dict:
    """A minimal valid raw config dict, for validate_config tests that only need a baseline to mutate."""
    return {
        "node": "h0",
        "group": "g",
        "neighbors": [],
        "cefore_conf_dir": "/does/not/need/to/exist",
        "state_dir": "/does/not/need/to/exist/either",
        "t0_ms": 0,
        "schedule": [],
        "probes": [],
    }


def _config(tmp_path: Path, **overrides):
    """Build a validated AgentConfig for agent-loop tests, with real cefore_conf_dir/state_dir under tmp_path."""
    raw = {
        "node": "h0",
        "group": "g",
        "neighbors": [],
        "cefore_conf_dir": str(tmp_path / "cefnetd"),
        "state_dir": str(tmp_path / "state"),
        "t0_ms": 0,
        "schedule": [],
        "probes": [],
    }
    raw.update(overrides)
    return validate_config(raw)


# -- config validation: exact diagnostics ------------------------------------------


def test_validate_config_rejects_a_non_object():
    """A config that is not a JSON object at all is rejected before any key is even looked at."""
    with pytest.raises(ConfigError) as exc_info:
        validate_config([])
    assert str(exc_info.value) == "config must be a JSON object"


def test_validate_config_rejects_an_unknown_key():
    """An unrecognized top-level key is rejected, not silently ignored."""
    raw = _minimal_raw()
    raw["bogus"] = 1
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "unknown config key: 'bogus'"


def test_validate_config_rejects_a_missing_required_key():
    """A missing required key is reported by name."""
    raw = _minimal_raw()
    del raw["group"]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "missing required config key: 'group'"


def test_validate_config_rejects_a_node_containing_a_slash():
    """node must be a valid wire name component before any name is ever built from it."""
    raw = _minimal_raw()
    raw["node"] = "h0/evil"
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "node must be a non-empty string without '/'"


def test_validate_config_rejects_a_negative_t0_ms():
    """t0_ms is an epoch millisecond and can never be negative."""
    raw = _minimal_raw()
    raw["t0_ms"] = -1
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "t0_ms must be >= 0"


def test_validate_config_rejects_a_schedule_entry_missing_a_key():
    """Each schedule entry must have every one of its five required keys."""
    raw = _minimal_raw()
    raw["schedule"] = [{"at_s": 0, "content_name": "x", "zone": "zone1", "disaster": "flood"}]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "schedule[0] missing required key: 'media'"


def test_validate_config_rejects_a_schedule_entry_with_an_out_of_vocabulary_zone():
    """zone must be one of schema.ZONES, the same fixed vocabulary the record itself enforces."""
    raw = _minimal_raw()
    raw["schedule"] = [{"at_s": 0, "content_name": "x", "zone": "zone9", "disaster": "flood", "media": "image"}]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == f"schedule[0].zone must be one of {sorted(schema.ZONES)}"


def test_validate_config_rejects_a_probe_entry_with_an_unknown_key():
    """A probe entry rejects any key beyond at_s/zone/disaster/media."""
    raw = _minimal_raw()
    raw["probes"] = [{"at_s": 0, "bogus": 1}]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "probes[0] has unknown key: 'bogus'"


def test_validate_config_accepts_a_probe_entry_with_only_some_attrs_filters():
    """zone/disaster/media are each independently optional on a probe entry; an absent one becomes None (any value)."""
    raw = _minimal_raw()
    raw["probes"] = [{"at_s": 1.5, "zone": "zone1"}]
    config = validate_config(raw)
    assert config.probes == (ScheduledProbe(at_s=1.5, zone="zone1", disaster=None, media=None),)


def test_validate_config_rejects_a_fault_drop_rec_entry_missing_times():
    """Each fault.drop_rec entry must have all of origin, seq and times."""
    raw = _minimal_raw()
    raw["fault"] = {"drop_rec": [{"origin": "h0", "seq": 1}]}
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "fault.drop_rec[0] missing required key: 'times'"


def test_validate_config_rejects_a_non_integer_interest_lifetime_ms():
    """A timing override's numeric kind is checked: interest_lifetime_ms must be an integer, not a float."""
    raw = _minimal_raw()
    raw["interest_lifetime_ms"] = 2.5
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "interest_lifetime_ms must be an integer"


def test_validate_config_rejects_a_zero_interest_lifetime_ms():
    """interest_lifetime_ms: 0 would make every sync Interest time out the instant
    it is sent, before any reply could ever arrive -- it must be > 0, not just >= 0.
    """
    raw = _minimal_raw()
    raw["interest_lifetime_ms"] = 0
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "interest_lifetime_ms must be > 0"


def test_validate_config_rejects_a_zero_receive_timeout_ms():
    """receive_timeout_ms: 0 would spin the agent's poll() loop at full CPU (every
    receive() returns instantly) -- it must be > 0, not just >= 0.
    """
    raw = _minimal_raw()
    raw["receive_timeout_ms"] = 0
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "receive_timeout_ms must be > 0"


def test_validate_config_rejects_a_zero_chunk_lifetime_ms():
    """chunk_lifetime_ms: 0 would make every probe's content fetch time out
    instantly -- it must be > 0, not just >= 0.
    """
    raw = _minimal_raw()
    raw["chunk_lifetime_ms"] = 0
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "chunk_lifetime_ms must be > 0"


def test_validate_config_rejects_a_neighbor_that_is_the_node_itself():
    """A node listing itself as a neighbor would have SyncEngine try to sync state
    and records with itself; this must be rejected at config validation, not left
    to misbehave at runtime.
    """
    raw = _minimal_raw()
    raw["node"] = "h0"
    raw["neighbors"] = ["h1", "h0"]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "neighbors must not contain the node itself"


def test_validate_config_rejects_duplicate_neighbors():
    """The same neighbor listed twice would double-count its in-flight fetch slots
    against max_in_flight_per_neighbor; this must be rejected, not silently folded.
    """
    raw = _minimal_raw()
    raw["neighbors"] = ["h1", "h1"]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "neighbors must not contain duplicates"


def test_validate_config_applies_sync_overrides():
    """A given timing override reaches the SyncConfig built from the parsed AgentConfig."""
    raw = _minimal_raw()
    raw["state_poll_interval_s"] = 5.0
    config = validate_config(raw)
    sync_config = build_sync_config(config)
    assert sync_config.state_poll_interval_s == 5.0


def test_validate_config_defaults_stop_at_s_to_none_when_absent():
    """stop_at_s is not required: a config that omits it never stops early (runs
    until SIGTERM/SIGINT, same as before this key existed)."""
    config = validate_config(_minimal_raw())
    assert config.stop_at_s is None


def test_validate_config_accepts_a_given_stop_at_s():
    """A given stop_at_s reaches the parsed AgentConfig unchanged."""
    raw = _minimal_raw()
    raw["stop_at_s"] = 130.0
    config = validate_config(raw)
    assert config.stop_at_s == 130.0


def test_validate_config_rejects_a_non_number_stop_at_s():
    """stop_at_s must be a number, same rule _check_numeric already applies to every
    other timing config key."""
    raw = _minimal_raw()
    raw["stop_at_s"] = "130"
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "stop_at_s must be a number"


def test_validate_config_rejects_a_negative_stop_at_s():
    """stop_at_s is t0-relative and must be >= 0: negative has no meaning (t0 is this
    agent's own start, nothing happens before it)."""
    raw = _minimal_raw()
    raw["stop_at_s"] = -1.0
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "stop_at_s must be >= 0"


def test_validate_config_defaults_counters_snapshot_at_s_to_empty_when_absent():
    """counters_snapshot_at_s is not required: a config that omits it schedules no
    mid-run snapshots."""
    config = validate_config(_minimal_raw())
    assert config.counters_snapshot_at_s == ()


def test_validate_config_accepts_a_given_counters_snapshot_at_s():
    """A given, strictly increasing counters_snapshot_at_s reaches the parsed
    AgentConfig unchanged, as a tuple."""
    raw = _minimal_raw()
    raw["counters_snapshot_at_s"] = [10.0, 20.5]
    config = validate_config(raw)
    assert config.counters_snapshot_at_s == (10.0, 20.5)


def test_validate_config_rejects_a_non_list_counters_snapshot_at_s():
    """counters_snapshot_at_s must be a list, not a bare number."""
    raw = _minimal_raw()
    raw["counters_snapshot_at_s"] = 10.0
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "counters_snapshot_at_s must be a list"


def test_validate_config_rejects_a_non_number_counters_snapshot_at_s_entry():
    """Each counters_snapshot_at_s entry is checked the same way as any other timing value."""
    raw = _minimal_raw()
    raw["counters_snapshot_at_s"] = [10.0, "20"]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "counters_snapshot_at_s[1] must be a number"


def test_validate_config_rejects_a_negative_counters_snapshot_at_s_entry():
    """Each counters_snapshot_at_s entry is t0-relative and must be >= 0."""
    raw = _minimal_raw()
    raw["counters_snapshot_at_s"] = [-1.0]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "counters_snapshot_at_s[0] must be >= 0"


def test_validate_config_rejects_a_non_increasing_counters_snapshot_at_s():
    """Two equal (or out-of-order) entries would make the second never due on its own
    -- the first drain already consumed it -- so this is rejected rather than
    silently accepted and then silently short one snapshot.
    """
    raw = _minimal_raw()
    raw["counters_snapshot_at_s"] = [10.0, 10.0]
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "counters_snapshot_at_s must be strictly increasing"


def test_load_config_applies_cli_overrides_onto_the_file(tmp_path: Path):
    """--node/--t0-ms/--cefore-conf-dir/--state-dir override whatever the file holds for
    those four keys -- ReCefore host_apps only knows them at scenario-start time, so a
    config file written ahead of time cannot carry the real t0_ms itself.
    """
    raw = _minimal_raw()
    raw["node"] = "placeholder"
    config_path = tmp_path / "h0.json"
    config_path.write_text(json.dumps(raw))
    config = load_config(
        str(config_path),
        node="h1",
        t0_ms=1_700_000_000_000,
        cefore_conf_dir="/real/h1",
        state_dir=str(tmp_path / "h1state"),
    )
    assert config.node == "h1"
    assert config.t0_ms == 1_700_000_000_000
    assert config.cefore_conf_dir == "/real/h1"
    assert config.state_dir == str(tmp_path / "h1state")


# -- the agent loop, against a fake cefpyco handle ----------------------------------


def test_build_agent_registers_its_own_prefix_and_creates_the_state_dir(tmp_path: Path):
    """Construction registers exactly this node's own prefix and creates state_dir if it does not exist yet."""
    handle = _FakeHandle()
    config = _config(tmp_path)
    build_agent(config, handle, clock=_FakeClock(0.0))
    assert handle.registered == ["ccnx:/semidx/g/h0"]
    assert Path(config.state_dir).is_dir()


def test_a_scheduled_record_fires_only_once_its_at_s_has_come_due(tmp_path: Path):
    """A schedule entry does not fire before its at_s, and fires exactly once once elapsed time reaches it."""
    clock = _FakeClock(1000.0)
    handle = _FakeHandle()
    config = _config(
        tmp_path,
        t0_ms=1_000_000,  # t0 at clock=1000.0, so elapsed = clock.value - 1000.0
        schedule=[
            {"at_s": 5, "content_name": "ccnx:/content/h0/a", "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
    )
    agent = build_agent(config, handle, clock=clock)
    events_path = Path(config.state_dir) / "events.jsonl"

    agent.step()  # elapsed = 0: not due yet (agent_start was already written at construction)
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [e["event"] for e in lines] == ["agent_start"]

    clock.value = 1005.0  # elapsed = 5
    agent.step()
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    created = [e for e in lines if e["event"] == "record_created"]
    assert len(created) == 1
    assert (created[0]["origin"], created[0]["seq"]) == ("h0", 1)
    # map.md "時刻は壁時計": every event line gets a wall-clock ts_ms, stamped by
    # EventWriter.write from the agent's own injected clock (1005.0s here) --
    # not merely present, but the exact value that clock reads at this step.
    assert created[0]["ts_ms"] == 1_005_000


def test_a_k_4_generated_schedule_becomes_4_records_at_each_generation_time(tmp_path: Path):
    """stage-2 map "負荷": the generator lists k = 4 entries per at_s, and the agent turns
    each due batch into 4 records in one step -- seqs 1-4 at the first time, 5-8 at the
    next -- with no agent change."""
    raw = evalgen.build_experiment(0.2, 7, "s2", "/out", k=4)
    node_config = gen.generate(gen.parse_experiment(raw), "/cfg").agent_configs["h0"]
    node_config.update(
        cefore_conf_dir=str(tmp_path / "cefnetd"), state_dir=str(tmp_path / "state"), t0_ms=1_000_000
    )
    config = validate_config(node_config)
    clock = _FakeClock(1000.0)
    agent = build_agent(config, _FakeHandle(), clock=clock)
    events_path = Path(config.state_dir) / "events.jsonl"

    def _created_seqs() -> list[int]:
        """Seqs of every own record created so far, in order."""
        lines = [json.loads(line) for line in events_path.read_text().splitlines()]
        return [e["seq"] for e in lines if e["event"] == "record_created"]

    clock.value = 1000.0 + evalgen.RECORD_START_S
    agent.step()
    assert _created_seqs() == [1, 2, 3, 4]
    clock.value += evalgen.RECORD_INTERVAL_S
    agent.step()
    assert _created_seqs() == [1, 2, 3, 4, 5, 6, 7, 8]


def test_a_record_fetch_that_gets_no_reply_in_time_emits_fetch_timeout(tmp_path: Path):
    """A record-fetch Interest sent to a neighbor that never replies is reported as
    fetch_timeout once its own lifetime elapses, via the real engine and store, driven
    only through the Agent's step() loop and a fake handle.
    """
    clock = _FakeClock(0.0)
    handle = _FakeHandle()
    config = _config(tmp_path, neighbors=["h1"], interest_lifetime_ms=1000)
    agent = build_agent(config, handle, clock=clock)
    events_path = Path(config.state_dir) / "events.jsonl"

    agent.step()  # on_tick sends the first state-request Interest to h1
    state_name = handle.sent_interests[-1][0]

    # Simulate h1 answering that it holds its own seq 1.
    state_payload = holder_state.encode({"h1": OriginProgress(hi=1, extra=())})
    handle.packets.append(_FakePacket(is_data=True, name=state_name, payload=state_payload))
    agent.step()  # routes the state reply, which immediately plans and sends a fetch Interest

    fetch_name = names.build_record_name("g", "h1", "h1", 1)
    assert any(sent_name == fetch_name for sent_name, *_ in handle.sent_interests)

    clock.value = 1.5  # past the fetch Interest's own 1000ms lifetime, with no Data ever arriving
    agent.step()

    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    timeouts = [e for e in lines if e["event"] == "fetch_timeout"]
    assert len(timeouts) == 1
    assert (timeouts[0]["origin"], timeouts[0]["seq"], timeouts[0]["neighbor"]) == ("h1", 1, "h1")


def test_fault_drop_rec_withholds_exactly_n_replies_then_answers(tmp_path: Path):
    """fault.drop_rec withholds the configured number of replies for one (origin, seq)
    and answers normally from the next request onward -- the real engine's
    handle_interest, reached end-to-end through Agent.step() and CefpycoTransport.
    """
    name = "ccnx:/semidx/g/h0/rec/h0/1"
    handle = _FakeHandle()
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": "ccnx:/content/h0/1", "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        fault={"drop_rec": [{"origin": "h0", "seq": 1, "times": 2}]},
    )
    agent = build_agent(config, handle, clock=_FakeClock(0.0))

    agent.step()  # creates the record; no Interest queued yet, so this is a no-op otherwise
    assert handle.sent_data == []

    for _ in range(2):
        handle.packets.append(_FakePacket(is_interest=True, name=name))
        agent.step()
        assert handle.sent_data == []  # withheld

    handle.packets.append(_FakePacket(is_interest=True, name=name))
    agent.step()
    assert len(handle.sent_data) == 1
    assert handle.sent_data[0][0] == name


def _read_events(config) -> list[dict]:
    """Every line this agent's events.jsonl holds so far, parsed."""
    events_path = Path(config.state_dir) / "events.jsonl"
    return [json.loads(line) for line in events_path.read_text().splitlines()]


def _step_until(agent, config, predicate, *, max_steps: int = 100) -> list[dict]:
    """step() the agent until `predicate(events)` holds, returning those events.

    2026-11-02: a probe's body fetch now spans many step()s (the loop keeps
    ticking while it is in flight), so tests that used to get the whole
    fetch out of one step() drive it to a condition instead. Bounded so a
    fetch that never settles fails the test rather than hanging it.
    """
    for _ in range(max_steps):
        events = _read_events(config)
        if predicate(events):
            return events
        agent.step()
    raise AssertionError(f"condition not reached within {max_steps} steps: {[e['event'] for e in events]}")


def _has_retrieved(events: list[dict]) -> bool:
    """Whether any probe_retrieved line has been written yet."""
    return any(e["event"] == "probe_retrieved" for e in events)


def _without_ts(event: dict) -> dict:
    """`event` minus its wall-clock ts_ms, for exact comparison of every other field."""
    return {k: v for k, v in event.items() if k != "ts_ms"}


def test_probe_discovers_and_retrieves_the_first_matching_record(tmp_path: Path):
    """A probe emits probe_discovered with every match, then fetches the first match's
    content body in full, emitting probe_retrieved with success=True and the byte count.

    Also pins down that the agent's own receive_timeout_ms/chunk_lifetime_ms config
    overrides actually reach CefpycoTransport, rather than silently falling back to
    its module-level defaults: both are given distinguishing values below (not equal
    to either default), and every receive() call and the fetch's own Interest must
    carry them.

    2026-11-02: the fetch no longer completes inside the step that discovers --
    that step only sends chunk 0's Interest, and the next step's poll() consumes
    the chunk. Both events carry probe_idx, this probe's 0-based index in the
    node's schedule, so a reader can pair them without relying on adjacency.
    """
    content_name = "ccnx:/content/h0/body"
    handle = _FakeHandle(
        [
            _FakePacket(),  # absorbed by the first step()'s poll(), before the probe fires
            _FakePacket(is_data=True, name=content_name, payload=b"hello", chunk_num=0, end_chunk_num=0),
        ]
    )
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        receive_timeout_ms=55,
        chunk_lifetime_ms=777,
    )
    agent = build_agent(config, handle, clock=_FakeClock(0.0))
    agent.step()  # discovers, sends chunk 0's Interest, returns without receiving again
    assert not _has_retrieved(_read_events(config))
    agent.step()  # its poll() consumes the chunk; the probe's retrieval is written

    lines = _read_events(config)
    discovered = next(e for e in lines if e["event"] == "probe_discovered")
    assert _without_ts(discovered) == {
        "event": "probe_discovered",
        "matches": [{"origin": "h0", "seq": 1, "content_name": content_name}],
        "probe_idx": 0,
    }
    retrieved = next(e for e in lines if e["event"] == "probe_retrieved")
    assert _without_ts(retrieved) == {
        "event": "probe_retrieved",
        "origin": "h0",
        "seq": 1,
        "content_name": content_name,
        "success": True,
        "bytes": 5,
        "probe_idx": 0,
    }
    assert handle.sent_interests[-1] == (content_name, 0, 777)
    assert handle.receive_timeout_calls == [55, 55]


def test_probe_retrieval_failure_does_not_block_the_loop(tmp_path: Path):
    """A probe whose match's content never arrives still emits probe_retrieved with
    success=False and bytes=0 once the chunk's lifetime elapses, and the loop keeps
    running afterward.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.2)  # auto-ticks so the chunk deadline is actually crossed
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        chunk_lifetime_ms=300,
    )
    agent = build_agent(config, handle, clock=clock)
    lines = _step_until(agent, config, _has_retrieved)

    retrieved = next(e for e in lines if e["event"] == "probe_retrieved")
    assert _without_ts(retrieved) == {
        "event": "probe_retrieved",
        "origin": "h0",
        "seq": 1,
        "content_name": content_name,
        "success": False,
        "bytes": 0,
        "probe_idx": 0,
    }
    # Sent at 0.2 (the first step's post-poll clock), so its 0.3 s lifetime ends
    # at 0.5; the step whose receive returns at 0.6 is the first to see it.
    assert retrieved["ts_ms"] == 600
    # Exactly one chunk Interest: a timed-out chunk is never retransmitted.
    assert [i for i in handle.sent_interests if i[0] == content_name] == [(content_name, 0, 300)]

    agent.step()  # the loop is still usable afterward; this must not raise


def test_the_loop_keeps_ticking_and_polling_state_while_a_probe_fetch_is_in_flight(tmp_path: Path):
    """2026-11-02 fix (evidence/07 section 5): while a probe's body is in flight,
    step() still runs engine.on_tick, so a state poll that falls due during the
    fetch goes out on schedule instead of after the fetch ends. With the old
    blocking fetch_content, the 0.4 s poll below went out only once the 2 s
    chunk wait had ended."""
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        neighbors=["h1"],
        state_poll_interval_s=0.3,
        state_poll_jitter_frac=0.0,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        chunk_lifetime_ms=2000,
    )
    agent = build_agent(config, handle, clock=clock)
    for _ in range(5):  # post-poll clock 0.1 .. 0.5
        agent.step()

    assert agent._transport.fetch_in_flight() is True
    lines = _read_events(config)
    assert not _has_retrieved(lines)
    polls = [e["ts_ms"] for e in lines if e["event"] == "decision" and e["kind"] == "state_poll"]
    assert polls == [100, 400]
    state_names = [n for (n, _chunk, _lifetime) in handle.sent_interests if n.startswith("ccnx:/semidx/")]
    assert state_names == [names.build_state_name("g", "h1", "h0", ms) for ms in (100, 400)]


def test_probe_targets_the_lowest_origin_seq_match_not_the_highest(tmp_path: Path):
    """_run_probe fetches matches[0], and query_by_attrs itself orders its results by
    (origin, seq) ascending -- so with two equally-matching records from different
    origins, the probe must always target the lower (origin, seq) pair
    deterministically, not whichever happened to be inserted or discovered last.
    """
    content_name_h0 = "ccnx:/content/h0/body"
    content_name_h1 = "ccnx:/content/h1/body"  # never backed by any Data below
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _FakePacket(),  # absorbed by the first step()'s poll()
            _FakePacket(is_data=True, name=content_name_h0, payload=b"from-h0", chunk_num=0, end_chunk_num=0),
        ],
        # Correct code resolves the fetch on the second packet above without ever
        # waiting out a deadline; a clock is still wired here (ticking, not frozen)
        # so that IF a regression picked matches[-1] (h1's unreachable content) the
        # fetch would time out cleanly instead of never reaching its own deadline.
        clock=clock,
        step_s=0.2,
    )
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name_h0, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
    )
    agent = build_agent(config, handle, clock=clock)
    # Seed a second, received record from a *later* origin with the same zone (as if
    # h1 had synced it from a neighbor), so the probe's own query sees two matches.
    record_h1 = schema.IndexRecord(
        origin="h1", seq=1, content_name=content_name_h1, zone="zone1", disaster="flood", media="image",
        observed_at=1,
    )
    payload_h1 = schema.encode(record_h1)
    agent._store.append_received("h1", 1, payload_h1, schema.content_hash(payload_h1))

    # Fires the h0 schedule entry (creating ("h0", 1)), then the probe, then its fetch.
    lines = _step_until(agent, config, _has_retrieved)

    discovered = next(e for e in lines if e["event"] == "probe_discovered")
    assert [(m["origin"], m["seq"]) for m in discovered["matches"]] == [("h0", 1), ("h1", 1)]
    retrieved = next(e for e in lines if e["event"] == "probe_retrieved")
    # If the probe targeted matches[-1] (h1's record) instead, this would be
    # ("h1", 1) and the fetch would fail (no Data for content_name_h1 above).
    assert (retrieved["origin"], retrieved["seq"]) == ("h0", 1)
    assert retrieved["success"] is True


def test_a_probe_due_while_another_is_in_flight_waits_for_it_to_finish(tmp_path: Path):
    """2026-11-02: at most one body fetch is in flight (every eval probe body has the
    same name, so two concurrent fetches' chunks could not be told apart). A probe
    that falls due mid-fetch waits, FIFO, and is discovered only once the earlier
    fetch has settled -- so each probe_idx keeps the order discovered(k),
    retrieved(k), discovered(k+1)."""
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}, {"at_s": 0.2, "zone": "zone1"}],
        chunk_lifetime_ms=500,
    )
    agent = build_agent(config, handle, clock=clock)
    for _ in range(4):  # post-poll clock 0.1 .. 0.4: the second probe is due, the first still in flight
        agent.step()
    assert [e["event"] for e in _read_events(config) if e["event"].startswith("probe_")] == ["probe_discovered"]

    lines = _step_until(agent, config, _has_retrieved)  # first fetch times out (sent 0.1, deadline 0.6)
    handle.packets.append(_FakePacket(is_data=True, name=content_name, payload=b"body", chunk_num=0, end_chunk_num=0))
    lines = _step_until(agent, config, lambda ev: sum(e["event"] == "probe_retrieved" for e in ev) == 2)

    probe_rows = [(e["event"], e["probe_idx"]) for e in lines if e["event"].startswith("probe_")]
    assert probe_rows == [
        ("probe_discovered", 0),
        ("probe_retrieved", 0),
        ("probe_discovered", 1),
        ("probe_retrieved", 1),
    ]
    retrieved = [e for e in lines if e["event"] == "probe_retrieved"]
    assert [(e["success"], e["bytes"]) for e in retrieved] == [(False, 0), (True, 4)]


def test_a_probe_body_is_counted_once_in_bytes_and_never_in_control_bytes(tmp_path: Path):
    """The body's chunk Interest and chunk name+payload go to bytes_sent/received only:
    the final counters line shows them exactly once there and not at all in the
    control counters (2026-10-22 fix; 2026-11-02: the chunk is now consumed inside
    poll(), ahead of _route_data, which would otherwise count it a second time)."""
    content_name = "ccnx:/content/h0/body"
    payload = b"x" * 1000
    handle = _FakeHandle(
        [_FakePacket(), _FakePacket(is_data=True, name=content_name, payload=payload, chunk_num=0, end_chunk_num=0)]
    )
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
    )
    agent = build_agent(config, handle, clock=_FakeClock(0.0))
    _step_until(agent, config, _has_retrieved)
    agent.shutdown()

    counters = _read_events(config)[-1]
    name_len = len(content_name.encode("utf-8"))
    assert _without_ts(counters) == {
        "event": "counters",
        "bytes_sent": name_len,
        "bytes_received": name_len + len(payload),
        "control_bytes_sent": 0,
        "control_bytes_received": 0,
    }


def test_a_stop_request_mid_probe_fetch_ends_the_wait_promptly_and_still_shuts_down(tmp_path: Path):
    """request_stop() landing while a probe's body is mid-fetch must stop the loop
    within one receive() -- a real SIGTERM can land at exactly that point, and
    host_apps only gives a process 2s between SIGTERM and SIGKILL. run() must then
    also exit and shut down (flush events, close the store) rather than needing a
    second, separate SIGTERM, and the unfinished fetch is still reported:
    probe_retrieved(success=False, bytes collected so far) right before the final
    counters line.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _FakePacket(),  # step 1's poll(): then the probe fires and sends chunk 0
            # step 2's poll(): chunk 0 of a longer body, so chunk 1 is requested next
            _FakePacket(is_data=True, name=content_name, payload=b"abc", chunk_num=0, end_chunk_num=None),
        ],
        clock=clock,
        step_s=0.1,
    )
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        chunk_lifetime_ms=2000,
    )
    agent = build_agent(config, handle, clock=clock)

    # Simulate a SIGTERM landing on the third receive(): step 3's poll(), while
    # chunk 1 is awaited.
    real_receive = handle.receive
    calls = {"n": 0}

    def receive_then_stop(timeout_ms: int):
        calls["n"] += 1
        if calls["n"] == 3:
            agent.request_stop()
        return real_receive(timeout_ms)

    handle.receive = receive_then_stop

    agent.run()  # must return promptly, not wait out chunk 1's 2 s lifetime
    assert clock.value == pytest.approx(0.3)

    lines = _read_events(config)
    assert [e["event"] for e in lines[-2:]] == ["probe_retrieved", "counters"]
    assert (lines[-2]["success"], lines[-2]["bytes"], lines[-2]["probe_idx"]) == (False, 3, 0)


def test_stop_at_s_abandons_an_in_progress_probe_when_the_deadline_is_crossed_mid_wait(tmp_path: Path):
    """A probe's body fetch waiting on content that never arrives must not hold
    the loop past stop_at_s: the loop notices the deadline on the receive that
    crosses it and stops (instead of only after the full chunk_lifetime_ms, 2s of
    fake-clock ticks here).

    The abandoned fetch is recorded as probe_retrieved(success=False, bytes=0),
    written at shutdown before the final counters line -- the same representation
    an ordinary unreachable-content failure already uses
    (test_probe_retrieval_failure_does_not_block_the_loop); stop_at_s needs no new
    event shape of its own.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        stop_at_s=0.5,
        chunk_lifetime_ms=2000,
    )
    agent = build_agent(config, handle, clock=clock)

    agent.run()

    # Stopped at the deadline (0.5), nowhere near the 2.1s this chunk's own
    # Interest lifetime would otherwise have run to.
    assert clock.value == pytest.approx(0.5)
    lines = _read_events(config)
    assert [e["event"] for e in lines[-2:]] == ["probe_retrieved", "counters"]
    assert (lines[-2]["success"], lines[-2]["bytes"]) == (False, 0)


def test_a_counters_snapshot_due_mid_probe_is_written_without_waiting_for_the_fetch(tmp_path: Path):
    """2026-11-02: a counters_snapshot_at_s entry that falls due while a probe's
    body is in flight is written in the step that captures it, so it can now
    sit between that probe's probe_discovered and probe_retrieved. That is
    the intended new shape: readers pair the two by probe_idx, not adjacency
    (check.py t1, analyze.node_probe_pairs). Before, the blocking fetch held
    the write back until the probe had returned.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        counters_snapshot_at_s=[0.25],  # falls strictly inside the probe's fetch (sent 0.1, deadline 0.6)
        chunk_lifetime_ms=500,
    )
    agent = build_agent(config, handle, clock=clock)

    lines = _step_until(agent, config, _has_retrieved)

    kinds = [e["event"] for e in lines]
    assert kinds.count("counters_snapshot") == 1
    assert kinds.index("probe_discovered") < kinds.index("counters_snapshot") < kinds.index("probe_retrieved")


def test_a_counters_snapshot_captured_mid_probe_excludes_that_probes_own_chunk_once_it_arrives(
    tmp_path: Path,
):
    """Pins down *where exactly* the capture happens relative to the fetch's chunk:
    before the chunk is counted, not after. Two blank packets (absorbed by steps 1
    and 2's poll()) put the chunk's own Data on the very receive() whose tick
    crosses elapsed 0.25 (step_s=0.1) -- the capture and the chunk's own arrival
    happen on the *same* should_stop()/receive() call inside poll(). If poll()'s
    post-receive should_stop() check were ever moved below the chunk's
    `bytes_received +=`, this chunk's bytes would already be counted by the time
    the snapshot captures, and the first assert below would fail.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    payload = b"a probe's own chunk 0 payload"
    handle = _FakeHandle(
        [
            _FakePacket(),  # step 1's poll(), before the probe fires
            _FakePacket(),  # step 2's poll()
            # step 3's poll() -- this tick (0.2 -> 0.3) crosses elapsed 0.25, on
            # the exact same call that delivers this chunk.
            _FakePacket(is_data=True, name=content_name, payload=payload, chunk_num=0, end_chunk_num=0),
        ],
        clock=clock,
        step_s=0.1,
    )
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        counters_snapshot_at_s=[0.25],
        chunk_lifetime_ms=2000,
    )
    agent = build_agent(config, handle, clock=clock)

    lines = _step_until(agent, config, _has_retrieved)

    retrieved = next(e for e in lines if e["event"] == "probe_retrieved")
    assert retrieved["success"] is True
    snapshot = next(e for e in lines if e["event"] == "counters_snapshot")
    assert snapshot["bytes_received"] == 0  # the chunk hadn't arrived yet when this was captured
    assert agent._transport.bytes_received > 0  # but it has, by the time this step ends


def test_a_counters_snapshot_captured_mid_probe_is_not_lost_when_that_probe_is_what_triggers_stop(
    tmp_path: Path,
):
    """The scenario that defeats a naive 'defer the write to the next step'
    fix: when the very receive() that captures a due counters_snapshot while a
    probe's body is in flight is also what notices stop_at_s has been reached
    (should_stop, Agent._on_receive_boundary, sets the flag), there is no next
    step -- run() sees _stop_requested and goes straight to shutdown(). The
    captured entry must still be written before shutdown's own `counters`
    line, not dropped for want of a later step to flush it.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        counters_snapshot_at_s=[0.5],
        stop_at_s=0.5,  # same instant: one receive boundary notices both
        chunk_lifetime_ms=2000,
    )
    agent = build_agent(config, handle, clock=clock)

    agent.run()

    lines = _read_events(config)
    kinds = [e["event"] for e in lines]
    assert kinds.count("counters_snapshot") == 1, f"the entry was lost: {kinds}"
    assert kinds.index("counters_snapshot") < kinds.index("counters")


def test_run_exits_and_shuts_down_cleanly_once_stop_is_requested(tmp_path: Path):
    """run() exits its loop and shuts down (flush remaining events, write the counters
    line, close the store) once request_stop() has been called -- the SIGTERM path,
    minus the signal delivery itself (see test_install_signal_handlers_requests_a_stop).
    """
    handle = _FakeHandle()
    config = _config(tmp_path)
    agent = build_agent(config, handle, clock=_FakeClock(0.0))
    agent.request_stop()
    agent.run()  # must return, not loop forever

    events_path = Path(config.state_dir) / "events.jsonl"
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert lines[-1]["event"] == "counters"
    assert lines[-1]["bytes_sent"] == 0
    assert lines[-1]["bytes_received"] == 0
    assert lines[-1]["control_bytes_sent"] == 0
    assert lines[-1]["control_bytes_received"] == 0

    # The store connection is closed: a further call must raise, proving close() really ran.
    with pytest.raises(sqlite3.ProgrammingError):
        agent._store.get_progress("h0")


def test_install_signal_handlers_requests_a_stop_without_raising(tmp_path: Path):
    """SIGTERM calls request_stop() rather than the default terminate-the-process behavior.

    Restores pytest's own prior SIGTERM/SIGINT handlers afterward (captured via
    signal.getsignal, not assumed to be SIG_DFL): leaving SIGINT on the OS default
    would make a later Ctrl-C raise KeyboardInterrupt instead of pytest's own handling.
    """
    import os

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)
    handle = _FakeHandle()
    config = _config(tmp_path)
    agent = build_agent(config, handle, clock=_FakeClock(0.0))
    install_signal_handlers(agent)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        assert agent._stop_requested is True
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        signal.signal(signal.SIGINT, previous_sigint)


def test_poll_jitter_rng_is_deterministic_per_node_and_differs_across_nodes():
    """The same node name reproduces the exact same jitter sequence every time; a
    different node name draws a different one -- map.md "2 秒 ±20%" needs real
    per-neighbor jitter, not two hosts polling in exact lockstep, but a run must
    still be reproducible from the node names alone.
    """
    first_h0 = [_poll_jitter_rng("h0")() for _ in range(5)]
    second_h0 = [_poll_jitter_rng("h0")() for _ in range(5)]
    assert first_h0 == second_h0

    h1 = [_poll_jitter_rng("h1")() for _ in range(5)]
    assert first_h0 != h1


def test_build_agent_seeds_the_engine_s_poll_jitter_from_the_node_name(tmp_path: Path):
    """build_agent must not leave the engine's poll_jitter_rng at SyncEngine's own
    zero-jitter default (lambda: 0.5), or every agent would poll on the exact same grid.
    """
    handle = _FakeHandle()
    config = _config(tmp_path)
    agent = build_agent(config, handle, clock=_FakeClock(0.0))
    assert agent._engine._poll_jitter_rng() == random.Random(config.node).random()


# -- state-poll interval choices (stage-2 map "行動と確率") ---------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"state_poll_interval_choices_s": []}, "state_poll_interval_choices_s must be a non-empty list"),
        ({"state_poll_interval_choices_s": 2.0}, "state_poll_interval_choices_s must be a non-empty list"),
        ({"state_poll_interval_choices_s": [1, 0]}, "state_poll_interval_choices_s[1] must be > 0"),
        ({"state_poll_interval_choices_s": [1, True]}, "state_poll_interval_choices_s[1] must be a number"),
        ({"state_poll_interval_choices_s": [1, float("nan")]}, "state_poll_interval_choices_s[1] must be finite"),
        ({"state_poll_interval_choices_s": [1, float("inf")]}, "state_poll_interval_choices_s[1] must be finite"),
        ({"state_poll_interval_choices_s": [float("-inf")]}, "state_poll_interval_choices_s[0] must be > 0"),
        ({"state_poll_interval_choices_s": [1, 2, 1.0]}, "state_poll_interval_choices_s must not contain duplicates"),
        (
            {"state_poll_interval_choices_s": [1, 2], "state_poll_jitter_frac": 0.2},
            "state_poll_interval_choices_s cannot be combined with state_poll_jitter_frac",
        ),
        ({"state_poll_interval_choices_s": [1, 2]}, "state_poll_interval_choices_s requires seed"),
        ({"state_poll_interval_choices_s": [1, 2], "seed": "7"}, "seed must be an integer"),
        ({"state_poll_choice_jitter_frac": 0.1}, "state_poll_choice_jitter_frac requires state_poll_interval_choices_s"),
        (
            {"state_poll_interval_choices_s": [1], "seed": 1, "state_poll_choice_jitter_frac": -0.1},
            "state_poll_choice_jitter_frac must be >= 0",
        ),
        (
            {"state_poll_interval_choices_s": [1], "seed": 1, "state_poll_choice_jitter_frac": 1.0},
            "state_poll_choice_jitter_frac must be < 1",
        ),
        (
            {"state_poll_interval_choices_s": [1], "seed": 1, "state_poll_choice_jitter_frac": float("nan")},
            "state_poll_choice_jitter_frac must be finite",
        ),
        (
            {"state_poll_interval_choices_s": [1], "seed": 1, "state_poll_choice_jitter_frac": True},
            "state_poll_choice_jitter_frac must be a number",
        ),
    ],
)
def test_validate_config_rejects_a_bad_state_poll_interval_choices_s(overrides: dict, message: str):
    """Each malformed choices/seed combination fails with its own exact diagnostic.
    Duplicates matter because the engine records action_prob = 1/len(choices), which
    is only the true probability when every value appears once; a missing seed matters
    because the choice sequence must be reproducible from the run's own seed."""
    raw = _minimal_raw()
    raw.update(overrides)
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


def test_load_config_rejects_a_nan_or_infinity_choice_written_as_json(tmp_path: Path):
    """Python's json reads the NaN/Infinity literals, so a config file can carry them;
    they must be refused there too, not only when built in Python."""
    for literal in ("NaN", "Infinity"):
        path = tmp_path / f"{literal}.json"
        text = json.dumps({**_minimal_raw(), "seed": 1, "state_poll_interval_choices_s": [1.0, 2.0]})
        path.write_text(text.replace("[1.0, 2.0]", f"[1.0, {literal}]"), encoding="utf-8")
        with pytest.raises(ConfigError) as exc_info:
            load_config(str(path))
        assert str(exc_info.value) == "state_poll_interval_choices_s[1] must be finite"


def test_validate_config_carries_choices_as_floats_and_the_seed():
    """Valid choices reach SyncConfig as a float tuple (so interval_s serializes as
    e.g. 2.0, like stage 1's), and the seed reaches the AgentConfig."""
    raw = _minimal_raw()
    raw["state_poll_interval_choices_s"] = [1, 2, 4.5]
    raw["seed"] = 7
    config = validate_config(raw)
    assert config.seed == 7
    assert build_sync_config(config).state_poll_interval_choices_s == (1.0, 2.0, 4.5)


def test_validate_config_leaves_choices_unset_and_seed_none_by_default():
    """A stage-1 config (no choices, no seed) keeps the jittered policy."""
    config = validate_config(_minimal_raw())
    assert config.seed is None
    assert build_sync_config(config).state_poll_interval_choices_s is None


def test_poll_choice_rng_is_deterministic_per_seed_and_node():
    """The same (seed, node) reproduces the same draws; changing either the seed or
    the node draws a different sequence -- unlike _poll_jitter_rng, a seed sweep
    really does vary the poll actions."""
    first = [_poll_choice_rng(7, "h0")() for _ in range(5)]
    assert first == [_poll_choice_rng(7, "h0")() for _ in range(5)]
    assert first != [_poll_choice_rng(8, "h0")() for _ in range(5)]
    assert first != [_poll_choice_rng(7, "h1")() for _ in range(5)]


def test_validate_config_carries_the_choice_jitter_and_defaults_it_to_0_1():
    """A given j reaches SyncConfig; with choices but no j, SyncConfig's 0.1 applies."""
    raw = _minimal_raw()
    raw.update(state_poll_interval_choices_s=[0.5], seed=1, state_poll_choice_jitter_frac=0)
    assert build_sync_config(validate_config(raw)).state_poll_choice_jitter_frac == 0.0
    del raw["state_poll_choice_jitter_frac"]
    assert build_sync_config(validate_config(raw)).state_poll_choice_jitter_frac == 0.1


def test_poll_choice_jitter_rng_is_its_own_stream_per_seed_and_node():
    """The jitter stream is reproducible per (seed, node), differs across seeds and
    nodes, and is not the choice stream itself."""
    first = [_poll_choice_jitter_rng(7, "h0")() for _ in range(5)]
    assert first == [_poll_choice_jitter_rng(7, "h0")() for _ in range(5)]
    assert first != [_poll_choice_jitter_rng(8, "h0")() for _ in range(5)]
    assert first != [_poll_choice_jitter_rng(7, "h1")() for _ in range(5)]
    assert first != [_poll_choice_rng(7, "h0")() for _ in range(5)]


def test_build_agent_wires_the_choice_jitter_rng_from_seed_and_node(tmp_path: Path):
    """build_agent hands the engine the (seed, node) jitter stream, not the default."""
    config = _config(tmp_path, neighbors=["h1"], state_poll_interval_choices_s=[0.5], seed=7)
    agent = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))
    assert agent._engine._poll_choice_jitter_rng() == random.Random("state_poll_interval_jitter:7:h0").random()


def _chosen_intervals(tmp_path: Path, seed: int, node: str = "h0") -> list[tuple[float, float]]:
    """Build one agent with choices (1, 2, 4) and `seed`, tick its engine through 30
    polls to h1, and return each state_poll decision's (interval_s, action_prob)."""
    config = _config(
        tmp_path / f"{node}-seed{seed}",
        node=node,
        neighbors=["h1"] if node != "h1" else ["h0"],
        state_poll_interval_choices_s=[1, 2, 4],
        seed=seed,
    )
    agent = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))
    engine = agent._engine
    rows: list[tuple[float, float]] = []
    now = 0.0
    while len(rows) < 30:
        engine.on_tick(now)
        for event in engine.drain_events():
            if event["event"] == "decision" and event["kind"] == "state_poll":
                rows.append((event["action"]["interval_s"], event["action_prob"]))
                now += event["action"]["applied_interval_s"]
    return rows


def test_build_agent_draws_choices_from_the_run_seed_and_node(tmp_path: Path):
    """End to end through build_agent: every chosen interval is one of the choices
    with action_prob exactly 1/3; the same seed and node reproduce the sequence and a
    different seed changes it."""
    rows = _chosen_intervals(tmp_path, seed=7)
    assert {interval for interval, _ in rows} <= {1.0, 2.0, 4.0}
    assert {prob for _, prob in rows} == {1 / 3}
    assert rows == _chosen_intervals(tmp_path / "again", seed=7)
    assert rows != _chosen_intervals(tmp_path, seed=8)


def test_built_agents_keep_every_applied_interval_within_the_jitter_bounds(tmp_path: Path):
    """End to end through build_agent with the default j = 0.1: each applied interval
    lies in [0.9, 1.1] times its chosen value, and the jitter is actually applied."""
    config = _config(tmp_path, neighbors=["h1"], state_poll_interval_choices_s=[1, 2, 4], seed=7)
    engine = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))._engine
    ratios = []
    now = 0.0
    while len(ratios) < 200:
        engine.on_tick(now)
        for event in engine.drain_events():
            if event["event"] == "decision" and event["kind"] == "state_poll":
                ratios.append(event["action"]["applied_interval_s"] / event["action"]["interval_s"])
                now += event["action"]["applied_interval_s"]
    assert all(0.9 <= r <= 1.1 for r in ratios)
    assert len(set(ratios)) == 200


def _coincident_fraction(tmp_path: Path, jitter_frac: float) -> float:
    """Two agents (h0, h1) with a single 0.5 s choice, seed 1, ticked at the same
    instants every 10 ms for 60 s: the fraction of h0's polls with an h1 poll
    within 10 ms."""
    sent: dict[str, list[int]] = {}
    engines = {}
    for node in ("h0", "h1"):
        config = _config(
            tmp_path / f"{node}-{jitter_frac}",
            node=node,
            neighbors=["h2"],
            state_poll_interval_choices_s=[0.5],
            seed=1,
            state_poll_choice_jitter_frac=jitter_frac,
        )
        engines[node] = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))._engine
        sent[node] = []
    for i in range(6001):
        for node, engine in engines.items():
            engine.on_tick(i * 0.01)
            sent[node] += [e["ts_ms"] for e in engine.drain_events() if e.get("kind") == "state_poll"]
    return sum(1 for t in sent["h0"] if any(abs(t - u) <= 10 for u in sent["h1"])) / len(sent["h0"])


def test_a_single_choice_with_jitter_no_longer_polls_in_lock_step(tmp_path: Path):
    """The trial's failure mode: agents starting together with one fixed interval poll in
    exact lock-step forever (j = 0: every poll coincides). With j = 0.1 their phases
    drift apart and coincidences fall to about what chance gives (7 of 119 here)."""
    assert _coincident_fraction(tmp_path, 0.0) == 1.0
    assert _coincident_fraction(tmp_path, 0.1) < 0.2


def test_two_agents_converge_their_stores_over_cross_wired_fake_handles(tmp_path: Path):
    """Two agents, each driven by its own fake handle that this test manually bridges to
    the other's, converge: h0's own record reaches h1 and h1's reaches h0, through the
    real engine, store and CefpycoTransport end to end on both sides -- not just one leg
    of the round trip tested in isolation, as the other tests in this file do.
    """
    clock = _FakeClock(0.0)
    handle0 = _FakeHandle()
    handle1 = _FakeHandle()
    config0 = _config(
        tmp_path / "h0",
        node="h0",
        neighbors=["h1"],
        schedule=[
            {"at_s": 0, "content_name": "ccnx:/content/h0/a", "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
    )
    config1 = _config(
        tmp_path / "h1",
        node="h1",
        neighbors=["h0"],
        schedule=[
            {"at_s": 0, "content_name": "ccnx:/content/h1/a", "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
    )
    agent0 = build_agent(config0, handle0, clock=clock)
    agent1 = build_agent(config1, handle1, clock=clock)

    def _bridge(sender: _FakeHandle, receiver: _FakeHandle) -> None:
        """Deliver everything `sender` has sent since the last bridge call into `receiver`'s queue."""
        while sender.sent_interests:
            name, _chunk_num, _lifetime = sender.sent_interests.pop(0)
            receiver.packets.append(_FakePacket(is_interest=True, name=name))
        while sender.sent_data:
            name, payload, _chunk_num, _expiry, _cache_time = sender.sent_data.pop(0)
            receiver.packets.append(_FakePacket(is_data=True, name=name, payload=payload))

    for _round in range(10):
        # Drain each side's queue fully before bridging again: step() reads at most one
        # packet per call, so a round that only steps once per side would let the queue
        # grow without bound instead of ever catching up to what the other side just sent.
        while handle0.packets:
            agent0.step()
        while handle1.packets:
            agent1.step()
        agent0.step()  # also let on_tick fire once with an empty queue, to plan new fetches
        agent1.step()
        _bridge(handle0, handle1)
        _bridge(handle1, handle0)
        clock.value += 3.0  # past state_poll_interval_s even at its full +20% jitter

    assert agent0._store.get_progress("h1").hi == 1
    assert agent1._store.get_progress("h0").hi == 1
    assert agent0._store.get_record("h1", 1) == agent1._store.get_record("h1", 1)
    assert agent1._store.get_record("h0", 1) == agent0._store.get_record("h0", 1)


# -- restart re-fire: a second life on the same state_dir must not redo the first's work ---


def test_a_second_life_on_the_same_state_dir_creates_no_duplicate_records_and_reprobes_nothing_past(
    tmp_path: Path,
):
    """Two lives of the same node, same config, same state_dir (ReCefore's host_apps
    gives no other way to stop/restart one host app than SIGTERM then relaunch): the
    first life runs two schedule entries and one probe, then stops (shutdown(), the
    same flush+close a real SIGTERM's run() does); a second life, built fresh against
    the same state_dir and a later clock, must not recreate the two already-made
    records and must not re-emit the already-run probe -- but it must still run the
    schedule entry and probe that are genuinely new in this life.
    """
    clock = _FakeClock(0.0)
    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 1, "content_name": "ccnx:/content/h0/a", "zone": "zone1", "disaster": "flood", "media": "image"},
            {"at_s": 2, "content_name": "ccnx:/content/h0/b", "zone": "zone1", "disaster": "flood", "media": "image"},
            {"at_s": 10, "content_name": "ccnx:/content/h0/c", "zone": "zone1", "disaster": "flood", "media": "image"},
        ],
        probes=[{"at_s": 1, "zone": "zone1"}, {"at_s": 10, "zone": "zone1"}],
    )

    # First life: elapsed reaches 3s, so only the at_s=1 and at_s=2 schedule entries
    # and the at_s=1 probe are due; at_s=10 entries are not reached yet. The probe's
    # body fetch has nothing to retrieve (no Data queued) and is still in flight
    # when this life shuts down, so shutdown() settles it as a failure.
    handle1 = _FakeHandle([], clock=clock, step_s=0.2)
    agent1 = build_agent(config, handle1, clock=clock)
    clock.value = 3.0
    agent1.step()
    agent1.shutdown()  # same flush+close a real SIGTERM's run() would have done

    events_path = Path(config.state_dir) / "events.jsonl"
    first_life = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [(e["origin"], e["seq"]) for e in first_life if e["event"] == "record_created"] == [
        ("h0", 1),
        ("h0", 2),
    ]
    assert len([e for e in first_life if e["event"] == "probe_discovered"]) == 1
    # 2026-11-02: the in-flight fetch is reported before this life's counters line.
    assert [e["event"] for e in first_life[-2:]] == ["probe_retrieved", "counters"]
    assert (first_life[-2]["success"], first_life[-2]["probe_idx"]) == (False, 0)

    # Second life: a fresh Agent/CefpycoTransport/EventWriter (a real relaunch would
    # reopen events.jsonl too) built against the *same* state_dir, with elapsed
    # already at 20s by the time it first steps -- every at_s <= 20 entry would be
    # "due" if nothing were skipped, including the two already fired in the first life.
    handle2 = _FakeHandle([], clock=clock, step_s=0.2)
    agent2 = build_agent(config, handle2, clock=clock)
    clock.value = 20.0
    agent2.step()

    second_life = [json.loads(line) for line in events_path.read_text().splitlines()][len(first_life) :]
    created_second = [e for e in second_life if e["event"] == "record_created"]
    # Only the at_s=10 entry ("c", seq 3) is new in this life; seq 1/2 must not reappear.
    assert [(e["origin"], e["seq"]) for e in created_second] == [("h0", 3)]
    assert agent2._store.get_progress("h0").hi == 3  # 2 from the first life + 1 new, never 4+

    discovered_second = [e for e in second_life if e["event"] == "probe_discovered"]
    # Only the at_s=10 probe is new; the at_s=1 probe must not re-fire.
    assert len(discovered_second) == 1
    # probe_idx is the probe's index in the node's whole schedule, read from the
    # store's persisted cursor, so it stays stable across the restart.
    assert discovered_second[0]["probe_idx"] == 1


def test_stop_at_s_ends_the_loop_exactly_as_sigterm_would_after_the_last_due_step(tmp_path: Path):
    """Once elapsed time reaches stop_at_s, run() stops -- same final-counters-then-
    close shutdown a real SIGTERM's run() loop does.

    state_poll_interval_s=0.3 (jitter_frac=0, so exactly 0.3, not +/-20%) and the
    handle's clock advancing 0.3s per poll() put a state-poll due at exactly
    0.3 and another at exactly 0.6 -- the same instant stop_at_s=0.6 is reached.
    Step 1 (pre-poll elapsed 0.0, < 0.6) polls to 0.3 and sends the first poll.
    Step 2 (pre-poll elapsed 0.3, still < 0.6, so poll() is still allowed to
    start) polls to 0.6 -- but unlike a real SIGTERM, which would let a step
    already in progress finish, stop_at_s is a measurement-window boundary:
    poll()'s own should_stop() check (right after its receive() returns, see
    CefpycoTransport.poll()) notices 0.6 has been reached immediately, before
    dispatch/on_tick ever run for this step, so this step sends nothing at
    all. Only step 1's Interest ever goes out.
    """
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.3)
    config = _config(
        tmp_path, neighbors=["h1"], stop_at_s=0.6, state_poll_interval_s=0.3, state_poll_jitter_frac=0.0
    )
    agent = build_agent(config, handle, clock=clock)

    agent.run()

    # Two receive() calls happened (step 1's and step 2's -- the second is
    # what carries the clock to 0.6 and is itself what notices the
    # deadline), but a third never does: that would have ticked the clock to
    # 0.9 and sent a third Interest once the next 0.3s interval elapsed.
    assert len(handle.receive_timeout_calls) == 2
    assert clock.value == 0.6

    # Only step 1's poll went out; step 2's own poll is held back by the
    # deadline it crossed getting there -- this is exactly the leak the
    # 2026-10-23 fix closes (see _on_receive_boundary's docstring).
    assert len(handle.sent_interests) == 1
    sent_bytes = sum(len(name.encode("utf-8")) for name, _, _ in handle.sent_interests)

    events_path = Path(config.state_dir) / "events.jsonl"
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    counters = [e for e in lines if e["event"] == "counters"]
    assert len(counters) == 1
    assert (
        counters[0]["bytes_sent"],
        counters[0]["bytes_received"],
        counters[0]["control_bytes_sent"],
        counters[0]["control_bytes_received"],
    ) == (sent_bytes, 0, sent_bytes, 0)


def test_stop_at_s_sends_no_bytes_after_the_deadline_when_a_receive_wait_crosses_it(tmp_path: Path):
    """A receive wait that straddles stop_at_s (starts before it, returns
    after it) must not let this step go on to tick and send -- even though
    the step itself started while still before the deadline.

    state_poll_interval_s=0.2 (no jitter) and step_s=0.3 on the fake handle
    put a state-poll due at elapsed 0.2 and another at 0.4, with stop_at_s=0.5
    landing strictly between them. Step 1's poll() carries the clock from 0.0
    to 0.3 (not yet past 0.5), ticks, and sends the first Interest. Step 2's
    poll() carries the clock from 0.3 to 0.6 -- past 0.5 -- and under the
    pre-fix code this step still ticked at elapsed 0.6 and sent the second
    poll anyway. Every Interest's own send time is recorded (the clock
    reading at the moment send_interest is actually called) to pin that none
    of them lands at or after the deadline, not just that the final count is
    right.
    """
    clock = _FakeClock(0.0)
    sent_at: list[float] = []

    class _TimestampingHandle(_FakeHandle):
        def send_interest(self, name: str, chunk_num: int, lifetime: int) -> None:
            sent_at.append(clock.value)
            super().send_interest(name, chunk_num, lifetime)

    handle = _TimestampingHandle([], clock=clock, step_s=0.3)
    config = _config(
        tmp_path, neighbors=["h1"], stop_at_s=0.5, state_poll_interval_s=0.2, state_poll_jitter_frac=0.0
    )
    agent = build_agent(config, handle, clock=clock)

    agent.step()  # clock 0.0 -> 0.3, ticks and sends the first poll (due at 0.2)
    assert not agent._stop_requested
    agent.step()  # clock 0.3 -> 0.6, crossing stop_at_s=0.5 inside this step's own receive wait

    assert clock.value == 0.6
    assert agent._stop_requested
    assert sent_at == [0.3]
    assert all(t < 0.5 for t in sent_at), f"an Interest was sent at or after the deadline: {sent_at}"


def test_a_relaunched_life_with_stop_at_s_already_past_stops_immediately(tmp_path: Path):
    """A relaunched life (same config, same state_dir, ReCefore's host_apps contract
    giving no other way to stop/start one host app than SIGTERM then relaunch)
    whose clock is already past t0+stop_at_s on its very first step must not poll
    or tick at all -- just write its own `counters` line (all-zero: nothing was
    ever sent or received in this life) and stop.
    """
    clock = _FakeClock(0.0)
    config = _config(tmp_path, neighbors=["h1"], stop_at_s=100.0)

    handle1 = _FakeHandle()
    agent1 = build_agent(config, handle1, clock=clock)
    clock.value = 1.0  # well before stop_at_s=100
    agent1.step()
    agent1.shutdown()

    events_path = Path(config.state_dir) / "events.jsonl"
    first_life = [json.loads(line) for line in events_path.read_text().splitlines()]

    clock.value = 150.0  # already past t0+stop_at_s=100 before life 2 is even built
    handle2 = _FakeHandle()
    agent2 = build_agent(config, handle2, clock=clock)
    agent2.run()

    assert handle2.sent_interests == []
    second_life = [json.loads(line) for line in events_path.read_text().splitlines()][len(first_life) :]
    # agent_start (written at construction, life 2's own) then counters
    # (written at shutdown) -- nothing else, since this life never polled
    # or ticked at all.
    assert [e["event"] for e in second_life] == ["agent_start", "counters"]
    counters = second_life[1]
    assert (
        counters["bytes_sent"],
        counters["bytes_received"],
        counters["control_bytes_sent"],
        counters["control_bytes_received"],
    ) == (0, 0, 0, 0)


def test_counters_snapshot_fires_once_per_entry_when_its_time_comes(tmp_path: Path):
    """Each counters_snapshot_at_s entry emits exactly one counters_snapshot event,
    not before its own at_s and not more than once."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle()  # no neighbors, no clock wiring: fully manual timing
    config = _config(tmp_path, counters_snapshot_at_s=[0.5, 1.0])
    agent = build_agent(config, handle, clock=clock)
    events_path = Path(config.state_dir) / "events.jsonl"

    clock.value = 0.3
    agent.step()
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [e["event"] for e in lines] == ["agent_start"]  # neither entry is due yet

    clock.value = 0.5
    agent.step()
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [e["event"] for e in lines] == ["agent_start", "counters_snapshot"]

    clock.value = 1.0
    agent.step()
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [e["event"] for e in lines] == ["agent_start", "counters_snapshot", "counters_snapshot"]


def test_counters_snapshot_reports_this_lifes_current_byte_counters(tmp_path: Path):
    """A counters_snapshot event's four byte fields are this life's own transport
    counters as of the end of the previous step (see _drain_counters_snapshots'
    own docstring for why not this step's own tick) -- not placeholders, and not
    the counters at shutdown.
    """
    clock = _FakeClock(0.0)
    handle = _FakeHandle()
    config = _config(tmp_path, neighbors=["h1"], counters_snapshot_at_s=[1.0])
    agent = build_agent(config, handle, clock=clock)
    events_path = Path(config.state_dir) / "events.jsonl"

    clock.value = 0.0
    agent.step()  # sends the first state-request Interest to h1 (due immediately)
    bytes_sent_so_far = agent._transport.bytes_sent
    assert bytes_sent_so_far > 0

    clock.value = 1.0
    agent.step()  # counters_snapshot_at_s[0]=1.0 fires, drained before this step's own tick
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    snapshots = [e for e in lines if e["event"] == "counters_snapshot"]
    assert len(snapshots) == 1
    assert (
        snapshots[0]["bytes_sent"],
        snapshots[0]["bytes_received"],
        snapshots[0]["control_bytes_sent"],
        snapshots[0]["control_bytes_received"],
    ) == (bytes_sent_so_far, 0, bytes_sent_so_far, 0)
    assert snapshots[0]["ts_ms"] == 1000


def test_counters_snapshot_excludes_a_send_whose_receive_wait_crossed_the_snapshot_time(tmp_path: Path):
    """A receive wait that starts before counters_snapshot_at_s but returns
    after it must not let the snapshot include bytes this same step's own
    on_tick is about to send.

    state_poll_interval_s=0.2 (no jitter) and step_s=0.3 on the fake handle
    put a state-poll due at elapsed 0.2 and another at 0.5, with the snapshot
    at 0.5 landing exactly on that second poll's own due time. Step 1's
    poll() carries the clock from 0.0 to 0.3 (not yet at 0.5) and sends the
    first Interest. Step 2's poll() carries the clock from 0.3 to 0.6,
    crossing 0.5 -- the pre-fix code only drained the snapshot against the
    pre-poll `now` (0.3, not yet due) and would not have taken it until the
    *next* step, by which point step 2's own second send had already landed
    in the counters it reports.
    """
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.3)
    config = _config(
        tmp_path, neighbors=["h1"], counters_snapshot_at_s=[0.5], state_poll_interval_s=0.2,
        state_poll_jitter_frac=0.0,
    )
    agent = build_agent(config, handle, clock=clock)

    agent.step()  # clock 0.0 -> 0.3, sends the first poll (due at 0.2)
    bytes_sent_after_step1 = agent._transport.bytes_sent
    assert bytes_sent_after_step1 > 0

    agent.step()  # clock 0.3 -> 0.6, crossing the 0.5 snapshot time inside this step's own receive wait

    events_path = Path(config.state_dir) / "events.jsonl"
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    snapshots = [e for e in lines if e["event"] == "counters_snapshot"]
    assert len(snapshots) == 1
    # The snapshot reports step 1's bytes only -- not step 2's own second send,
    # which happens after the snapshot is taken (see on the next assert).
    assert snapshots[0]["bytes_sent"] == bytes_sent_after_step1
    assert agent._transport.bytes_sent > bytes_sent_after_step1


def test_a_counters_snapshot_entry_exactly_at_stop_at_s_still_fires_before_the_stop(tmp_path: Path):
    """A counters_snapshot_at_s entry due at exactly the same instant as
    stop_at_s still fires on the step that notices the deadline, and its four
    byte fields exactly match the final `counters` line shutdown() writes --
    nothing more is ever sent once _on_receive_boundary has drained the
    snapshot and found the deadline reached in the same call, so the two
    lines describe the identical state.
    """
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.3)
    config = _config(
        tmp_path, neighbors=["h1"], stop_at_s=0.5, counters_snapshot_at_s=[0.5],
        state_poll_interval_s=0.2, state_poll_jitter_frac=0.0,
    )
    agent = build_agent(config, handle, clock=clock)

    agent.run()  # step 1 polls to 0.3 and sends; step 2's poll crosses 0.5, snapshotting then stopping

    events_path = Path(config.state_dir) / "events.jsonl"
    all_lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    # Step 1's on_tick also emits its own "decision" event (it decides to poll
    # h1's state) -- irrelevant to this test, which only cares about the two
    # counters-shaped lines and their relative order.
    lines = [e for e in all_lines if e["event"] in ("counters_snapshot", "counters")]
    assert [e["event"] for e in lines] == ["counters_snapshot", "counters"]
    snapshot, counters = lines
    fields = ("bytes_sent", "bytes_received", "control_bytes_sent", "control_bytes_received")
    assert tuple(snapshot[f] for f in fields) == tuple(counters[f] for f in fields)
    assert snapshot["bytes_sent"] > 0  # step 1's send did happen, so this pins down a non-trivial match
    # Both lines matching is not enough on its own -- the pre-fix code also
    # ended up with snapshot == counters (just one step late, after *both*
    # sends). Only step 1's Interest (due at 0.2) must ever have gone out;
    # step 2's own poll (due at 0.5, the same instant as the deadline) must
    # never have been sent at all.
    assert len(handle.sent_interests) == 1


def test_a_counters_snapshot_entry_exactly_at_a_fresh_lifes_start_still_fires(tmp_path: Path):
    """An entry whose at_s exactly equals elapsed time at construction is not
    'already past' (strict '<', not '<=' -- see Agent.__init__'s own comment): it
    is still due on this life's very first step, same as in an uninterrupted run.
    """
    clock = _FakeClock(2.0)
    config = _config(tmp_path, t0_ms=2000, counters_snapshot_at_s=[0.0])  # elapsed at construction: 0.0
    handle = _FakeHandle()
    agent = build_agent(config, handle, clock=clock)
    agent.step()
    events_path = Path(config.state_dir) / "events.jsonl"
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [e["event"] for e in lines] == ["agent_start", "counters_snapshot"]


def test_a_restarted_life_skips_counters_snapshot_entries_already_past(tmp_path: Path):
    """counters_snapshot_at_s has no store-backed progress cursor (byte counters are
    process-local, reset to 0 each life): an entry whose at_s has already elapsed
    by the time a relaunched life first constructs its Agent must never fire at
    all in that life -- re-emitting it would report this life's own
    fresh-from-zero counters under a timestamp that belongs to a different life
    entirely.
    """
    clock = _FakeClock(0.0)
    config = _config(tmp_path, counters_snapshot_at_s=[1.0, 5.0])

    handle1 = _FakeHandle()
    agent1 = build_agent(config, handle1, clock=clock)
    clock.value = 1.0
    agent1.step()  # the at_s=1.0 entry fires in life 1
    agent1.shutdown()

    events_path = Path(config.state_dir) / "events.jsonl"
    first_life = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [e["event"] for e in first_life] == ["agent_start", "counters_snapshot", "counters"]

    # Second life: the clock is already at 20s (past both entries) *before* this
    # life's Agent is even constructed -- the filter must see this life's own
    # start time, not life 1's.
    clock.value = 20.0
    handle2 = _FakeHandle()
    agent2 = build_agent(config, handle2, clock=clock)
    agent2.step()

    second_life = [json.loads(line) for line in events_path.read_text().splitlines()][len(first_life) :]
    # Life 2's own agent_start (unconditional, at construction) -- nothing
    # else, since both counters_snapshot entries are already past by then.
    assert [e["event"] for e in second_life] == ["agent_start"]


def test_build_agent_fails_at_startup_when_the_schedule_is_shorter_than_the_persisted_own_record_count(
    tmp_path: Path,
):
    """A state_dir already holding more own records than the given config's schedule
    has entries is not a timing question -- it is the config no longer matching the
    state_dir it was paired with (e.g. the wrong config file after an edit). This
    must fail at startup with an exact diagnostic, not silently run a truncated
    schedule or crash later on a negative slice doing something unintended.
    """
    import os

    config = _config(
        tmp_path,
        schedule=[
            {"at_s": 1, "content_name": "ccnx:/content/h0/a", "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
    )
    os.makedirs(config.state_dir, exist_ok=True)
    pre_seeded = Store(Path(config.state_dir) / "index.db")
    pre_seeded.append_own(
        origin="h0", content_name="x", zone="zone1", disaster="flood", media="image", observed_at=1
    )
    pre_seeded.append_own(
        origin="h0", content_name="y", zone="zone1", disaster="flood", media="image", observed_at=2
    )
    pre_seeded.close()

    handle = _FakeHandle()
    with pytest.raises(ConfigError) as exc_info:
        build_agent(config, handle, clock=_FakeClock(0.0))
    assert str(exc_info.value) == "h0: state_dir already holds 2 own record(s) but schedule has only 1 entries"


# -- 2026-10-23 regression (external review, P1 #1): engine event ts_ms is the
# processing time, not the flush time --------------------------------------


def _run_store_during_probe_wait(tmp_path: Path):
    """Run a real h0 agent that, while its probe's body fetch is in flight, receives
    and stores a record fetched from neighbor h1 -- the shape the external review's
    repro used (SyncEngine.on_record queued record_stored while this node's probe
    was blocked in what was then a synchronous content fetch, and that queued event
    was not flushed to events.jsonl until the probe returned). 2026-11-02: the fetch
    no longer blocks, so the record is now flushed in the same step that stored it,
    before the fake clock moves; the two tests below still pin the outcome but no
    longer tell a processing-time stamp from a write-time one.
    test_record_stored_still_queued_when_stop_at_s_passes_keeps_its_processing_time
    is the one that does.

    The clock starts at 129.7s (chosen so the in-flight record's own processing time
    lands at 129.9s -- inside evalgen's stage-1 [10s, 130s] measurement window -- while
    the probe's fetch only gives up once its 0.4 s chunk lifetime has run out, past
    the window's close) specifically so the two tests built on this scenario (ts_ms
    correctness, and evalagg non-censoring) both exercise the exact boundary the
    review's repro crossed.

    Returns (config, agent) once the probe's probe_retrieved has been written.
    """
    content_name = "ccnx:/content/h0/body"
    clock = _FakeClock(129.7)
    record = schema.IndexRecord(
        origin="h1", seq=1, content_name="ccnx:/content/h1/1", zone="zone1", disaster="flood", media="image",
        observed_at=1,
    )
    payload = schema.encode(record)
    fetch_name = names.build_record_name("g", "h1", "h1", 1)
    handle = _FakeHandle(
        [
            _FakePacket(),  # absorbed by the first step()'s poll(); then the probe fires
            # Arrives on the next step()'s poll(), strictly inside the probe's
            # fetch, at clock 129.9s: this is the record this test is about.
            _FakePacket(is_data=True, name=fetch_name, payload=payload),
        ],
        clock=clock,
        step_s=0.1,
    )
    config = _config(
        tmp_path,
        neighbors=["h1"],
        schedule=[
            {"at_s": 0, "content_name": content_name, "zone": "zone1", "disaster": "flood", "media": "image"}
        ],
        probes=[{"at_s": 0, "zone": "zone1"}],
        chunk_lifetime_ms=400,
    )
    agent = build_agent(config, handle, clock=clock)
    # Preload the tracker with h1 advertising (h1, 1) as missing -- the same
    # shortcut test_engine.py's own on_tick/decision tests use to put a
    # fetch in flight without first driving a real state_rx round trip.
    agent._engine._tracker.observe_state("h1", "h1", hi=1, extra=())

    _step_until(agent, config, _has_retrieved)  # on_tick sends the record fetch; the probe's body fetch spans it
    return config, agent


def test_record_stored_during_a_probes_content_wait_gets_its_own_processing_time(tmp_path: Path):
    """The record fetched from h1 while this node's probe body is in flight must log
    ts_ms = 129900 (the clock reading when SyncEngine.on_record actually ran), never
    the later clock reading at which the probe's fetch gives up -- the external
    review's exact repro (its own numbers: a store at 125.1s logged as 127s).
    """
    config, _agent = _run_store_during_probe_wait(tmp_path)
    events_path = Path(config.state_dir) / "events.jsonl"
    lines = [json.loads(line) for line in events_path.read_text().splitlines()]
    stored = next(e for e in lines if e["event"] == "record_stored")
    assert stored["ts_ms"] == 129_900
    retrieved = next(e for e in lines if e["event"] == "probe_retrieved")
    assert retrieved["success"] is False
    assert retrieved["ts_ms"] > 130_000  # the fetch really did outlast the window's close


def test_evalagg_does_not_censor_a_store_whose_processing_time_lands_before_window_end(tmp_path: Path):
    """Feeding h0's real events.jsonl from the scenario above into evalagg.analyze_run,
    with window_end_ms = 130000 (evalgen's own stage-1 WINDOW_END_S), the (h1, 1) store
    must be read as delivered (129900 <= 130000), not censored.

    Before this fix, record_stored's ts_ms would have been the flush-time 130200 --
    strictly past window_end_ms -- and this same row would have come back censored
    with no delivery latency at all, exactly the "in-window store misclassified as
    cut off" the review flagged.
    """
    config, _agent = _run_store_during_probe_wait(tmp_path)

    run_dir = tmp_path / "run"
    h0_src = Path(config.state_dir) / "events.jsonl"
    h0_dst = run_dir / "debug" / "node_dirs" / "h0" / "semindex" / "events.jsonl"
    h0_dst.parent.mkdir(parents=True)
    h0_dst.write_text(h0_src.read_text())

    # h1 is not a real agent in this test; its own events.jsonl only needs
    # the one line _created_ts_by_key actually reads: when it created the
    # record h0 goes on to fetch and store. 60s mirrors the review's own
    # repro ("60秒に作られたレコード").
    h1_dst = run_dir / "debug" / "node_dirs" / "h1" / "semindex" / "events.jsonl"
    h1_dst.parent.mkdir(parents=True)
    h1_dst.write_text(json.dumps({"event": "record_created", "origin": "h1", "seq": 1, "ts_ms": 60_000}) + "\n")

    run = evalagg.analyze_run(0.0, 1, str(run_dir))
    assert run.t0_source == "agent_start"

    rows = {(r["origin"], r["seq"], r["node"]): r for r in run.discovery_rows}
    row = rows[("h1", 1, "h0")]
    assert row["censored"] is False, row
    assert row["latency_ms"] == pytest.approx(69_900.0)


def test_record_stored_still_queued_when_stop_at_s_passes_keeps_its_processing_time(tmp_path: Path):
    """A record_stored queued at 129.9s whose flush only happens after the clock has
    moved past stop_at_s (= evalgen.WINDOW_END_S, 130s) must log ts_ms = 129900, and
    evalagg must judge the window/censoring rule on that, not on the flush time.

    2026-11-02: once the probe fetch stopped blocking, the record_stored in
    _run_store_during_probe_wait's scenario is flushed in the very step that
    queued it, before the fake clock moves, so the two tests above pass even if
    ts_ms were stamped at write time. This test keeps the event queued across a
    clock advance instead: on_record is wrapped to let 0.3s pass after it queues
    (standing in for the store's own write cost), the step's post-poll boundary
    check then sees elapsed >= stop_at_s and returns without draining, and only
    shutdown() writes the line -- at clock 130.2s, past the window's end. A
    write-time stamp would log 130200 and evalagg would censor the row.
    """
    clock = _FakeClock(129.7)
    record = schema.IndexRecord(
        origin="h1", seq=1, content_name="ccnx:/content/h1/1", zone="zone1", disaster="flood", media="image",
        observed_at=1,
    )
    fetch_name = names.build_record_name("g", "h1", "h1", 1)
    handle = _FakeHandle(
        [
            _FakePacket(),  # first step: nothing arrives; on_tick then sends the record fetch
            _FakePacket(is_data=True, name=fetch_name, payload=schema.encode(record)),  # second step, at 129.9s
        ],
        clock=clock,
        step_s=0.1,
    )
    config = _config(tmp_path, neighbors=["h1"], stop_at_s=evalgen.WINDOW_END_S)
    agent = build_agent(config, handle, clock=clock)
    # Same tracker shortcut as _run_store_during_probe_wait: put (h1, 1) in flight
    # without first driving a real state_rx round trip.
    agent._engine._tracker.observe_state("h1", "h1", hi=1, extra=())

    real_on_record = agent._engine.on_record

    def on_record_then_time_passes(name, payload, now):
        real_on_record(name, payload, now)
        clock.tick(0.3)

    agent._engine.on_record = on_record_then_time_passes

    agent.step()
    agent.step()
    assert clock() == pytest.approx(130.2)
    # Still queued: the step that stored it returned at the stop boundary without draining.
    assert [e for e in _read_events(config) if e["event"] == "record_stored"] == []
    agent.shutdown()

    events = _read_events(config)
    stored = next(e for e in events if e["event"] == "record_stored")
    assert stored["ts_ms"] == 129_900

    run_dir = tmp_path / "run"
    for node, text in (
        ("h0", (Path(config.state_dir) / "events.jsonl").read_text()),
        # h1's only line evalagg needs: when it created the record h0 stores.
        ("h1", json.dumps({"event": "record_created", "origin": "h1", "seq": 1, "ts_ms": 60_000}) + "\n"),
    ):
        dst = run_dir / "debug" / "node_dirs" / node / "semindex" / "events.jsonl"
        dst.parent.mkdir(parents=True)
        dst.write_text(text)

    run = evalagg.analyze_run(0.0, 1, str(run_dir))
    rows = {(r["origin"], r["seq"], r["node"]): r for r in run.discovery_rows}
    row = rows[("h1", 1, "h0")]
    assert row["censored"] is False, row
    assert row["latency_ms"] == pytest.approx(69_900.0)


# -- store_synchronous: index.db's PRAGMA synchronous --------------------------------


@pytest.mark.parametrize("value", ["normal", "Full", "EXTRA", "", 1, True, None, ["NORMAL"]])
def test_validate_config_rejects_a_store_synchronous_that_is_not_an_exact_mode_name(value):
    """Lower case, other SQLite modes, numbers, bools, null and lists are all refused the same way."""
    raw = _minimal_raw()
    raw["store_synchronous"] = value
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == "store_synchronous must be one of ['FULL', 'NORMAL', 'OFF']"


@pytest.mark.parametrize("value", ["FULL", "NORMAL", "OFF"])
def test_validate_config_accepts_each_store_synchronous_mode(value):
    """Each exact mode name is kept as given."""
    raw = _minimal_raw()
    raw["store_synchronous"] = value
    assert validate_config(raw).store_synchronous == value


def test_validate_config_defaults_store_synchronous_to_normal_when_absent():
    """Absent means NORMAL, the agents' default since 2026-10-29."""
    assert validate_config(_minimal_raw()).store_synchronous == "NORMAL"


def test_build_agent_opens_its_store_with_normal_when_no_mode_is_configured(tmp_path: Path):
    """A config without store_synchronous opens index.db with PRAGMA synchronous = 1 (NORMAL)."""
    agent = build_agent(_config(tmp_path), _FakeHandle(), clock=_FakeClock(0.0))
    assert agent._store._conn.execute("PRAGMA synchronous").fetchone()[0] == 1


@pytest.mark.parametrize(("value", "expected"), [("NORMAL", 1), ("OFF", 0), ("FULL", 2)])
def test_build_agent_opens_its_store_with_the_configured_synchronous_mode(tmp_path: Path, value, expected):
    """The configured mode reaches the agent's own index.db connection."""
    agent = build_agent(_config(tmp_path, store_synchronous=value), _FakeHandle(), clock=_FakeClock(0.0))
    assert agent._store._conn.execute("PRAGMA synchronous").fetchone()[0] == expected


# -- state_poll_policy (ADR 0004, re-decided next poll) -------------------------------


_POLICY = {"intervals_s": [10.043, 3.695], "jitter_frac": [0.1, 0.1]}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"state_poll_policy": [10.0]}, "state_poll_policy must be an object with keys intervals_s and jitter_frac"),
        (
            {"state_poll_policy": {"intervals_s": [10.0]}},
            "state_poll_policy must be an object with keys intervals_s and jitter_frac",
        ),
        (
            {"state_poll_policy": {**_POLICY, "extra": 1}},
            "state_poll_policy must be an object with keys intervals_s and jitter_frac",
        ),
        (
            {"state_poll_policy": {"intervals_s": [], "jitter_frac": []}},
            "state_poll_policy.intervals_s must be a list of 1 to 4 numbers",
        ),
        (
            {"state_poll_policy": {"intervals_s": [1, 2, 3, 4, 5], "jitter_frac": [0, 0, 0, 0, 0]}},
            "state_poll_policy.intervals_s must be a list of 1 to 4 numbers",
        ),
        (
            {"state_poll_policy": {"intervals_s": 10.0, "jitter_frac": [0]}},
            "state_poll_policy.intervals_s must be a list of 1 to 4 numbers",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0, 0], "jitter_frac": [0, 0]}},
            "state_poll_policy.intervals_s[1] must be > 0",
        ),
        (
            {"state_poll_policy": {"intervals_s": [True], "jitter_frac": [0]}},
            "state_poll_policy.intervals_s[0] must be a number",
        ),
        (
            {"state_poll_policy": {"intervals_s": [float("nan")], "jitter_frac": [0]}},
            "state_poll_policy.intervals_s[0] must be finite",
        ),
        (
            {"state_poll_policy": {"intervals_s": [float("inf")], "jitter_frac": [0]}},
            "state_poll_policy.intervals_s[0] must be finite",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0, 3.0], "jitter_frac": [0.1]}},
            "state_poll_policy.jitter_frac must be a list as long as state_poll_policy.intervals_s",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0], "jitter_frac": 0.1}},
            "state_poll_policy.jitter_frac must be a list as long as state_poll_policy.intervals_s",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0], "jitter_frac": [-0.1]}},
            "state_poll_policy.jitter_frac[0] must be >= 0",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0], "jitter_frac": [1.0]}},
            "state_poll_policy.jitter_frac[0] must be < 1",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0], "jitter_frac": [float("nan")]}},
            "state_poll_policy.jitter_frac[0] must be finite",
        ),
        (
            {"state_poll_policy": {"intervals_s": [10.0], "jitter_frac": [False]}},
            "state_poll_policy.jitter_frac[0] must be a number",
        ),
        (
            {"state_poll_policy": _POLICY, "seed": 1, "state_poll_interval_choices_s": [1.0]},
            "state_poll_policy cannot be combined with state_poll_interval_choices_s",
        ),
        (
            {"state_poll_policy": _POLICY, "seed": 1, "state_poll_choice_jitter_frac": 0.1},
            "state_poll_policy cannot be combined with state_poll_choice_jitter_frac",
        ),
        (
            {"state_poll_policy": _POLICY, "seed": 1, "state_poll_interval_s": 2.0},
            "state_poll_policy cannot be combined with state_poll_interval_s",
        ),
        (
            {"state_poll_policy": _POLICY, "seed": 1, "state_poll_jitter_frac": 0.2},
            "state_poll_policy cannot be combined with state_poll_jitter_frac",
        ),
        ({"state_poll_policy": _POLICY}, "state_poll_policy requires seed"),
        ({"state_poll_policy": _POLICY, "seed": 1.0}, "seed must be an integer"),
    ],
)
def test_validate_config_rejects_a_bad_state_poll_policy(overrides: dict, message: str):
    """Each malformed table, each combination with another poll-interval setting
    (each would silently mean nothing beside the table) and a missing seed (the jitter
    stream is seeded from it) fails with its own exact diagnostic."""
    raw = _minimal_raw()
    raw.update(overrides)
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


def test_validate_config_carries_the_state_poll_policy_as_float_tuples():
    """A valid table reaches SyncConfig as a StatePollPolicy of float tuples, and the
    seed reaches the AgentConfig; without the key SyncConfig has no policy."""
    raw = _minimal_raw()
    raw.update(state_poll_policy={"intervals_s": [10, 5], "jitter_frac": [0.1, 0]}, seed=3)
    config = validate_config(raw)
    assert config.seed == 3
    policy = build_sync_config(config).state_poll_policy
    assert policy == StatePollPolicy(intervals_s=(10.0, 5.0), jitter_frac=(0.1, 0.0))
    assert [type(v) for v in (*policy.intervals_s, *policy.jitter_frac)] == [float] * 4
    assert build_sync_config(validate_config(_minimal_raw())).state_poll_policy is None


def test_build_agent_draws_policy_jitter_from_the_seed_and_node_jitter_stream(tmp_path: Path):
    """End to end through build_agent: under a one-row table (x, 0.1) every state poll's
    applied interval is x * (1 + 0.1 * (2u - 1)) for successive u of the
    "state_poll_interval_jitter:{seed}:{node}" stream -- the choices-mode jitter
    stream, so this table polls when the single choice x would."""
    config = _config(
        tmp_path, neighbors=["h1"], state_poll_policy={"intervals_s": [3.695], "jitter_frac": [0.1]}, seed=7
    )
    engine = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))._engine
    stream = random.Random("state_poll_interval_jitter:7:h0").random
    applied = []
    now = 0.0
    while len(applied) < 5:
        engine.on_tick(now)
        for event in engine.drain_events():
            if event["event"] == "decision" and event["kind"] == "state_poll":
                applied.append(event["action"]["applied_interval_s"])
                now += event["action"]["applied_interval_s"]
    assert applied == [3.695 * (1 + 0.1 * (2 * stream() - 1)) for _ in range(5)]


# -- state_poll_rule (per-neighbor interval, 2026-11-18) -----------------------------


_RULE = {"i_min_s": 3.695, "factor": 2.0, "i_max_s": 10.043, "jitter_frac": 0.1, "on_timeout": "reset"}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"state_poll_rule": [3.695]},
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout",
        ),
        (
            {"state_poll_rule": {k: v for k, v in _RULE.items() if k != "factor"}},
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout",
        ),
        (
            {"state_poll_rule": {**_RULE, "extra": 1}},
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout",
        ),
        ({"state_poll_rule": {**_RULE, "i_min_s": True}}, "state_poll_rule.i_min_s must be a number"),
        ({"state_poll_rule": {**_RULE, "i_min_s": 0}}, "state_poll_rule.i_min_s must be > 0"),
        ({"state_poll_rule": {**_RULE, "i_min_s": float("nan")}}, "state_poll_rule.i_min_s must be finite"),
        ({"state_poll_rule": {**_RULE, "i_min_s": float("inf")}}, "state_poll_rule.i_min_s must be finite"),
        ({"state_poll_rule": {**_RULE, "factor": "2"}}, "state_poll_rule.factor must be a number"),
        # 0 and a negative factor are refused as not positive, before the >= 1 bound is reached.
        ({"state_poll_rule": {**_RULE, "factor": 0}}, "state_poll_rule.factor must be > 0"),
        ({"state_poll_rule": {**_RULE, "factor": -1.0}}, "state_poll_rule.factor must be > 0"),
        ({"state_poll_rule": {**_RULE, "factor": float("inf")}}, "state_poll_rule.factor must be finite"),
        ({"state_poll_rule": {**_RULE, "factor": float("nan")}}, "state_poll_rule.factor must be finite"),
        ({"state_poll_rule": {**_RULE, "factor": 0.5}}, "state_poll_rule.factor must be >= 1"),
        ({"state_poll_rule": {**_RULE, "i_max_s": None}}, "state_poll_rule.i_max_s must be a number"),
        ({"state_poll_rule": {**_RULE, "i_max_s": 0}}, "state_poll_rule.i_max_s must be > 0"),
        ({"state_poll_rule": {**_RULE, "i_max_s": float("inf")}}, "state_poll_rule.i_max_s must be finite"),
        (
            {"state_poll_rule": {**_RULE, "i_max_s": 3.0}},
            "state_poll_rule.i_max_s must be >= state_poll_rule.i_min_s",
        ),
        ({"state_poll_rule": {**_RULE, "jitter_frac": False}}, "state_poll_rule.jitter_frac must be a number"),
        ({"state_poll_rule": {**_RULE, "jitter_frac": -0.1}}, "state_poll_rule.jitter_frac must be >= 0"),
        ({"state_poll_rule": {**_RULE, "jitter_frac": float("nan")}}, "state_poll_rule.jitter_frac must be finite"),
        ({"state_poll_rule": {**_RULE, "jitter_frac": 1.0}}, "state_poll_rule.jitter_frac must be < 1"),
        ({"state_poll_rule": {**_RULE, "on_timeout": "grow"}}, 'state_poll_rule.on_timeout must be "keep" or "reset"'),
        ({"state_poll_rule": {**_RULE, "on_timeout": None}}, 'state_poll_rule.on_timeout must be "keep" or "reset"'),
        (
            {"state_poll_rule": _RULE, "seed": 1, "state_poll_policy": _POLICY},
            "state_poll_rule cannot be combined with state_poll_policy",
        ),
        (
            {"state_poll_rule": _RULE, "seed": 1, "state_poll_interval_choices_s": [1.0]},
            "state_poll_rule cannot be combined with state_poll_interval_choices_s",
        ),
        (
            {"state_poll_rule": _RULE, "seed": 1, "state_poll_choice_jitter_frac": 0.1},
            "state_poll_rule cannot be combined with state_poll_choice_jitter_frac",
        ),
        (
            {"state_poll_rule": _RULE, "seed": 1, "state_poll_interval_s": 2.0},
            "state_poll_rule cannot be combined with state_poll_interval_s",
        ),
        (
            {"state_poll_rule": _RULE, "seed": 1, "state_poll_jitter_frac": 0.2},
            "state_poll_rule cannot be combined with state_poll_jitter_frac",
        ),
        ({"state_poll_rule": _RULE}, "state_poll_rule requires seed"),
        ({"state_poll_rule": _RULE, "seed": 1.0}, "seed must be an integer"),
    ],
)
def test_validate_config_rejects_a_bad_state_poll_rule(overrides: dict, message: str):
    """Each malformed rule, each combination with another poll-interval setting (each
    would silently mean nothing beside the rule) and a missing seed (the jitter stream
    is seeded from it) fails with its own exact diagnostic."""
    raw = _minimal_raw()
    raw.update(overrides)
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


def test_validate_config_carries_the_state_poll_rule_as_floats():
    """A valid rule reaches SyncConfig as a StatePollRule of floats, and the seed reaches
    the AgentConfig; without the key SyncConfig has no rule."""
    raw = _minimal_raw()
    raw.update(
        state_poll_rule={"i_min_s": 4, "factor": 1, "i_max_s": 4, "jitter_frac": 0, "on_timeout": "keep"}, seed=3
    )
    config = validate_config(raw)
    assert config.seed == 3
    rule = build_sync_config(config).state_poll_rule
    assert rule == StatePollRule(i_min_s=4.0, factor=1.0, i_max_s=4.0, jitter_frac=0.0, on_timeout="keep")
    assert [type(v) for v in (rule.i_min_s, rule.factor, rule.i_max_s, rule.jitter_frac)] == [float] * 4
    assert build_sync_config(validate_config(_minimal_raw())).state_poll_rule is None


def test_build_agent_draws_rule_jitter_from_the_seed_and_node_jitter_stream(tmp_path: Path):
    """End to end through build_agent: under a rule whose interval can never move
    (factor 1, i_max_s = i_min_s) every state poll's applied interval is
    x * (1 + 0.1 * (2u - 1)) for successive u of the
    "state_poll_interval_jitter:{seed}:{node}" stream -- the same stream a one-row
    table draws from, so this rule polls when that table would."""
    config = _config(
        tmp_path,
        neighbors=["h1"],
        state_poll_rule={"i_min_s": 3.695, "factor": 1.0, "i_max_s": 3.695, "jitter_frac": 0.1, "on_timeout": "keep"},
        seed=7,
    )
    engine = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))._engine
    stream = random.Random("state_poll_interval_jitter:7:h0").random
    applied = []
    now = 0.0
    # Bounded: a re-decision that moved the next poll past `now` would otherwise leave
    # this loop waiting for a poll that never comes, a hang where a failure belongs.
    for _ in range(5):
        engine.on_tick(now)
        for event in engine.drain_events():
            if event["event"] == "decision" and event["kind"] == "state_poll":
                applied.append(event["action"]["applied_interval_s"])
                now += event["action"]["applied_interval_s"]
    assert applied == [3.695 * (1 + 0.1 * (2 * stream() - 1)) for _ in range(5)]


# -- state_poll_choice_redecide (re-draw the choices interval, 2026-11-22) ------------


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {"state_poll_choice_redecide": True},
            "state_poll_choice_redecide requires state_poll_interval_choices_s",
        ),
        (
            {"state_poll_choice_redecide": False},
            "state_poll_choice_redecide requires state_poll_interval_choices_s",
        ),
        (
            {"state_poll_policy": _POLICY, "seed": 1, "state_poll_choice_redecide": True},
            "state_poll_choice_redecide requires state_poll_interval_choices_s",
        ),
        (
            {"state_poll_rule": _RULE, "seed": 1, "state_poll_choice_redecide": True},
            "state_poll_choice_redecide requires state_poll_interval_choices_s",
        ),
        (
            {"state_poll_interval_choices_s": [1], "seed": 1, "state_poll_choice_redecide": 1},
            "state_poll_choice_redecide must be a boolean",
        ),
        (
            {"state_poll_interval_choices_s": [1], "seed": 1, "state_poll_choice_redecide": "true"},
            "state_poll_choice_redecide must be a boolean",
        ),
    ],
)
def test_validate_config_rejects_the_redecide_knob_without_choices_or_as_a_non_boolean(
    overrides: dict, message: str
):
    """The knob draws from the choices stream, so it means nothing without the choices
    and is refused rather than silently ignored -- beside a table or a rule too, which
    have no choices to re-draw. `false` is refused the same way: a config that names a
    key that cannot apply is a config that does not mean what it says. 1 and "true"
    are refused because Python's truthiness would turn the re-decision on from a value
    this key never promised to read. Each fails with its own exact diagnostic."""
    raw = _minimal_raw()
    raw.update(overrides)
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


def test_validate_config_carries_the_redecide_knob_and_defaults_it_to_off():
    """A given true reaches SyncConfig; with choices and no key, SyncConfig's False
    applies, which is what every choices run made before the key did."""
    raw = _minimal_raw()
    raw.update(state_poll_interval_choices_s=[0.5], seed=1, state_poll_choice_redecide=True)
    assert build_sync_config(validate_config(raw)).state_poll_choice_redecide is True
    del raw["state_poll_choice_redecide"]
    assert build_sync_config(validate_config(raw)).state_poll_choice_redecide is False


# -- state_poll_decider (external decider object, 2026-11-27) ----------------

_DECIDER = {"path": "/abs/decider.py", "sha256": "0" * 64, "factory": "build", "args": {}}
_DECIDER_CHOICES = [3.695, 6.0, 10.043]


@pytest.fixture(autouse=True)
def _clean_decider_module():
    """Keep the fixed import slot empty between tests, since `sys.modules` is a
    process-wide dict: a build_agent test below that loads a real decider file
    would otherwise leave the slot populated for whatever test runs next."""
    sys.modules.pop(DECIDER_MODULE_NAME, None)
    yield
    sys.modules.pop(DECIDER_MODULE_NAME, None)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"state_poll_decider": _DECIDER, "state_poll_policy": _POLICY, "seed": 1},
            "state_poll_decider cannot be combined with state_poll_policy",
        ),
        (
            {"state_poll_decider": _DECIDER, "state_poll_rule": _RULE, "seed": 1},
            "state_poll_decider cannot be combined with state_poll_rule",
        ),
        ({"state_poll_decider": _DECIDER}, "state_poll_decider requires state_poll_interval_choices_s"),
        (
            {"state_poll_decider": _DECIDER, "state_poll_interval_choices_s": _DECIDER_CHOICES, "seed": 1},
            "state_poll_decider requires state_poll_choice_redecide",
        ),
        (
            {
                "state_poll_decider": _DECIDER,
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": False,
                "seed": 1,
            },
            "state_poll_decider requires state_poll_choice_redecide",
        ),
        (
            {
                "state_poll_decider": [1],
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider must be an object with keys path, sha256, factory and args",
        ),
        (
            {
                "state_poll_decider": {k: v for k, v in _DECIDER.items() if k != "args"},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider must be an object with keys path, sha256, factory and args",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "extra": 1},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider must be an object with keys path, sha256, factory and args",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "path": "relative/decider.py"},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.path must be a non-empty absolute path",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "path": ""},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.path must be a non-empty absolute path",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "path": 7},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.path must be a non-empty absolute path",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "sha256": "0" * 63},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.sha256 must be 64 lower-case hex characters",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "sha256": "F" * 64},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.sha256 must be 64 lower-case hex characters",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "factory": "not an identifier"},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.factory must be a Python identifier",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "factory": "1bad"},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.factory must be a Python identifier",
        ),
        (
            {
                "state_poll_decider": {**_DECIDER, "args": [1]},
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider.args must be an object",
        ),
        (
            {
                "state_poll_decider": _DECIDER,
                "state_poll_interval_choices_s": [2.0],
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms",
        ),
        (
            # Exactly on the bound (strict >, not >=): 3.0 * (1 - 0) * 1000 = 3000.0,
            # interest_lifetime_ms + receive_timeout_ms = 2900 + 100 = 3000. Chosen so
            # both sides are exact in float, which 2.1 * 1000 (DEFAULT_RECEIVE_TIMEOUT_MS's
            # own 100 plus a non-finite jitter fraction elsewhere in this file) is not.
            {
                "state_poll_decider": _DECIDER,
                "state_poll_interval_choices_s": [3.0],
                "state_poll_choice_jitter_frac": 0.0,
                "interest_lifetime_ms": 2900,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms",
        ),
        (
            # Clears the bound unjittered (2.2 * 1000 = 2200 > 2100) but not once
            # state_poll_choice_jitter_frac is actually applied (2.2 * 0.9 * 1000 =
            # 1980, not > 2100): catches a check that drops the
            # (1 - state_poll_choice_jitter_frac) factor instead of multiplying by it.
            {
                "state_poll_decider": _DECIDER,
                "state_poll_interval_choices_s": [2.2],
                "state_poll_choice_jitter_frac": 0.1,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms",
        ),
        (
            # Clears the bound against the default receive_timeout_ms (3.0 * 1000 =
            # 3000 > 2000 + 100) but not against this config's own 1000 ms
            # (3000, not > 2000 + 1000 = 3000): catches a check that reads
            # DEFAULT_RECEIVE_TIMEOUT_MS instead of this config's own
            # receive_timeout_ms.
            {
                "state_poll_decider": _DECIDER,
                "state_poll_interval_choices_s": [3.0],
                "state_poll_choice_jitter_frac": 0.0,
                "receive_timeout_ms": 1000,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms",
        ),
        (
            # Two choices straddling the bound: the smallest (0.5 * 1000 = 500) fails
            # it against the default 2000 + 100, the largest (10.0 * 1000 = 10000)
            # clears it easily. Catches a check that reads max(choices) in place of
            # min(choices), which would pass this config though the engine can still
            # poll again, on the smaller choice, before a poll driven by it resolves.
            {
                "state_poll_decider": _DECIDER,
                "state_poll_interval_choices_s": [0.5, 10.0],
                "state_poll_choice_jitter_frac": 0.0,
                "state_poll_choice_redecide": True,
                "seed": 1,
            },
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms",
        ),
    ],
)
def test_validate_config_rejects_a_bad_state_poll_decider(overrides: dict, message: str):
    """Each refusal of the decider key -- combined with a policy or a rule, without
    choices, without redecide present and true, a malformed spec, and a choice set
    that cannot clear the port's own bound -- fails with its own exact diagnostic."""
    raw = _minimal_raw()
    raw.update(overrides)
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


def test_validate_config_accepts_a_state_poll_decider_one_ms_inside_the_bound():
    """One millisecond inside the bound (interest_lifetime_ms 2899, one less than the
    exact-equality refusal above) passes -- `>`, not `>=`, on the other side too."""
    raw = _minimal_raw()
    raw.update(
        state_poll_interval_choices_s=[3.0],
        state_poll_choice_jitter_frac=0.0,
        interest_lifetime_ms=2899,
        state_poll_choice_redecide=True,
        seed=1,
        state_poll_decider=_DECIDER,
    )
    assert build_sync_config(validate_config(raw)).state_poll_decider == _DECIDER


def test_validate_config_carries_the_state_poll_decider_and_leaves_it_out_when_unset():
    """A valid spec reaches SyncConfig as given; without the key SyncConfig has none."""
    raw = _minimal_raw()
    raw.update(
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_redecide=True,
        seed=1,
        state_poll_decider=_DECIDER,
    )
    config = validate_config(raw)
    assert build_sync_config(config).state_poll_decider == _DECIDER
    assert build_sync_config(validate_config(_minimal_raw())).state_poll_decider is None


def _write_const_decider(path: Path) -> None:
    """A decider file whose factory `build(node, value, closed)` returns a decider
    that always answers `value` and records a close() call into the list `closed`."""
    path.write_text(
        "class _Const:\n"
        "    def __init__(self, value, closed):\n"
        "        self.value = value\n"
        "        self.closed = closed\n"
        "    def decide(self, obs):\n"
        "        return self.value\n"
        "    def collect(self):\n"
        "        return []\n"
        "    def close(self):\n"
        "        self.closed.append(True)\n"
        "\n"
        "def build(node, value, closed):\n"
        "    return _Const(value, closed)\n",
        encoding="utf-8",
    )


def test_build_agent_wires_a_decider_file_into_a_decider_mode_engine(tmp_path: Path):
    """End to end through build_agent: a decider spec naming a file written at
    tmp_path reaches SyncEngine as a working poll_decider, and every state-poll
    decision is the constant it returns, with action_prob 1.0 (the decider replaces
    the draw, not its probability, so the engine never records a probability no
    decision of the run had)."""
    decider_path = tmp_path / "const_decider.py"
    _write_const_decider(decider_path)
    digest = hashlib.sha256(decider_path.read_bytes()).hexdigest()
    config = _config(
        tmp_path,
        neighbors=["h1"],
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_jitter_frac=0.1,
        state_poll_choice_redecide=True,
        seed=7,
        state_poll_decider={
            "path": str(decider_path),
            "sha256": digest,
            "factory": "build",
            "args": {"value": 6.0, "closed": []},
        },
    )
    agent = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))
    engine = agent._engine
    assert engine._poll_decider is not None
    events = []
    now = 0.0
    for _ in range(3):
        engine.on_tick(now)
        for event in engine.drain_events():
            if event["event"] == "decision" and event["kind"] == "state_poll":
                events.append(event)
                now += event["action"]["applied_interval_s"]
    assert len(events) == 3
    assert [e["action"]["interval_s"] for e in events] == [6.0, 6.0, 6.0]
    assert [e["action_prob"] for e in events] == [1.0, 1.0, 1.0]


def test_agent_shutdown_closes_the_poll_decider_exactly_once(tmp_path: Path):
    """shutdown() closes a configured decider; not the engine's job (the engine is
    never told to shut down, only this Agent is)."""
    decider_path = tmp_path / "const_decider.py"
    _write_const_decider(decider_path)
    digest = hashlib.sha256(decider_path.read_bytes()).hexdigest()
    closed: list = []
    config = _config(
        tmp_path,
        neighbors=["h1"],
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_redecide=True,
        seed=7,
        state_poll_decider={
            "path": str(decider_path),
            "sha256": digest,
            "factory": "build",
            "args": {"value": 6.0, "closed": closed},
        },
    )
    agent = build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))
    agent.shutdown()
    assert closed == [True]


def test_no_decider_run_never_touches_the_loader(tmp_path: Path, monkeypatch):
    """With state_poll_decider absent, build_agent must not call load_poll_decider at
    all and the fixed import slot must stay empty: the only path to the loader is
    config.sync_overrides carrying the key (build_agent's own guard), so a run that
    never asked for a decider cannot reach it, importable file or not.

    Patched where build_agent actually looks it up -- semindex.agent imports the name
    directly (`from semindex.decider import load_poll_decider`), so patching
    semindex.decider's own attribute would not be seen here."""

    def _must_not_be_called(spec, *, node):
        raise AssertionError("load_poll_decider must not be called without the field")

    monkeypatch.setattr("semindex.agent.load_poll_decider", _must_not_be_called)
    config = _config(tmp_path, neighbors=["h1"])
    build_agent(config, _FakeHandle(), clock=_FakeClock(0.0))
    assert DECIDER_MODULE_NAME not in sys.modules


def _write_deferring_decider(path: Path) -> None:
    """A decider file whose factory `build(node, interval)` returns a decider that
    answers `interval` synchronously at a send and defers every resolution,
    auto-queuing that resolution's own answer for its very next collect() call --
    enough to show a stop reached right after the deferral still finds that answer
    available at shutdown. close() discards whatever was not collected, as a client
    that drops its connection does: a shutdown that closed the decider before its
    last collect would otherwise go unnoticed by a fake whose answers outlive close()."""
    path.write_text(
        "class _Deferring:\n"
        "    def __init__(self, interval):\n"
        "        self.interval = interval\n"
        "        self._ready = []\n"
        "    def decide(self, obs):\n"
        "        if obs['where']['kind'] == 'state_poll':\n"
        "            return self.interval\n"
        "        token = (obs['where']['neighbor'], obs['resolved']['poll_epoch_ms'])\n"
        "        self._ready.append((token, self.interval, {}))\n"
        "        return None\n"
        "    def collect(self):\n"
        "        ready, self._ready = self._ready, []\n"
        "        return ready\n"
        "    def close(self):\n"
        "        self._ready = []\n"
        "\n"
        "def build(node, interval):\n"
        "    return _Deferring(interval)\n",
        encoding="utf-8",
    )


def test_the_last_deferral_of_a_run_is_collected_in_shutdown(tmp_path: Path):
    """A stop boundary reached right after a resolution has deferred, with its
    answer already available, is not lost: shutdown's own drain applies it, the row
    is written, unanswered is 0, the decider_counts line precedes counters, and
    counters stays the last line -- the same shutdown-order property
    test_a_counters_snapshot_captured_mid_probe_is_not_lost_when_that_probe_is_what_triggers_stop
    and test_stop_at_s_ends_the_loop_exactly_as_sigterm_would_after_the_last_due_step
    pin for a counters_snapshot and for stop_at_s itself.

    Timed so the poll sent at the first tick (t=0.1s) times out at exactly t=0.4s
    (interest_lifetime_ms=300), the last tick run() ever reaches, and stop_at_s=0.5s
    is crossed on the very next step's poll() -- so that step returns before calling
    on_tick again and the deferred answer (auto-queued the instant it deferred) is
    collected nowhere but shutdown's own drain.
    """
    decider_path = tmp_path / "deferring_decider.py"
    _write_deferring_decider(decider_path)
    digest = hashlib.sha256(decider_path.read_bytes()).hexdigest()
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        neighbors=["h1"],
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_jitter_frac=0.1,
        state_poll_choice_redecide=True,
        seed=7,
        interest_lifetime_ms=300,
        stop_at_s=0.5,
        state_poll_decider={
            "path": str(decider_path),
            "sha256": digest,
            "factory": "build",
            "args": {"interval": _DECIDER_CHOICES[0]},
        },
    )
    agent = build_agent(config, handle, clock=clock)

    agent.run()

    lines = _read_events(config)
    kinds = [e["event"] for e in lines]
    assert kinds.count("counters") == 1
    assert kinds[-1] == "counters"
    assert kinds.index("decider_counts") < kinds.index("counters")
    reschedule = next(e for e in lines if e["event"] == "decision" and e["kind"] == "state_poll_reschedule")
    assert reschedule["action"]["trigger"] == "timed_out"
    assert reschedule["action"]["late"] is False
    decider_counts = next(e for e in lines if e["event"] == "decider_counts")
    assert lines.index(reschedule) < lines.index(decider_counts)  # the drain runs before _drain_engine_events
    assert decider_counts["deferred"] == 1
    assert decider_counts["applied"] == 1
    assert decider_counts["late"] == 0
    assert decider_counts["unanswered"] == 0
    assert decider_counts["unanswered_asked"] == []  # everything was answered


def _write_never_answering_decider(path: Path) -> None:
    """A decider file whose factory `build(node, interval)` answers `interval`
    synchronously at a send, defers every resolution (decide() returns None at
    one), and never queues an answer for collect() (which always returns []) --
    so the deferral is left outstanding through shutdown and unanswered_asked
    has something to report."""
    path.write_text(
        "class _NeverAnswering:\n"
        "    def __init__(self, interval):\n"
        "        self.interval = interval\n"
        "    def decide(self, obs):\n"
        "        if obs['where']['kind'] == 'state_poll':\n"
        "            return self.interval\n"
        "        return None\n"
        "    def collect(self):\n"
        "        return []\n"
        "    def close(self):\n"
        "        pass\n"
        "\n"
        "def build(node, interval):\n"
        "    return _NeverAnswering(interval)\n",
        encoding="utf-8",
    )


def test_shutdown_s_decider_counts_row_carries_the_unanswered_deferral_s_own_stamp(tmp_path: Path):
    """A resolution deferred and never answered is still pending at shutdown: the
    decider_counts row's unanswered_asked names its neighbor and poll_epoch_ms and
    stamps asked_ms with the resolution instant. This only checks that the row
    exists and precedes counters -- a missing row, or one written after counters,
    fails it -- not that it comes after close(): that ordering is unguarded here
    (it is only observable when close() itself raises)."""
    decider_path = tmp_path / "never_answering_decider.py"
    _write_never_answering_decider(decider_path)
    digest = hashlib.sha256(decider_path.read_bytes()).hexdigest()
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.1)
    config = _config(
        tmp_path,
        neighbors=["h1"],
        state_poll_interval_choices_s=_DECIDER_CHOICES,
        state_poll_choice_jitter_frac=0.1,
        state_poll_choice_redecide=True,
        seed=7,
        interest_lifetime_ms=300,
        stop_at_s=0.5,
        state_poll_decider={
            "path": str(decider_path),
            "sha256": digest,
            "factory": "build",
            "args": {"interval": _DECIDER_CHOICES[0]},
        },
    )
    agent = build_agent(config, handle, clock=clock)

    agent.run()

    lines = _read_events(config)
    kinds = [e["event"] for e in lines]
    assert kinds[-1] == "counters"
    decider_counts = next(e for e in lines if e["event"] == "decider_counts")
    assert kinds.index("decider_counts") < kinds.index("counters")
    # The whole row, not key by key: a key that is not one of these would be written
    # into every decider run's log and no per-key assert would notice it.
    assert decider_counts == {
        "event": "decider_counts",
        "ts_ms": decider_counts["ts_ms"],
        "deferred": 1,
        "applied": 0,
        "late": 0,
        "clamped_by_wait": 0,
        "overlap": 0,
        "orphan": 0,
        "unanswered": 1,
        "unanswered_asked": [{"neighbor": "h1", "poll_epoch_ms": 100, "asked_ms": 400}],
    }


# -- sync_mode (2026-12-08, ADR 0006) ------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sync_mode": "FULL"}, 'sync_mode must be "diff" or "full"'),
        ({"sync_mode": True}, 'sync_mode must be "diff" or "full"'),
        ({"sync_mode": ["full"]}, 'sync_mode must be "diff" or "full"'),
        ({"sync_mode": "full", "state_poll_policy": _POLICY, "seed": 1}, "sync_mode full cannot be combined with state_poll_policy"),
        ({"sync_mode": "full", "state_poll_rule": _RULE, "seed": 1}, "sync_mode full cannot be combined with state_poll_rule"),
        (
            {"sync_mode": "full", "state_poll_interval_choices_s": [2.0], "state_poll_choice_redecide": True, "seed": 1},
            "sync_mode full cannot be combined with state_poll_choice_redecide",
        ),
        (
            {
                "sync_mode": "full",
                "state_poll_interval_choices_s": _DECIDER_CHOICES,
                "state_poll_choice_redecide": True,
                "state_poll_decider": _DECIDER,
                "seed": 1,
            },
            "sync_mode full cannot be combined with state_poll_decider",
        ),
    ],
)
def test_validate_config_rejects_a_bad_sync_mode(overrides: dict, message: str):
    """An unknown mode, or full mode beside a poll mode that re-decides on a state reply,
    is refused with its exact diagnostic."""
    raw = {**_minimal_raw(), **overrides}
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"state_poll_interval_choices_s": [2.0, 5.0], "seed": 1},
        {"state_poll_interval_choices_s": [2.0], "state_poll_choice_redecide": False, "seed": 1},
    ],
)
def test_validate_config_passes_full_sync_mode_to_the_engine_with_send_time_intervals(overrides: dict):
    """Full mode with stage 1's interval or with choices (redecide off) reaches SyncConfig."""
    config = validate_config({**_minimal_raw(), "sync_mode": "full", **overrides})
    assert build_sync_config(config).sync_mode == "full"


def test_validate_config_leaves_sync_mode_at_diff_when_absent_or_diff():
    """Absent means the engine's default, diff; an explicit "diff" is accepted and means the same."""
    assert "sync_mode" not in validate_config(_minimal_raw()).sync_overrides
    assert build_sync_config(validate_config(_minimal_raw())).sync_mode == "diff"
    assert build_sync_config(validate_config({**_minimal_raw(), "sync_mode": "diff"})).sync_mode == "diff"


# -- the query: body fetches of matching stored records (2026-12-08) ----------------


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"query_origin": "h0"}, "query_origin requires query_filter"),
        ({"query_filter": {}}, "query_filter requires query_origin"),
        ({"query_origin": "a/b", "query_filter": {}}, "query_origin must be a non-empty string without '/'"),
        ({"query_origin": "h1", "query_filter": {}}, "query_origin must not be the node itself"),
        ({"query_origin": "h0", "query_filter": []}, "query_filter must be an object"),
        ({"query_origin": "h0", "query_filter": {"color": "red"}}, "query_filter has unknown key: 'color'"),
        (
            {"query_origin": "h0", "query_filter": {"zone": "zone99"}},
            f"query_filter.zone must be one of {sorted(schema.ZONES)}",
        ),
        (
            {"query_origin": "h0", "query_filter": {}, "probes": [{"at_s": 1}]},
            "query_filter cannot be combined with probes",
        ),
    ],
)
def test_validate_config_rejects_a_bad_query(overrides: dict, message: str):
    """Each malformed query is refused with its own exact message."""
    raw = {**_minimal_raw(), "node": "h1", **overrides}
    with pytest.raises(ConfigError) as exc_info:
        validate_config(raw)
    assert str(exc_info.value) == message


def test_validate_config_carries_the_query_and_leaves_it_unset_by_default():
    """A valid pair is carried as given; without it both fields are None."""
    config = validate_config({**_minimal_raw(), "node": "h1", "query_origin": "h0", "query_filter": {"zone": "zone1"}})
    assert (config.query_origin, config.query_filter) == ("h0", {"zone": "zone1"})
    config = validate_config(_minimal_raw())
    assert (config.query_origin, config.query_filter) == (None, None)


def _record_packet(origin: str, seq: int, zone: str, content_name: str) -> _FakePacket:
    """A record reply from holder `origin` for its own (origin, seq), as a neighbor's Data."""
    record = schema.IndexRecord(
        origin=origin, seq=seq, content_name=content_name, zone=zone, disaster="flood", media="image", observed_at=1
    )
    return _FakePacket(is_data=True, name=names.build_record_name("g", origin, origin, seq), payload=schema.encode(record))


def _serve_bodies(handle: _FakeHandle, clock: _FakeClock, bodies: dict[str, bytes], drop_first: dict[str, int]):
    """Answer each chunk Interest for a name in `bodies` with its whole body as one chunk,
    except the first `drop_first[name]` Interests for it; returns [(name, sent_at), ...]."""
    sent: list[tuple[str, float]] = []
    real_send = handle.send_interest

    def send_interest(name: str, chunk_num: int, lifetime: int) -> None:
        real_send(name, chunk_num, lifetime)
        if name not in bodies:
            return
        sent.append((name, clock.value))
        if drop_first.get(name, 0) > 0:
            drop_first[name] -= 1
            return
        handle.packets.append(_FakePacket(is_data=True, name=name, payload=bodies[name], chunk_num=0, end_chunk_num=0))

    handle.send_interest = send_interest
    return sent


def _query_config(tmp_path: Path, **overrides):
    """h1 running a zone1 query on origin h0, with a short chunk lifetime."""
    settings = {"node": "h1", "query_origin": "h0", "query_filter": {"zone": "zone1"}, "chunk_lifetime_ms": 300}
    return _config(tmp_path, **{**settings, **overrides})


def test_a_matching_stored_record_is_logged_and_its_body_fetched(tmp_path: Path):
    """A record from the query's origin that holds every filter value is logged as query_match
    at its store time, and its body is fetched; a record of another zone or another origin is not."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _record_packet("h0", 1, "zone2", "ccnx:/content/h0/r1"),
            _record_packet("h2", 1, "zone1", "ccnx:/content/h2/body"),
            _record_packet("h0", 2, "zone1", "ccnx:/content/h0/r2"),
        ],
        clock=clock,
    )
    _serve_bodies(handle, clock, {"ccnx:/content/h0/r2": b"body-of-r2"}, {})
    config = _query_config(tmp_path)
    agent = build_agent(config, handle, clock=clock)
    lines = _step_until(agent, config, lambda ev: any(e["event"] == "body_fetch" for e in ev))

    stored = next(e for e in lines if e["event"] == "record_stored" and e["seq"] == 2)
    matches = [e for e in lines if e["event"] == "query_match"]
    assert matches == [
        {"event": "query_match", "ts_ms": stored["ts_ms"], "origin": "h0", "seq": 2, "content_name": "ccnx:/content/h0/r2"}
    ]
    fetches = [_without_ts(e) for e in lines if e["event"] == "body_fetch"]
    assert fetches == [
        {
            "event": "body_fetch",
            "origin": "h0",
            "seq": 2,
            "content_name": "ccnx:/content/h0/r2",
            "attempt": 1,
            "success": True,
            "bytes": 10,
        }
    ]
    assert [i for i in handle.sent_interests if i[0].startswith("ccnx:/content/")] == [
        ("ccnx:/content/h0/r2", 0, 300)
    ]


def test_a_failed_body_fetch_retries_at_the_back_of_the_queue_after_the_wait(tmp_path: Path):
    """A failed fetch is logged, waits BODY_FETCH_RETRY_WAIT_S, then rejoins the back of the
    queue: a match queued meanwhile is fetched first, and the retry logs attempt 2."""
    from semindex.agent import BODY_FETCH_RETRY_WAIT_S

    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _record_packet("h0", 1, "zone1", "ccnx:/content/h0/r1"),
            _record_packet("h0", 2, "zone1", "ccnx:/content/h0/r2"),
        ],
        clock=clock,
    )
    sent = _serve_bodies(
        handle, clock, {"ccnx:/content/h0/r1": b"one", "ccnx:/content/h0/r2": b"two"}, {"ccnx:/content/h0/r1": 1}
    )
    config = _query_config(tmp_path)
    agent = build_agent(config, handle, clock=clock)
    lines = _step_until(agent, config, lambda ev: sum(e["event"] == "body_fetch" for e in ev) == 3)

    fetches = [(e["seq"], e["attempt"], e["success"]) for e in lines if e["event"] == "body_fetch"]
    assert fetches == [(1, 1, False), (2, 1, True), (1, 2, True)]
    assert [name for name, _ in sent] == ["ccnx:/content/h0/r1", "ccnx:/content/h0/r2", "ccnx:/content/h0/r1"]
    failed_at_ms = next(e["ts_ms"] for e in lines if e["event"] == "body_fetch" and not e["success"])
    assert sent[2][1] * 1000 >= failed_at_ms + BODY_FETCH_RETRY_WAIT_S * 1000


def test_a_body_fetch_is_counted_in_bytes_and_never_in_control_bytes(tmp_path: Path):
    """The body's chunk Interest and Data move only bytes_sent/received; the control
    counters hold the record reply alone."""
    clock = _FakeClock(0.0)
    record = _record_packet("h0", 1, "zone1", "ccnx:/content/h0/r1")
    handle = _FakeHandle([record], clock=clock)
    body = b"b" * 700
    _serve_bodies(handle, clock, {"ccnx:/content/h0/r1": body}, {})
    config = _query_config(tmp_path)
    agent = build_agent(config, handle, clock=clock)
    _step_until(agent, config, lambda ev: any(e["event"] == "body_fetch" for e in ev))
    agent.shutdown()

    counters = _read_events(config)[-1]
    record_len = len(record.name.encode("utf-8")) + len(record.payload)
    body_name_len = len(b"ccnx:/content/h0/r1")
    assert _without_ts(counters) == {
        "event": "counters",
        "bytes_sent": body_name_len,
        "bytes_received": record_len + body_name_len + len(body),
        "control_bytes_sent": 0,
        "control_bytes_received": record_len,
    }


def test_a_body_fetch_in_flight_at_stop_is_logged_failed_and_nothing_new_starts(tmp_path: Path):
    """Stopping mid-fetch ends it as body_fetch(success=False) before the counters line,
    and the match still queued behind it is never fetched."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _record_packet("h0", 1, "zone1", "ccnx:/content/h0/r1"),
            _record_packet("h0", 2, "zone1", "ccnx:/content/h0/r2"),
        ],
        clock=clock,
    )
    sent = _serve_bodies(handle, clock, {"ccnx:/content/h0/r1": b"x"}, {"ccnx:/content/h0/r1": 1})
    config = _query_config(tmp_path, chunk_lifetime_ms=5000)
    agent = build_agent(config, handle, clock=clock)
    agent.step()
    agent.step()
    agent.request_stop()
    agent.run()

    lines = _read_events(config)
    assert [e["event"] for e in lines[-2:]] == ["body_fetch", "counters"]
    assert (lines[-2]["seq"], lines[-2]["attempt"], lines[-2]["success"], lines[-2]["bytes"]) == (1, 1, False, 0)
    assert [name for name, _ in sent] == ["ccnx:/content/h0/r1"]


def test_a_record_stored_from_a_snapshot_page_matches_the_query_too(tmp_path: Path):
    """In full sync mode a matching record arrives in a snapshot page, and is matched and
    fetched exactly as one arriving by record fetch."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock)
    _serve_bodies(handle, clock, {"ccnx:/content/h0/r1": b"paged"}, {})
    config = _query_config(tmp_path, neighbors=["h0"], sync_mode="full")
    agent = build_agent(config, handle, clock=clock)
    page_names: list[str] = []
    for _ in range(100):
        agent.step()
        page_names = [
            i[0]
            for i in handle.sent_interests
            if i[0].startswith("ccnx:/semidx/") and isinstance(names.parse(i[0]), names.SnapshotName)
        ]
        if page_names:
            break
    payload = schema.encode(
        schema.IndexRecord(
            origin="h0", seq=1, content_name="ccnx:/content/h0/r1", zone="zone1", disaster="flood", media="image",
            observed_at=1,
        )
    )
    handle.packets.append(
        _FakePacket(is_data=True, name=page_names[0], payload=snapshot.encode_page([("h0", 1, payload)]))
    )
    lines = _step_until(agent, config, lambda ev: any(e["event"] == "body_fetch" for e in ev))
    assert [(e["origin"], e["seq"]) for e in lines if e["event"] == "query_match"] == [("h0", 1)]
    fetch = next(e for e in lines if e["event"] == "body_fetch")
    assert (fetch["success"], fetch["bytes"]) == (True, 5)


def test_a_body_fetch_asks_for_a_window_of_chunks_and_its_retry_only_for_the_missing_ones(tmp_path: Path):
    """The config's body_chunk_window reaches the query's fetch, and attempt 2 carries on from
    the chunks attempt 1 held, its bytes counting the whole body."""
    clock = _FakeClock(0.0)
    name = "ccnx:/content/h0/r1"
    handle = _FakeHandle([_record_packet("h0", 1, "zone1", name)], clock=clock)
    real_send = handle.send_interest
    asked: list[int] = []

    def send_interest(interest_name: str, chunk_num: int, lifetime: int) -> None:
        """Serve a 4-chunk body, losing chunk 2 the first time it is asked for."""
        real_send(interest_name, chunk_num, lifetime)
        if interest_name != name:
            return
        asked.append(chunk_num)
        if chunk_num > 3 or (chunk_num == 2 and asked.count(2) == 1):
            return
        end = 3 if chunk_num == 3 else None
        handle.packets.append(
            _FakePacket(is_data=True, name=name, payload=b"x" * 10, chunk_num=chunk_num, end_chunk_num=end)
        )

    handle.send_interest = send_interest
    config = _query_config(tmp_path, body_chunk_window=2)
    agent = build_agent(config, handle, clock=clock)
    lines = _step_until(agent, config, lambda ev: sum(e["event"] == "body_fetch" for e in ev) == 2)
    fetches = [(e["attempt"], e["success"], e["bytes"]) for e in lines if e["event"] == "body_fetch"]
    assert fetches == [(1, False, 30), (2, True, 40)]
    assert asked == [0, 1, 2, 3, 2]
