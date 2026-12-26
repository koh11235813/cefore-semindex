"""semindex.gen: one experiment description -> a ReCefore scenario plus per-node agent configs.

A hand-written ReCefore YAML plus N hand-written agent JSON files (the
shape examples/two_host_sync.yaml/h0.json/h1.json were built as) risks the
two files disagreeing about a content name: the put event's `uri` and an
Index record's `content_name` are independent strings an author could
type differently without anything noticing. This module removes that risk
structurally by deriving both from one experiment description, in one
place (`_content_name_for`), so they cannot drift apart. With `body_bytes`
(2026-12-08), the publisher's per-record names and the body publisher's
puts are likewise both derived from one rule (`body_uri`, `creation_seqs`).

It also always emits the handful of ReCefore config shapes map.md and the
agent's own schema settled on for this baseline (ADR-0001/0002): `k: 1`
(see the module docstring link below for why), `hosts >= 3`, explicit
`links`, `prefix_routes` for every Sync-agent host, one `host_apps` entry
covering every Sync-agent host (plus, with `body_bytes`, a second one running
the body publisher on the publisher host), `warmup_gets` restricted to the publisher
fetching its own body, `debug.artifacts: ["node_dirs"]` so events.jsonl
survives teardown, and the publisher's `put` always at `at: 0`.

Run as:

    python -m semindex.gen <experiment.json> <outdir>

stdlib only: the emitted `<name>.yaml` is written as indented JSON, which
is valid YAML (JSON is a structural subset of YAML 1.1/1.2, and
ReCefore's own loader reads a `.yaml` file with `yaml.safe_load`) -- this
avoids hand-rolling a YAML block-style serializer for a format this
module fully controls the shape of.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass

from semindex import schema
from semindex.cefpyco_transport import DEFAULT_RECEIVE_TIMEOUT_MS
from semindex.engine import SyncConfig
from semindex.store import STORE_SYNCHRONOUS_MODES

# This generator and the agent it configures live in, and are only ever
# run from, this one repo's own venv -- ReCefore's host_apps argv is a
# literal argv list (no shell, no $PATH lookup), so the interpreter must
# be named by an absolute path matching examples/two_host_sync.yaml's own
# host_apps entry.
SEMINDEX_VENV_PYTHON = "/home/lab_shared/cefore-semindex/.venv/bin/python3"

# 2026-10-23 fix: that venv's editable install resolves `semindex` to the
# main checkout's src/, so an agent launched from it ran whatever branch
# that checkout had out, not the code that generated its config (a
# generator on a feature worktree emitted agent keys the main checkout's
# agent rejected at startup). Pinning PYTHONPATH to the src/ directory of
# the package doing the generating keeps generator and agent the same
# code; PYTHONPATH precedes the editable install's path entry.
SEMINDEX_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# map.md has no readiness hook between a host_apps process starting and
# cefnetd being reachable from it; the two-host kit budgets a few seconds
# for that gap before any node tries to register a prefix or send
# anything. A schedule entry due before this margin has elapsed could fire
# before the agent's cefpyco handle is even usable.
MIN_FIRST_RECORD_MARGIN_S = 3.0

_ATTR_FIELDS = ("zone", "disaster", "media")


class ExperimentError(ValueError):
    """An experiment description failed validation."""


@dataclass(frozen=True)
class ScheduleSpec:
    """One record-creation entry for one agent host, before `content_name` is filled in."""

    at_s: float
    zone: str
    disaster: str
    media: str


@dataclass(frozen=True)
class ProbeSpec:
    """One probe entry for one agent host; `None` attrs mean "any value", as agent.py accepts."""

    at_s: float
    zone: str | None
    disaster: str | None
    media: str | None


@dataclass(frozen=True)
class FaultDropRecSpec:
    """One fault.drop_rec entry: withhold replies for (origin, seq) `times` times."""

    origin: str
    seq: int
    times: int


@dataclass(frozen=True)
class EventSpec:
    """One ReCefore scheduler event passed through into the generated YAML's `events` list.

    `fields` holds every key besides `at`/`type` (e.g. `nodes` for
    link_down/link_up, `nodes`/`bandwidth` for bw_set, `host`/`downtime_s`
    for host_app_restart), kept as
    a plain dict since this module does not need to interpret them --
    only pass them through unchanged to the one place that does
    (ReCefore's own scheduler/validator).
    """

    at: float
    type: str
    fields: dict


@dataclass(frozen=True)
class PublisherSpec:
    """The one host that publishes a real content body via ReCefore's `put`."""

    host: int
    uri: str
    file: str
    expiry: float
    cache_time: float


@dataclass(frozen=True)
class QuerySpec:
    """The query host's watch: records from `origin` whose attrs equal every `filter` entry."""

    host: int
    origin: int
    filter: dict[str, str]


@dataclass(frozen=True)
class ExperimentSpec:
    """A fully validated experiment description: everything `generate()` needs, nothing it has to re-derive."""

    name: str
    num: int
    seed: int
    group: str
    hosts: int
    links: tuple[tuple[int, int], ...]
    duration: int
    output_dir: str
    agents: tuple[int, ...]
    publisher: PublisherSpec
    schedule: dict[int, tuple[ScheduleSpec, ...]]
    probes: dict[int, tuple[ProbeSpec, ...]]
    fault: dict[int, tuple[FaultDropRecSpec, ...]]
    events: tuple[EventSpec, ...]
    stop_at_s: float | None
    counters_snapshot_at_s: tuple[float, ...]
    state_poll_interval_choices_s: tuple[float, ...] | None
    state_poll_choice_jitter_frac: float | None
    # True to re-decide the choices interval when a poll resolves, or None if the key
    # was absent (2026-11-22; see parse_state_poll_choice_redecide).
    state_poll_choice_redecide: bool | None
    # {"intervals_s": [...], "jitter_frac": [...]}, both lists of floats, or None.
    state_poll_policy: dict[str, list[float]] | None
    # {"i_min_s": ..., "factor": ..., "i_max_s": ..., "jitter_frac": ..., "on_timeout": "keep"|"reset"}, or None.
    state_poll_rule: dict[str, float | str] | None
    # {"path": ..., "sha256": ..., "factory": ..., "args": {...}}, or None.
    state_poll_decider: dict | None
    max_in_flight_per_neighbor: int | None
    store_synchronous: str | None
    # "diff" or "full", or None if the key was absent (2026-12-08; see parse_sync_mode).
    sync_mode: str | None
    # Size of every per-record body the publisher puts, or None if the key was absent
    # (2026-12-08; see parse_body_bytes).
    body_bytes: int | None = None
    # The one host that watches its store for the publisher's matching records and
    # fetches their bodies, or None if the key was absent (2026-12-08; see parse_query).
    query: QuerySpec | None = None
    # How many chunks of a body the query host asks for at once, or None if the key was
    # absent (2026-12-27; see parse_body_chunk_window).
    body_chunk_window: int | None = None


_TOP_LEVEL_REQUIRED = (
    "name",
    "num",
    "seed",
    "group",
    "hosts",
    "links",
    "duration",
    "output_dir",
    "agents",
    "publisher",
)
_TOP_LEVEL_OPTIONAL = (
    "schedule",
    "probes",
    "fault",
    "events",
    "stop_at_s",
    "counters_snapshot_at_s",
    "state_poll_interval_choices_s",
    "state_poll_choice_jitter_frac",
    "state_poll_choice_redecide",
    "state_poll_policy",
    "state_poll_rule",
    "state_poll_decider",
    "max_in_flight_per_neighbor",
    "store_synchronous",
    "sync_mode",
    "body_bytes",
    "query",
    "body_chunk_window",
)
_TOP_LEVEL_ALLOWED = frozenset(_TOP_LEVEL_REQUIRED) | frozenset(_TOP_LEVEL_OPTIONAL)

_PUBLISHER_REQUIRED = ("host", "uri", "file", "expiry", "cache_time")
_SCHEDULE_ENTRY_ALLOWED = frozenset({"at_s", "zone", "disaster", "media"})
_PROBE_ENTRY_ALLOWED = frozenset({"at_s", "zone", "disaster", "media"})
_FAULT_DROP_REC_ALLOWED = frozenset({"origin", "seq", "times"})
_EVENT_ALLOWED_TYPES = frozenset({"link_down", "link_up", "bw_set", "host_app_restart"})
_LINK_EVENT_REQUIRED = frozenset({"nodes"})
_BW_SET_EVENT_REQUIRED = frozenset({"nodes", "bandwidth"})
# Mininet's TCIntf ignores a rate above this with only a log line, and ReCefore
# still records the bw_set as successful, so a larger value would run unlimited
# while every stored artifact says it was limited.
BW_MBPS_MAX = 1000.0
# 2026-12-08: Mininet writes the rate into tc as `%fMbit`, six decimals, so a rate
# much below 1 kbit/s is rounded far from the one stored, and one below 1e-6
# becomes `0.000000Mbit`, which tc would refuse with only a log line; either way
# the run would not run at the rate every stored artifact names.
BW_MBPS_MIN = 0.001
_RESTART_EVENT_REQUIRED = frozenset({"host", "downtime_s"})
# The largest body the eval runs use. cefputfile splits a body into chunks of its default
# block size, 1024 bytes, which the body puts leave unset. 2026-12-27: was 1024, one chunk.
BODY_BYTES_MAX = 128 * 1024
BODY_CHUNK_WINDOW_MAX = 64
_QUERY_KEYS = ("host", "origin", "filter")
# The one body file every per-record put reads, written next to the agent configs.
BODY_FILE_NAME = "body.bin"
# Where the body publisher logs one line per put, in the publisher's node dir.
BODY_PUTS_FILE_NAME = "body_puts.jsonl"


def _node_name(host: int) -> str:
    """The one place a host index becomes a node name; every other module reads this convention, none re-derives it."""
    return f"h{host}"


def _content_name_for(host: int, spec_publisher: PublisherSpec) -> str:
    """The content name this host's own Index records point at.

    The publisher's own records must name exactly the body it actually
    published via `put` -- any other string here would make the put event
    and the record schedule disagree about what was published. Every
    other agent host has no real `put` behind it in these experiments, so
    its records get a per-node placeholder name instead: no generated
    experiment in this baseline has a second real publisher, so nothing
    else ever has to match it. With `body_bytes` the publisher's records name
    their own bodies instead (`body_uri`), and this name applies only to the
    other hosts.
    """
    if host == spec_publisher.host:
        return spec_publisher.uri
    return f"ccnx:/content/{_node_name(host)}/body"


def body_prefix(host: int) -> str:
    """The name prefix every per-record body of `host` sits under, routed to `host`."""
    return f"ccnx:/content/{_node_name(host)}"


def body_uri(host: int, seq: int) -> str:
    """The content name of `host`'s per-record body for its record `seq`.

    Public so the validity check derives the names it expects from the same rule
    the generator wrote them with.
    """
    return f"{body_prefix(host)}/r{seq}"


def body_publisher_config_name(host: int) -> str:
    """The file name of `host`'s body publisher config, beside its agent config."""
    return f"{_node_name(host)}.bodies.json"


def creation_seqs(at_s: list[float]) -> list[int]:
    """The seq the agent gives each schedule entry, in the entries' own order.

    The agent creates its records in at_s order, ties in schedule order (a stable
    sort), numbering them from 1, so this ranks the entries the same way. Public
    for the same reason as `body_uri`.
    """
    order = sorted(range(len(at_s)), key=lambda i: at_s[i])
    seqs = [0] * len(at_s)
    for rank, idx in enumerate(order):
        seqs[idx] = rank + 1
    return seqs


def _require_int(value, label: str) -> int:
    """Validate `value` as an int (not a bool, which is a Python int subtype) and return it."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ExperimentError(f"{label} must be an integer")
    return value


def _require_number(value, label: str) -> float:
    """Validate `value` as an int or float (not a bool) and return it as a float."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ExperimentError(f"{label} must be a number")
    return float(value)


def _require_non_empty_string(value, label: str) -> str:
    """Validate `value` as a non-empty string and return it."""
    if not isinstance(value, str) or not value:
        raise ExperimentError(f"{label} must be a non-empty string")
    return value


def _require_host_index(value, label: str, hosts: int) -> int:
    """Validate `value` as an integer host index in range [0, hosts) and return it."""
    host = _require_int(value, label)
    if host < 0 or host >= hosts:
        raise ExperimentError(f"{label} must be in range [0, {hosts})")
    return host


def _parse_host_key(host_key: str, label: str) -> int:
    """Parse a schedule/probes/fault dict key (a JSON object key, always a string) as a host index."""
    try:
        return int(host_key)
    except (TypeError, ValueError):
        raise ExperimentError(f"{label} must be an integer host index") from None


def _parse_publisher(raw, hosts: int) -> PublisherSpec:
    """Validate the required `publisher` block and build the `PublisherSpec` it describes."""
    if not isinstance(raw, dict):
        raise ExperimentError("publisher must be an object")
    unknown = sorted(set(raw) - set(_PUBLISHER_REQUIRED))
    if unknown:
        raise ExperimentError(f"publisher has unknown key: {unknown[0]!r}")
    missing = [k for k in _PUBLISHER_REQUIRED if k not in raw]
    if missing:
        raise ExperimentError(f"publisher missing required key: {missing[0]!r}")
    host = _require_host_index(raw["host"], "publisher.host", hosts)
    uri = _require_non_empty_string(raw["uri"], "publisher.uri")
    file_ = _require_non_empty_string(raw["file"], "publisher.file")
    expiry = _require_number(raw["expiry"], "publisher.expiry")
    cache_time = _require_number(raw["cache_time"], "publisher.cache_time")
    return PublisherSpec(host=host, uri=uri, file=file_, expiry=expiry, cache_time=cache_time)


def _parse_links(raw, hosts: int) -> tuple[tuple[int, int], ...]:
    """Validate the required `links` list of [host_a, host_b] pairs and build the tuple of pairs it describes."""
    if not isinstance(raw, list) or not raw:
        raise ExperimentError("links must be a non-empty list of [host_a, host_b] pairs")
    links = []
    for idx, entry in enumerate(raw):
        prefix = f"links[{idx}]"
        if not isinstance(entry, list) or len(entry) != 2:
            raise ExperimentError(f"{prefix} must be a 2-element list")
        a = _require_host_index(entry[0], f"{prefix}[0]", hosts)
        b = _require_host_index(entry[1], f"{prefix}[1]", hosts)
        if a == b:
            raise ExperimentError(f"{prefix} must not link a host to itself")
        links.append((a, b))
    return tuple(links)


def _parse_agents(raw, hosts: int) -> tuple[int, ...]:
    """Validate the required `agents` list of host indices and return it sorted, as a tuple."""
    if not isinstance(raw, list) or not raw:
        raise ExperimentError("agents must be a non-empty list of host indices")
    agents = [_require_host_index(h, f"agents[{idx}]", hosts) for idx, h in enumerate(raw)]
    if len(agents) != len(set(agents)):
        raise ExperimentError("agents must not contain duplicates")
    return tuple(sorted(agents))


def _neighbors_of(host: int, links: tuple[tuple[int, int], ...], agents: tuple[int, ...]) -> tuple[str, ...]:
    """Every other agent host directly linked to `host`, as node names, in ascending host order.

    Scoped to `agents`, not every linked host: a non-agent host (e.g. an
    idle router kept only to satisfy ReCefore's `hosts >= 3`) runs no
    Sync agent and so can never be a sync neighbor, even if it sits
    directly on the link.
    """
    neighbor_hosts = set()
    for a, b in links:
        if a == host and b in agents:
            neighbor_hosts.add(b)
        elif b == host and a in agents:
            neighbor_hosts.add(a)
    neighbor_hosts.discard(host)
    return tuple(_node_name(h) for h in sorted(neighbor_hosts))


def _parse_schedule(raw, hosts: int, agents: tuple[int, ...]) -> dict[int, tuple[ScheduleSpec, ...]]:
    """Validate the optional `schedule` block (host index -> record-creation entries) and build it."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ExperimentError("schedule must be an object keyed by host index")
    result: dict[int, tuple[ScheduleSpec, ...]] = {}
    for host_key, entries in raw.items():
        host = _require_host_index(_parse_host_key(host_key, "schedule key"), f"schedule[{host_key!r}]", hosts)
        if host not in agents:
            raise ExperimentError(f"schedule[{host_key!r}] names a host that is not in agents")
        if not isinstance(entries, list):
            raise ExperimentError(f"schedule[{host_key!r}] must be a list")
        parsed = []
        for idx, entry in enumerate(entries):
            prefix = f"schedule[{host_key!r}][{idx}]"
            if not isinstance(entry, dict):
                raise ExperimentError(f"{prefix} must be an object")
            unknown = sorted(set(entry) - _SCHEDULE_ENTRY_ALLOWED)
            if unknown:
                raise ExperimentError(f"{prefix} has unknown key: {unknown[0]!r}")
            missing = [k for k in ("at_s",) + _ATTR_FIELDS if k not in entry]
            if missing:
                raise ExperimentError(f"{prefix} missing required key: {missing[0]!r}")
            at_s = _require_number(entry["at_s"], f"{prefix}.at_s")
            zone = entry["zone"]
            if zone not in schema.ZONES:
                raise ExperimentError(f"{prefix}.zone must be one of {sorted(schema.ZONES)}")
            disaster = entry["disaster"]
            if disaster not in schema.DISASTERS:
                raise ExperimentError(f"{prefix}.disaster must be one of {sorted(schema.DISASTERS)}")
            media = entry["media"]
            if media not in schema.MEDIA:
                raise ExperimentError(f"{prefix}.media must be one of {sorted(schema.MEDIA)}")
            parsed.append(ScheduleSpec(at_s=at_s, zone=zone, disaster=disaster, media=media))
        result[host] = tuple(parsed)
    return result


def _parse_probes(raw, hosts: int, agents: tuple[int, ...]) -> dict[int, tuple[ProbeSpec, ...]]:
    """Validate the optional `probes` block (host index -> probe entries) and build it."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ExperimentError("probes must be an object keyed by host index")
    result: dict[int, tuple[ProbeSpec, ...]] = {}
    for host_key, entries in raw.items():
        host = _require_host_index(_parse_host_key(host_key, "probes key"), f"probes[{host_key!r}]", hosts)
        if host not in agents:
            raise ExperimentError(f"probes[{host_key!r}] names a host that is not in agents")
        if not isinstance(entries, list):
            raise ExperimentError(f"probes[{host_key!r}] must be a list")
        parsed = []
        for idx, entry in enumerate(entries):
            prefix = f"probes[{host_key!r}][{idx}]"
            if not isinstance(entry, dict):
                raise ExperimentError(f"{prefix} must be an object")
            unknown = sorted(set(entry) - _PROBE_ENTRY_ALLOWED)
            if unknown:
                raise ExperimentError(f"{prefix} has unknown key: {unknown[0]!r}")
            if "at_s" not in entry:
                raise ExperimentError(f"{prefix} missing required key: 'at_s'")
            at_s = _require_number(entry["at_s"], f"{prefix}.at_s")
            values: dict[str, str | None] = {}
            vocab_by_field = {"zone": schema.ZONES, "disaster": schema.DISASTERS, "media": schema.MEDIA}
            for field_name, vocabulary in vocab_by_field.items():
                if field_name in entry:
                    if entry[field_name] not in vocabulary:
                        raise ExperimentError(f"{prefix}.{field_name} must be one of {sorted(vocabulary)}")
                    values[field_name] = entry[field_name]
                else:
                    values[field_name] = None
            parsed.append(ProbeSpec(at_s=at_s, **values))
        result[host] = tuple(parsed)
    return result


def _parse_fault(raw, hosts: int, agents: tuple[int, ...]) -> dict[int, tuple[FaultDropRecSpec, ...]]:
    """Validate the optional `fault` block (host index -> drop_rec entries) and build it."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ExperimentError("fault must be an object keyed by host index")
    result: dict[int, tuple[FaultDropRecSpec, ...]] = {}
    for host_key, block in raw.items():
        host = _require_host_index(_parse_host_key(host_key, "fault key"), f"fault[{host_key!r}]", hosts)
        if host not in agents:
            raise ExperimentError(f"fault[{host_key!r}] names a host that is not in agents")
        if not isinstance(block, dict):
            raise ExperimentError(f"fault[{host_key!r}] must be an object")
        unknown = sorted(set(block) - {"drop_rec"})
        if unknown:
            raise ExperimentError(f"fault[{host_key!r}] has unknown key: {unknown[0]!r}")
        drop_rec = block.get("drop_rec", [])
        if not isinstance(drop_rec, list):
            raise ExperimentError(f"fault[{host_key!r}].drop_rec must be a list")
        parsed = []
        for idx, entry in enumerate(drop_rec):
            prefix = f"fault[{host_key!r}].drop_rec[{idx}]"
            if not isinstance(entry, dict):
                raise ExperimentError(f"{prefix} must be an object")
            unknown_entry = sorted(set(entry) - _FAULT_DROP_REC_ALLOWED)
            if unknown_entry:
                raise ExperimentError(f"{prefix} has unknown key: {unknown_entry[0]!r}")
            missing_entry = [k for k in _FAULT_DROP_REC_ALLOWED if k not in entry]
            if missing_entry:
                raise ExperimentError(f"{prefix} missing required key: {sorted(missing_entry)[0]!r}")
            origin = _require_non_empty_string(entry["origin"], f"{prefix}.origin")
            seq = _require_int(entry["seq"], f"{prefix}.seq")
            if seq < 1:
                raise ExperimentError(f"{prefix}.seq must be >= 1")
            times = _require_int(entry["times"], f"{prefix}.times")
            if times < 1:
                raise ExperimentError(f"{prefix}.times must be >= 1")
            parsed.append(FaultDropRecSpec(origin=origin, seq=seq, times=times))
        result[host] = tuple(parsed)
    return result


def parse_bw_mbps(raw, label: str) -> float:
    """Validate one link rate in Mbps (a finite number, BW_MBPS_MIN <= raw <= BW_MBPS_MAX) and return it as a float.

    Public so a sweep can refuse a bad rate once, up front, with the same rule
    the generated bw_set events are checked against here.
    """
    value = _require_number(raw, label)
    if not math.isfinite(value) or value < BW_MBPS_MIN or value > BW_MBPS_MAX:
        raise ExperimentError(f"{label} must be a finite number >= {BW_MBPS_MIN:g} and <= {BW_MBPS_MAX:g}")
    return value


def _parse_events(raw, hosts: int, links: tuple[tuple[int, int], ...]) -> tuple[EventSpec, ...]:
    """Validate the optional `events` list (link_down/link_up/bw_set/host_app_restart) and build it."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ExperimentError("events must be a list")
    parsed = []
    for idx, entry in enumerate(raw):
        prefix = f"events[{idx}]"
        if not isinstance(entry, dict):
            raise ExperimentError(f"{prefix} must be an object")
        if "at" not in entry:
            raise ExperimentError(f"{prefix} missing required key: 'at'")
        if "type" not in entry:
            raise ExperimentError(f"{prefix} missing required key: 'type'")
        at = _require_number(entry["at"], f"{prefix}.at")
        if at < 0:
            raise ExperimentError(f"{prefix}.at must be >= 0")
        event_type = entry["type"]
        if event_type not in _EVENT_ALLOWED_TYPES:
            raise ExperimentError(f"{prefix}.type must be one of {sorted(_EVENT_ALLOWED_TYPES)}")
        fields = {k: v for k, v in entry.items() if k not in ("at", "type")}
        if event_type in ("link_down", "link_up"):
            missing = sorted(_LINK_EVENT_REQUIRED - set(fields))
            if missing:
                raise ExperimentError(f"{prefix} missing required key: {missing[0]!r}")
            nodes = fields["nodes"]
            if not isinstance(nodes, list) or len(nodes) != 2:
                raise ExperimentError(f"{prefix}.nodes must be a 2-element list")
            for pos, h in enumerate(nodes):
                _require_host_index(h, f"{prefix}.nodes[{pos}]", hosts)
        elif event_type == "bw_set":
            missing = sorted(_BW_SET_EVENT_REQUIRED - set(fields))
            if missing:
                raise ExperimentError(f"{prefix} missing required key: {missing[0]!r}")
            nodes = fields["nodes"]
            if not isinstance(nodes, list) or len(nodes) != 2:
                raise ExperimentError(f"{prefix}.nodes must be a 2-element list")
            for pos, h in enumerate(nodes):
                _require_host_index(h, f"{prefix}.nodes[{pos}]", hosts)
            # ReCefore reports a bw_set on a pair with no shared switch as a
            # failed event, not a config error, so the run would start and
            # carry on at full rate on every link.
            if frozenset(nodes) not in {frozenset(link) for link in links}:
                raise ExperimentError(f"{prefix}.nodes must be the two ends of one of links")
            parse_bw_mbps(fields["bandwidth"], f"{prefix}.bandwidth")
        elif event_type == "host_app_restart":
            missing = sorted(_RESTART_EVENT_REQUIRED - set(fields))
            if missing:
                raise ExperimentError(f"{prefix} missing required key: {missing[0]!r}")
            _require_host_index(fields["host"], f"{prefix}.host", hosts)
            downtime_s = _require_number(fields["downtime_s"], f"{prefix}.downtime_s")
            if downtime_s <= 0:
                raise ExperimentError(f"{prefix}.downtime_s must be > 0")
        parsed.append(EventSpec(at=at, type=event_type, fields=fields))
    return tuple(parsed)


def _parse_stop_at_s(raw) -> float | None:
    """Validate the optional `stop_at_s` top-level key and return it, or None if absent.

    Forwarded verbatim into every generated agent config; this module
    checks only that the value is a number, never what an agent process
    does with it.
    """
    if raw is None:
        return None
    return _require_number(raw, "stop_at_s")


def _parse_counters_snapshot_at_s(raw) -> tuple[float, ...]:
    """Validate the optional `counters_snapshot_at_s` top-level key and build the tuple it describes.

    Forwarded verbatim into every generated agent config; this module
    checks only that the value is a list of numbers. An absent key builds
    an empty tuple, which is indistinguishable from an explicit `[]`.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ExperimentError("counters_snapshot_at_s must be a list of numbers")
    return tuple(_require_number(v, f"counters_snapshot_at_s[{idx}]") for idx, v in enumerate(raw))


def parse_state_poll_interval_choices_s(raw) -> tuple[float, ...] | None:
    """Validate the optional `state_poll_interval_choices_s` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, the same as
    stop_at_s. 2026-10-26 fix: each value must be a finite number > 0 -- NaN
    and infinity used to pass -- checked here, not only by the agent, because a non-finite interval stops that agent's
    polling for good and would otherwise surface only after a full run;
    agent.validate_config still owns the rest of the policy's rules
    (non-empty, no duplicates).
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ExperimentError("state_poll_interval_choices_s must be a list of numbers")
    result = []
    for idx, v in enumerate(raw):
        label = f"state_poll_interval_choices_s[{idx}]"
        value = _require_number(v, label)
        if not math.isfinite(value) or value <= 0:
            raise ExperimentError(f"{label} must be a finite number > 0")
        result.append(value)
    return tuple(result)


def parse_state_poll_choice_jitter_frac(raw, *, have_choices: bool) -> float | None:
    """Validate the optional `state_poll_choice_jitter_frac` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config. Checked here as well
    as by the agent (finite, in [0, 1), only with choices) so a bad value fails
    at generation, not after a full run.
    """
    if raw is None:
        return None
    if not have_choices:
        raise ExperimentError("state_poll_choice_jitter_frac requires state_poll_interval_choices_s")
    value = _require_number(raw, "state_poll_choice_jitter_frac")
    if not math.isfinite(value) or not 0 <= value < 1:
        raise ExperimentError("state_poll_choice_jitter_frac must be a finite number in [0, 1)")
    return value


def parse_state_poll_choice_redecide(raw, *, have_choices: bool) -> bool | None:
    """Validate the optional `state_poll_choice_redecide` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, where it makes a poll that
    is answered or times out re-draw the choices interval instead of leaving the draw
    made at the previous poll's send time standing (engine.SyncConfig). 2026-11-22:
    checked here as well as by the agent (a real boolean, only with choices) so a bad
    value fails at generation, not after a full run. The structural and combination
    messages are the agent's text, as for the choice jitter.
    """
    if raw is None:
        return None
    if not have_choices:
        raise ExperimentError("state_poll_choice_redecide requires state_poll_interval_choices_s")
    if not isinstance(raw, bool):
        raise ExperimentError("state_poll_choice_redecide must be a boolean")
    return raw


def parse_state_poll_decider(
    raw,
    *,
    have_policy: bool,
    have_rule: bool,
    have_choices: bool,
    have_redecide: bool,
    choices: tuple[float, ...] | None,
    choice_jitter_frac: float | None,
) -> dict | None:
    """Validate the optional `state_poll_decider` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, where it names the external
    object the agent asks for each poll's next interval (semindex.decider, reached
    through agent.build_agent). 2026-11-27: every rule agent._validate_poll_decider
    enforces is checked here too, so a bad spec fails at generation, not at every
    agent's startup mid-run. `have_policy`/`have_rule` are checked here rather than by
    adding this key to parse_state_poll_policy's/parse_state_poll_rule's own
    combination parameters, the same reason the agent's own validator gives (see its
    docstring): those two functions' parameters name only the keys that existed when
    each was written. Every message here, the bound's included, is the agent's own
    text verbatim; none of it is this module's own phrasing. The bound below
    reads `interest_lifetime_ms` and `receive_timeout_ms` off the agent's own defaults,
    not off a top-level experiment key -- neither is one, so every generated config
    actually runs with exactly these two values.
    """
    if raw is None:
        return None
    if have_policy:
        raise ExperimentError("state_poll_decider cannot be combined with state_poll_policy")
    if have_rule:
        raise ExperimentError("state_poll_decider cannot be combined with state_poll_rule")
    if not have_choices:
        raise ExperimentError("state_poll_decider requires state_poll_interval_choices_s")
    if not have_redecide:
        raise ExperimentError("state_poll_decider requires state_poll_choice_redecide")
    if not isinstance(raw, dict) or set(raw) != {"path", "sha256", "factory", "args"}:
        raise ExperimentError("state_poll_decider must be an object with keys path, sha256, factory and args")
    path = raw["path"]
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        raise ExperimentError("state_poll_decider.path must be a non-empty absolute path")
    sha256 = raw["sha256"]
    if not isinstance(sha256, str) or len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise ExperimentError("state_poll_decider.sha256 must be 64 lower-case hex characters")
    factory = raw["factory"]
    if not isinstance(factory, str) or not factory.isidentifier():
        raise ExperimentError("state_poll_decider.factory must be a Python identifier")
    args = raw["args"]
    if not isinstance(args, dict):
        raise ExperimentError("state_poll_decider.args must be an object")
    effective_jitter = (
        choice_jitter_frac if choice_jitter_frac is not None else SyncConfig.state_poll_choice_jitter_frac
    )
    smallest_applied_ms = min(choices) * (1 - effective_jitter) * 1000
    if not smallest_applied_ms > SyncConfig.interest_lifetime_ms + DEFAULT_RECEIVE_TIMEOUT_MS:
        raise ExperimentError(
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms"
        )
    return {"path": path, "sha256": sha256, "factory": factory, "args": dict(args)}


def parse_state_poll_policy(raw, *, have_choices: bool, have_choice_jitter: bool) -> dict[str, list[float]] | None:
    """Validate the optional `state_poll_policy` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, where it is the
    interval table the agent re-decides each next poll from (ADR 0004): an
    object with `intervals_s` and `jitter_frac`, equal-length lists of 1 to 4
    numbers, row k used after k consecutive poll timeouts. 2026-11-03: every
    rule agent._validate_poll_policy enforces is checked here too -- intervals
    finite and > 0, each jitter finite in [0, 1), and no combination with the
    choices keys, which the table would silently ignore -- so a bad policy
    fails at generation, not at every agent's startup mid-run. The numeric
    messages use this module's own phrasing (as for the choices); the
    structural and combination ones are the agent's text. The agent's "requires
    seed" rule has no counterpart here: `seed` is a required top-level key.
    The agent's other combined keys (state_poll_interval_s and
    state_poll_jitter_frac) are not experiment keys at all.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"intervals_s", "jitter_frac"}:
        raise ExperimentError("state_poll_policy must be an object with keys intervals_s and jitter_frac")
    intervals = raw["intervals_s"]
    if not isinstance(intervals, list) or not 1 <= len(intervals) <= 4:
        raise ExperimentError("state_poll_policy.intervals_s must be a list of 1 to 4 numbers")
    interval_values = []
    for idx, v in enumerate(intervals):
        label = f"state_poll_policy.intervals_s[{idx}]"
        value = _require_number(v, label)
        if not math.isfinite(value) or value <= 0:
            raise ExperimentError(f"{label} must be a finite number > 0")
        interval_values.append(value)
    jitters = raw["jitter_frac"]
    if not isinstance(jitters, list) or len(jitters) != len(intervals):
        raise ExperimentError("state_poll_policy.jitter_frac must be a list as long as state_poll_policy.intervals_s")
    jitter_values = []
    for idx, v in enumerate(jitters):
        label = f"state_poll_policy.jitter_frac[{idx}]"
        value = _require_number(v, label)
        if not math.isfinite(value) or not 0 <= value < 1:
            raise ExperimentError(f"{label} must be a finite number in [0, 1)")
        jitter_values.append(value)
    if have_choices:
        raise ExperimentError("state_poll_policy cannot be combined with state_poll_interval_choices_s")
    if have_choice_jitter:
        raise ExperimentError("state_poll_policy cannot be combined with state_poll_choice_jitter_frac")
    return {"intervals_s": interval_values, "jitter_frac": jitter_values}


def parse_state_poll_rule(
    raw, *, have_policy: bool, have_choices: bool, have_choice_jitter: bool
) -> dict[str, float | str] | None:
    """Validate the optional `state_poll_rule` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, where it is the
    per-neighbor interval the agent moves with what each reply carried
    (engine.StatePollRule): the interval starts at `i_min_s`, is multiplied by
    `factor` up to `i_max_s` for a reply that brought nothing new, drops to
    `i_min_s` for one that brought something, and on a timeout either stays put
    or drops to `i_min_s` as `on_timeout` says. 2026-11-18: every rule
    agent._validate_poll_rule enforces is checked here too, so a bad rule fails
    at generation, not at every agent's startup mid-run. The numeric messages
    use this module's own phrasing (as for the policy); the structural and
    combination ones are the agent's text. The agent's "requires seed" rule has
    no counterpart here: `seed` is a required top-level key. The agent's other
    combined keys (state_poll_interval_s and state_poll_jitter_frac) are not
    experiment keys at all.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"i_min_s", "factor", "i_max_s", "jitter_frac", "on_timeout"}:
        raise ExperimentError(
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout"
        )
    i_min_s = _require_number(raw["i_min_s"], "state_poll_rule.i_min_s")
    if not math.isfinite(i_min_s) or i_min_s <= 0:
        raise ExperimentError("state_poll_rule.i_min_s must be a finite number > 0")
    factor = _require_number(raw["factor"], "state_poll_rule.factor")
    # A factor below 1 would shrink the interval on a reply that brought nothing,
    # which is the opposite of the backing-off this rule exists to express.
    if not math.isfinite(factor) or factor < 1:
        raise ExperimentError("state_poll_rule.factor must be a finite number >= 1")
    i_max_s = _require_number(raw["i_max_s"], "state_poll_rule.i_max_s")
    if not math.isfinite(i_max_s) or i_max_s < i_min_s:
        raise ExperimentError("state_poll_rule.i_max_s must be a finite number >= state_poll_rule.i_min_s")
    jitter_frac = _require_number(raw["jitter_frac"], "state_poll_rule.jitter_frac")
    if not math.isfinite(jitter_frac) or not 0 <= jitter_frac < 1:
        raise ExperimentError("state_poll_rule.jitter_frac must be a finite number in [0, 1)")
    on_timeout = raw["on_timeout"]
    if not isinstance(on_timeout, str) or on_timeout not in ("keep", "reset"):
        raise ExperimentError('state_poll_rule.on_timeout must be "keep" or "reset"')
    if have_policy:
        raise ExperimentError("state_poll_rule cannot be combined with state_poll_policy")
    if have_choices:
        raise ExperimentError("state_poll_rule cannot be combined with state_poll_interval_choices_s")
    if have_choice_jitter:
        raise ExperimentError("state_poll_rule cannot be combined with state_poll_choice_jitter_frac")
    return {
        "i_min_s": i_min_s,
        "factor": factor,
        "i_max_s": i_max_s,
        "jitter_frac": jitter_frac,
        "on_timeout": on_timeout,
    }


def parse_max_in_flight_per_neighbor(raw) -> int | None:
    """Validate the optional `max_in_flight_per_neighbor` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, where it caps the
    fetch Interests an agent keeps outstanding toward any one neighbor. The
    agent itself accepts 0, but 0 would leave no fetch slot at all, so no
    record ever propagates and the run measures nothing; that is refused here,
    at generation, rather than discovered after a full run. A bool is refused
    too, since Python would otherwise take True as 1.
    """
    if raw is None:
        return None
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
        raise ExperimentError("max_in_flight_per_neighbor must be an integer >= 1")
    return raw


def parse_store_synchronous(raw) -> str | None:
    """Validate the optional `store_synchronous` top-level key, or None if absent.

    Forwarded verbatim into every generated agent config, where it sets the
    agents' index.db `PRAGMA synchronous`. The agent refuses anything but
    the exact mode names with this same message; checking here too stops a
    bad value at generation instead of at every agent's startup mid-run.
    """
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in STORE_SYNCHRONOUS_MODES:
        raise ExperimentError(f"store_synchronous must be one of {list(STORE_SYNCHRONOUS_MODES)}")
    return raw


def parse_body_bytes(raw) -> int | None:
    """Validate the optional `body_bytes` top-level key (1..BODY_BYTES_MAX), or None if absent.

    With it, every record of the publisher names a body of its own, put at the
    record's creation time (see `_build_body_publisher_config`).
    """
    if raw is None:
        return None
    value = _require_int(raw, "body_bytes")
    if value < 1 or value > BODY_BYTES_MAX:
        raise ExperimentError(f"body_bytes must be in range [1, {BODY_BYTES_MAX}]")
    return value


def parse_body_chunk_window(raw, *, have_query: bool) -> int | None:
    """Validate the optional `body_chunk_window` top-level key (1..BODY_CHUNK_WINDOW_MAX), or
    None if absent: how many chunks of a body the query host asks for at once. Without a
    query nothing would read it, so it is refused rather than ignored."""
    if raw is None:
        return None
    value = _require_int(raw, "body_chunk_window")
    if value < 1 or value > BODY_CHUNK_WINDOW_MAX:
        raise ExperimentError(f"body_chunk_window must be in range [1, {BODY_CHUNK_WINDOW_MAX}]")
    if not have_query:
        raise ExperimentError("body_chunk_window requires query")
    return value


def parse_query(
    raw, hosts: int, agents: tuple[int, ...], probe_hosts: frozenset[int], *, have_body_bytes: bool
) -> QuerySpec | None:
    """Validate the optional `query` top-level key, or None if absent.

    `{"host": h, "origin": o, "filter": {attr: value, ...}}`: the agent on `host`
    logs every record from `origin` it stores whose attrs equal every filter
    entry, and fetches its body. An empty filter matches every record, as a
    probe with no attrs does. The host must not run probes: the agent fetches
    one body at a time, and a query sharing that with probes would change when
    the probes' own fetches run. 2026-12-08: a query also requires `body_bytes`.
    Without it every record of the publisher names the one seed body put at t0, so
    each fetch after the first could be answered by a copy of that same body, and
    the fetch results would not say whether a record's own content was reachable.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ExperimentError("query must be an object")
    unknown = sorted(set(raw) - set(_QUERY_KEYS))
    if unknown:
        raise ExperimentError(f"query has unknown key: {unknown[0]!r}")
    missing = [k for k in _QUERY_KEYS if k not in raw]
    if missing:
        raise ExperimentError(f"query missing required key: {missing[0]!r}")
    host = _require_host_index(raw["host"], "query.host", hosts)
    origin = _require_host_index(raw["origin"], "query.origin", hosts)
    for label, value in (("query.host", host), ("query.origin", origin)):
        if value not in agents:
            raise ExperimentError(f"{label} names a host that is not in agents")
    if origin == host:
        raise ExperimentError("query.origin must differ from query.host")
    if host in probe_hosts:
        raise ExperimentError("query.host must not run probes")
    filter_raw = raw["filter"]
    if not isinstance(filter_raw, dict):
        raise ExperimentError("query.filter must be an object")
    vocab_by_field = {"zone": schema.ZONES, "disaster": schema.DISASTERS, "media": schema.MEDIA}
    unknown = sorted(set(filter_raw) - set(vocab_by_field))
    if unknown:
        raise ExperimentError(f"query.filter has unknown key: {unknown[0]!r}")
    for field_name in sorted(filter_raw):
        vocabulary = vocab_by_field[field_name]
        if not isinstance(filter_raw[field_name], str) or filter_raw[field_name] not in vocabulary:
            raise ExperimentError(f"query.filter.{field_name} must be one of {sorted(vocabulary)}")
    # Last, so every malformed query still reports its own shape error first.
    if not have_body_bytes:
        raise ExperimentError("query requires body_bytes")
    return QuerySpec(host=host, origin=origin, filter=dict(filter_raw))


def parse_sync_mode(
    raw, *, have_policy: bool, have_rule: bool, have_redecide: bool, have_decider: bool, have_fault: bool
) -> str | None:
    """Validate the optional `sync_mode` top-level key, or None if absent.

    Forwarded into every generated agent config only when "full", where it pages
    each neighbor's whole index once per poll instead of polling its state (ADR
    0006). 2026-12-08: checked here as well as by the agent, with the agent's
    messages, so a full-mode run beside a poll mode that re-decides on a state
    reply -- which full mode never receives -- fails at generation, not after a
    full run. A fault.drop_rec is refused here only, not by the agent: it withholds
    a holder's replies to record Interests, which no node sends when every node runs
    full mode, as every generated one does, so check.py's expected fetch timeouts
    could never happen; an agent alone cannot tell whether its neighbors run full
    mode too.
    """
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in ("diff", "full"):
        raise ExperimentError('sync_mode must be "diff" or "full"')
    if raw == "full":
        for key, present in (
            ("state_poll_policy", have_policy),
            ("state_poll_rule", have_rule),
            ("state_poll_decider", have_decider),
            ("state_poll_choice_redecide", have_redecide),
            ("fault", have_fault),
        ):
            if present:
                raise ExperimentError(f"sync_mode full cannot be combined with {key}")
    return raw


def parse_experiment(raw: dict) -> ExperimentSpec:
    """Validate an experiment description dict and build the `ExperimentSpec` it describes.

    Checks run in a fixed order (object shape, unknown/missing top-level
    keys, then each field) so the same malformed input always raises the
    same `ExperimentError` message, the same discipline agent.py's
    validate_config uses for its own config.
    """
    if not isinstance(raw, dict):
        raise ExperimentError("experiment description must be a JSON object")
    unknown = sorted(set(raw) - _TOP_LEVEL_ALLOWED)
    if unknown:
        raise ExperimentError(f"unknown experiment key: {unknown[0]!r}")
    missing = [k for k in _TOP_LEVEL_REQUIRED if k not in raw]
    if missing:
        raise ExperimentError(f"missing required experiment key: {missing[0]!r}")

    name = _require_non_empty_string(raw["name"], "name")
    # 2026-10-22 fix: `name` becomes a path component verbatim when the
    # generated config and per-node files are written out
    # (`<outdir>/<name>.yaml`, `<outdir>/<name>/<node>.json`), with no
    # further sanitizing at that point -- an absolute path, an embedded
    # separator (e.g. "../escaped"), or "." / ".." would let a generated
    # experiment write outside the `outdir` it was meant to stay under.
    # Checked once here, at the one validation boundary every path into an
    # ExperimentSpec already goes through.
    if os.path.isabs(name) or "/" in name or os.sep in name or name in (".", ".."):
        raise ExperimentError(f"name must not be a path: {name!r}")
    num = _require_int(raw["num"], "num")
    seed = _require_int(raw["seed"], "seed")
    group = _require_non_empty_string(raw["group"], "group")

    hosts = _require_int(raw["hosts"], "hosts")
    if hosts < 3:
        # ReCefore's own disaster scenario rejects hosts < 3 outright
        # (two_host_sync.yaml's own comment); every generated experiment
        # inherits that floor rather than discovering it at run time.
        raise ExperimentError("hosts must be >= 3")

    links = _parse_links(raw["links"], hosts)
    # 2026-10-22: cross-checked a generated t1.yaml against the companion
    # ReCefore checkout's own validate_config() and it rejected duration as
    # a float -- that option is declared type "int" there (OptionSpec in
    # src/core/config/validator.py), and a whole-numbered float like 100.0
    # still fails it. Stricter than _require_number on purpose.
    duration = _require_int(raw["duration"], "duration")
    if duration <= 0:
        raise ExperimentError("duration must be > 0")
    output_dir = _require_non_empty_string(raw["output_dir"], "output_dir")
    agents = _parse_agents(raw["agents"], hosts)
    publisher = _parse_publisher(raw["publisher"], hosts)

    schedule = _parse_schedule(raw.get("schedule"), hosts, agents)
    probes = _parse_probes(raw.get("probes"), hosts, agents)
    fault = _parse_fault(raw.get("fault"), hosts, agents)
    events = _parse_events(raw.get("events"), hosts, links)
    stop_at_s = _parse_stop_at_s(raw.get("stop_at_s"))
    counters_snapshot_at_s = _parse_counters_snapshot_at_s(raw.get("counters_snapshot_at_s"))
    # 2026-11-03: the policy is validated before the choices keys, as in the
    # agent, so a policy combined with state_poll_choice_jitter_frac reports the
    # combination rather than that key's own "requires state_poll_interval_choices_s".
    state_poll_policy = parse_state_poll_policy(
        raw.get("state_poll_policy"),
        have_choices=raw.get("state_poll_interval_choices_s") is not None,
        have_choice_jitter=raw.get("state_poll_choice_jitter_frac") is not None,
    )
    # 2026-11-18: after the policy, before the choices keys, so that a rule set
    # beside either reports the combination under the rule's own name, and the
    # policy's own checks stay exactly the text they were.
    state_poll_rule = parse_state_poll_rule(
        raw.get("state_poll_rule"),
        have_policy=raw.get("state_poll_policy") is not None,
        have_choices=raw.get("state_poll_interval_choices_s") is not None,
        have_choice_jitter=raw.get("state_poll_choice_jitter_frac") is not None,
    )
    state_poll_interval_choices_s = parse_state_poll_interval_choices_s(raw.get("state_poll_interval_choices_s"))
    state_poll_choice_jitter_frac = parse_state_poll_choice_jitter_frac(
        raw.get("state_poll_choice_jitter_frac"), have_choices=state_poll_interval_choices_s is not None
    )
    # 2026-11-22: after the choices, whose presence decides whether this key is legal
    # at all; the table and the rule are parsed before them and already refuse the
    # choices, so no combination reaches here unreported.
    state_poll_choice_redecide = parse_state_poll_choice_redecide(
        raw.get("state_poll_choice_redecide"), have_choices=state_poll_interval_choices_s is not None
    )
    # 2026-11-27: after the redecide knob, whose presence (and truth) it requires.
    state_poll_decider = parse_state_poll_decider(
        raw.get("state_poll_decider"),
        have_policy=raw.get("state_poll_policy") is not None,
        have_rule=raw.get("state_poll_rule") is not None,
        have_choices=state_poll_interval_choices_s is not None,
        have_redecide=state_poll_choice_redecide is True,
        choices=state_poll_interval_choices_s,
        choice_jitter_frac=state_poll_choice_jitter_frac,
    )
    max_in_flight_per_neighbor = parse_max_in_flight_per_neighbor(raw.get("max_in_flight_per_neighbor"))
    store_synchronous = parse_store_synchronous(raw.get("store_synchronous"))
    # 2026-12-08: last, as in the agent, so no earlier key's diagnostic changes.
    sync_mode = parse_sync_mode(
        raw.get("sync_mode"),
        have_policy=state_poll_policy is not None,
        have_rule=state_poll_rule is not None,
        have_redecide=state_poll_choice_redecide is True,
        have_decider=state_poll_decider is not None,
        have_fault=any(fault.values()),
    )
    # 2026-12-08: after every existing key, so none of their diagnostics changes.
    body_bytes = parse_body_bytes(raw.get("body_bytes"))
    query = parse_query(
        raw.get("query"),
        hosts,
        agents,
        frozenset(h for h, entries in probes.items() if entries),
        have_body_bytes=body_bytes is not None,
    )
    body_chunk_window = parse_body_chunk_window(raw.get("body_chunk_window"), have_query=query is not None)

    all_at_s = [entry.at_s for entries in schedule.values() for entry in entries]
    if all_at_s and min(all_at_s) < MIN_FIRST_RECORD_MARGIN_S:
        raise ExperimentError(
            f"earliest schedule at_s ({min(all_at_s)}) is below the "
            f"{MIN_FIRST_RECORD_MARGIN_S}s startup margin (no host_apps readiness hook)"
        )

    return ExperimentSpec(
        name=name,
        num=num,
        seed=seed,
        group=group,
        hosts=hosts,
        links=links,
        duration=duration,
        output_dir=output_dir,
        agents=agents,
        publisher=publisher,
        schedule=schedule,
        probes=probes,
        fault=fault,
        events=events,
        stop_at_s=stop_at_s,
        counters_snapshot_at_s=counters_snapshot_at_s,
        state_poll_interval_choices_s=state_poll_interval_choices_s,
        state_poll_choice_jitter_frac=state_poll_choice_jitter_frac,
        state_poll_choice_redecide=state_poll_choice_redecide,
        state_poll_policy=state_poll_policy,
        state_poll_rule=state_poll_rule,
        state_poll_decider=state_poll_decider,
        max_in_flight_per_neighbor=max_in_flight_per_neighbor,
        store_synchronous=store_synchronous,
        sync_mode=sync_mode,
        body_bytes=body_bytes,
        query=query,
        body_chunk_window=body_chunk_window,
    )


@dataclass(frozen=True)
class GeneratedFiles:
    """What `generate()` produces: the ReCefore config dict plus one agent config dict per agent host.

    `body_publisher_config` is the body publisher's JSON config, or None when the
    experiment has no `body_bytes` and so no per-record bodies.
    """

    recefore_config: dict
    agent_configs: dict[str, dict]  # node name -> agent JSON config
    body_publisher_config: dict | None = None


def _build_recefore_config(spec: ExperimentSpec, config_dir_abspath: str) -> dict:
    """Build the ReCefore disaster config dict (written out as `<name>.yaml`)."""
    put_event = {
        "at": 0,
        "type": "put",
        "host": spec.publisher.host,
        "uri": spec.publisher.uri,
        "file": spec.publisher.file,
        "expiry": spec.publisher.expiry,
        "cache_time": spec.publisher.cache_time,
    }
    passthrough_events = [{"at": e.at, "type": e.type, **e.fields} for e in spec.events]

    prefix_routes = {f"ccnx:/semidx/{spec.group}/{_node_name(h)}": h for h in spec.agents}
    # The per-record bodies have no put event behind them, which is what routes
    # the one seed body, so one prefix route carries Interests for all of them.
    if spec.body_bytes is not None:
        prefix_routes[body_prefix(spec.publisher.host)] = spec.publisher.host

    config_path_template = f"{config_dir_abspath}/" + "{node}.json"
    host_apps = [
        {
            "hosts": list(spec.agents),
            "argv": [
                SEMINDEX_VENV_PYTHON,
                "-m",
                "semindex.agent",
                "--config",
                config_path_template,
                "--node",
                "{node}",
                "--t0-ms",
                "{t0_ms}",
                "--cefore-conf-dir",
                "{cefore_conf_dir}",
                "--state-dir",
                "{node_dir}/semindex",
            ],
            "env": {"PYTHONPATH": SEMINDEX_SRC_DIR},
            "log": "{node_dir}/semindex_agent.log",
        }
    ]
    # 2026-12-08 (ADR 0007): the per-record bodies are put by a host app of their
    # own, not by ReCefore put events. In autotest mode ReCefore runs every put in
    # a seed batch that must finish before any other event starts, so a put at a
    # record's time would hold back every link event until the last record.
    if spec.body_bytes is not None:
        host_apps.append(
            {
                "hosts": [spec.publisher.host],
                "argv": [
                    SEMINDEX_VENV_PYTHON,
                    "-m",
                    "semindex.bodypub",
                    "--config",
                    f"{config_dir_abspath}/{body_publisher_config_name(spec.publisher.host)}",
                    "--t0-ms",
                    "{t0_ms}",
                    "--cefore-conf-dir",
                    "{cefore_conf_dir}",
                    "--out",
                    "{node_dir}/semindex/" + BODY_PUTS_FILE_NAME,
                ],
                "env": {"PYTHONPATH": SEMINDEX_SRC_DIR},
                "log": "{node_dir}/semindex_bodypub.log",
            }
        )

    return {
        "hosts": spec.hosts,
        "seed": spec.seed,
        # ADR-0002's naming scheme registers exactly one prefix per node
        # (map.md "重なるプレフィックスを複数登録しない"); FIB fan-out
        # beyond the direct next hop plays no role a Sync agent relies on
        # here, so every generated experiment pins the floor value.
        "k": 1,
        "num": spec.num,
        "output_dir": spec.output_dir,
        "no_cli": True,
        "duration": spec.duration,
        "results_json": "results.json",
        "publisher_host": spec.publisher.host,
        "links": [list(pair) for pair in spec.links],
        "prefix_routes": prefix_routes,
        "debug": {"artifacts": ["node_dirs"]},
        "warmup_gets": [{"host": spec.publisher.host, "uri": spec.publisher.uri}],
        "events": [put_event] + passthrough_events,
        "host_apps": host_apps,
    }


def _build_agent_config(spec: ExperimentSpec, host: int) -> dict:
    """Build one agent host's JSON config (written out as `<name>/<node>.json`)."""
    node = _node_name(host)
    entries = spec.schedule.get(host, ())
    if spec.body_bytes is not None and host == spec.publisher.host:
        content_names = [body_uri(host, seq) for seq in creation_seqs([e.at_s for e in entries])]
    else:
        content_names = [_content_name_for(host, spec.publisher)] * len(entries)

    schedule = [
        {"at_s": e.at_s, "content_name": content_name, "zone": e.zone, "disaster": e.disaster, "media": e.media}
        for e, content_name in zip(entries, content_names)
    ]
    probes = []
    for p in spec.probes.get(host, ()):
        entry: dict = {"at_s": p.at_s}
        for field_name in _ATTR_FIELDS:
            value = getattr(p, field_name)
            if value is not None:
                entry[field_name] = value
        probes.append(entry)

    config = {
        "node": node,
        "group": spec.group,
        "neighbors": list(_neighbors_of(host, spec.links, spec.agents)),
        # Overridden on every real invocation by host_apps' own
        # --cefore-conf-dir/--state-dir/--t0-ms CLI flags (agent.py's
        # module docstring); kept as an obviously-a-placeholder string so
        # a run that forgot to pass the override fails loudly instead of
        # writing into some directory that happens to exist.
        "cefore_conf_dir": "/placeholder-overridden-by---cefore-conf-dir",
        "state_dir": "/placeholder-overridden-by---state-dir",
        "t0_ms": 0,
        "schedule": schedule,
        "probes": probes,
    }

    # Both optional and, when present, identical for every agent host --
    # this experiment description has no per-host notion of "stop" or
    # "snapshot" times, only one shared measurement boundary.
    if spec.stop_at_s is not None:
        config["stop_at_s"] = spec.stop_at_s
    if spec.counters_snapshot_at_s:
        config["counters_snapshot_at_s"] = list(spec.counters_snapshot_at_s)
    # Only with choices: the agent's choice rng is seeded from (seed, node), and
    # leaving both out otherwise keeps a stage-1 agent config byte for byte.
    if spec.state_poll_interval_choices_s is not None:
        config["seed"] = spec.seed
        config["state_poll_interval_choices_s"] = list(spec.state_poll_interval_choices_s)
    if spec.state_poll_choice_jitter_frac is not None:
        config["state_poll_choice_jitter_frac"] = spec.state_poll_choice_jitter_frac
    # 2026-11-22: written only when on, not when the experiment spelled out `false`,
    # so a config made with the knob off is byte for byte what it was before the key
    # existed and every choices run collected before this code regenerates its bytes.
    if spec.state_poll_choice_redecide:
        config["state_poll_choice_redecide"] = True
    # Same rule as the choices (2026-11-03): the policy draws its jitter from an
    # rng seeded from (seed, node), and leaving both out without a policy keeps
    # every existing agent config byte for byte. parse_experiment never lets
    # both a policy and choices through, so `seed` is written at most once.
    if spec.state_poll_policy is not None:
        config["seed"] = spec.seed
        config["state_poll_policy"] = {
            "intervals_s": list(spec.state_poll_policy["intervals_s"]),
            "jitter_frac": list(spec.state_poll_policy["jitter_frac"]),
        }
    # Same rule as the policy (2026-11-18): the rule draws its jitter from an rng
    # seeded from (seed, node), and leaving both out keeps every agent config made
    # before this key byte for byte. parse_experiment never lets a rule through
    # beside a policy or the choices, so `seed` is written at most once.
    if spec.state_poll_rule is not None:
        config["seed"] = spec.seed
        config["state_poll_rule"] = dict(spec.state_poll_rule)
    # 2026-11-27: the decider rides the choices (parse_experiment never lets it through
    # without them), which already write `seed` above, so nothing further is needed here.
    # Left out, the config stays byte for byte what it was before this key existed.
    if spec.state_poll_decider is not None:
        config["state_poll_decider"] = dict(spec.state_poll_decider)
    # Only when given: left out, the agent keeps SyncConfig's default cap and
    # the config stays byte for byte what it was before this key existed.
    if spec.max_in_flight_per_neighbor is not None:
        config["max_in_flight_per_neighbor"] = spec.max_in_flight_per_neighbor
    # Same rule: left out, the config stays byte for byte what it was, and the
    # agent opens index.db with its own default mode. 2026-10-29: that default
    # changed from SQLite's FULL to NORMAL, so an unchanged config now runs
    # NORMAL; "FULL" must be given to reproduce runs from before then.
    if spec.store_synchronous is not None:
        config["store_synchronous"] = spec.store_synchronous
    # 2026-12-08: written only for "full", never as an explicit "diff", so a config
    # made without full mode is byte for byte what it was before the key existed.
    if spec.sync_mode == "full":
        config["sync_mode"] = "full"
    # 2026-12-08: only on the query host, so every other config, and every config
    # of an experiment without a query, stays byte for byte what it was.
    if spec.query is not None and host == spec.query.host:
        config["query_origin"] = _node_name(spec.query.origin)
        config["query_filter"] = dict(spec.query.filter)
        if spec.body_chunk_window is not None:
            config["body_chunk_window"] = spec.body_chunk_window

    drop_rec = spec.fault.get(host, ())
    if drop_rec:
        config["fault"] = {
            "drop_rec": [{"origin": d.origin, "seq": d.seq, "times": d.times} for d in drop_rec]
        }
    return config


def generate(spec: ExperimentSpec, config_dir_abspath: str) -> GeneratedFiles:
    """Build the ReCefore config and every agent config `spec` describes.

    `config_dir_abspath` is the absolute path the generated `<name>/<node>.json`
    files will be written under -- it must be absolute because it is
    baked into the ReCefore config's own `host_apps[].argv` (a literal
    argv list, resolved with no shell and no cwd assumption).
    """
    return GeneratedFiles(
        recefore_config=_build_recefore_config(spec, config_dir_abspath),
        agent_configs={_node_name(h): _build_agent_config(spec, h) for h in spec.agents},
        body_publisher_config=_build_body_publisher_config(spec, config_dir_abspath),
    )


def _build_body_publisher_config(spec: ExperimentSpec, config_dir_abspath: str) -> dict | None:
    """Build the body publisher's config (written out as `<name>/<node>.bodies.json`), or None without bodies.

    One put per publisher record, at the record's own at_s and under the same
    name its record carries, with the seed put's expiry and cache time.
    """
    if spec.body_bytes is None:
        return None
    host = spec.publisher.host
    entries = spec.schedule.get(host, ())
    seqs = creation_seqs([e.at_s for e in entries])
    return {
        "file": f"{config_dir_abspath}/{BODY_FILE_NAME}",
        "expiry": spec.publisher.expiry,
        "cache_time": spec.publisher.cache_time,
        # In seq order, which is creation order: the publisher works through them front to back.
        "puts": [
            {"at_s": e.at_s, "uri": body_uri(host, seq)}
            for seq, e in sorted(zip(seqs, entries), key=lambda pair: pair[0])
        ],
    }


def write_experiment(experiment_path: str, outdir: str) -> list[str]:
    """Read, validate and generate `experiment_path` into `outdir`; return the paths written.

    Writes `<outdir>/<name>.yaml` and `<outdir>/<name>/<node>.json` for
    every agent host. `outdir` is created if missing; `<outdir>/<name>`
    (the per-node config directory) likewise. With `body_bytes`, also writes
    the body publisher's `<name>/<node>.bodies.json` and the body file it puts.
    """
    with open(experiment_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    spec = parse_experiment(raw)

    outdir_abspath = os.path.abspath(outdir)
    config_dir_abspath = os.path.join(outdir_abspath, spec.name)
    generated = generate(spec, config_dir_abspath)

    os.makedirs(outdir_abspath, exist_ok=True)
    os.makedirs(config_dir_abspath, exist_ok=True)

    written = []

    yaml_path = os.path.join(outdir_abspath, f"{spec.name}.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"# Generated by semindex.gen from {os.path.abspath(experiment_path)}; do not hand-edit.\n")
        json.dump(generated.recefore_config, f, indent=2, sort_keys=True)
        f.write("\n")
    written.append(yaml_path)

    for node, config in generated.agent_configs.items():
        node_path = os.path.join(config_dir_abspath, f"{node}.json")
        with open(node_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, sort_keys=True)
            f.write("\n")
        written.append(node_path)

    if generated.body_publisher_config is not None:
        bodies_path = os.path.join(config_dir_abspath, body_publisher_config_name(spec.publisher.host))
        with open(bodies_path, "w", encoding="utf-8") as f:
            json.dump(generated.body_publisher_config, f, indent=2, sort_keys=True)
            f.write("\n")
        written.append(bodies_path)
        body_path = os.path.join(config_dir_abspath, BODY_FILE_NAME)
        with open(body_path, "wb") as f:
            f.write(body_content(spec.body_bytes))
        written.append(body_path)

    return written


def body_content(size: int) -> bytes:
    """The `size` bytes every per-record body holds: one fixed printable pattern, so a
    fetched body can be checked by eye and two runs of one size put the same bytes."""
    pattern = b"semindex-body\n"
    return (pattern * (size // len(pattern) + 1))[:size]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Path to the experiment description JSON file")
    parser.add_argument("outdir", help="Directory to write <name>.yaml and <name>/<node>.json into")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: validate and generate one experiment description into `outdir`."""
    args = parse_args(argv)
    try:
        written = write_experiment(args.experiment, args.outdir)
    except ExperimentError as exc:
        print(f"semindex.gen: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
