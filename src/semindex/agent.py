"""semindex.agent: the single-threaded Sync agent process.

Wires a Store, SyncEngine and CefpycoTransport together from a JSON
config, runs the receive/dispatch/tick loop, fires scheduled record
creations and probes relative to a scenario's t0, and writes
hN/semindex/events.jsonl. Run as:

    python -m semindex.agent --config <path.json> \
        [--node ...] [--t0-ms ...] [--cefore-conf-dir ...] [--state-dir ...]

The four CLI overrides exist because ReCefore's host_apps only expands
{node}/{node_dir}/{cefore_conf_dir}/{t0_ms} inside a host app's own argv,
never inside a file that argv happens to point at -- so a config file
written ahead of a scenario cannot itself contain the one value (t0_ms)
that is only known once the scenario starts. The static part of a node's
config (group, neighbors, schedule, probes, fault, timing overrides)
lives in the JSON file; these four runtime values are merged into it
before the single validate_config() pass that checks the merged result,
so a config given entirely on the command line and one given entirely in
the file are validated identically.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from semindex import schema
from semindex.cefpyco_transport import DEFAULT_RECEIVE_TIMEOUT_MS, CefpycoHandle, CefpycoTransport
from semindex.decider import load_poll_decider
from semindex.engine import StatePollPolicy, StatePollRule, SyncConfig, SyncEngine
from semindex.store import DEFAULT_STORE_SYNCHRONOUS, STORE_SYNCHRONOUS_MODES, Store

# How long a failed query body fetch waits before rejoining the back of the queue.
# Above 1 s on purpose: Cefore v0.12's PIT absorbs a same-name Interest until the
# first one's lifetime + 1 s, and the failure is only seen once that lifetime has
# passed, so a quicker retry would be swallowed without reaching the publisher.
BODY_FETCH_RETRY_WAIT_S = 2.0

# cefpyco_smoke's own default Interest lifetime for a chunk fetch
# (/home/lab_shared/cefpyco/semindex_smoke/chunk_fetch.py); reused here as
# this agent's default for a probe's content-body retrieval.
DEFAULT_CHUNK_LIFETIME_MS = 2000


class ConfigError(ValueError):
    """A config file (or a CLI override merged into it) failed validation."""


@dataclass(frozen=True)
class ScheduledRecord:
    """One scheduled own-record creation: relative seconds from t0, plus its content and attrs."""

    at_s: float
    content_name: str
    zone: str
    disaster: str
    media: str


@dataclass(frozen=True)
class ScheduledProbe:
    """One scheduled probe: relative seconds from t0, plus an attrs filter (None = any value)."""

    at_s: float
    zone: str | None
    disaster: str | None
    media: str | None


@dataclass(frozen=True)
class AgentConfig:
    """Everything one agent process needs, parsed and validated from its JSON config."""

    node: str
    group: str
    neighbors: tuple[str, ...]
    cefore_conf_dir: str
    state_dir: str
    t0_ms: int
    schedule: tuple[ScheduledRecord, ...]
    probes: tuple[ScheduledProbe, ...]
    fault_drop_rec: dict[tuple[str, int], int]
    sync_overrides: dict[str, float | int | bool | str | tuple[float, ...] | StatePollPolicy | StatePollRule | dict]
    receive_timeout_ms: int
    chunk_lifetime_ms: int
    # t0-relative seconds; None means never stop early (run until SIGTERM/SIGINT).
    stop_at_s: float | None
    # t0-relative seconds, strictly increasing; empty means no mid-run snapshots.
    counters_snapshot_at_s: tuple[float, ...]
    # The run's seed, or None if the config gave none. Only the
    # state_poll_interval_choices_s policy (see _poll_choice_rng) and, since
    # 2026-11-03, the state_poll_policy table and, since 2026-11-18, the
    # state_poll_rule (both for their jitter) draw from it.
    seed: int | None
    # The index.db `PRAGMA synchronous` mode; NORMAL unless the config names
    # another (see Store.__init__ and DEFAULT_STORE_SYNCHRONOUS).
    store_synchronous: str = DEFAULT_STORE_SYNCHRONOUS
    # The origin whose stored records the query watches, and the attrs they must
    # equal; both None when the config sets no query (see _validate_query).
    query_origin: str | None = None
    query_filter: dict[str, str] | None = None
    # How many chunk Interests a query body fetch keeps outstanding. Probe fetches
    # always keep one, so their timing stays comparable with earlier runs.
    body_chunk_window: int = 1


# The SyncConfig fields an agent config may override; map.md's "時間・サ
# イズの初期値" table is SyncConfig's own defaults, so a key left out of
# the config simply keeps that default. `bool` is a subtype of `int` in
# Python, so _check_numeric rejects it explicitly rather than silently
# accepting True/False as 1/0.
_SYNC_OVERRIDE_KEYS: dict[str, type] = {
    "state_poll_interval_s": float,
    "state_poll_jitter_frac": float,
    "interest_lifetime_ms": int,
    "fetch_backoff_initial_s": float,
    "fetch_backoff_multiplier": float,
    "fetch_backoff_max_s": float,
    "max_in_flight_per_neighbor": int,
    "max_missing_per_origin": int,
    "state_data_expiry_s": float,
    "state_data_cache_time_s": float,
    "record_data_expiry_s": float,
    "record_data_cache_time_s": float,
}

# Agent/transport-level numeric overrides: not SyncEngine fields (kept out
# of _SYNC_OVERRIDE_KEYS for that reason), validated by the same rule.
_AGENT_NUMERIC_KEYS: dict[str, type] = {
    "receive_timeout_ms": int,
    "chunk_lifetime_ms": int,
    "body_chunk_window": int,
}

_REQUIRED_KEYS = (
    "node",
    "group",
    "neighbors",
    "cefore_conf_dir",
    "state_dir",
    "t0_ms",
    "schedule",
    "probes",
)
_ALLOWED_KEYS = (
    frozenset(_REQUIRED_KEYS)
    | {
        "fault",
        "stop_at_s",
        "counters_snapshot_at_s",
        "seed",
        "state_poll_interval_choices_s",
        "state_poll_choice_jitter_frac",
        "state_poll_choice_redecide",
        "state_poll_policy",
        "state_poll_rule",
        "state_poll_decider",
        "sync_mode",
        "query_origin",
        "query_filter",
        # A Store setting, not a SyncConfig field, so it is not in
        # _SYNC_OVERRIDE_KEYS; nor is it numeric, so not in _AGENT_NUMERIC_KEYS.
        "store_synchronous",
    }
    | set(_SYNC_OVERRIDE_KEYS)
    | set(_AGENT_NUMERIC_KEYS)
)

_SCHEDULE_ENTRY_REQUIRED = ("at_s", "content_name", "zone", "disaster", "media")
_SCHEDULE_ENTRY_KEYS = frozenset(_SCHEDULE_ENTRY_REQUIRED)

_PROBE_ENTRY_REQUIRED = ("at_s",)
_PROBE_ENTRY_OPTIONAL = ("zone", "disaster", "media")
_PROBE_ENTRY_KEYS = frozenset(_PROBE_ENTRY_REQUIRED) | frozenset(_PROBE_ENTRY_OPTIONAL)

_FAULT_DROP_REC_ENTRY_KEYS = frozenset({"origin", "seq", "times"})


# 2026-10-22 fix: receive_timeout_ms/chunk_lifetime_ms/interest_lifetime_ms
# used to only be checked >= 0, so 0 passed validation -- receive_timeout_ms:
# 0 spins the agent's poll() loop at full CPU (every receive() returns
# instantly), and chunk_lifetime_ms/interest_lifetime_ms: 0 makes every
# fetch/sync Interest time out the instant it is sent, before any reply
# could ever arrive. All three must be strictly positive; every other
# numeric override (e.g. state_poll_interval_s) may still legitimately be 0.
_POSITIVE_NUMERIC_KEYS = frozenset({"receive_timeout_ms", "chunk_lifetime_ms", "interest_lifetime_ms", "body_chunk_window"})


def _check_numeric(key: str, value, kind: type, *, positive: bool = False) -> None:
    """Validate one numeric config value: the right numeric kind, never a bool, and
    either >= 0 (the general case) or > 0 when `positive` is set -- see
    _POSITIVE_NUMERIC_KEYS for which keys need the stricter bound and why.
    """
    if kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
        label = "an integer"
    else:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        label = "a number"
    if not ok:
        raise ConfigError(f"{key} must be {label}")
    if positive:
        if value <= 0:
            raise ConfigError(f"{key} must be > 0")
    elif value < 0:
        raise ConfigError(f"{key} must be >= 0")


def _check_name_component(value, label: str) -> str:
    """Validate `value` as a non-empty string with no '/' -- names.validate_component's own
    rule, reused here so a bad node/group/neighbor name is rejected with a config-level
    diagnostic before any wire name is ever built from it.
    """
    if not isinstance(value, str) or not value or "/" in value:
        raise ConfigError(f"{label} must be a non-empty string without '/'")
    return value


def _check_non_empty_string(value, label: str) -> str:
    """Validate `value` as a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{label} must be a non-empty string")
    return value


def _check_attr_value(value, label: str, vocabulary: frozenset) -> str:
    """Validate `value` as a non-empty string drawn from `vocabulary` (schema.py's own fixed attrs vocabulary)."""
    if not isinstance(value, str) or value not in vocabulary:
        raise ConfigError(f"{label} must be one of {sorted(vocabulary)}")
    return value


def _validate_schedule_entry(entry, idx: int) -> ScheduledRecord:
    """Validate one schedule[] entry and build the ScheduledRecord it describes."""
    prefix = f"schedule[{idx}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{prefix} must be an object")
    unknown = sorted(set(entry) - _SCHEDULE_ENTRY_KEYS)
    if unknown:
        raise ConfigError(f"{prefix} has unknown key: {unknown[0]!r}")
    missing = [k for k in _SCHEDULE_ENTRY_REQUIRED if k not in entry]
    if missing:
        raise ConfigError(f"{prefix} missing required key: {missing[0]!r}")
    _check_numeric(f"{prefix}.at_s", entry["at_s"], float)
    content_name = _check_non_empty_string(entry["content_name"], f"{prefix}.content_name")
    zone = _check_attr_value(entry["zone"], f"{prefix}.zone", schema.ZONES)
    disaster = _check_attr_value(entry["disaster"], f"{prefix}.disaster", schema.DISASTERS)
    media = _check_attr_value(entry["media"], f"{prefix}.media", schema.MEDIA)
    return ScheduledRecord(
        at_s=float(entry["at_s"]), content_name=content_name, zone=zone, disaster=disaster, media=media
    )


def _validate_probe_entry(entry, idx: int) -> ScheduledProbe:
    """Validate one probes[] entry and build the ScheduledProbe it describes."""
    prefix = f"probes[{idx}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{prefix} must be an object")
    unknown = sorted(set(entry) - _PROBE_ENTRY_KEYS)
    if unknown:
        raise ConfigError(f"{prefix} has unknown key: {unknown[0]!r}")
    missing = [k for k in _PROBE_ENTRY_REQUIRED if k not in entry]
    if missing:
        raise ConfigError(f"{prefix} missing required key: {missing[0]!r}")
    _check_numeric(f"{prefix}.at_s", entry["at_s"], float)
    vocab_by_field = {"zone": schema.ZONES, "disaster": schema.DISASTERS, "media": schema.MEDIA}
    values: dict[str, str | None] = {}
    for field_name, vocabulary in vocab_by_field.items():
        if field_name in entry:
            values[field_name] = _check_attr_value(entry[field_name], f"{prefix}.{field_name}", vocabulary)
        else:
            values[field_name] = None
    return ScheduledProbe(at_s=float(entry["at_s"]), **values)


def _validate_fault(raw: dict) -> dict[tuple[str, int], int]:
    """Validate the optional `fault` block and build the (origin, seq) -> times mapping
    SyncConfig.fault_drop_rec expects. Absent entirely, this is just {} -- fault is
    test-only and must never appear in a production config (map.md).
    """
    if "fault" not in raw:
        return {}
    fault = raw["fault"]
    if not isinstance(fault, dict):
        raise ConfigError("fault must be an object")
    unknown = sorted(set(fault) - {"drop_rec"})
    if unknown:
        raise ConfigError(f"fault has unknown key: {unknown[0]!r}")
    drop_rec = fault.get("drop_rec", [])
    if not isinstance(drop_rec, list):
        raise ConfigError("fault.drop_rec must be a list")
    result: dict[tuple[str, int], int] = {}
    for idx, entry in enumerate(drop_rec):
        prefix = f"fault.drop_rec[{idx}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{prefix} must be an object")
        unknown_entry = sorted(set(entry) - _FAULT_DROP_REC_ENTRY_KEYS)
        if unknown_entry:
            raise ConfigError(f"{prefix} has unknown key: {unknown_entry[0]!r}")
        missing_entry = [k for k in ("origin", "seq", "times") if k not in entry]
        if missing_entry:
            raise ConfigError(f"{prefix} missing required key: {missing_entry[0]!r}")
        origin = _check_name_component(entry["origin"], f"{prefix}.origin")
        seq = entry["seq"]
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
            raise ConfigError(f"{prefix}.seq must be an integer >= 1")
        times = entry["times"]
        if not isinstance(times, int) or isinstance(times, bool) or times < 1:
            raise ConfigError(f"{prefix}.times must be an integer >= 1")
        result[(origin, seq)] = times
    return result


def _validate_counters_snapshot_at_s(raw: dict) -> tuple[float, ...]:
    """Validate the optional top-level `counters_snapshot_at_s` key: a strictly
    increasing list of t0-relative seconds (each >= 0), one counters_snapshot
    event per entry (Agent._drain_counters_snapshots). Absent entirely means
    none are scheduled -- the same "a key left out just keeps doing nothing new"
    convention as every other optional config key here.
    """
    if "counters_snapshot_at_s" not in raw:
        return ()
    raw_list = raw["counters_snapshot_at_s"]
    if not isinstance(raw_list, list):
        raise ConfigError("counters_snapshot_at_s must be a list")
    result: list[float] = []
    for idx, value in enumerate(raw_list):
        _check_numeric(f"counters_snapshot_at_s[{idx}]", value, float)
        if result and value <= result[-1]:
            raise ConfigError("counters_snapshot_at_s must be strictly increasing")
        result.append(float(value))
    return tuple(result)


def _validate_poll_interval_choices(raw) -> tuple[float, ...] | None:
    """Validate the optional `state_poll_interval_choices_s` list (stage-2 map "行動と確率").

    Duplicates are rejected, not collapsed: the engine records action_prob as
    1/len(choices), which is only the true probability of the chosen value when
    every value appears once. Combining it with state_poll_interval_s or
    state_poll_jitter_frac is rejected because the choices policy ignores both,
    and a config that sets them would silently not mean what it says.
    """
    if "state_poll_interval_choices_s" not in raw:
        return None
    raw_list = raw["state_poll_interval_choices_s"]
    if not isinstance(raw_list, list) or not raw_list:
        raise ConfigError("state_poll_interval_choices_s must be a non-empty list")
    for idx, value in enumerate(raw_list):
        label = f"state_poll_interval_choices_s[{idx}]"
        _check_numeric(label, value, float, positive=True)
        # 2026-10-26 fix: NaN and +Infinity (both accepted by Python's json)
        # passed the > 0 check, and a non-finite interval makes the next poll's
        # due time unreachable, so that neighbor was never polled again.
        if not math.isfinite(value):
            raise ConfigError(f"{label} must be finite")
    if len(set(raw_list)) != len(raw_list):
        raise ConfigError("state_poll_interval_choices_s must not contain duplicates")
    for key in ("state_poll_interval_s", "state_poll_jitter_frac"):
        if key in raw:
            raise ConfigError(f"state_poll_interval_choices_s cannot be combined with {key}")
    return tuple(float(value) for value in raw_list)


def _validate_choice_jitter_frac(raw, *, have_choices: bool) -> float | None:
    """Validate the optional `state_poll_choice_jitter_frac` (stage-2 map "選択肢の間隔のゆらぎ").

    Only meaningful with choices, so it is refused without them rather than
    silently ignored. Must be finite and in [0, 1): 1 or more would let the
    applied interval reach 0 or go negative. Absent means SyncConfig's default.
    """
    if "state_poll_choice_jitter_frac" not in raw:
        return None
    if not have_choices:
        raise ConfigError("state_poll_choice_jitter_frac requires state_poll_interval_choices_s")
    value = raw["state_poll_choice_jitter_frac"]
    _check_numeric("state_poll_choice_jitter_frac", value, float)
    if not math.isfinite(value):
        raise ConfigError("state_poll_choice_jitter_frac must be finite")
    if value >= 1:
        raise ConfigError("state_poll_choice_jitter_frac must be < 1")
    return float(value)


def _validate_choice_redecide(raw, *, have_choices: bool) -> bool | None:
    """Validate the optional `state_poll_choice_redecide` (2026-11-22): whether a poll
    that is answered or times out re-draws the choices interval instead of leaving the
    draw made at the previous poll's send time standing.

    Only meaningful with choices, so it is refused without them rather than silently
    ignored, state_poll_choice_jitter_frac's own rule. Must be a real boolean: 1 or
    "true" would turn the re-decision on through Python's truthiness while the config
    says something this key never promised to read. Absent means SyncConfig's
    default, which is off.
    """
    if "state_poll_choice_redecide" not in raw:
        return None
    if not have_choices:
        raise ConfigError("state_poll_choice_redecide requires state_poll_interval_choices_s")
    value = raw["state_poll_choice_redecide"]
    if not isinstance(value, bool):
        raise ConfigError("state_poll_choice_redecide must be a boolean")
    return value


def _validate_poll_decider(
    raw,
    *,
    have_policy: bool,
    have_rule: bool,
    have_choices: bool,
    have_redecide: bool,
    choices: tuple[float, ...] | None,
    choice_jitter_frac: float,
    interest_lifetime_ms: int,
    receive_timeout_ms: int,
) -> dict | None:
    """Validate the optional `state_poll_decider` (2026-11-27): the spec of an external
    object SyncEngine asks for each poll's next interval, loaded by semindex.decider
    from the file this spec names (see build_agent).

    Checked exclusivity before sufficiency, so a decider set beside a rule is
    reported as the combination and not as "nothing to pick from" (the rule already
    silences the choices one frame up, so by the time a decider beside a rule
    reached "requires choices" that would be the wrong diagnosis): combined with a
    policy or a rule; requires choices; requires redecide (present and true -- a decider
    never asked at a resolution could not be the thing polling); the spec's own shape
    (`path`, `sha256`, `factory`, `args`, nothing else); and the bound every poll a
    decider drives must clear, so that a poll is always resolved -- timed out or
    answered -- before the pair's next poll is sent: the choice set's smallest
    applied interval must still exceed the poll's own timeout plus one tick, or a
    poll can be superseded before it resolves, leaving the next poll's own
    send-time decision reading `last_poll_status` as still pending for it while
    the superseded poll itself is silently never resolved.

    `have_policy`/`have_rule` are checked here rather than by editing the policy's or
    the rule's own combination lists (_validate_poll_policy, _validate_poll_rule): those
    lists name only the keys that existed when each was written, and a decider set
    beside either is still refused, here, under this key's own name -- the same reason
    the policy's list was never taught about the rule.
    """
    if "state_poll_decider" not in raw:
        return None
    if have_policy:
        raise ConfigError("state_poll_decider cannot be combined with state_poll_policy")
    if have_rule:
        raise ConfigError("state_poll_decider cannot be combined with state_poll_rule")
    if not have_choices:
        raise ConfigError("state_poll_decider requires state_poll_interval_choices_s")
    if not have_redecide:
        raise ConfigError("state_poll_decider requires state_poll_choice_redecide")
    value = raw["state_poll_decider"]
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "factory", "args"}:
        raise ConfigError("state_poll_decider must be an object with keys path, sha256, factory and args")
    path = value["path"]
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        raise ConfigError("state_poll_decider.path must be a non-empty absolute path")
    sha256 = value["sha256"]
    if not isinstance(sha256, str) or len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise ConfigError("state_poll_decider.sha256 must be 64 lower-case hex characters")
    factory = value["factory"]
    if not isinstance(factory, str) or not factory.isidentifier():
        raise ConfigError("state_poll_decider.factory must be a Python identifier")
    args = value["args"]
    if not isinstance(args, dict):
        raise ConfigError("state_poll_decider.args must be an object")
    # The port's own bound: a poll this
    # decider drives must not be superseded by the pair's own next poll before it
    # resolves, or last_poll_status and consecutive_poll_timeouts stop meaning what the
    # port's equivalent fields mean. Named fields, not literals, so a change to either
    # default moves this bound with it.
    smallest_applied_ms = min(choices) * (1 - choice_jitter_frac) * 1000
    if not smallest_applied_ms > interest_lifetime_ms + receive_timeout_ms:
        raise ConfigError(
            "state_poll_decider requires min(state_poll_interval_choices_s) * "
            "(1 - state_poll_choice_jitter_frac) * 1000 > interest_lifetime_ms + receive_timeout_ms"
        )
    return {"path": path, "sha256": sha256, "factory": factory, "args": dict(args)}


def _validate_poll_policy(raw) -> StatePollPolicy | None:
    """Validate the optional `state_poll_policy` table (ADR 0004): an object with
    `intervals_s` and `jitter_frac`, equal-length lists of 1 to 4 numbers, row k
    used after k consecutive poll timeouts (the last row for every larger count,
    so a fifth row could never be told apart from the fourth).

    Intervals must be positive and finite, like the choices: a non-finite one
    would leave the next poll unreachable. Each jitter fraction is finite and in
    [0, 1), state_poll_choice_jitter_frac's own rule. Combining the table with
    the choices or with stage 1's interval settings is rejected: the table
    ignores them all, and a config that sets them would silently not mean what
    it says.
    """
    if "state_poll_policy" not in raw:
        return None
    value = raw["state_poll_policy"]
    if not isinstance(value, dict) or set(value) != {"intervals_s", "jitter_frac"}:
        raise ConfigError("state_poll_policy must be an object with keys intervals_s and jitter_frac")
    intervals = value["intervals_s"]
    if not isinstance(intervals, list) or not 1 <= len(intervals) <= 4:
        raise ConfigError("state_poll_policy.intervals_s must be a list of 1 to 4 numbers")
    for idx, interval in enumerate(intervals):
        label = f"state_poll_policy.intervals_s[{idx}]"
        _check_numeric(label, interval, float, positive=True)
        if not math.isfinite(interval):
            raise ConfigError(f"{label} must be finite")
    jitters = value["jitter_frac"]
    if not isinstance(jitters, list) or len(jitters) != len(intervals):
        raise ConfigError("state_poll_policy.jitter_frac must be a list as long as state_poll_policy.intervals_s")
    for idx, jitter in enumerate(jitters):
        label = f"state_poll_policy.jitter_frac[{idx}]"
        _check_numeric(label, jitter, float)
        if not math.isfinite(jitter):
            raise ConfigError(f"{label} must be finite")
        if jitter >= 1:
            raise ConfigError(f"{label} must be < 1")
    for key in (
        "state_poll_interval_choices_s",
        "state_poll_choice_jitter_frac",
        "state_poll_interval_s",
        "state_poll_jitter_frac",
    ):
        if key in raw:
            raise ConfigError(f"state_poll_policy cannot be combined with {key}")
    return StatePollPolicy(
        intervals_s=tuple(float(v) for v in intervals), jitter_frac=tuple(float(v) for v in jitters)
    )


def _validate_poll_rule(raw) -> StatePollRule | None:
    """Validate the optional `state_poll_rule` (engine.StatePollRule): an object with
    `i_min_s`, `factor`, `i_max_s`, `jitter_frac` and `on_timeout`, the per-neighbor
    interval the engine moves with what each reply carried.

    `i_min_s` must be positive and finite, like a policy row's interval: a
    non-finite one would leave the next poll unreachable. `factor` below 1 would
    shrink the interval on a reply that brought nothing new, the opposite of the
    backing-off this rule is for, and `i_max_s` below `i_min_s` would make the
    ceiling bite before the floor, so the interval could never sit where it starts.
    `jitter_frac` is finite and in [0, 1), state_poll_choice_jitter_frac's own rule.
    Each finiteness check comes before the bound it guards: NaN compares false
    against everything, so it would otherwise pass as a legal factor. Combining the
    rule with the table, the choices or stage 1's interval settings is rejected: the
    rule ignores them all, and a config that sets them would silently not mean what
    it says.
    """
    if "state_poll_rule" not in raw:
        return None
    value = raw["state_poll_rule"]
    if not isinstance(value, dict) or set(value) != {"i_min_s", "factor", "i_max_s", "jitter_frac", "on_timeout"}:
        raise ConfigError(
            "state_poll_rule must be an object with keys i_min_s, factor, i_max_s, jitter_frac and on_timeout"
        )
    i_min_s = value["i_min_s"]
    _check_numeric("state_poll_rule.i_min_s", i_min_s, float, positive=True)
    if not math.isfinite(i_min_s):
        raise ConfigError("state_poll_rule.i_min_s must be finite")
    factor = value["factor"]
    _check_numeric("state_poll_rule.factor", factor, float, positive=True)
    if not math.isfinite(factor):
        raise ConfigError("state_poll_rule.factor must be finite")
    if factor < 1:
        raise ConfigError("state_poll_rule.factor must be >= 1")
    i_max_s = value["i_max_s"]
    _check_numeric("state_poll_rule.i_max_s", i_max_s, float, positive=True)
    if not math.isfinite(i_max_s):
        raise ConfigError("state_poll_rule.i_max_s must be finite")
    if i_max_s < i_min_s:
        raise ConfigError("state_poll_rule.i_max_s must be >= state_poll_rule.i_min_s")
    jitter_frac = value["jitter_frac"]
    _check_numeric("state_poll_rule.jitter_frac", jitter_frac, float)
    if not math.isfinite(jitter_frac):
        raise ConfigError("state_poll_rule.jitter_frac must be finite")
    if jitter_frac >= 1:
        raise ConfigError("state_poll_rule.jitter_frac must be < 1")
    on_timeout = value["on_timeout"]
    if not isinstance(on_timeout, str) or on_timeout not in ("keep", "reset"):
        raise ConfigError('state_poll_rule.on_timeout must be "keep" or "reset"')
    for key in (
        "state_poll_policy",
        "state_poll_interval_choices_s",
        "state_poll_choice_jitter_frac",
        "state_poll_interval_s",
        "state_poll_jitter_frac",
    ):
        if key in raw:
            raise ConfigError(f"state_poll_rule cannot be combined with {key}")
    return StatePollRule(
        i_min_s=float(i_min_s),
        factor=float(factor),
        i_max_s=float(i_max_s),
        jitter_frac=float(jitter_frac),
        on_timeout=on_timeout,
    )


def _validate_sync_mode(
    raw, *, have_policy: bool, have_rule: bool, have_redecide: bool, have_decider: bool
) -> str | None:
    """Validate the optional `sync_mode` (2026-12-08, ADR 0006): "diff", the default,
    or "full", which pages each neighbor's whole index once per poll instead of
    polling its state.

    Full mode keeps only the poll modes decided once, at send time -- stage 1's
    interval and the choices. Every mode that re-decides on resolution reads a
    state reply (its arrival, or under a rule and a decider what it held), and full
    mode never receives one, so such a config would silently run a different
    schedule from the one it names. Checked last, so no earlier key's diagnostic
    changes for a config that also sets this one.
    """
    if "sync_mode" not in raw:
        return None
    value = raw["sync_mode"]
    if not isinstance(value, str) or value not in ("diff", "full"):
        raise ConfigError('sync_mode must be "diff" or "full"')
    if value == "full":
        for key, present in (
            ("state_poll_policy", have_policy),
            ("state_poll_rule", have_rule),
            ("state_poll_decider", have_decider),
            ("state_poll_choice_redecide", have_redecide),
        ):
            if present:
                raise ConfigError(f"sync_mode full cannot be combined with {key}")
    return value


def _validate_query(raw, *, node: str, have_probes: bool) -> tuple[str | None, dict[str, str] | None]:
    """Validate the optional `query_origin`/`query_filter` pair (2026-12-08), or (None, None).

    Both or neither. The filter maps attrs to the values a record must hold, as a
    probe's attrs do, and an empty one matches every record. The origin must be
    another node: this node's own records are created here, never stored as
    received, so a query on them could never match. A query cannot share a node
    with probes: the transport holds one content fetch at a time, and the two
    queues taking turns would move when the probes' fetches run. Checked last, so
    no earlier key's diagnostic changes for a config that also sets these.
    """
    if "query_origin" not in raw and "query_filter" not in raw:
        return None, None
    if "query_filter" not in raw:
        raise ConfigError("query_origin requires query_filter")
    if "query_origin" not in raw:
        raise ConfigError("query_filter requires query_origin")
    origin = _check_name_component(raw["query_origin"], "query_origin")
    if origin == node:
        raise ConfigError("query_origin must not be the node itself")
    filter_raw = raw["query_filter"]
    if not isinstance(filter_raw, dict):
        raise ConfigError("query_filter must be an object")
    vocab_by_field = {"zone": schema.ZONES, "disaster": schema.DISASTERS, "media": schema.MEDIA}
    unknown = sorted(set(filter_raw) - set(vocab_by_field))
    if unknown:
        raise ConfigError(f"query_filter has unknown key: {unknown[0]!r}")
    for field_name in sorted(filter_raw):
        _check_attr_value(filter_raw[field_name], f"query_filter.{field_name}", vocab_by_field[field_name])
    if have_probes:
        raise ConfigError("query_filter cannot be combined with probes")
    return origin, dict(filter_raw)


def _validate_seed(raw, *, required_by: str | None) -> int | None:
    """Validate the optional run `seed`; `required_by` names the policy key that
    actually draws from it, when one is set."""
    if "seed" not in raw:
        if required_by is not None:
            raise ConfigError(f"{required_by} requires seed")
        return None
    value = raw["seed"]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError("seed must be an integer")
    return value


def _validate_store_synchronous(raw) -> str:
    """Validate the optional `store_synchronous` (index.db's `PRAGMA synchronous` mode), or NORMAL if absent.

    Exact upper-case mode names only: SQLite itself would take "normal" or 1
    as well, but then one setting could be written several ways in configs
    and the run records made from them. isinstance rejects a bool before the
    membership test could ever see it. An explicit null is refused like any
    other non-name: absent is the one way to ask for the default.

    2026-10-29: absent used to mean "issue no PRAGMA" (SQLite's FULL); it now
    means NORMAL (see DEFAULT_STORE_SYNCHRONOUS for why), so configs written
    without the key -- every stage-1 and earlier stage-2 one -- now run NORMAL.
    """
    if "store_synchronous" not in raw:
        return DEFAULT_STORE_SYNCHRONOUS
    value = raw["store_synchronous"]
    if not isinstance(value, str) or value not in STORE_SYNCHRONOUS_MODES:
        raise ConfigError(f"store_synchronous must be one of {list(STORE_SYNCHRONOUS_MODES)}")
    return value


def validate_config(raw) -> AgentConfig:
    """Validate a merged config dict (JSON file plus any CLI overrides) and build the AgentConfig it describes.

    Checks run in a fixed order -- object shape, unknown keys, missing
    required keys, then each field in a fixed order -- so the same
    malformed input always raises the exact same ConfigError message.
    """
    if not isinstance(raw, dict):
        raise ConfigError("config must be a JSON object")
    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        raise ConfigError(f"unknown config key: {unknown[0]!r}")
    missing = [k for k in _REQUIRED_KEYS if k not in raw]
    if missing:
        raise ConfigError(f"missing required config key: {missing[0]!r}")

    node = _check_name_component(raw["node"], "node")
    group = _check_name_component(raw["group"], "group")

    neighbors_raw = raw["neighbors"]
    if not isinstance(neighbors_raw, list):
        raise ConfigError("neighbors must be a list of strings")
    neighbors = tuple(
        _check_name_component(n, f"neighbors[{idx}]") for idx, n in enumerate(neighbors_raw)
    )
    # 2026-10-22 fix: neither check used to run, so a node could list
    # itself as a neighbor (SyncEngine would then sync state/records with
    # itself) or list the same neighbor twice (double-counting its
    # in-flight fetch slots against max_in_flight_per_neighbor).
    if node in neighbors:
        raise ConfigError("neighbors must not contain the node itself")
    if len(neighbors) != len(set(neighbors)):
        raise ConfigError("neighbors must not contain duplicates")

    cefore_conf_dir = _check_non_empty_string(raw["cefore_conf_dir"], "cefore_conf_dir")
    state_dir = _check_non_empty_string(raw["state_dir"], "state_dir")

    _check_numeric("t0_ms", raw["t0_ms"], int)
    t0_ms = raw["t0_ms"]

    schedule_raw = raw["schedule"]
    if not isinstance(schedule_raw, list):
        raise ConfigError("schedule must be a list")
    schedule = tuple(_validate_schedule_entry(entry, idx) for idx, entry in enumerate(schedule_raw))

    probes_raw = raw["probes"]
    if not isinstance(probes_raw, list):
        raise ConfigError("probes must be a list")
    probes = tuple(_validate_probe_entry(entry, idx) for idx, entry in enumerate(probes_raw))

    fault_drop_rec = _validate_fault(raw)

    # stop_at_s has no sensible non-None default (unlike every _AGENT_NUMERIC_KEYS
    # entry, which already defaults to a real timeout): absent must mean "never
    # stop early", not 0 seconds, so it is read and checked directly rather than
    # through _AGENT_NUMERIC_KEYS' raw.get()-with-a-default pattern.
    stop_at_s_raw = raw.get("stop_at_s")
    if stop_at_s_raw is not None:
        _check_numeric("stop_at_s", stop_at_s_raw, float)
    stop_at_s = float(stop_at_s_raw) if stop_at_s_raw is not None else None

    counters_snapshot_at_s = _validate_counters_snapshot_at_s(raw)

    sync_overrides: dict[str, float | int | bool | str | tuple[float, ...] | StatePollPolicy | StatePollRule | dict] = {}
    for key, kind in _SYNC_OVERRIDE_KEYS.items():
        if key in raw:
            _check_numeric(key, raw[key], kind, positive=key in _POSITIVE_NUMERIC_KEYS)
            sync_overrides[key] = raw[key]

    for key, kind in _AGENT_NUMERIC_KEYS.items():
        if key in raw:
            _check_numeric(key, raw[key], kind, positive=key in _POSITIVE_NUMERIC_KEYS)

    # 2026-11-03: validated before the choices keys, so a table combined with
    # state_poll_choice_jitter_frac reports the combination rather than that
    # key's own "requires state_poll_interval_choices_s".
    poll_policy = _validate_poll_policy(raw)
    if poll_policy is not None:
        sync_overrides["state_poll_policy"] = poll_policy
    # 2026-11-18: after the table, before the choices keys, so a rule set beside
    # either reports the combination under the rule's own name.
    poll_rule = _validate_poll_rule(raw)
    if poll_rule is not None:
        sync_overrides["state_poll_rule"] = poll_rule
    poll_interval_choices = _validate_poll_interval_choices(raw)
    if poll_interval_choices is not None:
        sync_overrides["state_poll_interval_choices_s"] = poll_interval_choices
    choice_jitter_frac = _validate_choice_jitter_frac(raw, have_choices=poll_interval_choices is not None)
    if choice_jitter_frac is not None:
        sync_overrides["state_poll_choice_jitter_frac"] = choice_jitter_frac
    # 2026-11-22: the key rides on the choices, so it is validated after them, where
    # whether they were given is already known. A table or a rule set beside it with
    # no choices is reported by this key's own "requires" message; with choices, by
    # the table's or the rule's own combination message, which runs first.
    choice_redecide = _validate_choice_redecide(raw, have_choices=poll_interval_choices is not None)
    if choice_redecide is not None:
        sync_overrides["state_poll_choice_redecide"] = choice_redecide
    # 2026-11-27: after the redecide knob, whose presence (and truth) it requires.
    poll_decider = _validate_poll_decider(
        raw,
        have_policy=poll_policy is not None,
        have_rule=poll_rule is not None,
        have_choices=poll_interval_choices is not None,
        have_redecide=choice_redecide is True,
        choices=poll_interval_choices,
        choice_jitter_frac=(
            choice_jitter_frac if choice_jitter_frac is not None else SyncConfig.state_poll_choice_jitter_frac
        ),
        interest_lifetime_ms=sync_overrides.get("interest_lifetime_ms", SyncConfig.interest_lifetime_ms),
        receive_timeout_ms=raw.get("receive_timeout_ms", DEFAULT_RECEIVE_TIMEOUT_MS),
    )
    if poll_decider is not None:
        sync_overrides["state_poll_decider"] = poll_decider
    if poll_policy is not None:
        seed_required_by = "state_poll_policy"
    elif poll_rule is not None:
        seed_required_by = "state_poll_rule"
    elif poll_interval_choices is not None:
        seed_required_by = "state_poll_interval_choices_s"
    else:
        seed_required_by = None
    seed = _validate_seed(raw, required_by=seed_required_by)
    store_synchronous = _validate_store_synchronous(raw)
    sync_mode = _validate_sync_mode(
        raw,
        have_policy=poll_policy is not None,
        have_rule=poll_rule is not None,
        have_redecide=choice_redecide is True,
        have_decider=poll_decider is not None,
    )
    if sync_mode is not None:
        sync_overrides["sync_mode"] = sync_mode
    query_origin, query_filter = _validate_query(raw, node=node, have_probes=bool(probes))

    return AgentConfig(
        node=node,
        group=group,
        neighbors=neighbors,
        cefore_conf_dir=cefore_conf_dir,
        state_dir=state_dir,
        t0_ms=t0_ms,
        schedule=schedule,
        probes=probes,
        fault_drop_rec=fault_drop_rec,
        sync_overrides=sync_overrides,
        receive_timeout_ms=raw.get("receive_timeout_ms", DEFAULT_RECEIVE_TIMEOUT_MS),
        chunk_lifetime_ms=raw.get("chunk_lifetime_ms", DEFAULT_CHUNK_LIFETIME_MS),
        stop_at_s=stop_at_s,
        counters_snapshot_at_s=counters_snapshot_at_s,
        seed=seed,
        store_synchronous=store_synchronous,
        query_origin=query_origin,
        query_filter=query_filter,
        body_chunk_window=raw.get("body_chunk_window", 1),
    )


def load_config(
    path: str,
    *,
    node: str | None = None,
    t0_ms: int | None = None,
    cefore_conf_dir: str | None = None,
    state_dir: str | None = None,
) -> AgentConfig:
    """Read the JSON config at `path`, merge in any given overrides, and validate the result.

    See the module docstring for why node/t0_ms/cefore_conf_dir/state_dir
    are accepted as overrides rather than required to already be in the
    file.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ConfigError("config must be a JSON object")
    merged = dict(raw)
    if node is not None:
        merged["node"] = node
    if t0_ms is not None:
        merged["t0_ms"] = t0_ms
    if cefore_conf_dir is not None:
        merged["cefore_conf_dir"] = cefore_conf_dir
    if state_dir is not None:
        merged["state_dir"] = state_dir
    return validate_config(merged)


def _poll_jitter_rng(node: str) -> Callable[[], float]:
    """Build the [0, 1) jitter source for one node's state-poll timing (map.md "2 秒 ±20%").

    Seeded from the node's own name (random.Random(str) hashes it with
    SHA-512 internally, so this is stable across processes and
    independent of PYTHONHASHSEED): two agents in the same run draw
    different jitter sequences and so poll on different offsets from the
    2s grid, while the same node name always reproduces the exact same
    sequence from one run to the next.
    """
    return random.Random(node).random


def _poll_choice_rng(seed: int, node: str) -> Callable[[], float]:
    """Build the [0, 1) source one node draws its state-poll interval choices from
    (stage-2 map "行動と確率").

    Seeded from the run seed *and* the node name, unlike _poll_jitter_rng's
    node-only seed: stage 1's jitter repeated the exact same sequence in every
    run, so seeds never varied the poll timing. Here a different seed draws a
    different action sequence (more coverage of each choice across runs), while
    the same (seed, node) still reproduces it exactly. The "state_poll_interval"
    prefix keeps this stream apart from any other draw ever seeded from the same
    pair; random.Random(str) hashes it with SHA-512, so it is stable across
    processes and independent of PYTHONHASHSEED.
    """
    return random.Random(f"state_poll_interval:{seed}:{node}").random


def _poll_choice_jitter_rng(seed: int, node: str) -> Callable[[], float]:
    """Build the [0, 1) source for one node's choices-mode interval jitter.

    Seeded from (seed, node) like _poll_choice_rng but under its own prefix, so
    it is a separate stream: changing j, or the number of choices, never shifts
    which value the choice rng picks. A state_poll_policy table (2026-11-03)
    draws its jitter from this same stream, once per poll, so a one-row table
    polls exactly when the single choice it equals would under the same seed. A
    state_poll_rule (2026-11-18) draws from it the same way, so a rule whose
    interval can never move polls when that one-row table does.
    """
    return random.Random(f"state_poll_interval_jitter:{seed}:{node}").random


def build_sync_config(config: AgentConfig) -> SyncConfig:
    """Build the SyncEngine's own SyncConfig from an AgentConfig, applying its timing overrides."""
    return SyncConfig(
        group=config.group,
        node=config.node,
        neighbors=config.neighbors,
        fault_drop_rec=dict(config.fault_drop_rec),
        **config.sync_overrides,
    )


class EventWriter:
    """Appends one JSON object per line to events.jsonl, flushing after every write.

    ReCefore's host_apps contract gives a host app SIGTERM, then SIGKILL
    2s later -- every event this process has already decided to record
    must be durable well before that, so this flushes on every write
    rather than relying on buffered I/O to catch up eventually.
    """

    def __init__(self, path: str, *, clock: Callable[[], float] = time.time) -> None:
        """Open `path` for appending; `clock` stamps each event with the current wall-clock ms."""
        self._file = open(path, "a", encoding="utf-8")
        self._clock = clock

    def write(self, event: dict) -> None:
        """Append `event` as one JSON line, stamping it with the current wall-clock epoch ms
        only when it does not already carry its own `ts_ms`.

        `{"ts_ms": ..., **event}` puts the write-time stamp first so any
        `ts_ms` already in `event` overrides it in the merged dict -- never
        the other way around. This is how counters_snapshot's own
        captured-ahead-of-write ts_ms (agent.py's _capture_due_snapshots) has
        always survived to the written line, and is also what now lets
        SyncEngine's own queued events (record_created/record_stored/
        decision/state_rx/fetch_timeout/conflict -- every engine._emit call)
        carry the processing-time ts_ms the engine stamped them with at
        creation, rather than the time this write() call happens to run at,
        which used to be seconds later for an event queued during what was
        then a probe's synchronous content fetch (see SyncEngine._emit_decision's
        own comment). An agent-level event with no `now` of its own to draw on
        (agent_start, probe_discovered, probe_retrieved, the final
        `counters` line) still gets today's stamp-at-write-time default.
        """
        stamped = {"ts_ms": round(self._clock() * 1000), **event}
        self._file.write(json.dumps(stamped, sort_keys=True) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the underlying file."""
        self._file.close()


class Agent:
    """The single-threaded Sync agent loop.

    Each step() receives/dispatches at most one cefpyco packet, ticks the
    engine's own due state-polls and fetch plans, fires any schedule/probe
    entries whose time has come, and flushes every event produced. run()
    repeats step() until request_stop() has been called (from a signal
    handler, or directly in a test), then shuts down.
    """

    def __init__(
        self,
        config: AgentConfig,
        engine: SyncEngine,
        store: Store,
        transport: CefpycoTransport,
        events: EventWriter,
        poll_decider: object | None = None,
    ) -> None:
        """Wire the four already-constructed pieces together; schedule/probe entries are consumed in time order.

        2026-10-22 fix: a restart (SIGTERM, then relaunched with the same
        config and state_dir -- ReCefore's host_apps gives no other way to
        stop/start a node) used to re-fire every schedule/probe entry whose
        at_s had already come due in a prior life, duplicating that node's
        own records and re-emitting past probe_discovered/probe_retrieved
        events. Both fixes below skip exactly the entries a prior life
        already ran, using progress durably persisted in `store` (which
        outlives this process) rather than anything held only in memory.

        `poll_decider` (2026-11-27), when given, is the same object `engine` itself
        holds (build_agent loads it once and passes it to both); this Agent's only use
        of its own reference is to close it at shutdown, which is not the engine's job.
        """
        self._config = config
        self._engine = engine
        self._store = store
        self._transport = transport
        self._events = events
        self._poll_decider = poll_decider

        # 2026-10-23: records this life's own t0_ms directly, as the very
        # first thing this life ever writes -- a later measurement tool
        # (semindex.evalagg) used to have to INFER t0 from indirect
        # evidence (a scheduler event's timestamp, or a boundary like
        # stop_at_s/counters_snapshot_at_s firing a tick or so late)
        # because the value this process actually ran with never reached
        # events.jsonl literally. Written before anything else in this
        # life, restart included (a second life re-runs Agent.__init__
        # from scratch, so it gets its own agent_start line too), so a
        # reader never has to guess which life an agent_start belongs to.
        # Uses ts_ms's normal stamp-at-write-time default rather than a
        # pre-set one (contrast counters_snapshot's own queued write) --
        # this event has nothing to capture ahead of time, it is written
        # synchronously right here.
        self._events.write({"event": "agent_start", "node": config.node, "t0_ms": config.t0_ms})

        self._schedule = sorted(config.schedule, key=lambda e: e.at_s)
        self._probes = sorted(config.probes, key=lambda e: e.at_s)

        # Own records are created 1:1 with schedule entries, in at_s order
        # (_drain_schedule pops exactly one entry per create_record call,
        # and received records never add to this count: a neighbor can
        # never advertise a higher seq for this node's own origin than
        # this node itself already holds, since that neighbor only knows
        # of a seq because this node created and propagated it first --
        # so the tracker never plans a fetch for this node's own origin),
        # so store.get_progress(node).hi -- the count of this node's own
        # records already durably written -- is exactly how many of the
        # earliest (lowest at_s) schedule entries a prior life already
        # fired. A schedule shorter than that is not a timing question at
        # all, it is the config no longer matching the state_dir it was
        # paired with (e.g. the wrong config file after an edit), so this
        # fails at startup rather than silently running a truncated
        # schedule or re-deriving the wrong entries to skip.
        already_created = self._store.get_progress(self._config.node).hi
        if already_created > len(self._schedule):
            raise ConfigError(
                f"{self._config.node}: state_dir already holds {already_created} own "
                f"record(s) but schedule has only {len(self._schedule)} entries"
            )
        self._schedule = self._schedule[already_created:]

        # Probes have no per-origin progress counter to reuse (they are not
        # records), so the store keeps a dedicated cursor instead -- see
        # Store.get_probe_count/record_probe_executed. A persisted count
        # ahead of this life's probe list simply leaves no probes to run
        # (list slicing past the end yields []); that is a config/state
        # mismatch of the same shape as the schedule one above, but no
        # restart scenario in this baseline exercises it yet, so it is
        # left unenforced here rather than guessed at ahead of need.
        already_probed = self._store.get_probe_count()
        self._probes = self._probes[already_probed:]

        self._stop_at_s = config.stop_at_s

        # counters_snapshot_at_s has no store-backed cursor like schedule/probes
        # above: CefpycoTransport's byte counters are process-local and start at
        # 0 every life, so re-emitting a "past" entry on restart would report
        # this life's own fresh-from-zero counters under a timestamp that
        # belongs to a different life entirely. An entry already past --
        # strictly before this life's own start, so one landing exactly at this
        # instant still gets its chance on the very first step -- is dropped
        # right here, against the transport's own clock, rather than carried
        # into the per-step drain loop where elapsed time has already
        # overtaken it.
        init_elapsed = self._elapsed_s(self._transport.now())
        self._counters_snapshot_at_s = [t for t in config.counters_snapshot_at_s if t >= init_elapsed]

        self._stop_requested = False

        # Captured counters_snapshot events awaiting their actual write --
        # see _capture_due_snapshots/_emit_pending_snapshots for why the two
        # are split.
        self._pending_snapshots: list[dict] = []

        # The probe whose body fetch the transport currently holds (its
        # probe_retrieved fields, probe_idx included), or None. At most one:
        # see _drain_probes.
        self._fetching: dict | None = None

        # The query's body fetches (2026-12-08), each item a record's origin, seq,
        # content_name and the number of its next attempt: the items waiting their
        # turn (FIFO), the failed ones waiting out BODY_FETCH_RETRY_WAIT_S before
        # rejoining the back of that queue (ready time, item), and the one whose
        # fetch the transport holds. Nothing here when the config sets no query.
        self._body_queue: deque[dict] = deque()
        self._body_cooling: list[tuple[float, dict]] = []
        self._body_fetching: dict | None = None

    def request_stop(self) -> None:
        """Ask the loop to exit after its current step; safe to call from a signal handler."""
        self._stop_requested = True

    def _on_receive_boundary(self) -> bool:
        """Run once every time a blocking receive() call returns control to this
        agent -- step()'s own pre-poll and post-poll calls, and (wired as
        the transport's should_stop) CefpycoTransport.poll() -- so none of
        these call sites can act on whatever that receive() returned
        without first re-checking both measurement boundaries against the
        clock reading *at this exact point*, not the reading taken before
        that receive() started blocking.

        Captures (does not yet write -- see _emit_pending_snapshots) any
        counters_snapshot_at_s entry now due, using the counters as they
        stand right here, then reports whether stop_at_s has also been
        reached, setting the stop flag if so.

        2026-10-23 fix: stop_at_s and counters_snapshot_at_s used to each be
        checked/captured only once per step(), against the clock reading
        taken *before* that step's own poll() call. A blocking receive (up
        to receive_timeout_ms), or what was then a probe's blocking body
        fetch (up to chunk_lifetime_ms per chunk), could each cross either
        boundary while blocked, and the step/probe would still
        dispatch/tick/send, or a snapshot would not be captured until a
        later step/never at all if that step turned out to be the run's
        last one, by which point the counters it would report had already
        moved on. Calling this same check at every receive boundary bounds
        the remaining error by the one packet/chunk a single receive() call
        can return, not by receive_timeout_ms -- see step()'s own docstring
        for the exact remaining bound.

        Capture is split from the actual event write: this runs from inside
        CefpycoTransport.poll(), and only step() (and, as a last-resort
        safety net, shutdown()) writes events, via _emit_pending_snapshots.
        2026-11-02: the split was introduced to keep a snapshot from landing
        between a probe's probe_discovered and probe_retrieved while the
        body fetch blocked inside the probe. The fetch no longer blocks and
        the two are no longer adjacent (a snapshot captured mid-fetch is
        written at the end of the step that captured it, so it can land
        between them); the split is kept so the transport's callback still
        never writes to events.jsonl.
        """
        now = self._transport.now()
        self._capture_due_snapshots(now)
        if self._stop_at_s is not None and self._elapsed_s(now) >= self._stop_at_s:
            self.request_stop()
        return self._stop_requested

    def _elapsed_s(self, now: float) -> float:
        """Seconds since this agent's t0, given `now` in the same wall-clock seconds as t0_ms."""
        return now - self._config.t0_ms / 1000.0

    def _drain_schedule(self, now: float) -> None:
        """Create every scheduled record whose at_s has come due."""
        elapsed = self._elapsed_s(now)
        while self._schedule and self._schedule[0].at_s <= elapsed:
            entry = self._schedule.pop(0)
            self._engine.create_record(
                content_name=entry.content_name,
                zone=entry.zone,
                disaster=entry.disaster,
                media=entry.media,
                observed_at=round(now * 1000),
            )

    def _drain_probes(self, now: float) -> None:
        """Settle a finished probe body fetch, then run every scheduled probe whose
        at_s has come due, one body fetch at a time.

        2026-11-02 fix (evidence/07 section 5): a probe's body used to be
        fetched synchronously here, so engine.on_tick did not run until it
        ended and state polls went out up to ~1 s late. The fetch is now
        started here and advanced by CefpycoTransport.poll() over later
        steps. Only one runs at a time -- every eval probe body has the same
        name, so two in flight could not be told apart -- so a probe that
        falls due while one is in flight stays queued (FIFO) and is run,
        discovery included, once that fetch has settled. A probe with no
        matches starts no fetch and so does not hold the next one back.

        2026-10-23 fix: stops firing further due probes, leaving them queued,
        the instant request_stop() has been set, so a life that has decided
        to stop never starts a fresh fetch.
        """
        self._settle_probe_fetch()
        elapsed = self._elapsed_s(now)
        while (
            self._probes
            and self._probes[0].at_s <= elapsed
            and not self._stop_requested
            and self._fetching is None
        ):
            entry = self._probes.pop(0)
            self._run_probe(entry)

    def _run_probe(self, probe: ScheduledProbe) -> None:
        """Query the local Semantic Index by `probe`'s attrs, then start fetching the first match's content body.

        Discovery (probe_discovered) and retrieval (probe_retrieved) are
        recorded as separate events even when both happen, and a failed
        retrieval affects only this one probe: the loop continues either way.
        probe_retrieved is written later, by _settle_probe_fetch, with other
        events possibly in between; both carry probe_idx (this probe's
        0-based index in the node's schedule, i.e. the store's probe cursor
        before it ran, so it stays stable across restarts) for a reader to
        pair them by.
        """
        probe_idx = self._store.get_probe_count()
        matches = self._store.query_by_attrs(zone=probe.zone, disaster=probe.disaster, media=probe.media)
        self._events.write(
            {
                "event": "probe_discovered",
                "matches": [{"origin": m.origin, "seq": m.seq, "content_name": m.content_name} for m in matches],
                "probe_idx": probe_idx,
            }
        )
        # A probe counts as executed once its probe_discovered line is
        # written (map.md's restart contract), regardless of whether a
        # match or a retrieval followed -- so this is recorded right here,
        # not after the retrieval, and unconditionally on the early
        # `return` for no matches.
        self._store.record_probe_executed()
        if not matches:
            return
        target = matches[0]
        self._transport.start_fetch(target.content_name, chunk_lifetime_ms=self._config.chunk_lifetime_ms)
        self._fetching = {
            "event": "probe_retrieved",
            "origin": target.origin,
            "seq": target.seq,
            "content_name": target.content_name,
            "probe_idx": probe_idx,
        }

    def _settle_probe_fetch(self) -> None:
        """Write probe_retrieved for the in-flight probe once its body fetch has a result; a no-op otherwise."""
        if self._fetching is None:
            return
        result = self._transport.take_fetch_result()
        if result is None:
            return
        success, total_bytes = result
        self._events.write({**self._fetching, "success": success, "bytes": total_bytes})
        self._fetching = None

    def _capture_due_snapshots(self, now: float) -> None:
        """Capture (queue in self._pending_snapshots, do not yet write -- see
        _emit_pending_snapshots) one counters_snapshot entry for every due
        entry of config key counters_snapshot_at_s: this life's current byte
        counters, under the same four fields shutdown()'s own `counters`
        line uses, but a different event name on purpose -- analyze.py and
        check.py both key their own counters handling off the exact string
        "counters", so a written counters_snapshot line needs no
        special-casing in either to stay invisible to them.

        Called from _on_receive_boundary only -- step()'s own pre-poll and
        post-poll calls, and (via transport.should_stop) from inside poll()
        right after its receive() -- so an entry due at exactly this instant
        always captures the counters as they stood at that exact receive
        boundary, never counters this same step's own post-receive
        tick/send (or the chunk that receive() just returned) is about to
        add. `now` is captured into the queued dict's own ts_ms
        (EventWriter.write lets a pre-set key in the event win over its own
        stamp-at-write-time default), since the write itself may happen one
        or more receive boundaries later than this capture -- so a
        counters_snapshot line's ts_ms can be *earlier* than the line
        immediately before it in events.jsonl (e.g. a probe's own
        probe_retrieved, written in the same step as a snapshot captured
        inside that step's poll()): this is not a clock bug, it is the write
        catching up to a capture it was deliberately held back from making
        sooner. Neither check.py nor analyze.py sorts raw
        events.jsonl lines by ts_ms before pairing anything, so this never
        confuses either reader.
        """
        elapsed = self._elapsed_s(now)
        while self._counters_snapshot_at_s and self._counters_snapshot_at_s[0] <= elapsed:
            self._counters_snapshot_at_s.pop(0)
            self._pending_snapshots.append(
                {
                    "event": "counters_snapshot",
                    "ts_ms": round(now * 1000),
                    "bytes_sent": self._transport.bytes_sent,
                    "bytes_received": self._transport.bytes_received,
                    "control_bytes_sent": self._transport.control_bytes_sent,
                    "control_bytes_received": self._transport.control_bytes_received,
                }
            )

    def _emit_pending_snapshots(self) -> None:
        """Write every counters_snapshot captured (by _capture_due_snapshots)
        since the last call, in capture order, then clear the queue; a no-op
        when nothing is pending. Called by step() itself, never from inside
        the transport (see _on_receive_boundary's own docstring);
        shutdown() also calls this, once, as a last-resort safety net in
        case a life ends between two of step()'s own calls to it.
        """
        for snapshot in self._pending_snapshots:
            self._events.write(snapshot)
        self._pending_snapshots = []

    def _drain_engine_events(self) -> None:
        """Flush every event the engine has queued since the last drain, matching
        each newly stored record against the query as it goes."""
        for event in self._engine.drain_events():
            self._events.write(event)
            if event["event"] == "record_stored":
                self._match_query(event)

    def _match_query(self, stored: dict) -> None:
        """Log query_match and queue a body fetch when the record `stored` announces
        comes from the query's origin and holds every filter value; else do nothing.

        record_stored is emitted only for a record this node did not hold yet,
        whether it came by record fetch or snapshot page, so each record matches
        at most once. query_match carries the store's own ts_ms, the instant the
        record became known here.
        """
        if self._config.query_origin is None or stored["origin"] != self._config.query_origin:
            return
        record = schema.decode(self._store.get_record(stored["origin"], stored["seq"]))
        if any(getattr(record, field_name) != value for field_name, value in self._config.query_filter.items()):
            return
        self._events.write(
            {
                "event": "query_match",
                "ts_ms": stored["ts_ms"],
                "origin": record.origin,
                "seq": record.seq,
                "content_name": record.content_name,
            }
        )
        self._body_queue.append(
            {"origin": record.origin, "seq": record.seq, "content_name": record.content_name, "attempt": 1}
        )

    def _drain_body_fetches(self, now: float) -> None:
        """Settle a finished query body fetch, return cooled-off retries to the back of
        the queue, then start the queue's next fetch if none is in flight.

        One fetch at a time, as for probes: the transport holds a single fetch.
        A stop request leaves the queue as it is, so a stopping life starts no
        fresh fetch.
        """
        self._settle_body_fetch(now)
        cooled = [item for ready_at, item in self._body_cooling if ready_at <= now]
        self._body_cooling = [(ready_at, item) for ready_at, item in self._body_cooling if ready_at > now]
        self._body_queue.extend(cooled)
        if self._stop_requested or self._body_fetching is not None or not self._body_queue:
            return
        item = self._body_queue.popleft()
        # resume: without it a body of many chunks would start over after every lost
        # chunk, and under load might never finish.
        self._transport.start_fetch(
            item["content_name"],
            chunk_lifetime_ms=self._config.chunk_lifetime_ms,
            window=self._config.body_chunk_window,
            resume=True,
        )
        self._body_fetching = item

    def _settle_body_fetch(self, now: float) -> None:
        """Write body_fetch for the in-flight query fetch once it has a result, and set
        a failed one aside to retry after BODY_FETCH_RETRY_WAIT_S; a no-op otherwise.

        Every attempt gets its own line: the analysis judges a deadline later from
        these, so none is decided here.
        """
        if self._body_fetching is None:
            return
        result = self._transport.take_fetch_result()
        if result is None:
            return
        success, total_bytes = result
        item = self._body_fetching
        self._body_fetching = None
        self._events.write({"event": "body_fetch", **item, "success": success, "bytes": total_bytes})
        if not success:
            self._body_cooling.append((now + BODY_FETCH_RETRY_WAIT_S, {**item, "attempt": item["attempt"] + 1}))

    def step(self) -> None:
        """One loop iteration: capture/emit any due counters_snapshot, stop if
        stop_at_s has been reached, else poll the transport, tick the
        engine, settle a finished probe body fetch, fire due schedule/probe
        entries, and flush events.

        stop_at_s is a measurement-window boundary, not a real SIGTERM: the
        step that first notices it has been reached must not send one more
        Interest or fire one more schedule/probe entry only to have the
        result thrown away. Unlike a real SIGTERM, which only asks the step
        already in progress to be the last one, nothing here is allowed to
        finish "in progress" past this boundary.

        2026-10-23 fix: stop_at_s and counters_snapshot_at_s used to each be
        checked/captured only once per step, against `now` read *before*
        poll() -- but poll() itself blocks for up to receive_timeout_ms,
        long enough to cross either on its own, and this step would still
        tick/send against the post-poll `now` (or a snapshot would not be
        captured until the *next* step, by which point this step's own
        post-receive send had already mutated the counters it reports, or
        never at all if this step turned out to be the run's last one) once
        control returned. _on_receive_boundary is called again right here,
        with the post-poll `now`, for exactly that reason. CefpycoTransport
        .poll() runs the same check itself (via transport.should_stop =
        Agent._on_receive_boundary) right after its own receive() returns,
        before dispatching anything, so a packet (a probe body's chunk
        included) is never dispatched or counted past the boundary either
        (see _on_receive_boundary's own docstring for why what it captures
        there isn't written until _emit_pending_snapshots runs, below).

        The remaining bound: should_stop() is checked against the clock
        reading *after* receive() returns, not against when a packet
        physically arrived, so two single-step errors are possible, never
        more. (a) A packet that in truth arrived a moment before the
        deadline can still be dropped unprocessed, if receive() itself
        happened to return at or after it -- an in-window packet
        under-counted, not an out-of-window one leaking in. (b) When poll()
        is instead allowed to continue (its post-receive `now` still short
        of the deadline), on_tick below runs against that same `now` and may
        send -- modeled as landing exactly then, but a real send has no
        wall-clock cost here, so if `now` was a hair before the deadline the
        physical send could land a hair after it. Both are bounded by one
        receive()/dispatch/tick, never by the full receive_timeout_ms.

        This also gives restart its "already past" behavior for free, with no
        separate check: a relaunched life whose very first step already finds
        itself past stop_at_s takes this same early return before ever calling
        poll() or on_tick(), so it stops immediately -- see run()/shutdown()
        for where the final `counters` line actually gets written.

        An entry due at exactly stop_at_s is still captured on this, the
        last step, before that same step's early return skips everything
        else, and is emitted right there -- _on_receive_boundary captures
        before testing the deadline, not after.
        """
        if self._on_receive_boundary():
            self._emit_pending_snapshots()
            return
        self._transport.poll()
        if self._on_receive_boundary():
            self._emit_pending_snapshots()
            return
        now = self._transport.now()
        self._engine.on_tick(now)
        self._drain_schedule(now)
        self._drain_probes(now)
        self._emit_pending_snapshots()
        self._drain_engine_events()
        self._drain_body_fetches(now)

    def run(self) -> None:
        """Loop step() until request_stop() has been called, then shut down."""
        while not self._stop_requested:
            self.step()
        self.shutdown()

    def shutdown(self) -> None:
        """Settle the probe body fetch, flush any remaining events, write the final byte counters, and close the store.

        Counters are written once, here, rather than periodically: this
        baseline's scenarios are short enough that a single end-of-run
        total is sufficient, and it keeps every other event line free of
        a running total that would otherwise have to be repeated on each one.

        2026-10-23 fix: _emit_pending_snapshots() is called here too, before
        the `counters` line, as a last-resort safety net -- step() itself
        already calls it on every one of its own exit paths, so this should
        normally find nothing pending, but a stop triggered from somewhere
        this file hasn't been made to call it from must still never lose an
        already-captured entry rather than silently dropping it.

        2026-11-02: a probe body fetch still in flight when the loop stops
        is ended here as probe_retrieved(success=False, bytes so far), so,
        as when the fetch blocked inside the step, every probe that started
        a fetch has its probe_retrieved before this life's `counters` line.
        A fetch that had already finished but was not yet written keeps its
        own result. A query body fetch (2026-12-08) is ended the same way, as
        its last body_fetch line.

        2026-11-27: a poll decider is closed here, after the engine's own events are
        drained and before the `counters` line, so a `close()` that raises leaves no
        `counters` line and this life is flagged (evalvalid's counters_count/
        last_line_not_counters) rather than averaged in, the same reasoning
        SyncEngine._decide's own exceptions are left uncaught for.

        2026-11-27: before that drain, this is also the one place a deferred
        answer collected after the loop's very last on_tick gets applied --
        Agent.step() never calls on_tick again once _stop_requested is set, so an
        answer that arrived only in that gap would otherwise sit in the engine's
        pending store forever and be counted `unanswered` although it had, in
        truth, arrived. Its own `decider_counts` line is written right after
        `close()`, still before `counters`, so a reader of this life's seven counts
        never has to wait for a later life's events to see the final tally.
        """
        self._transport.abort_fetch()
        self._settle_probe_fetch()
        self._settle_body_fetch(self._transport.now())
        self._emit_pending_snapshots()
        if self._poll_decider is not None:
            self._engine.collect_decider_answers(self._transport.now())
        self._drain_engine_events()
        if self._poll_decider is not None:
            self._poll_decider.close()
            self._events.write(
                {
                    "event": "decider_counts",
                    **self._engine.decider_counts(),
                    # 2026-11-27: unanswered_asked carries when each still-pending
                    # resolution was asked, so a reader can tell a count that is
                    # only non-zero because the run stopped sooner after the ask
                    # than this decider takes to answer from one where the decider
                    # was slow or gone. Always present, even as [], so an
                    # absent key is never read as "nothing pending" by a reader
                    # that cannot otherwise tell that apart from "an older run".
                    "unanswered_asked": self._engine.decider_unanswered(),
                }
            )
        self._events.write(
            {
                "event": "counters",
                "bytes_sent": self._transport.bytes_sent,
                "bytes_received": self._transport.bytes_received,
                # 2026-10-22 fix: bytes_sent/received above also
                # include a probe's own content-body fetch, so an analysis
                # reading this line for *sync protocol* overhead needs a
                # total that excludes it -- see cefpyco_transport's own
                # "Byte counters" docstring entry.
                "control_bytes_sent": self._transport.control_bytes_sent,
                "control_bytes_received": self._transport.control_bytes_received,
            }
        )
        self._events.close()
        self._store.close()


def build_agent(config: AgentConfig, handle: CefpycoHandle, *, clock: Callable[[], float] = time.time) -> Agent:
    """Wire one agent's Store, SyncEngine, CefpycoTransport and EventWriter together from `config`.

    `handle` only needs to match cefpyco_transport.CefpycoHandle's shape:
    a real cefpyco handle in main(), a fake one in tests. See
    CefpycoTransport.__init__ for why the engine is bound to the
    transport only after the engine itself has finished constructing.
    """
    os.makedirs(config.state_dir, exist_ok=True)
    store = Store(os.path.join(config.state_dir, "index.db"), synchronous=config.store_synchronous)
    transport = CefpycoTransport(handle, clock=clock, receive_timeout_ms=config.receive_timeout_ms)
    # validate_config guarantees a seed whenever choices, a state_poll_policy or
    # a state_poll_rule are set; without any of them the engine never draws these
    # two rngs, so their defaults stay. A policy and a rule draw only
    # poll_choice_jitter_rng.
    choice_rng = (
        {}
        if config.seed is None
        else {
            "poll_choice_rng": _poll_choice_rng(config.seed, config.node),
            "poll_choice_jitter_rng": _poll_choice_jitter_rng(config.seed, config.node),
        }
    )
    # 2026-11-27: loaded only when validate_config carried the key, so a run that asked
    # for no decider never imports the decider file (or whatever it in turn depends on).
    decider_spec = config.sync_overrides.get("state_poll_decider")
    poll_decider = None if decider_spec is None else load_poll_decider(decider_spec, node=config.node)
    engine = SyncEngine(
        build_sync_config(config),
        store,
        transport,
        poll_jitter_rng=_poll_jitter_rng(config.node),
        poll_decider=poll_decider,
        **choice_rng,
    )
    transport.engine = engine
    events = EventWriter(os.path.join(config.state_dir, "events.jsonl"), clock=clock)
    agent = Agent(config, engine, store, transport, events, poll_decider=poll_decider)
    # Same construction-order reason as transport.engine above: the Agent
    # that owns the real stop flag (and the counters_snapshot/stop_at_s
    # boundary check that now lives alongside it, _on_receive_boundary) can
    # only be built from this transport, not the other way around.
    transport.should_stop = agent._on_receive_boundary
    return agent


def install_signal_handlers(agent: Agent) -> None:
    """Make SIGTERM and SIGINT request a clean stop rather than killing the process outright.

    Only sets a flag: the current receive()/send_data() call is allowed
    to finish first, so a signal can never land mid-call across the
    Python/C boundary and leave the cefpyco handle in an inconsistent
    state (the same reasoning cefpyco's own semindex_smoke/producer.py
    uses for its SIGTERM/SIGINT handler).
    """

    def _request_stop(_signum, _frame) -> None:
        agent.request_stop()

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the agent process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to this node's JSON config")
    parser.add_argument("--node", default=None, help="Override the config's node name")
    parser.add_argument("--t0-ms", type=int, default=None, dest="t0_ms", help="Override the config's t0_ms")
    parser.add_argument("--cefore-conf-dir", default=None, help="Override the config's cefore_conf_dir")
    parser.add_argument("--state-dir", default=None, help="Override the config's state_dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: load the config, build the agent against a real cefpyco handle, and run until signaled.

    cefpyco is imported here, not at module scope, so this module (and
    everything testable in it) stays importable without cefpyco's native
    extension ever having to load -- this repo's own CLAUDE.md: "the sync
    core is transport-independent; cefpyco is reached only through the
    transport adapter."
    """
    import cefpyco

    args = parse_args(argv)
    config = load_config(
        args.config,
        node=args.node,
        t0_ms=args.t0_ms,
        cefore_conf_dir=args.cefore_conf_dir,
        state_dir=args.state_dir,
    )
    with cefpyco.create_handle(ceforedir=config.cefore_conf_dir, portnum=0) as handle:
        agent = build_agent(config, handle)
        install_signal_handlers(agent)
        agent.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
