"""Wire names for the Sync protocol: holder-scoped state and record names.

This module is the single place that builds and parses them, so the
format changes in one place if it ever has to. See the map's "Wire names
(fixed)" decision for the authoritative grammar.

Grammar (ccnx:/semidx/<group>/<holder>/...):
    state name:    ccnx:/semidx/<group>/<holder>/sv/<requester>/<epoch_ms>
    record name:   ccnx:/semidx/<group>/<holder>/rec/<origin>/<seq>
    snapshot name: ccnx:/semidx/<group>/<holder>/ix/<requester>/<epoch_ms>/<cursor>

A snapshot name asks for one page of the holder's whole index (ADR-0006):
`<epoch_ms>` is the snapshot's start, shared by all of its pages, and
`<cursor>` is "0" for the first page or "<origin>.<seq>" of the last
record the previous page returned.

`<holder>` is whoever is being asked to answer: a direct neighbor for a
state request, and either a direct neighbor or, when relaying, whichever
holder is known to have the record -- never necessarily the record's
Index origin (ADR-0002). A node registers exactly one prefix for itself
as holder:
    ccnx:/semidx/<group>/<self>
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PREFIX = "ccnx:/semidx"

# 2026-10-22 fix: str.isdigit() accepts Unicode digits outside plain
# ASCII 0-9 (e.g. the superscript '²'), which int() then fails to parse,
# raising an uncaught ValueError instead of MalformedNameError. Matching
# against this pattern instead of calling isdigit() restricts a decimal
# component to the exact character set int() can always parse.
_DECIMAL_RE = re.compile(r"[0-9]+")


class MalformedNameError(ValueError):
    """A wire name did not match the fixed grammar above."""


@dataclass(frozen=True)
class StateName:
    """A parsed state-request name: holder's progress, as seen by `requester` at `epoch_ms`."""

    group: str
    holder: str
    requester: str
    epoch_ms: int


@dataclass(frozen=True)
class RecordName:
    """A parsed record name: `holder`'s copy of (origin, seq)."""

    group: str
    holder: str
    origin: str
    seq: int


@dataclass(frozen=True)
class SnapshotName:
    """A parsed snapshot-page name: `requester` asking `holder` for the records after `after`.

    `after` is None for a snapshot's first page.
    """

    group: str
    holder: str
    requester: str
    epoch_ms: int
    after: tuple[str, int] | None


def validate_component(value: str, label: str) -> None:
    """Raise MalformedNameError unless `value` is a single, non-empty path segment.

    A '/' inside it would silently change how many segments split() sees,
    which is exactly the kind of ambiguity a wire grammar cannot allow.
    """
    if not value or "/" in value:
        raise MalformedNameError(f"{label} must be a non-empty name component without '/'")


def _parse_int_component(value: str, label: str) -> int:
    """Parse `value` as a plain decimal integer, or raise MalformedNameError.

    Requires plain decimal digits: int() would also accept a leading
    '+', internal '_' separators, or surrounding whitespace, none of
    which a Cefore name component should ever carry.
    """
    if not _DECIMAL_RE.fullmatch(value):
        raise MalformedNameError(f"{label} must be a non-negative decimal integer")
    return int(value)


def registration_prefix(group: str, node: str) -> str:
    """The single prefix a node registers for itself as holder."""
    validate_component(group, "group")
    validate_component(node, "node")
    return f"{PREFIX}/{group}/{node}"


def build_state_name(group: str, holder: str, requester: str, epoch_ms: int) -> str:
    """Build a state-request name: `requester` asking `holder` for its progress."""
    validate_component(group, "group")
    validate_component(holder, "holder")
    validate_component(requester, "requester")
    # 2026-10-22 fix: the `< 0` check below passes for a bool (True < 0
    # is False) or a float (1.5 < 0 is False) just as it does for a
    # plain int, so without this check build_state_name could silently
    # emit a wire name whose last segment is "True" or "1.5" -- not a
    # decimal integer at all -- instead of raising at the point of
    # misuse.
    if not isinstance(epoch_ms, int) or isinstance(epoch_ms, bool):
        raise MalformedNameError("epoch_ms must be an integer")
    if epoch_ms < 0:
        raise MalformedNameError("epoch_ms must be non-negative")
    return f"{PREFIX}/{group}/{holder}/sv/{requester}/{epoch_ms}"


def build_record_name(group: str, holder: str, origin: str, seq: int) -> str:
    """Build a record name: `holder`'s copy of (origin, seq)."""
    validate_component(group, "group")
    validate_component(holder, "holder")
    validate_component(origin, "origin")
    if not isinstance(seq, int) or isinstance(seq, bool):
        raise MalformedNameError("seq must be an integer")
    if seq < 1:
        raise MalformedNameError("seq must be >= 1")
    return f"{PREFIX}/{group}/{holder}/rec/{origin}/{seq}"


def format_cursor(after: tuple[str, int] | None) -> str:
    """The cursor component for a snapshot page: "0" to start, else "<origin>.<seq>" of the last record returned."""
    if after is None:
        return "0"
    origin, seq = after
    validate_component(origin, "cursor origin")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
        raise MalformedNameError("cursor seq must be an integer >= 1")
    return f"{origin}.{seq}"


def parse_cursor(value: str) -> tuple[str, int] | None:
    """Parse a cursor component back into (origin, seq), or None for the start cursor "0".

    Split on the last '.', since an origin is any name component and may
    itself contain one, while the seq after it never does.
    """
    if value == "0":
        return None
    origin, dot, seq_text = value.rpartition(".")
    if not dot or not origin:
        raise MalformedNameError("cursor must be '0' or '<origin>.<seq>'")
    validate_component(origin, "cursor origin")
    seq = _parse_int_component(seq_text, "cursor seq")
    if seq < 1:
        raise MalformedNameError("cursor seq must be >= 1")
    return origin, seq


def build_snapshot_name(group: str, holder: str, requester: str, epoch_ms: int, after: tuple[str, int] | None) -> str:
    """Build a snapshot-page name: `requester` asking `holder` for its records after `after`."""
    validate_component(group, "group")
    validate_component(holder, "holder")
    validate_component(requester, "requester")
    if not isinstance(epoch_ms, int) or isinstance(epoch_ms, bool):
        raise MalformedNameError("epoch_ms must be an integer")
    if epoch_ms < 0:
        raise MalformedNameError("epoch_ms must be non-negative")
    return f"{PREFIX}/{group}/{holder}/ix/{requester}/{epoch_ms}/{format_cursor(after)}"


def parse(name: str) -> StateName | RecordName | SnapshotName:
    """Parse any Sync protocol name, dispatching on its kind segment (sv/rec/ix)."""
    if not name.startswith(PREFIX + "/"):
        raise MalformedNameError(f"name must start with '{PREFIX}/'")
    rest = name[len(PREFIX) + 1 :]
    segments = rest.split("/")
    # A snapshot name is the one kind with a sixth segment, so its count is
    # checked on its own and every other kind keeps the five-segment rule.
    if len(segments) >= 3 and segments[2] == "ix":
        if len(segments) != 6:
            raise MalformedNameError("snapshot name must have exactly 6 segments after the fixed prefix")
        group, holder, _, requester, epoch_text, cursor = segments
        validate_component(group, "group")
        validate_component(holder, "holder")
        validate_component(requester, "requester")
        epoch_ms = _parse_int_component(epoch_text, "epoch_ms")
        return SnapshotName(
            group=group, holder=holder, requester=requester, epoch_ms=epoch_ms, after=parse_cursor(cursor)
        )
    if len(segments) != 5:
        raise MalformedNameError("name must have exactly 5 segments after the fixed prefix")
    group, holder, kind, third, fourth = segments
    validate_component(group, "group")
    validate_component(holder, "holder")
    if kind == "sv":
        validate_component(third, "requester")
        epoch_ms = _parse_int_component(fourth, "epoch_ms")
        return StateName(group=group, holder=holder, requester=third, epoch_ms=epoch_ms)
    if kind == "rec":
        validate_component(third, "origin")
        seq = _parse_int_component(fourth, "seq")
        if seq < 1:
            raise MalformedNameError("seq must be >= 1")
        return RecordName(group=group, holder=holder, origin=third, seq=seq)
    raise MalformedNameError("name kind segment must be 'sv', 'rec' or 'ix'")
