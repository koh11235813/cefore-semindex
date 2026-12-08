"""Codec for one page of a full-index snapshot (ADR-0006): whole records after a cursor.

A page is canonical JSON, `{"next": "<origin>.<seq>", "records": [...]}` or
`{"last": true, "records": [...]}`, whose `records` are a holder's stored
records in (origin, seq) order, each exactly its canonical wire bytes. This
module only encodes and decodes that representation; which records go in
is the holder's store, and what is done with them is the engine's.
"""

from __future__ import annotations

import json
from typing import Iterable

from semindex import names, schema

# A page shares the state reply's ceiling, so one Data never outgrows what
# the state poll it replaces already sends.
MAX_PAGE_BYTES = 8192

_NEXT_KEYS = frozenset({"next", "records"})
_LAST_KEYS = frozenset({"last", "records"})


class SnapshotPageError(ValueError):
    """An encoded or received snapshot page violated the wire limit, shape or order."""


def _dump(body: dict) -> bytes:
    """Serialize `body` as canonical wire JSON: sorted keys, no incidental whitespace."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _envelope(next_after: tuple[str, int] | None) -> tuple[bytes, bytes]:
    """The bytes before and after a page's record list, for a page ending at `next_after` (None: the last page)."""
    if next_after is None:
        head = _dump({"last": True, "records": []})
    else:
        head = _dump({"next": names.format_cursor(next_after), "records": []})
    # The empty list's "[]" is where the records go; "]}" closes the page.
    return head[: -len(b"]}")], b"]}"


def encode_page(rows: Iterable[tuple[str, int, bytes]]) -> bytes:
    """Pack whole records from `rows`, in the order given, into one page of at most MAX_PAGE_BYTES.

    `rows` yields (origin, seq, canonical bytes) in (origin, seq) order and
    is read only as far as the page fills. Records are spliced in as their
    stored bytes rather than re-serialized, so the page's size is known
    exactly while packing and the requester hashes the very bytes the
    holder stored. A record is taken only if the page still fits with a
    `next` cursor pointing at it; the `last` envelope is never longer than
    that, so the page still fits when `rows` turns out to be exhausted.
    """
    kept: list[bytes] = []
    body = 0
    last_key: tuple[str, int] | None = None
    for origin, seq, payload in rows:
        size = body + len(payload) + (1 if kept else 0)
        head, tail = _envelope((origin, seq))
        if len(head) + size + len(tail) > MAX_PAGE_BYTES:
            # A stored record is at most schema.MAX_RECORD_BYTES, so the first
            # always fits; were it not to, an empty page here would read as
            # `last` and end the snapshot with records still unsent.
            if last_key is None:
                raise SnapshotPageError(f"record ({origin}, {seq}) does not fit in an empty snapshot page")
            head, tail = _envelope(last_key)
            return head + b",".join(kept) + tail
        kept.append(payload)
        body = size
        last_key = (origin, seq)
    head, tail = _envelope(None)
    return head + b",".join(kept) + tail


def decode_page(
    data: bytes, after: tuple[str, int] | None
) -> tuple[list[tuple[schema.IndexRecord, bytes]], tuple[str, int] | None]:
    """Parse a page answering a request for the records after `after`.

    Returns each record with its canonical bytes, and the cursor to ask for
    next, or None when the page is the snapshot's last. Every record goes
    through schema.decode, as a record fetch does; beyond that, the page must
    itself be canonical (so each record's bytes are exactly what the holder
    sent), its records must run strictly upward from `after`, and a `next`
    cursor must equal its last record's key -- a page that does not move the
    cursor forward would otherwise have the requester ask for it forever.
    """
    if len(data) > MAX_PAGE_BYTES:
        raise SnapshotPageError(f"snapshot page is {len(data)} bytes, over the {MAX_PAGE_BYTES} byte limit")
    try:
        obj = json.loads(data.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotPageError("snapshot page is not valid JSON") from exc
    if not isinstance(obj, dict) or set(obj) not in (_NEXT_KEYS, _LAST_KEYS):
        raise SnapshotPageError("snapshot page must have exactly records and either next or last")
    if "last" in obj and obj["last"] is not True:
        raise SnapshotPageError("snapshot page last must be true")
    if not isinstance(obj["records"], list) or not all(isinstance(entry, dict) for entry in obj["records"]):
        raise SnapshotPageError("snapshot page records must be a list of objects")
    if data != _dump(obj):
        raise SnapshotPageError("snapshot page is not canonical JSON")

    records: list[tuple[schema.IndexRecord, bytes]] = []
    previous = after
    for entry in obj["records"]:
        payload = _dump(entry)
        try:
            record = schema.decode(payload)
        except schema.RecordError as exc:
            raise SnapshotPageError(f"snapshot page record rejected: {exc}") from exc
        # A record fetch can only store an origin its own name carried; a page
        # has no such name per record, so the origin is held to the same rule
        # here, or this node could store a record it can never name again.
        try:
            names.validate_component(record.origin, "record origin")
        except names.MalformedNameError as exc:
            raise SnapshotPageError(f"snapshot page record rejected: {exc}") from exc
        key = (record.origin, record.seq)
        if previous is not None and key <= previous:
            raise SnapshotPageError("snapshot page records must run strictly upward from the cursor")
        records.append((record, payload))
        previous = key

    if "last" in obj:
        return records, None
    if not isinstance(obj["next"], str):
        raise SnapshotPageError("snapshot page next must be a cursor string")
    try:
        next_after = names.parse_cursor(obj["next"])
    except names.MalformedNameError as exc:
        raise SnapshotPageError(f"snapshot page next is malformed: {exc}") from exc
    if not records or next_after != previous:
        raise SnapshotPageError("snapshot page next must be the key of its last record")
    return records, next_after
