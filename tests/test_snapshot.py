"""Tests for the snapshot page codec (ADR-0006): whole records after a cursor, at most 8 KiB."""

from __future__ import annotations

import json

import pytest

from semindex import schema, snapshot


def _row(origin: str, seq: int, content_len: int = 20) -> tuple[str, int, bytes]:
    """One (origin, seq, canonical bytes) row, with a content name `content_len` characters long."""
    record = schema.IndexRecord(
        origin=origin,
        seq=seq,
        content_name="c" * content_len,
        zone="zone1",
        disaster="flood",
        media="image",
        observed_at=seq,
    )
    return origin, seq, schema.encode(record)


def test_an_exhausted_source_makes_a_last_page_whose_records_are_the_stored_bytes():
    """Every row fits: the page is `last`, and each record decodes back to exactly its stored bytes."""
    rows = [_row("h0", 1), _row("h0", 2), _row("h1", 1)]
    page = snapshot.encode_page(iter(rows))
    assert page.startswith(b'{"last":true,"records":[')
    records, next_after = snapshot.decode_page(page, None)
    assert next_after is None
    assert [data for _, data in records] == [payload for _, _, payload in rows]
    assert [(r.origin, r.seq) for r, _ in records] == [("h0", 1), ("h0", 2), ("h1", 1)]


def test_an_empty_source_makes_an_empty_last_page():
    """Nothing after the cursor is still an answer: an empty last page."""
    assert snapshot.encode_page(iter(())) == b'{"last":true,"records":[]}'
    assert snapshot.decode_page(b'{"last":true,"records":[]}', ("h0", 3)) == ([], None)


def test_a_page_fills_to_the_limit_and_points_next_at_its_last_record():
    """Rows past what fits are left for the next page, whose cursor is the last record kept;
    the page stays within MAX_PAGE_BYTES, and one more record would not have fit."""
    rows = [_row("h0", seq, content_len=1500) for seq in range(1, 11)]
    consumed: list[int] = []

    def source():
        for row in rows:
            consumed.append(row[1])
            yield row

    page = snapshot.encode_page(source())
    assert len(page) <= snapshot.MAX_PAGE_BYTES
    records, next_after = snapshot.decode_page(page, None)
    kept = len(records)
    assert next_after == ("h0", kept)
    assert len(page) + 1 + len(rows[kept][2]) > snapshot.MAX_PAGE_BYTES
    # The source is read one row past what was kept, never to its end.
    assert consumed == list(range(1, kept + 2))


def test_encoding_refuses_a_record_that_could_not_fit_an_empty_page():
    """A row bigger than a page would otherwise come back as an empty `last` page and end the
    snapshot with records unsent; the encoder refuses instead."""
    huge = ("h0", 1, b"x" * snapshot.MAX_PAGE_BYTES)
    with pytest.raises(snapshot.SnapshotPageError) as exc_info:
        snapshot.encode_page(iter([huge]))
    assert str(exc_info.value) == "record (h0, 1) does not fit in an empty snapshot page"


def _page(body: dict) -> bytes:
    """`body` as canonical JSON, the way a compliant holder would serialize it."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _obj(row: tuple[str, int, bytes]) -> dict:
    """A row's record as the JSON object it is inside a page."""
    return json.loads(row[2])


@pytest.mark.parametrize(
    "data,after,expected_message",
    [
        (b"x" * (snapshot.MAX_PAGE_BYTES + 1), None, "snapshot page is 8193 bytes, over the 8192 byte limit"),
        (b"{", None, "snapshot page is not valid JSON"),
        (b"[]", None, "snapshot page must have exactly records and either next or last"),
        (_page({"records": []}), None, "snapshot page must have exactly records and either next or last"),
        (
            _page({"last": True, "next": "h0.1", "records": []}),
            None,
            "snapshot page must have exactly records and either next or last",
        ),
        (_page({"last": False, "records": []}), None, "snapshot page last must be true"),
        (_page({"last": True, "records": [1]}), None, "snapshot page records must be a list of objects"),
        (b'{"last":true, "records":[]}', None, "snapshot page is not canonical JSON"),
        (
            _page({"last": True, "records": [{"origin": "h0"}]}),
            None,
            "snapshot page record rejected: record payload must have exactly the keys "
            "['attrs', 'content_name', 'model_id', 'observed_at', 'origin', 'schema_version', 'seq', 'supersedes']",
        ),
        (
            _page({"last": True, "records": [_obj(_row("h0/x", 1))]}),
            None,
            "snapshot page record rejected: record origin must be a non-empty name component without '/'",
        ),
        (
            _page({"last": True, "records": [_obj(_row("h0", 2)), _obj(_row("h0", 1))]}),
            None,
            "snapshot page records must run strictly upward from the cursor",
        ),
        (
            _page({"last": True, "records": [_obj(_row("h0", 3))]}),
            ("h0", 3),
            "snapshot page records must run strictly upward from the cursor",
        ),
        (_page({"next": 7, "records": [_obj(_row("h0", 1))]}), None, "snapshot page next must be a cursor string"),
        (
            _page({"next": "h0", "records": [_obj(_row("h0", 1))]}),
            None,
            "snapshot page next is malformed: cursor must be '0' or '<origin>.<seq>'",
        ),
        (
            _page({"next": "h0.2", "records": [_obj(_row("h0", 1))]}),
            None,
            "snapshot page next must be the key of its last record",
        ),
        (_page({"next": "h0.1", "records": []}), ("h0", 1), "snapshot page next must be the key of its last record"),
        (_page({"next": "0", "records": [_obj(_row("h0", 1))]}), None, "snapshot page next must be the key of its last record"),
    ],
)
def test_decode_rejects_a_malformed_page(data: bytes, after, expected_message: str):
    """Every listed malformed page is rejected with its exact diagnostic message, a `next` that
    would not move the cursor forward included."""
    with pytest.raises(snapshot.SnapshotPageError) as exc_info:
        snapshot.decode_page(data, after)
    assert str(exc_info.value) == expected_message
