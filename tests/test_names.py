"""Tests for the Sync protocol wire names (state, record and snapshot page)."""

from __future__ import annotations

import pytest

from semindex import names


def test_registration_prefix():
    """The registration prefix is exactly group and node joined under the fixed PREFIX."""
    assert names.registration_prefix("g", "h0") == "ccnx:/semidx/g/h0"


def test_state_name_round_trip():
    """A built state name parses back to the exact fields it was built from."""
    built = names.build_state_name("g", "h1", "h0", 1700000000000)
    assert built == "ccnx:/semidx/g/h1/sv/h0/1700000000000"
    parsed = names.parse(built)
    assert parsed == names.StateName(group="g", holder="h1", requester="h0", epoch_ms=1700000000000)


def test_record_name_round_trip():
    """A built record name parses back to the exact fields it was built from."""
    built = names.build_record_name("g", "h1", "h0", 3)
    assert built == "ccnx:/semidx/g/h1/rec/h0/3"
    parsed = names.parse(built)
    assert parsed == names.RecordName(group="g", holder="h1", origin="h0", seq=3)


def test_build_record_name_rejects_seq_below_one():
    """seq below 1 is rejected at build time with an exact diagnostic."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.build_record_name("g", "h1", "h0", 0)
    assert str(exc_info.value) == "seq must be >= 1"


def test_build_state_name_rejects_negative_epoch_ms():
    """A negative epoch_ms is rejected at build time with an exact diagnostic."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.build_state_name("g", "h1", "h0", -1)
    assert str(exc_info.value) == "epoch_ms must be non-negative"


def test_build_rejects_component_containing_slash():
    """Any component containing '/' is rejected at build time, naming which component."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.build_record_name("g", "h1/evil", "h0", 1)
    assert str(exc_info.value) == "holder must be a non-empty name component without '/'"


def test_build_state_name_rejects_a_bool_epoch_ms():
    """A bool epoch_ms is rejected even though bool is a subtype of int that would otherwise pass a bare `< 0` check."""
    # 2026-10-22 fix regression: `True < 0` is False, same as any
    # non-negative int, so without an explicit type check this used to
    # build "ccnx:/semidx/g/h1/sv/h0/True" -- not a decimal integer at
    # all -- instead of raising at the point of misuse.
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.build_state_name("g", "h1", "h0", True)
    assert str(exc_info.value) == "epoch_ms must be an integer"


def test_build_record_name_rejects_a_float_seq():
    """A float seq is rejected even though it could otherwise satisfy a bare `>= 1` check."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.build_record_name("g", "h1", "h0", 1.5)
    assert str(exc_info.value) == "seq must be an integer"


@pytest.mark.parametrize(
    "name,expected_message",
    [
        ("ccnx:/other/g/h1/sv/h0/1", "name must start with 'ccnx:/semidx/'"),
        ("ccnx:/semidx/g/h1/sv/h0", "name must have exactly 5 segments after the fixed prefix"),
        ("ccnx:/semidx/g/h1/sv/h0/1/extra", "name must have exactly 5 segments after the fixed prefix"),
        ("ccnx:/semidx/g/h1/wrong/h0/1", "name kind segment must be 'sv', 'rec' or 'ix'"),
        ("ccnx:/semidx/g/h1/sv/h0/abc", "epoch_ms must be a non-negative decimal integer"),
        ("ccnx:/semidx/g/h1/rec/h0/abc", "seq must be a non-negative decimal integer"),
        ("ccnx:/semidx/g/h1/rec/h0/0", "seq must be >= 1"),
        ("ccnx:/semidx/g//sv/h0/1", "holder must be a non-empty name component without '/'"),
        ("ccnx:/semidx/g/h1/sv/h0/-1", "epoch_ms must be a non-negative decimal integer"),
        # 2026-10-22 fix regression: '²'.isdigit() is True but int('²')
        # raises ValueError -- it is category "No" (Number, other), not
        # the decimal-digit category int() normalizes -- so this used
        # to escape as an uncaught ValueError instead of this error.
        ("ccnx:/semidx/g/h1/sv/h0/²", "epoch_ms must be a non-negative decimal integer"),
    ],
)
def test_parse_rejects_malformed_names(name, expected_message):
    """Every listed malformed wire name is rejected with its exact diagnostic message."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.parse(name)
    assert str(exc_info.value) == expected_message


# -- snapshot pages (ix): a cursor position, not a page number --


def test_snapshot_name_round_trip_from_the_start():
    """A first-page snapshot name carries cursor "0" and parses back with no position."""
    built = names.build_snapshot_name("g", "h1", "h0", 1700000000000, None)
    assert built == "ccnx:/semidx/g/h1/ix/h0/1700000000000/0"
    assert names.parse(built) == names.SnapshotName(
        group="g", holder="h1", requester="h0", epoch_ms=1700000000000, after=None
    )


def test_snapshot_name_round_trip_after_a_record():
    """A later page's cursor is "<origin>.<seq>" of the last record returned, and parses back to that key."""
    built = names.build_snapshot_name("g", "h1", "h0", 5, ("h2", 17))
    assert built == "ccnx:/semidx/g/h1/ix/h0/5/h2.17"
    assert names.parse(built).after == ("h2", 17)


def test_cursor_splits_on_the_last_dot_so_an_origin_may_contain_one():
    """An origin is any name component, '.' included; the seq after the last '.' never has one."""
    assert names.format_cursor(("a.b", 3)) == "a.b.3"
    assert names.parse_cursor("a.b.3") == ("a.b", 3)


@pytest.mark.parametrize(
    "name,expected_message",
    [
        ("ccnx:/semidx/g/h1/ix/h0/5", "snapshot name must have exactly 6 segments after the fixed prefix"),
        ("ccnx:/semidx/g/h1/ix/h0/5/0/x", "snapshot name must have exactly 6 segments after the fixed prefix"),
        ("ccnx:/semidx/g/h1/ix/h0/x/0", "epoch_ms must be a non-negative decimal integer"),
        ("ccnx:/semidx/g/h1/ix/h0/5/h2", "cursor must be '0' or '<origin>.<seq>'"),
        ("ccnx:/semidx/g/h1/ix/h0/5/.3", "cursor must be '0' or '<origin>.<seq>'"),
        ("ccnx:/semidx/g/h1/ix/h0/5/h2.", "cursor seq must be a non-negative decimal integer"),
        ("ccnx:/semidx/g/h1/ix/h0/5/h2.0", "cursor seq must be >= 1"),
        ("ccnx:/semidx/g/h1/ix//5/0", "requester must be a non-empty name component without '/'"),
    ],
)
def test_parse_rejects_malformed_snapshot_names(name, expected_message):
    """Every listed malformed snapshot name is rejected with its exact diagnostic message."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.parse(name)
    assert str(exc_info.value) == expected_message


@pytest.mark.parametrize(
    "after,expected_message",
    [
        (("h2", 0), "cursor seq must be an integer >= 1"),
        (("h2", True), "cursor seq must be an integer >= 1"),
        (("", 1), "cursor origin must be a non-empty name component without '/'"),
    ],
)
def test_build_snapshot_name_rejects_a_bad_cursor(after, expected_message):
    """A cursor that could not be parsed back is refused when the name is built."""
    with pytest.raises(names.MalformedNameError) as exc_info:
        names.build_snapshot_name("g", "h1", "h0", 5, after)
    assert str(exc_info.value) == expected_message
