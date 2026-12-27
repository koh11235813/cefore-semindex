"""Tests for CefpycoTransport against a fake cefpyco handle (no root, no real cefnetd)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from semindex import holder_state, schema, snapshot
from semindex.cefpyco_transport import CefpycoTransport
from semindex.transport import Response


@dataclass
class _FakePacket:
    """A stand-in for cefpyco.CcnPacketInfo: only the fields CefpycoTransport reads."""

    is_interest: bool = False
    is_data: bool = False
    name: str | None = None
    payload: bytes | None = None
    chunk_num: int | None = None
    end_chunk_num: int | None = None


_NOTHING = _FakePacket()  # what a bare receive() timeout looks like: no Interest, no Data


class _FakeClock:
    """A monotonic-clock stand-in that only advances when told to.

    `tick()` is called from `_FakeHandle.receive()` when a handle is wired
    to one (mirrors cefpyco's own semindex_smoke test doubles): a real
    receive() call costs up to its own timeout_ms of wall-clock time, so a
    fake handle advancing this clock by that same amount per call is what
    lets a deadline-based test resolve in a bounded number of iterations
    without actually sleeping.
    """

    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def tick(self, step: float) -> None:
        self.value += step


class _FakeHandle:
    """A controllable stand-in for CefpycoTransport's CefpycoHandle protocol.

    `packets` is drained by receive(), oldest first; once empty, every
    further receive() returns _NOTHING, matching a real handle when
    nothing arrives within its own timeout_ms. If `clock` is given,
    receive() advances it by `step_s` on every call, so a test that waits
    out a deadline by calling poll() repeatedly (each call one receive())
    terminates without an actual sleep.
    """

    def __init__(self, packets=None, *, clock: _FakeClock | None = None, step_s: float = 0.1) -> None:
        self.packets = list(packets or [])
        self._clock = clock
        self._step_s = step_s
        self.registered: list[str] = []
        self.sent_interests: list[tuple[str, int, int]] = []  # (name, chunk_num, lifetime)
        self.sent_data: list[tuple[str, bytes, int, int, int]] = []  # (name, payload, chunk_num, expiry, cache_time)
        # 2026-10-22 fix: nothing recorded what timeout_ms a caller actually
        # passed to receive(), so a config's receive_timeout_ms silently
        # failing to reach CefpycoTransport (and hitting the module's own
        # DEFAULT_RECEIVE_TIMEOUT_MS instead) would still pass every test.
        self.receive_timeout_calls: list[int] = []

    def register(self, name: str) -> None:
        """Record that `name` was registered."""
        self.registered.append(name)

    def send_interest(self, name: str, chunk_num: int, lifetime: int) -> None:
        """Record the Interest that was sent; no delivery happens here."""
        self.sent_interests.append((name, chunk_num, lifetime))

    def send_data(self, name: str, payload: bytes, chunk_num: int, expiry: int, cache_time: int) -> None:
        """Record the Data that was sent."""
        self.sent_data.append((name, payload, chunk_num, expiry, cache_time))

    def receive(self, timeout_ms: int) -> _FakePacket:
        """Pop and return the next queued packet, or _NOTHING once the queue is empty."""
        self.receive_timeout_calls.append(timeout_ms)
        if self._clock is not None:
            self._clock.tick(self._step_s)
        if self.packets:
            return self.packets.pop(0)
        return _NOTHING


class _StubEngine:
    """A minimal SyncEngine double: records every call and returns whatever the test configured."""

    def __init__(self) -> None:
        self.handle_interest_calls: list[str] = []
        self.handle_interest_result = None
        self.on_state_calls: list[tuple[str, bytes, float, int]] = []
        self.on_record_calls: list[tuple[str, bytes, float]] = []
        self.on_fetch_timeout_calls: list[tuple[str, float]] = []
        self.on_snapshot_page_calls: list[tuple[str, bytes, float]] = []

    def handle_interest(self, name: str):
        """Record the call and either return the configured Response/None, or raise the configured exception."""
        self.handle_interest_calls.append(name)
        if isinstance(self.handle_interest_result, BaseException):
            raise self.handle_interest_result
        return self.handle_interest_result

    def on_state(self, neighbor: str, payload: bytes, now: float, *, poll_epoch_ms: int) -> None:
        """Record the call."""
        self.on_state_calls.append((neighbor, payload, now, poll_epoch_ms))

    def on_record(self, name: str, payload: bytes, now: float) -> None:
        """Record the call."""
        self.on_record_calls.append((name, payload, now))

    def on_fetch_timeout(self, name: str, now: float) -> None:
        """Record the call."""
        self.on_fetch_timeout_calls.append((name, now))

    def on_snapshot_page(self, name: str, payload: bytes, now: float) -> None:
        """Record the call."""
        self.on_snapshot_page_calls.append((name, payload, now))


def _record_payload(origin: str = "h0", seq: int = 3) -> bytes:
    """Build one encoded, well-formed record, for tests that only need a valid Data payload."""
    record = schema.IndexRecord(
        origin=origin,
        seq=seq,
        content_name=f"ccnx:/content/{origin}/{seq}",
        zone="zone1",
        disaster="flood",
        media="image",
        observed_at=1,
    )
    return schema.encode(record)


def test_register_delegates_to_the_handle():
    """register() is a pass-through to handle.register."""
    handle = _FakeHandle()
    transport = CefpycoTransport(handle, _StubEngine())
    transport.register("ccnx:/semidx/g/h0")
    assert handle.registered == ["ccnx:/semidx/g/h0"]


def test_send_interest_sends_without_a_chunk_tlv_and_counts_the_name_bytes():
    """send_interest passes chunk_num=-1 (no chunk TLV) and counts the name's UTF-8 length as sent."""
    name = "ccnx:/semidx/g/h1/sv/h0/1000"
    handle = _FakeHandle()
    transport = CefpycoTransport(handle, _StubEngine(), clock=_FakeClock(100.0))
    transport.send_interest(name, 2000)
    assert handle.sent_interests == [(name, -1, 2000)]
    assert transport.bytes_sent == len(name.encode("utf-8"))
    assert transport.control_bytes_sent == transport.bytes_sent


def test_poll_dispatches_an_incoming_interest_to_a_response_as_data():
    """poll() answers an incoming Interest whose handle_interest call returns a Response, as Data."""
    name = "ccnx:/semidx/g/h0/rec/h0/1"
    handle = _FakeHandle([_FakePacket(is_interest=True, name=name)])
    engine = _StubEngine()
    engine.handle_interest_result = Response(payload=b'{"x":1}', expiry_s=3600.0, cache_time_s=300.0)
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()
    assert engine.handle_interest_calls == [name]
    assert handle.sent_data == [(name, b'{"x":1}', -1, 3600000, 300000)]
    assert transport.bytes_sent == len(name.encode("utf-8")) + len(b'{"x":1}')
    assert transport.bytes_received == len(name.encode("utf-8"))
    assert transport.control_bytes_sent == transport.bytes_sent
    assert transport.control_bytes_received == transport.bytes_received


def test_poll_lets_an_interest_expire_when_handle_interest_returns_none():
    """No Response (unparsable name, wrong holder, fault.drop_rec, record not held) sends no Data."""
    handle = _FakeHandle([_FakePacket(is_interest=True, name="ccnx:/semidx/g/h0/rec/h0/9")])
    transport = CefpycoTransport(handle, _StubEngine(), clock=_FakeClock(0.0))
    transport.poll()
    assert handle.sent_data == []


def test_poll_catches_a_holder_state_error_from_handle_interest_and_lets_the_interest_expire():
    """holder_state.encode can raise HolderStateError when it cannot fit even with every
    origin's extra truncated away (map.md "ページングは無し"); this must not crash the loop
    that also serves every other neighbor.
    """
    handle = _FakeHandle([_FakePacket(is_interest=True, name="ccnx:/semidx/g/h0/sv/h1/5")])
    engine = _StubEngine()
    engine.handle_interest_result = holder_state.HolderStateError("too big")
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()  # must not raise
    assert handle.sent_data == []


def test_poll_routes_data_with_no_payload_tlv_without_crashing():
    """cefpyco's CcnPacketInfo.payload is None for a Data TLV with no payload at all
    (its own payload_s property guards the same way); len(None) must not reach
    _route_data's byte-counting and crash the loop.
    """
    name = "ccnx:/semidx/g/h1/rec/h0/3"
    handle = _FakeHandle([_FakePacket(is_data=True, name=name, payload=None)])
    engine = _StubEngine()
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(5.0))
    transport.poll()  # must not raise
    assert engine.on_record_calls == [(name, b"", 5.0)]
    assert transport.bytes_received == len(name.encode("utf-8"))


def test_poll_refuses_to_send_a_response_payload_over_the_wire_limit_for_its_kind():
    """A record Response over schema.MAX_RECORD_BYTES is dropped rather than handed to
    send_data -- the last line of defense map.md calls out (cefpyco's send_data itself
    does not check payload length).
    """
    name = "ccnx:/semidx/g/h0/rec/h0/1"
    oversized = b"x" * (schema.MAX_RECORD_BYTES + 1)
    handle = _FakeHandle([_FakePacket(is_interest=True, name=name)])
    engine = _StubEngine()
    engine.handle_interest_result = Response(payload=oversized, expiry_s=3600.0, cache_time_s=300.0)
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()
    assert handle.sent_data == []


def test_poll_refuses_a_state_response_payload_over_the_wire_limit_for_its_kind():
    """The same wire-limit refusal as the record case above, but for a state name --
    exercises the *other* branch of the isinstance(parsed, names.StateName) limit
    selection, which the record-only test above cannot: a regression that always
    applied schema.MAX_RECORD_BYTES (2 KiB) regardless of kind would still pass
    that test but must fail this one.
    """
    name = "ccnx:/semidx/g/h0/sv/h1/5"
    oversized = b"x" * (holder_state.MAX_ENCODED_BYTES + 1)
    handle = _FakeHandle([_FakePacket(is_interest=True, name=name)])
    engine = _StubEngine()
    engine.handle_interest_result = Response(payload=oversized, expiry_s=1.0, cache_time_s=0.0)
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()
    assert handle.sent_data == []


def test_poll_sends_a_state_response_payload_between_the_record_and_state_limits():
    """A state Response over schema.MAX_RECORD_BYTES but within
    holder_state.MAX_ENCODED_BYTES is sent, not dropped -- the companion to the
    test above. Together the two prove the limit selection actually picks the
    *state* limit for a state name rather than always applying the smaller
    *record* one (which this test alone would catch) or always applying the
    larger *state* one (which the test above alone would catch).
    """
    name = "ccnx:/semidx/g/h0/sv/h1/5"
    payload = b"x" * (schema.MAX_RECORD_BYTES + 1)
    assert len(payload) <= holder_state.MAX_ENCODED_BYTES
    handle = _FakeHandle([_FakePacket(is_interest=True, name=name)])
    engine = _StubEngine()
    engine.handle_interest_result = Response(payload=payload, expiry_s=1.0, cache_time_s=0.0)
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()
    assert handle.sent_data == [(name, payload, -1, 1000, 0)]


def test_poll_routes_state_data_to_on_state_with_the_holder_from_the_name():
    """A Data reply for a state name is routed to on_state with the holder segment as the
    neighbor and the name's epoch_ms as the poll it answers."""
    name = "ccnx:/semidx/g/h1/sv/h0/1000"
    payload = holder_state.encode({})
    handle = _FakeHandle([_FakePacket(is_data=True, name=name, payload=payload)])
    engine = _StubEngine()
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(5.0))
    transport.poll()
    assert engine.on_state_calls == [("h1", payload, 5.0, 1000)]
    assert transport.bytes_received == len(name.encode("utf-8")) + len(payload)
    assert transport.control_bytes_received == transport.bytes_received


def test_poll_routes_record_data_to_on_record_with_the_full_name():
    """A Data reply for a record name is routed to on_record with the name itself
    (on_record derives the neighbor from the name's own holder segment).
    """
    name = "ccnx:/semidx/g/h1/rec/h0/3"
    payload = _record_payload()
    handle = _FakeHandle([_FakePacket(is_data=True, name=name, payload=payload)])
    engine = _StubEngine()
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(5.0))
    transport.poll()
    assert engine.on_record_calls == [(name, payload, 5.0)]


def test_send_interest_then_poll_past_the_deadline_with_no_data_reports_a_timeout_exactly_once():
    """An Interest whose lifetime elapses with no Data calls the engine's timeout path exactly once."""
    name = "ccnx:/semidx/g/h1/rec/h0/3"
    handle = _FakeHandle()
    engine = _StubEngine()
    clock = _FakeClock(0.0)
    transport = CefpycoTransport(handle, engine, clock=clock)
    transport.send_interest(name, 2000)  # lifetime_ms=2000 -> deadline at clock=2.0
    clock.value = 1.0
    transport.poll()
    assert engine.on_fetch_timeout_calls == []
    clock.value = 2.5
    transport.poll()
    assert engine.on_fetch_timeout_calls == [(name, 2.5)]
    # The deadline is consumed: a further poll at a later time must not re-report it.
    clock.value = 3.0
    transport.poll()
    assert engine.on_fetch_timeout_calls == [(name, 2.5)]


def test_late_data_after_the_deadline_already_fired_is_still_routed_not_dropped():
    """Data arriving after its own deadline already fired is still a valid reply: the
    tracker already released that fetch's in-flight slot on the timeout, so a late
    on_record call is exactly as valid as an on-time one.
    """
    name = "ccnx:/semidx/g/h1/rec/h0/3"
    payload = _record_payload()
    handle = _FakeHandle()
    engine = _StubEngine()
    clock = _FakeClock(0.0)
    transport = CefpycoTransport(handle, engine, clock=clock)
    transport.send_interest(name, 1000)  # deadline at clock=1.0
    clock.value = 1.5
    transport.poll()  # nothing has arrived yet -> this is the timeout
    assert engine.on_fetch_timeout_calls == [(name, 1.5)]
    handle.packets.append(_FakePacket(is_data=True, name=name, payload=payload))
    clock.value = 1.6
    transport.poll()
    assert engine.on_record_calls == [(name, payload, 1.6)]


def test_on_time_data_pops_the_deadline_so_a_later_poll_reports_no_timeout():
    """Data that arrives before its own deadline must remove that deadline from
    tracking, not just deliver the reply -- a later poll() at a time past where
    the deadline would have been must then report no timeout for that name. The
    reassembly path (_dispatch's Data branch) must actually execute the pop; a
    version that delivered the reply without popping would still pass every
    other test here (the deadline is correct until the next poll() re-checks it),
    which is why it needs this test of its own.
    """
    name = "ccnx:/semidx/g/h1/rec/h0/3"
    payload = _record_payload()
    handle = _FakeHandle()
    engine = _StubEngine()
    clock = _FakeClock(0.0)
    transport = CefpycoTransport(handle, engine, clock=clock)
    transport.send_interest(name, 1000)  # deadline at clock=1.0
    handle.packets.append(_FakePacket(is_data=True, name=name, payload=payload))
    clock.value = 0.5
    transport.poll()  # on-time Data: delivered, and its deadline must be gone
    assert engine.on_record_calls == [(name, payload, 0.5)]
    clock.value = 2.0  # past the original (now-stale) deadline
    transport.poll()
    assert engine.on_fetch_timeout_calls == []


def _poll_until_fetch_done(transport: CefpycoTransport, max_polls: int = 100) -> tuple[bool, int]:
    """Drive poll() the way the agent loop does until the in-flight fetch has a result.

    Bounded so a regression that never finishes a fetch fails the test
    instead of hanging it.
    """
    for _ in range(max_polls):
        transport.poll()
        result = transport.take_fetch_result()
        if result is not None:
            return result
    raise AssertionError(f"fetch still unfinished after {max_polls} polls")


def test_start_fetch_reassembles_every_chunk_and_stops_at_end_chunk_num():
    """Fetches chunk 0..end one Interest at a time, each next Interest sent only once
    the previous chunk has been consumed by poll()."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _FakePacket(is_data=True, name=name, payload=b"hello-", chunk_num=0, end_chunk_num=None),
            _FakePacket(is_data=True, name=name, payload=b"world!", chunk_num=1, end_chunk_num=1),
        ],
        clock=clock,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    # start_fetch only sends chunk 0; it never receives, so it cannot block the loop.
    assert handle.sent_interests == [(name, 0, 2000)]
    assert handle.receive_timeout_calls == []
    assert transport.fetch_in_flight() is True
    assert _poll_until_fetch_done(transport) == (True, len(b"hello-world!"))
    assert [chunk_num for (_name, chunk_num, _lifetime) in handle.sent_interests] == [0, 1]
    assert transport.fetch_in_flight() is False


def test_take_fetch_result_returns_a_finished_result_exactly_once():
    """A result is handed out once and then cleared, so the agent can never write
    the same probe_retrieved twice; while a fetch is still waiting there is none."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(), _FakePacket(is_data=True, name=name, payload=b"x", chunk_num=0, end_chunk_num=0)],
        clock=clock,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    assert transport.take_fetch_result() is None  # idle
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    transport.poll()  # nothing arrives
    assert transport.take_fetch_result() is None  # still waiting
    transport.poll()  # the chunk
    assert transport.take_fetch_result() == (True, 1)
    assert transport.take_fetch_result() is None


def test_start_fetch_refuses_a_second_fetch_while_one_is_unsettled():
    """At most one fetch at a time: every probe body shares one name, so a second
    concurrent fetch's chunks could not be told apart from the first's."""
    name = "ccnx:/content/h0/body"
    transport = CefpycoTransport(_FakeHandle(), _StubEngine(), clock=_FakeClock(0.0))
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    with pytest.raises(RuntimeError) as exc_info:
        transport.start_fetch(name, chunk_lifetime_ms=2000)
    assert str(exc_info.value) == "a content fetch is still unsettled"


def test_start_fetch_does_not_move_the_control_byte_counters():
    """2026-10-22 fix: the fetch's own Interests/payloads count toward
    bytes_sent/received but never toward control_bytes_sent/received -- a large probe body must not
    inflate what a reader treats as sync-protocol overhead. The chunk is counted exactly once
    (2026-11-02: poll() intercepts it before _route_data, which would count it again)."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    large_payload = b"x" * 433390  # T1's own live retrieval was this size
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=large_payload, chunk_num=0, end_chunk_num=0)],
        clock=clock,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    assert _poll_until_fetch_done(transport) == (True, len(large_payload))
    assert transport.bytes_sent == len(name.encode("utf-8"))
    assert transport.bytes_received == len(name.encode("utf-8")) + len(large_payload)
    assert transport.control_bytes_sent == 0
    assert transport.control_bytes_received == 0


def test_start_fetch_does_not_stop_early_when_a_later_chunk_advertises_the_end():
    """end_chunk_num == chunk_num (equality, not merely `is not None`) is what decides
    the fetch is complete. cefputfile only sets end_chunk_num on the last chunk, so
    this is latent today, but chunk 0 advertising end_chunk_num=1 (the real end is
    chunk 1) must not stop the fetch after chunk 0 -- the earlier reassembly test
    above has end_chunk_num=None on chunk 0 and so cannot catch a regression to
    `is not None` alone.
    """
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _FakePacket(is_data=True, name=name, payload=b"hello-", chunk_num=0, end_chunk_num=1),
            _FakePacket(is_data=True, name=name, payload=b"world!", chunk_num=1, end_chunk_num=1),
        ],
        clock=clock,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    assert _poll_until_fetch_done(transport) == (True, len(b"hello-world!"))
    assert [chunk_num for (_name, chunk_num, _lifetime) in handle.sent_interests] == [0, 1]


def test_start_fetch_fails_if_a_chunk_never_arrives_within_its_lifetime():
    """A chunk whose Interest lifetime elapses with no matching Data fails the fetch,
    with the bytes already collected from earlier chunks -- and is never retransmitted
    (Cefore v0.12's PIT would absorb a same-name retry within lifetime + 1 s)."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=b"abc", chunk_num=0, end_chunk_num=None)],
        clock=clock,
        step_s=0.2,
    )
    engine = _StubEngine()
    transport = CefpycoTransport(handle, engine, clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=500)
    assert _poll_until_fetch_done(transport) == (False, 3)
    assert [chunk_num for (_name, chunk_num, _lifetime) in handle.sent_interests] == [0, 1]
    # chunk 1 was sent at clock 0.2, so its deadline is 0.7; the poll whose
    # receive returns at 0.8 is the first to find it past due.
    assert clock.value == pytest.approx(0.8)
    # A per-chunk deadline is not a sync Interest deadline: the engine is never told.
    assert engine.on_fetch_timeout_calls == []


def test_start_fetch_still_accepts_a_chunk_on_the_receive_that_crosses_its_deadline():
    """A chunk returned by the very receive() whose tick reaches the deadline is
    consumed before the deadline is judged -- the same rule the old blocking
    fetch_content had (it only checked the deadline before each receive)."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(), _FakePacket(is_data=True, name=name, payload=b"late", chunk_num=0, end_chunk_num=0)],
        clock=clock,
        step_s=0.25,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=500)
    assert _poll_until_fetch_done(transport) == (True, 4)
    assert clock.value == 0.5


def test_start_fetch_gives_up_after_max_chunks_without_an_end_chunk_num():
    """A guard against spinning forever on an object published with no end_chunk_num."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=b"ab", chunk_num=n, end_chunk_num=None) for n in range(5)],
        clock=clock,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000, max_chunks=2)
    assert _poll_until_fetch_done(transport) == (False, 4)
    assert [chunk_num for (_name, chunk_num, _lifetime) in handle.sent_interests] == [0, 1]


def test_poll_dispatches_sync_traffic_while_a_fetch_is_in_flight():
    """A neighbor Interest arriving mid-fetch is still served, not dropped: cefpyco's
    receive buffer is a single process-wide static one, so a packet not read here is
    gone, not merely delayed (module docstring).
    """
    content_name = "ccnx:/content/h0/body"
    sync_name = "ccnx:/semidx/g/h0/rec/h0/1"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [
            _FakePacket(is_interest=True, name=sync_name),
            _FakePacket(is_data=True, name=content_name, payload=b"x", chunk_num=0, end_chunk_num=0),
        ],
        clock=clock,
    )
    engine = _StubEngine()
    engine.handle_interest_result = Response(payload=b"{}", expiry_s=1.0, cache_time_s=0.0)
    transport = CefpycoTransport(handle, engine, clock=clock)
    transport.start_fetch(content_name, chunk_lifetime_ms=2000)
    assert _poll_until_fetch_done(transport) == (True, 1)
    assert engine.handle_interest_calls == [sync_name]
    assert handle.sent_data == [(sync_name, b"{}", -1, 1000, 0)]


def test_poll_still_times_out_sync_interests_while_a_fetch_is_in_flight():
    """A sync Interest's own deadline keeps being judged by poll() during a fetch,
    exactly as it was inside the old blocking fetch_content's wait loop."""
    content_name = "ccnx:/content/h0/body"
    sync_name = "ccnx:/semidx/g/h1/rec/h1/1"
    clock = _FakeClock(0.0)
    handle = _FakeHandle([], clock=clock, step_s=0.2)
    engine = _StubEngine()
    transport = CefpycoTransport(handle, engine, clock=clock)
    transport.send_interest(sync_name, 300)
    transport.start_fetch(content_name, chunk_lifetime_ms=2000)
    transport.poll()  # 0.2
    transport.poll()  # 0.4: past the sync Interest's 0.3 deadline
    assert engine.on_fetch_timeout_calls == [(sync_name, 0.4)]
    assert transport.fetch_in_flight() is True


def test_start_fetch_treats_a_chunk_with_no_payload_tlv_as_empty_not_a_crash():
    """The same payload=None case as the poll()/on_record test above, but on
    the fetch's own chunk-matching path: a chunk Data with no payload TLV
    (chunk_num present, payload None) must count as 0 bytes, not raise.
    """
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=None, chunk_num=0, end_chunk_num=0)],
        clock=clock,
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    assert _poll_until_fetch_done(transport) == (True, 0)


def test_poll_leaves_a_chunk_that_arrives_past_should_stop_unconsumed():
    """A chunk returned by the receive() after which should_stop() reports true is
    abandoned unprocessed and uncounted, the same as any other packet that receive
    returned past the stop boundary."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=b"x", chunk_num=0, end_chunk_num=0)], clock=clock
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock, should_stop=lambda: True)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    transport.poll()
    assert transport.take_fetch_result() is None
    assert transport.fetch_in_flight() is True
    assert transport.bytes_received == 0


def test_abort_fetch_ends_an_in_flight_fetch_as_a_failure_with_the_bytes_so_far():
    """The stop path: an in-flight fetch is settled as (False, bytes collected so far),
    so the agent can still write its probe_retrieved before the final counters line."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=b"abc", chunk_num=0, end_chunk_num=None)], clock=clock
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    transport.poll()  # chunk 0 consumed, chunk 1 requested
    transport.abort_fetch()
    assert transport.fetch_in_flight() is False
    assert transport.take_fetch_result() == (False, 3)


def test_abort_fetch_keeps_a_fetch_that_already_finished():
    """A fetch that finished before the stop is reported as it finished, not
    overwritten as a failure just because nobody collected it yet."""
    name = "ccnx:/content/h0/body"
    clock = _FakeClock(0.0)
    handle = _FakeHandle(
        [_FakePacket(is_data=True, name=name, payload=b"abc", chunk_num=0, end_chunk_num=0)], clock=clock
    )
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(name, chunk_lifetime_ms=2000)
    transport.poll()
    transport.abort_fetch()
    assert transport.take_fetch_result() == (True, 3)


def test_poll_sends_a_snapshot_page_between_the_record_and_page_limits_and_counts_it():
    """A snapshot page over schema.MAX_RECORD_BYTES but within snapshot.MAX_PAGE_BYTES is sent
    with the state reply's timing, and counted as control traffic -- the limit is chosen by the
    name's kind, so a page is never held to the record's 2 KiB."""
    name = "ccnx:/semidx/g/h0/ix/h1/5/h0.3"
    payload = b"x" * snapshot.MAX_PAGE_BYTES
    handle = _FakeHandle([_FakePacket(is_interest=True, name=name)])
    engine = _StubEngine()
    engine.handle_interest_result = Response(payload=payload, expiry_s=1.0, cache_time_s=0.0)
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()
    assert handle.sent_data == [(name, payload, -1, 1000, 0)]
    sent = len(name) + len(payload)
    assert (transport.bytes_sent, transport.control_bytes_sent) == (sent, sent)
    assert transport.control_bytes_received == len(name)


def test_poll_refuses_a_snapshot_page_over_the_page_limit():
    """One byte over snapshot.MAX_PAGE_BYTES is dropped, like an oversize reply of any kind."""
    name = "ccnx:/semidx/g/h0/ix/h1/5/0"
    handle = _FakeHandle([_FakePacket(is_interest=True, name=name)])
    engine = _StubEngine()
    engine.handle_interest_result = Response(
        payload=b"x" * (snapshot.MAX_PAGE_BYTES + 1), expiry_s=1.0, cache_time_s=0.0
    )
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(0.0))
    transport.poll()
    assert handle.sent_data == []


def test_poll_routes_a_snapshot_page_reply_to_the_engine_and_counts_it_as_control():
    """A Data under an ix name goes to on_snapshot_page, not on_record, and its name and payload
    count as control bytes received."""
    name = "ccnx:/semidx/g/h1/ix/h0/5/0"
    payload = b'{"last":true,"records":[]}'
    handle = _FakeHandle([_FakePacket(is_data=True, name=name, payload=payload)])
    engine = _StubEngine()
    transport = CefpycoTransport(handle, engine, clock=_FakeClock(7.0))
    transport.poll()
    assert engine.on_snapshot_page_calls == [(name, payload, 7.0)]
    assert engine.on_record_calls == []
    assert transport.control_bytes_received == len(name) + len(payload)


_BODY = "ccnx:/content/h0/r1"


def _chunk(chunk_num: int, end: int | None = None, payload: bytes = b"ab") -> _FakePacket:
    """One chunk of _BODY, marked as the last one when `end` is its own number."""
    return _FakePacket(is_data=True, name=_BODY, payload=payload, chunk_num=chunk_num, end_chunk_num=end)


def _sent_chunks(handle: _FakeHandle) -> list[int]:
    """The chunk numbers asked for so far, in order."""
    return [chunk_num for (_name, chunk_num, _lifetime) in handle.sent_interests]


def test_a_window_opens_after_chunk_0_and_takes_chunks_in_any_order():
    """Chunk 0 goes alone, then `window` Interests stay outstanding; the fetch succeeds only
    once every chunk up to the marked end is held, not when the end itself arrives."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle([_chunk(0), _chunk(2), _chunk(3, end=3), _chunk(1)], clock=clock)
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(_BODY, chunk_lifetime_ms=2000, window=3)
    assert _sent_chunks(handle) == [0]
    transport.poll()
    assert _sent_chunks(handle) == [0, 1, 2, 3]
    transport.poll()
    assert _sent_chunks(handle) == [0, 1, 2, 3, 4]
    transport.poll()  # the end: chunk 4 does not exist, and nothing past the end is asked for
    assert transport.take_fetch_result() is None
    transport.poll()
    assert transport.take_fetch_result() == (True, 8)
    assert _sent_chunks(handle) == [0, 1, 2, 3, 4]


def test_a_one_chunk_body_costs_one_interest_at_any_window():
    """The window never overshoots a body that fits one chunk."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle([_chunk(0, end=0)], clock=clock)
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(_BODY, chunk_lifetime_ms=2000, window=8)
    assert _poll_until_fetch_done(transport) == (True, 2)
    assert _sent_chunks(handle) == [0]


def test_a_chunk_asked_for_past_the_end_does_not_fail_the_fetch():
    """Its deadline is forgotten when the end arrives, while a real missing chunk's still counts."""
    clock = _FakeClock(0.0)
    # Chunks 1, 2, 3 go out at 0.1; chunk 1, the end, arrives at 0.2.
    handle = _FakeHandle([_chunk(0), _chunk(1, end=1)], clock=clock, step_s=0.1)
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(_BODY, chunk_lifetime_ms=300, window=3)
    assert _poll_until_fetch_done(transport) == (True, 4)


def test_a_failed_resume_fetch_waits_for_its_other_chunks_then_resumes_with_the_missing_one():
    """After chunk 1 expires nothing new is asked for, chunk 2 still counts, and the next
    resume fetch asks for chunk 1 before going on."""
    clock = _FakeClock(0.0)
    # 0.2: chunk 0, so 1 and 2 go out. 0.4: chunk 2, so 3 goes out. 1 is found expired at 0.8;
    # 3 arrives on the receive that crosses its own deadline, and still counts.
    handle = _FakeHandle([_chunk(0), _chunk(2), _FakePacket(), _FakePacket(), _chunk(3)], clock=clock, step_s=0.2)
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(_BODY, chunk_lifetime_ms=500, window=2, resume=True)
    assert _poll_until_fetch_done(transport) == (False, 6)
    assert _sent_chunks(handle) == [0, 1, 2, 3]
    handle.packets.extend([_chunk(1), _chunk(4, end=4)])
    transport.start_fetch(_BODY, chunk_lifetime_ms=500, window=2, resume=True)
    assert _poll_until_fetch_done(transport) == (True, 10)
    assert _sent_chunks(handle) == [0, 1, 2, 3, 1, 4, 5]


def test_a_fetch_without_resume_starts_over():
    """A probe's fetch times a whole retrieval, so it must not pick up an earlier one's chunks."""
    clock = _FakeClock(0.0)
    handle = _FakeHandle([_chunk(0)], clock=clock, step_s=0.2)
    transport = CefpycoTransport(handle, _StubEngine(), clock=clock)
    transport.start_fetch(_BODY, chunk_lifetime_ms=500)
    assert _poll_until_fetch_done(transport) == (False, 2)
    transport.start_fetch(_BODY, chunk_lifetime_ms=500)
    assert _sent_chunks(handle) == [0, 1, 0]
