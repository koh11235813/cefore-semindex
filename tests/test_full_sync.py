"""Tests for sync_mode "full" (ADR-0006): each poll pages the neighbor's whole index by cursor."""

from __future__ import annotations

from pathlib import Path

from semindex import evalagg, names
from semindex.engine import SyncConfig, SyncEngine
from semindex.store import Store

from fakes import FakeNetwork


class _Spy:
    """A Transport that records every name its node sends and passes it on to `inner`."""

    def __init__(self, inner) -> None:
        """Wrap `inner`, starting with nothing sent."""
        self._inner = inner
        self.sent: list[str] = []

    def register(self, prefix: str) -> None:
        """Pass the registration through."""
        self._inner.register(prefix)

    def send_interest(self, name: str, lifetime_ms: int) -> None:
        """Remember `name`, then send it."""
        self.sent.append(name)
        self._inner.send_interest(name, lifetime_ms)


class _Silent:
    """A Transport that records what is sent and delivers nothing, so a test hands replies in itself."""

    def __init__(self) -> None:
        """Start with nothing sent."""
        self.sent: list[str] = []

    def register(self, prefix: str) -> None:
        """Nothing to register."""

    def send_interest(self, name: str, lifetime_ms: int) -> None:
        """Remember `name`; never resolve it."""
        self.sent.append(name)


def _holder(tmp_path: Path, records: int, *, node: str = "h1", network: FakeNetwork | None = None) -> SyncEngine:
    """A diff-mode node with `records` records of its own and no neighbors, on `network` if given."""
    store = Store(tmp_path / f"{node}.db")
    transport = network.transport_for(node) if network is not None else _Silent()
    engine = SyncEngine(SyncConfig(group="g", node=node, neighbors=()), store, transport)
    if network is not None:
        network.add_node(node, engine)
    for i in range(records):
        _create(engine, i)
    return engine


def _create(engine: SyncEngine, i: int) -> None:
    """Have `engine` create one record of its own, with a content name long enough to fill pages quickly."""
    engine.create_record(content_name=f"ccnx:/content/{i}/" + "x" * 200, zone="zone1", disaster="flood",
                         media="image", observed_at=i)


def _requester(tmp_path: Path, transport, *, node: str = "h0", neighbors: tuple[str, ...] = ("h1",)):
    """A full-mode node polling `neighbors`, its sends going through `transport`."""
    store = Store(tmp_path / f"{node}.db")
    config = SyncConfig(group="g", node=node, neighbors=neighbors, sync_mode="full")
    return SyncEngine(config, store, transport), store


def _drain(network: FakeNetwork, now: float) -> None:
    """Resolve Interests until none is left, each page asking for the next within the same instant."""
    while network.pending_count():
        network.pump(now)


def _events(events: list[dict], name: str) -> list[dict]:
    """The events called `name`, in order."""
    return [e for e in events if e["event"] == name]


def test_full_mode_copies_a_multi_page_index_with_snapshot_pages_only(tmp_path: Path):
    """One poll pages the holder's whole index, page after page by cursor, stores every record
    once with the holder named, logs one state_poll decision and one snapshot_done, and sends
    neither a state poll nor a record fetch."""
    network = FakeNetwork()
    _holder(tmp_path, 100, network=network)
    spy = _Spy(network.transport_for("h0"))
    requester, store = _requester(tmp_path, spy)
    network.add_node("h0", requester)

    requester.on_tick(0.0)
    _drain(network, 0.0)

    assert store.get_progress("h1").hi == 100
    parsed = [names.parse(n) for n in spy.sent]
    assert all(isinstance(p, names.SnapshotName) and p.epoch_ms == 0 for p in parsed)
    assert parsed[0].after is None
    assert [p.after for p in parsed[1:]] == sorted(p.after for p in parsed[1:])
    events = requester.drain_events()
    assert [e["kind"] for e in _events(events, "decision")] == ["state_poll"]
    assert _events(events, "decision")[0]["action"] == {"neighbor": "h1", "interval_s": 2.0}
    stored = _events(events, "record_stored")
    assert sorted((e["origin"], e["seq"]) for e in stored) == [("h1", seq) for seq in range(1, 101)]
    assert {e["holder"] for e in stored} == {"h1"}
    assert _events(events, "snapshot_done") == [
        {"event": "snapshot_done", "ts_ms": 0, "neighbor": "h1", "epoch_ms": 0, "pages": len(spy.sent), "records": 100}
    ]
    assert len(spy.sent) >= 3


def test_the_next_period_resends_the_whole_index_as_duplicates(tmp_path: Path):
    """Records already held are transferred again every period: the second snapshot carries all
    of them, stores none anew and reports no conflict."""
    network = FakeNetwork()
    _holder(tmp_path, 30, network=network)
    requester, _ = _requester(tmp_path, network.transport_for("h0"))
    network.add_node("h0", requester)
    requester.on_tick(0.0)
    _drain(network, 0.0)
    requester.drain_events()

    requester.on_tick(1.9)
    assert network.pending_count() == 0
    requester.on_tick(2.0)
    _drain(network, 2.0)
    events = requester.drain_events()
    assert _events(events, "record_stored") == []
    assert _events(events, "conflict") == []
    assert [(e["epoch_ms"], e["records"]) for e in _events(events, "snapshot_done")] == [(2000, 30)]


def test_a_record_first_fetched_by_name_is_a_duplicate_when_a_page_carries_it(tmp_path: Path):
    """The requester hashes the holder's exact stored bytes either way, so the same record
    reaching it by record fetch and then in a page is one record, not a conflict."""
    network = FakeNetwork()
    holder = _holder(tmp_path, 3, network=network)
    requester, _ = _requester(tmp_path, network.transport_for("h0"))
    network.add_node("h0", requester)
    rec_name = names.build_record_name("g", "h1", "h1", 2)
    requester.on_record(rec_name, holder.handle_interest(rec_name).payload, 0.0)

    requester.on_tick(0.0)
    _drain(network, 0.0)
    events = requester.drain_events()
    assert _events(events, "conflict") == []
    assert [e["seq"] for e in _events(events, "record_stored")] == [2, 1, 3]


def test_a_timed_out_page_abandons_the_snapshot_and_the_next_poll_reports_it(tmp_path: Path):
    """A page unanswered past its lifetime, judged from the clock, abandons the snapshot; the
    next poll's row reports the first page as timed out. Once a first page is answered, the
    row after reports it answered, as a state poll's would."""
    network = FakeNetwork()
    _holder(tmp_path, 2, network=network)
    requester, _ = _requester(tmp_path, network.transport_for("h0"))
    network.add_node("h0", requester)
    network.partition("h0", "h1")

    requester.on_tick(0.0)
    _drain(network, 0.0)
    requester.on_tick(1.999)
    assert _events(requester.drain_events(), "snapshot_abandoned") == []
    network.heal("h0", "h1")
    requester.on_tick(2.0)
    events = requester.drain_events()
    assert _events(events, "snapshot_abandoned") == [
        {"event": "snapshot_abandoned", "ts_ms": 2000, "neighbor": "h1", "epoch_ms": 0, "pages": 0, "records": 0,
         "cause": "timeout"}
    ]
    row = _events(events, "decision")[0]
    assert (row["state"]["last_poll_status"], row["state"]["consecutive_poll_timeouts"]) == ("timed_out", 1)

    _drain(network, 2.0)
    requester.drain_events()
    requester.on_tick(4.0)
    row = _events(requester.drain_events(), "decision")[0]
    assert (row["state"]["last_poll_status"], row["state"]["consecutive_poll_timeouts"]) == ("answered", 0)


def test_a_start_that_falls_due_mid_snapshot_waits_for_it_to_end(tmp_path: Path):
    """A snapshot running past the next due time is not cut short: no second snapshot starts
    until the running one completes, and the next one starts on the first tick after that."""
    holder = _holder(tmp_path, 100)
    transport = _Silent()
    requester, _ = _requester(tmp_path, transport)

    requester.on_tick(0.0)
    first = transport.sent[-1]
    requester.on_snapshot_page(first, holder.handle_interest(first).payload, 1.5)
    second = transport.sent[-1]
    assert names.parse(second).after is not None
    requester.on_tick(2.0)
    requester.on_tick(3.0)
    assert transport.sent == [first, second]

    now = 3.0
    while not _events(requester.drain_events(), "snapshot_done"):
        page = transport.sent[-1]
        requester.on_snapshot_page(page, holder.handle_interest(page).payload, now)
    requester.on_tick(now)
    assert names.parse(transport.sent[-1]) == names.SnapshotName(
        group="g", holder="h1", requester="h0", epoch_ms=3000, after=None
    )


def test_a_rejected_page_abandons_the_snapshot_and_a_stale_page_asks_for_nothing(tmp_path: Path):
    """A page that fails to decode abandons its snapshot. A well-formed page arriving for a
    snapshot already abandoned still has its records stored, but no further page is asked for."""
    holder = _holder(tmp_path, 100)
    transport = _Silent()
    requester, store = _requester(tmp_path, transport)

    requester.on_tick(0.0)
    first = transport.sent[-1]
    requester.on_snapshot_page(first, b"not json", 0.1)
    assert _events(requester.drain_events(), "snapshot_abandoned") == [
        {"event": "snapshot_abandoned", "ts_ms": 100, "neighbor": "h1", "epoch_ms": 0, "pages": 0, "records": 0,
         "cause": "rejected"}
    ]
    requester.on_snapshot_page(first, holder.handle_interest(first).payload, 0.2)
    assert transport.sent == [first]
    assert store.get_progress("h1").hi > 0
    assert _events(requester.drain_events(), "snapshot_done") == []


def test_a_record_created_mid_snapshot_is_neither_skipped_nor_duplicated(tmp_path: Path):
    """The holder's store grows between two pages; the new record lies ahead of the cursor and
    arrives in a later page, and every record is stored exactly once."""
    holder = _holder(tmp_path, 60)
    transport = _Silent()
    requester, store = _requester(tmp_path, transport)

    requester.on_tick(0.0)
    page = transport.sent[-1]
    requester.on_snapshot_page(page, holder.handle_interest(page).payload, 0.0)
    _create(holder, 60)
    while not _events(requester.drain_events(), "snapshot_done"):
        page = transport.sent[-1]
        requester.on_snapshot_page(page, holder.handle_interest(page).payload, 0.0)

    assert store.get_progress("h1").hi == 61
    assert [(o, s) for o, s, _ in store.records_after(None, 100)] == [("h1", seq) for seq in range(1, 62)]


def test_a_holder_answers_a_snapshot_page_only_under_its_own_name(tmp_path: Path):
    """A page Interest addressed to another holder gets no answer, like any other kind; one
    addressed to this holder gets the state reply's expiry and cache time."""
    holder = _holder(tmp_path, 1)
    assert holder.handle_interest("ccnx:/semidx/g/h9/ix/h0/5/0") is None
    response = holder.handle_interest("ccnx:/semidx/g/h1/ix/h0/5/0")
    assert (response.expiry_s, response.cache_time_s) == (1.0, 0.0)
    assert response.payload == b'{"last":true,"records":[' + holder._store.get_record("h1", 1) + b"]}"


def test_polls_csv_counts_each_snapshot_start_as_a_poll_sent_and_no_state_reply(tmp_path: Path):
    """A full-mode node's events read by evalagg: one `polls_sent` per snapshot started,
    `state_rx` 0 since no state reply exists in this mode, nothing else counted."""
    network = FakeNetwork()
    _holder(tmp_path, 5, network=network)
    requester, _ = _requester(tmp_path, network.transport_for("h0"))
    network.add_node("h0", requester)
    events: list[dict] = []
    for now in (0.0, 2.0, 4.0):
        requester.on_tick(now)
        _drain(network, now)
        events += requester.drain_events()

    assert len(_events(events, "snapshot_done")) == 3
    assert evalagg._poll_rows({"h0": events}, 0, 10_000) == [
        {"node": "h0", "neighbor": "h1", "polls_sent": 3, "state_rx": 0, "reschedule_answered": 0,
         "reschedule_timed_out": 0, "reschedule_clamped": 0, "late_replies": 0}
    ]
