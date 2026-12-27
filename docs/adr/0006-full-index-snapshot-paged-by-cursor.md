# A full-sync baseline pages each neighbor's whole index under its own wire kind, by cursor

To set a lower bound on what diff synchronization saves, a run can now replace every state poll with a full copy of the neighbor's index: at each poll time the requester asks for `ccnx:/semidx/<group>/<holder>/ix/<requester>/<epoch_ms>/<cursor>`, and the holder answers with its stored records after the cursor, whole and in (origin, seq) order, packed into one Data of at most 8 KiB with either the cursor of the page's last record or a mark that it is the last page. The requester stores every record through the same checks and store path as a fetched record, then asks for the next page, one page in flight per neighbor, until the last; even records it already holds are sent, because re-sending the whole index each period is what this mode measures. It fetches nothing by record name, so the control bytes a run reports are snapshot bytes only. `<epoch_ms>` is the snapshot's start and `<cursor>` is `0` or `<origin>.<seq>`; the agent config key `sync_mode` selects the mode, "diff" by default.

The cursor is a position in (origin, seq), not a page number. Records keep arriving while a snapshot is paged through, and a page number fixed against a store that has since grown would make the next page repeat or skip records; a position is answered by "everything after this key", which neither repeats nor skips whatever was inserted meanwhile. It also makes every page name distinct within one snapshot, as the start time makes them distinct across snapshots.

## Considered Options

- **Re-fetching every record under its existing `rec` name each period.** Rejected: those names repeat from one period to the next, so Cefore's Content Store answers them on the path (records carry a 300 s cache time) and the PIT aggregates a repeat still in flight. The holder would not see most of them, its byte counters would not count them, and the run would report a fraction of the traffic it claims to model.
- **Page index in the name.** Rejected for the repeat-or-skip reason above.
- **The whole index in one reply.** Rejected: the index grows without bound over a run and one unchunked Data cannot; paging keeps every reply under the state reply's existing ceiling however large the index grows.

## Consequences

- A page carries a cache time of 0 and the state reply's expiry, since the answer under one cursor changes as records arrive.
- A page that times out, or fails to decode, abandons that snapshot until the next period, with no backoff; a page arriving after that still has its records stored. A start that falls due while a snapshot is still running waits for it, so a snapshot longer than the period runs back to back with the next one rather than never finishing.
- A snapshot start is logged as an ordinary `state_poll` decision and its first page is that poll's reply, so poll counts and the reply-status fields keep their meaning; the outcome of each snapshot is its own `snapshot_done` or `snapshot_abandoned` event, and `state_rx` never occurs in this mode.
- Full mode keeps only the poll intervals decided at send time, stage 1's and the choices. Every mode that re-decides when a state reply arrives, or reads what one held, is refused beside it, since no state reply arrives.
- The holder serves `ix` in either mode, and a page shares the state reply's 8 KiB ceiling, which the transport now applies by the name's kind.
