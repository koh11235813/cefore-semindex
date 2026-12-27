# Per-record content bodies are put by a host app on the publisher, not by ReCefore put events

To measure how long a far host takes to obtain the content behind a record, a run can now give each of the publisher h0's records a body of its own: the record names `ccnx:/content/h0/r<seq>`, and an N-byte body is put under that name at the record's creation time. A small program, `semindex.bodypub`, runs as a second `host_apps` entry on h0. It starts Cefore's `cefputfile` for each body at its record's `at_s` past t0, with `-d` set to h0's Cefore config dir, the same directory ReCefore's own `put` uses, and it does not wait for one put before starting the next. It logs one `body_put` line per put to `body_puts.jsonl`. One prefix route, `ccnx:/content/h0` to h0, carries Interests for every body. The seed put of `ccnx:/content/h0/body` at `at: 0` and its warmup get are unchanged. The experiment key is `body_bytes`, written only when given.

The Publisher is still `cefputfile`, the command ReCefore's `put` runs. Only the timing moved out of ReCefore, and ReCefore learns nothing about synchronization (ADR 0001).

## Considered Options

- **A ReCefore `put` event at each record's `at`.** Rejected. In autotest mode (`no_cli` plus `results_json`, which every generated run uses), ReCefore runs every `put` in a seed batch before the warmup and before the batch that holds link events and `bw_set`, and waits for the seed batch to finish (`scenarios/disaster.py`, `_run_autotest_experiment`). Puts at 13 to 110 s would hold every link event back until the last record.
- **Every body put at `at: 0`.** Rejected. The seed batch runs puts one at a time, and `cefputfile` sleeps 1 s before it exits. Thirty to fifty puts would push the first link events far past their scheduled times; the lead-in is 10 s.
- **`pubsub_pub` events, which run in the evaluation batch.** Rejected. Each one first waits a startup grace (1 s by default) and then waits for cefpubfile to exit, up to a deadline of at least 5 s, all on the single content-runner thread (`runtime/content_ops.py`, `_do_pubsub_pub`). Puts several records apart would queue behind one another and land late, by an amount nothing bounds below that deadline. Whether cefpubfile's content answers plain chunk Interests was not examined.
- **The Sync agent serving bodies itself.** Rejected. It would make the agent a content publisher beside its one job, and the body would come from an application, not from the Cefore content path a real publisher uses.

## Consequences

- Body puts have no results.json rows. The validity check reads h0's `body_puts.jsonl` instead and flags each body without a successful line as `body_put_failed:<seq>`, each whose put started more than the record-schedule slack past its time as `body_put_late:<seq>`, or the whole file as `body_puts_unreadable:h0`. The seed put keeps its own check.
- A body is at most 128 KiB, put in chunks of cefputfile's default block size, 1024 bytes; the put passes no block size. Until 2026-12-27 the limit was 1024 bytes, exactly one chunk. The query host asks for one chunk at a time unless `body_chunk_window` says more, and a retry asks only for the chunks still missing. The bodies of one run must fit the publisher's local cache (32768 chunks in ReCefore's publisher template).
- The body name uses the seq the agent will give the record. The generator ranks the schedule by `at_s`, ties in schedule order, which is the order the agent creates records in.
- h2's probes fetch whatever their first match names, so with bodies a probe of an h0 record fetches an N-byte body rather than the seed body.
- A restart of h0's host apps also restarts the body publisher, which then puts every body again from the start. No generated run restarts h0.
