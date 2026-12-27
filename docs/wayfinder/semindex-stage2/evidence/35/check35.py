"""The smoke's checks (spec.md): a 128 KiB body arrives whole, and the arms keep running under the load.

    python3 -B check35.py /home/lab_shared/ev35-smoke      exit 1 if any check fails
"""

import glob
import json
import sys

SIZE = 131072
failed = False


def check(what, ok):
    """Print one check's outcome and remember a failure."""
    global failed
    failed |= not ok
    print("ok  " if ok else "FAIL", what)


for stage, p in (("s35dnw8b131072", "p0"), ("s35fnw8b131072", "p0.2"), ("s35few8b131072", "p0.2")):
    d = f"{sys.argv[1]}/{stage}/{p}/71"
    meta = json.load(open(f"{d}/meta.json"))
    check(f"{stage}: valid, flags {meta['validity']['flags']}", meta["validity"]["valid"])
    events = {}
    for node in ("h2", "h4"):
        (path,) = glob.glob(f"{d}/**/{node}/**/events.jsonl", recursive=True)
        events[node] = [json.loads(line) for line in open(path)]
    check(f"{stage}: h2 ran no probe", not any(e["event"].startswith("probe") for e in events["h2"]))
    fetches = [e for e in events["h4"] if e["event"] == "body_fetch"]
    whole = [e for e in fetches if e["success"]]
    check(f"{stage}: every successful fetch holds {SIZE} bytes ({len(whole)} of {len(fetches)} attempts)", all(e["bytes"] == SIZE for e in whole))
    if p == "p0":
        # Nothing here should lose a chunk: 10 Mbps, no outage. A miss points at the publisher's
        # cache or the fetch itself, not at the network.
        matched = {e["seq"] for e in events["h4"] if e["event"] == "query_match" and e["ts_ms"] <= events["h4"][-1]["ts_ms"] - 10_000}
        missing = matched - {e["seq"] for e in whole}
        check(f"{stage}: all {len(matched)} bodies named 10 s before the end arrived, missing {sorted(missing)}", matched and not missing)
sys.exit(failed)
