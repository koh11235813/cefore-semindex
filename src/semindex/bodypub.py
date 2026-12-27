"""semindex.bodypub: put each per-record content body with cefputfile at its record's time.

The Publisher of a per-record body is still Cefore's own cefputfile, the
command ReCefore's `put` event runs; this program only decides when. It
exists because ReCefore's autotest mode runs every `put` event in a seed
batch that must finish before any other event may start (ADR 0007), so
bodies put by ReCefore at their records' times would hold back every link
event of the run.

It reads one JSON config written by `semindex.gen` (`file`, `expiry`,
`cache_time`, and `puts`: `[{"at_s", "uri"}, ...]` in creation order),
starts one cefputfile per entry once `at_s` seconds past t0 have elapsed,
without waiting for the previous one, and appends one `body_put` line per
finished put to `--out`. It then idles until SIGTERM, because a host app is
expected to run until ReCefore stops it. Run as:

    python -m semindex.bodypub --config <path.json> --t0-ms <ms> \
        --cefore-conf-dir <dir> --out <path.jsonl>
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable

from semindex.agent import EventWriter

# Looked up on PATH, as ReCefore's own put does.
CEFPUTFILE = "cefputfile"

# How long the loop sleeps between checks; puts land this late at most.
STEP_S = 0.05


@dataclass(frozen=True)
class BodyPut:
    """One scheduled put: seconds past t0, and the content name to publish under."""

    at_s: float
    uri: str


def cefputfile_argv(uri: str, file: str, expiry: float, cache_time: float, cefore_conf_dir: str) -> list[str]:
    """The cefputfile command for one body, with the seed put's expiry and cache time
    and the node's own Cefore config dir, the directory ReCefore's put passes as `-d`."""
    return [CEFPUTFILE, uri, "-f", file, "-e", f"{expiry:g}", "-t", f"{cache_time:g}", "-d", cefore_conf_dir]


class BodyPublisher:
    """Starts each due put and logs each finished one; `step()` does one round of both."""

    def __init__(
        self,
        puts: list[BodyPut],
        argv_for: Callable[[str], list[str]],
        t0_ms: int,
        events: EventWriter,
        *,
        spawn: Callable[[list[str]], subprocess.Popen] = subprocess.Popen,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """`puts` must be in at_s order; `argv_for(uri)` builds the command for one put."""
        self._pending = list(puts)
        self._argv_for = argv_for
        self._t0_s = t0_ms / 1000.0
        self._events = events
        self._spawn = spawn
        self._clock = clock
        self._running: list[tuple[BodyPut, int, subprocess.Popen]] = []

    def step(self) -> None:
        """Start every put whose time has come, then log every put that has finished.

        A put whose command cannot even be started is logged at once with no exit
        code, so every scheduled put ends with exactly one line either way.
        """
        now = self._clock()
        while self._pending and self._pending[0].at_s <= now - self._t0_s:
            put = self._pending.pop(0)
            started_ms = round(now * 1000)
            try:
                process = self._spawn(self._argv_for(put.uri))
            except OSError as exc:
                self._write(put, started_ms, None, error=str(exc))
                continue
            self._running.append((put, started_ms, process))
        still_running = []
        for put, started_ms, process in self._running:
            exit_code = process.poll()
            if exit_code is None:
                still_running.append((put, started_ms, process))
            else:
                self._write(put, started_ms, exit_code)
        self._running = still_running

    def _write(self, put: BodyPut, started_ms: int, exit_code: int | None, *, error: str | None = None) -> None:
        """Append one put's outcome line; `success` is cefputfile's own exit status 0."""
        event = {
            "event": "body_put",
            "at_s": put.at_s,
            "uri": put.uri,
            "started_ms": started_ms,
            "exit_code": exit_code,
            "success": exit_code == 0,
        }
        if error is not None:
            event["error"] = error
        self._events.write(event)


def load_puts(raw: dict) -> list[BodyPut]:
    """The config's `puts` in at_s order (a stable sort, so creation order stays within one at_s)."""
    return sorted((BodyPut(at_s=float(p["at_s"]), uri=p["uri"]) for p in raw["puts"]), key=lambda p: p.at_s)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the body publisher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="The body publisher config semindex.gen wrote")
    parser.add_argument("--t0-ms", type=int, required=True, dest="t0_ms", help="The scenario's t0, epoch ms")
    parser.add_argument("--cefore-conf-dir", required=True, help="This node's Cefore config dir")
    parser.add_argument("--out", required=True, help="The JSON-lines file to append one line per put to")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: put every body at its time, then idle until SIGTERM or SIGINT."""
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        raw = json.load(f)
    stop = []
    signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.append(True))
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop.append(True))
    # The agent creates this same state dir; whichever process starts first makes it.
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    events = EventWriter(args.out)
    publisher = BodyPublisher(
        load_puts(raw),
        lambda uri: cefputfile_argv(uri, raw["file"], raw["expiry"], raw["cache_time"], args.cefore_conf_dir),
        args.t0_ms,
        events,
    )
    while not stop:
        publisher.step()
        time.sleep(STEP_S)
    events.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
