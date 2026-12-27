"""Tests for semindex.bodypub: per-record body puts at their records' times."""

from __future__ import annotations

import json
from pathlib import Path

from semindex import bodypub
from semindex.agent import EventWriter
from semindex.bodypub import BodyPublisher, BodyPut, cefputfile_argv, load_puts

from test_cefpyco_transport import _FakeClock


class _FakeProcess:
    """A started cefputfile whose exit code the test sets; None while it still runs."""

    def __init__(self) -> None:
        self.exit_code: int | None = None

    def poll(self) -> int | None:
        """The exit code once set, else None, as Popen.poll() reports."""
        return self.exit_code


class _FakeSpawn:
    """Records every argv it is asked to start and hands back one _FakeProcess per call."""

    def __init__(self, fail_for: str | None = None) -> None:
        self.argvs: list[list[str]] = []
        self.processes: list[_FakeProcess] = []
        self._fail_for = fail_for

    def __call__(self, argv: list[str]) -> _FakeProcess:
        """Start one fake process, or raise as a missing binary would for `fail_for`'s uri."""
        if argv[1] == self._fail_for:
            raise FileNotFoundError("no cefputfile")
        self.argvs.append(argv)
        self.processes.append(_FakeProcess())
        return self.processes[-1]


def _lines(path: Path) -> list[dict]:
    """Every line written to `path`, parsed."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def _publisher(tmp_path: Path, spawn: _FakeSpawn, clock: _FakeClock) -> tuple[BodyPublisher, Path]:
    """A publisher with t0 = 100 s and two puts, at 5 s and 7 s past it."""
    out = tmp_path / "body_puts.jsonl"
    puts = [BodyPut(5.0, "ccnx:/content/h0/r1"), BodyPut(7.0, "ccnx:/content/h0/r2")]
    publisher = BodyPublisher(
        puts, lambda uri: ["cefputfile", uri], 100_000, EventWriter(str(out), clock=clock), spawn=spawn, clock=clock
    )
    return publisher, out


def test_cefputfile_argv_matches_the_seed_puts_flags():
    """The command names the body file, the expiry and cache time, and the node's conf dir."""
    assert cefputfile_argv("ccnx:/content/h0/r1", "/cfg/body.bin", 3000.0, 3000.0, "/run/h0") == [
        "cefputfile",
        "ccnx:/content/h0/r1",
        "-f",
        "/cfg/body.bin",
        "-e",
        "3000",
        "-t",
        "3000",
        "-d",
        "/run/h0",
    ]


def test_load_puts_orders_by_at_s_and_keeps_creation_order_within_one_at_s():
    """A stable sort by at_s: two puts sharing one at_s keep the order the config gave."""
    raw = {"puts": [{"at_s": 7, "uri": "c"}, {"at_s": 5, "uri": "a"}, {"at_s": 5, "uri": "b"}]}
    assert load_puts(raw) == [BodyPut(5.0, "a"), BodyPut(5.0, "b"), BodyPut(7.0, "c")]


def test_a_put_starts_only_once_its_time_has_come(tmp_path: Path):
    """Nothing starts before t0 + at_s; at that instant the put starts without waiting for
    the one before it to finish."""
    spawn, clock = _FakeSpawn(), _FakeClock(104.9)
    publisher, _ = _publisher(tmp_path, spawn, clock)
    publisher.step()
    assert spawn.argvs == []
    clock.value = 105.0
    publisher.step()
    assert spawn.argvs == [["cefputfile", "ccnx:/content/h0/r1"]]
    clock.value = 107.0
    publisher.step()
    assert spawn.argvs == [["cefputfile", "ccnx:/content/h0/r1"], ["cefputfile", "ccnx:/content/h0/r2"]]


def test_each_finished_put_logs_one_line_with_its_exit_code(tmp_path: Path):
    """A put is logged once, when its process has exited; exit 0 is success, any other is not."""
    spawn, clock = _FakeSpawn(), _FakeClock(107.0)
    publisher, out = _publisher(tmp_path, spawn, clock)
    publisher.step()
    assert _lines(out) == []
    spawn.processes[1].exit_code = 1
    clock.value = 108.0
    publisher.step()
    spawn.processes[0].exit_code = 0
    clock.value = 108.5
    publisher.step()
    publisher.step()
    assert _lines(out) == [
        {
            "event": "body_put",
            "ts_ms": 108000,
            "at_s": 7.0,
            "uri": "ccnx:/content/h0/r2",
            "started_ms": 107000,
            "exit_code": 1,
            "success": False,
        },
        {
            "event": "body_put",
            "ts_ms": 108500,
            "at_s": 5.0,
            "uri": "ccnx:/content/h0/r1",
            "started_ms": 107000,
            "exit_code": 0,
            "success": True,
        },
    ]


def test_a_put_that_cannot_start_is_logged_at_once_and_the_rest_still_run(tmp_path: Path):
    """A command that cannot be started gets one failed line with the error, and the next
    put still starts."""
    spawn, clock = _FakeSpawn(fail_for="ccnx:/content/h0/r1"), _FakeClock(107.0)
    publisher, out = _publisher(tmp_path, spawn, clock)
    publisher.step()
    assert _lines(out) == [
        {
            "event": "body_put",
            "ts_ms": 107000,
            "at_s": 5.0,
            "uri": "ccnx:/content/h0/r1",
            "started_ms": 107000,
            "exit_code": None,
            "success": False,
            "error": "no cefputfile",
        }
    ]
    assert spawn.argvs == [["cefputfile", "ccnx:/content/h0/r2"]]


def test_main_parses_the_four_arguments():
    """The four flags the generated host app passes are all required and parsed as given."""
    args = bodypub.parse_args(["--config", "/c.json", "--t0-ms", "5", "--cefore-conf-dir", "/h0", "--out", "/o"])
    assert (args.config, args.t0_ms, args.cefore_conf_dir, args.out) == ("/c.json", 5, "/h0", "/o")


def test_main_puts_a_due_body_logs_it_and_exits_0_on_sigterm(tmp_path: Path):
    """The real entry point, in its own process with `true` standing in for cefputfile:
    it creates the missing output dir, logs the due put as a success, keeps running
    after its last put, and exits 0 on SIGTERM."""
    import os
    import signal
    import subprocess
    import sys
    import time

    config = tmp_path / "h0.bodies.json"
    config.write_text(
        json.dumps({"file": "/unused", "expiry": 3000, "cache_time": 3000, "puts": [{"at_s": 0, "uri": "ccnx:/x/r1"}]})
    )
    out = tmp_path / "not-yet" / "body_puts.jsonl"
    src = str(Path(bodypub.__file__).resolve().parents[1])
    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from semindex import bodypub\n"
        "bodypub.CEFPUTFILE = 'true'\n"
        "sys.exit(bodypub.main(sys.argv[1:]))\n"
    ) % (src,)
    t0_ms = int(time.time() * 1000) - 1000
    process = subprocess.Popen(
        [sys.executable, "-c", script, "--config", str(config), "--t0-ms", str(t0_ms),
         "--cefore-conf-dir", str(tmp_path), "--out", str(out)]
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (out.exists() and out.read_text()):
            time.sleep(0.05)
        assert process.poll() is None  # still running after its last put
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=10) == 0
    finally:
        if process.poll() is None:
            os.kill(process.pid, signal.SIGKILL)
    rows = _lines(out)
    assert [(r["event"], r["uri"], r["exit_code"], r["success"]) for r in rows] == [
        ("body_put", "ccnx:/x/r1", 0, True)
    ]
