"""Root check of share_watch.sh on two namespaces joined by one 100 kbit/s port; needs tc, ip, nsenter.

Fills the port with 8 KB index replies whose payload names a body, sends 600-byte bodies beside
them, and prints how long the bodies took and how many bytes each class sent, per mode.
"""

import os
import socket
import struct
import subprocess
import tempfile
import threading
import time

SO_SNDBUFFORCE = 32  # not in the socket module
HERE = os.path.dirname(os.path.abspath(__file__))


def sh(c, **k):
    return subprocess.run(
        c, shell=True, check=True, capture_output=True, text=True, **k
    ).stdout


def packet(segments, payload, opt=0):
    """A CCNx Object as cefnetd lays it out: 8-byte fixed header, `opt` optional bytes, message, name."""
    name = b"".join(struct.pack("!HH", 1, len(s)) + s for s in segments)
    msg = (
        struct.pack("!HH", 0, len(name))
        + name
        + struct.pack("!HH", 1, len(payload))
        + payload
    )
    msg = struct.pack("!HH", 2, len(msg)) + msg
    return (
        struct.pack("!BBHBBBB", 1, 1, 8 + opt + len(msg), 32, 0, 0, 8 + opt)
        + b"\0" * opt
        + msg
    )


def netns(pid):
    """Move this thread into the network namespace of `pid`."""
    fd = os.open(f"/proc/{pid}/ns/net", os.O_RDONLY)
    os.setns(fd, 0)
    os.close(fd)


def trial(mode):
    hosts = [
        subprocess.Popen(
            [
                "unshare",
                "-n",
                "bash",
                "-c",
                f"exec -a x sleep 60 & exec -a bash bash -c 'read' mininet:h{i}",
            ],
            stdin=subprocess.PIPE,
        )
        for i in (0, 1)
    ]
    time.sleep(0.5)
    a, b = (h.pid for h in hosts)
    log = tempfile.mktemp()
    try:
        sh(f"ip link add h0-eth0 netns {a} type veth peer name h1-eth0 netns {b}")
        for i, p in enumerate((a, b)):
            sh(
                f"nsenter -t {p} -n sh -c 'ip addr add 10.9.0.{i + 1}/24 dev h{i}-eth0; ip link set h{i}-eth0 up'"
            )
        watch = subprocess.Popen(
            [
                "bash",
                f"{HERE}/share_watch.sh",
                log,
                str(os.getpid()),
                mode,
                "100",
                "20",
                "1000",
                "0.3",
            ]
        )
        sh(f"nsenter -t {a} -n tc qdisc add dev h0-eth0 root handle 5:0 htb default 1")
        sh(
            f"nsenter -t {a} -n tc class add dev h0-eth0 parent 5:0 classid 5:1 htb rate 100kbit burst 15k"
        )
        time.sleep(1.5)
        got, sent, stop = {}, {}, time.time() + 25
        nbytes = [0]

        def receive():
            netns(b)
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("10.9.0.2", 9896))
            s.settimeout(1)
            while time.time() < stop:
                try:
                    d = s.recv(65535)
                except TimeoutError:
                    continue
                nbytes[0] += len(d)
                if d.endswith(b"BODY"):
                    got[d[-8:-4]] = time.time()

        def send():
            netns(a)
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            # Cefore's sysctl file gives cefnetd's sockets this much; the default would block here.
            s.setsockopt(socket.SOL_SOCKET, SO_SNDBUFFORCE, 33554432)
            s.connect(("10.9.0.2", 9896))
            index = packet(
                [b"semidx", b"g", b"h0", b"ix"], b"ccnx:/content/h0/r5 " * 400
            )
            n = 0
            while time.time() < stop:  # one blocking socket for both, as in cefnetd
                s.send(index)
                if n % 5 == 0:
                    key = b"%04d" % (n // 5)
                    sent[key] = time.time()
                    s.send(
                        packet(
                            [b"content", b"h0", b"r5"],
                            b"x" * 512 + key + b"BODY",
                            opt=(n % 2) * 6,
                        )
                    )
                n += 1
                time.sleep(0.2)

        ts = [threading.Thread(target=f) for f in (receive, send)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        watch.kill()
        watch.wait()
        due = [k for k in sent if sent[k] < stop - 12]
        waits = sorted(got[k] - sent[k] for k in due if k in got)
        rows = [line.split("\t") for line in open(log).read().splitlines()]
        last = {r[4]: r[5:] for r in rows if r[1] == "tc" and r[2] == "h0"}
        print(
            mode,
            f"bodies {len(waits)}/{len(due)}",
            "median wait %.2f s" % (waits[len(waits) // 2] if waits else -1),
            f"goodput {nbytes[0] * 8 / 25 / 1000:.0f} kbit/s",
            "applied",
            sum(r[1] == "applied" for r in rows),
            "classes",
            last,
        )
        return (
            len(waits),
            len(due),
            waits[len(waits) // 2] if waits else None,
            last,
            len(got),
            nbytes[0],
        )
    finally:
        for h in hosts:
            h.kill()
        subprocess.run(["pkill", "-P", ",".join(str(h.pid) for h in hosts)])


if __name__ == "__main__":
    none, share, equal = (trial(m) for m in ("none", "share", "equal"))
    assert share[0] == share[1] and share[2] < 0.5, (
        "a body still waits or is lost with its own share"
    )
    assert equal[0] == equal[1] and equal[2] < 1, (
        "a body still waits or is lost with an equal-priority share"
    )
    assert 600 * share[1] < int(share[3]["5:10"][0]) < 700 * len(range(0, 130, 5)), (
        "index bytes in the body class"
    )
    assert int(share[3]["5:1"][0]) < 100_000 / 8 * 28 + 15_000, (
        "the port ran above its rate"
    )
    assert none[2] is None or none[2] > 2, "the body did not wait without a share"
    print("ok")
