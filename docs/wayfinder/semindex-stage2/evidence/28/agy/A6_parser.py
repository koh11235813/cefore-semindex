#!/usr/bin/env python3
"""Pure-text parser: state_text (str) -> fixed 261-dim float32 vector.

Reads ONLY what `state_text` says (no engine state, no observe, no feat_v2, no costs/seed/stream/k).
Provides `verify_roundtrip(state_text)` to prove 100% lossless parsing of every non-legend line.
"""
from __future__ import annotations

import re
import numpy as np

MAX_ORIGINS = 8
MAX_PEERS = 4
MAX_EXCHANGES = 8
FEATURE_DIM = 261  # 7 (res) + 8 (scalars) + 5 (counts) + 8*20 (origins) + 1 (ex_cnt) + 8*10 (exchanges)

_RE_RES = re.compile(
    r"^just resolved: the poll sent (-?\d+\.\d) s ago was (answered|timed_out), "
    r"reply (unknown|with content|empty)$"
)
_RE_SCALARS = re.compile(
    r"^in flight (\d+), consecutive poll timeouts (\d+), "
    r"previous poll (none yet|answered|timed_out|pending), "
    r"last fetch timeout (none|-?\d+\.\d s ago)$"
)
_RE_COUNTS = re.compile(
    r"^origins (\d+)( \(more left out\))?, peers (\d+), "
    r"this decision polls (p\d+|a peer none of these origins names)$"
)
_RE_ORIGIN = re.compile(
    r"^  o(\d+) held (\d+) missing (\d+) \| (.+?)(?: \(\+(\d+) more\))?$"
)
_RE_ADV = re.compile(r"^p(\d+) held (\d+) told (\d+)$")
_RE_EX_HDR = re.compile(
    r"^last (\d+) exchanges, newest first: age, outcome, reply, decided, waited$"
)
_RE_EX = re.compile(
    r"^  (-?\d+\.\d) s ago (answered|timed_out) (-|content|empty) "
    r"(\d+\.\d{3}) s waited (\d+\.\d{3}) s( \(clamped\))?$"
)

_RES_TRIGGERS = ("answered", "timed_out")
_RES_EMPTIES = ("unknown", "with content", "empty")
_STATUSES = ("none yet", "answered", "timed_out", "pending")
_EX_REPLIES = ("-", "content", "empty")


def _strip_legend(lines: list[str]) -> list[str]:
    if lines and lines[-1].startswith("o1.. and p1.. are positions"):
        return lines[:-1]
    return lines


def parse_state_text(state_text: str) -> np.ndarray:
    """Parse `state_text` alone into a fixed 261-dim float32 vector."""
    lines = _strip_legend(state_text.splitlines())
    if not lines:
        raise ValueError("Empty state_text")

    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    idx = 0
    pos = 0

    # 1. Resolution (7 dims)
    head = lines[pos]
    pos += 1
    if head == "state poll reschedule":
        m = _RE_RES.match(lines[pos])
        if not m:
            raise ValueError(f"Bad resolution line: {lines[pos]!r}")
        pos += 1
        vec[idx] = 1.0
        vec[idx + 1] = float(m.group(1))
        vec[idx + 2 + _RES_TRIGGERS.index(m.group(2))] = 1.0
        vec[idx + 4 + _RES_EMPTIES.index(m.group(3))] = 1.0
    elif head == "state poll":
        pass
    else:
        raise ValueError(f"Unexpected header line: {head!r}")
    idx += 7

    # 2. Pair scalars (8 dims)
    m = _RE_SCALARS.match(lines[pos])
    if not m:
        raise ValueError(f"Bad scalars line: {lines[pos]!r}")
    pos += 1
    vec[idx] = float(m.group(1))
    vec[idx + 1] = float(m.group(2))
    vec[idx + 2 + _STATUSES.index(m.group(3))] = 1.0
    ft_str = m.group(4)
    if ft_str != "none":
        vec[idx + 6] = 1.0
        vec[idx + 7] = float(ft_str[:-6])  # strip " s ago"
    idx += 8

    # 3. Counts & polled peer (5 dims)
    m = _RE_COUNTS.match(lines[pos])
    if not m:
        raise ValueError(f"Bad counts line: {lines[pos]!r}")
    pos += 1
    n_origins = int(m.group(1))
    if n_origins > MAX_ORIGINS:
        raise ValueError(f"origins_shown {n_origins} > {MAX_ORIGINS}")
    vec[idx] = float(n_origins)
    vec[idx + 1] = 1.0 if m.group(2) is not None else 0.0
    vec[idx + 2] = float(m.group(3))
    pp_str = m.group(4)
    if pp_str.startswith("p"):
        vec[idx + 3] = 1.0
        vec[idx + 4] = float(pp_str[1:])
    idx += 5

    # 4. Origins table (8 * 20 = 160 dims)
    for o_i in range(MAX_ORIGINS):
        if o_i < n_origins:
            m = _RE_ORIGIN.match(lines[pos])
            if not m or int(m.group(1)) != o_i + 1:
                raise ValueError(f"Bad origin line at {o_i}: {lines[pos]!r}")
            pos += 1
            vec[idx] = 1.0
            vec[idx + 1] = float(m.group(2))
            vec[idx + 2] = float(m.group(3))
            vec[idx + 3] = float(m.group(5)) if m.group(5) is not None else 0.0
            told_str = m.group(4)
            advs = [] if told_str == "no peer told it" else told_str.split("; ")
            if len(advs) > MAX_PEERS:
                raise ValueError(f"advertisers {len(advs)} > {MAX_PEERS}")
            for p_j in range(MAX_PEERS):
                p_off = idx + 4 + p_j * 4
                if p_j < len(advs):
                    ma = _RE_ADV.match(advs[p_j])
                    if not ma:
                        raise ValueError(f"Bad advertiser token: {advs[p_j]!r}")
                    vec[p_off] = 1.0
                    vec[p_off + 1] = float(ma.group(1))
                    vec[p_off + 2] = float(ma.group(2))
                    vec[p_off + 3] = float(ma.group(3))
        idx += 20

    # 5. Exchanges count (1 dim)
    m = _RE_EX_HDR.match(lines[pos])
    if not m:
        raise ValueError(f"Bad exchanges header: {lines[pos]!r}")
    pos += 1
    n_ex = int(m.group(1))
    if n_ex > MAX_EXCHANGES:
        raise ValueError(f"exchanges {n_ex} > {MAX_EXCHANGES}")
    vec[idx] = float(n_ex)
    idx += 1

    # 6. Exchanges table (8 * 10 = 80 dims)
    for x_i in range(MAX_EXCHANGES):
        if x_i < n_ex:
            m = _RE_EX.match(lines[pos])
            if not m:
                raise ValueError(f"Bad exchange line at {x_i}: {lines[pos]!r}")
            pos += 1
            vec[idx] = 1.0
            vec[idx + 1] = float(m.group(1))
            vec[idx + 2 + _RES_TRIGGERS.index(m.group(2))] = 1.0
            vec[idx + 4 + _EX_REPLIES.index(m.group(3))] = 1.0
            vec[idx + 7] = float(m.group(4))
            vec[idx + 8] = float(m.group(5))
            vec[idx + 9] = 1.0 if m.group(6) is not None else 0.0
        idx += 10

    if pos != len(lines):
        raise ValueError(f"Unparsed trailing lines starting at {pos}: {lines[pos:]!r}")
    assert idx == FEATURE_DIM
    return vec


def render_from_vector(vec: np.ndarray) -> str:
    """Reconstruct the non-legend `state_text` body from a 261-dim vector (for lossless round-trip verification)."""
    lines = []
    idx = 0

    # 1. Resolution
    if vec[idx] > 0.5:
        lines.append("state poll reschedule")
        trig = _RES_TRIGGERS[int(np.argmax(vec[idx + 2 : idx + 4]))]
        emp = _RES_EMPTIES[int(np.argmax(vec[idx + 4 : idx + 7]))]
        lines.append(f"just resolved: the poll sent {vec[idx + 1]:.1f} s ago was {trig}, reply {emp}")
    else:
        lines.append("state poll")
    idx += 7

    # 2. Scalars
    st = _STATUSES[int(np.argmax(vec[idx + 2 : idx + 6]))]
    ft = f"{vec[idx + 7]:.1f} s ago" if vec[idx + 6] > 0.5 else "none"
    lines.append(
        f"in flight {int(round(vec[idx]))}, consecutive poll timeouts {int(round(vec[idx + 1]))}, "
        f"previous poll {st}, last fetch timeout {ft}"
    )
    idx += 8

    # 3. Counts
    n_origins = int(round(vec[idx]))
    omitted = " (more left out)" if vec[idx + 1] > 0.5 else ""
    pp = f"p{int(round(vec[idx + 4]))}" if vec[idx + 3] > 0.5 else "a peer none of these origins names"
    lines.append(f"origins {n_origins}{omitted}, peers {int(round(vec[idx + 2]))}, this decision polls {pp}")
    idx += 5

    # 4. Origins
    for o_i in range(MAX_ORIGINS):
        if vec[idx] > 0.5:
            advs = []
            for p_j in range(MAX_PEERS):
                p_off = idx + 4 + p_j * 4
                if vec[p_off] > 0.5:
                    advs.append(
                        f"p{int(round(vec[p_off + 1]))} held {int(round(vec[p_off + 2]))} "
                        f"told {int(round(vec[p_off + 3]))}"
                    )
            told_s = "; ".join(advs) if advs else "no peer told it"
            om_p = int(round(vec[idx + 3]))
            more_s = f" (+{om_p} more)" if om_p > 0 else ""
            lines.append(f"  o{o_i + 1} held {int(round(vec[idx + 1]))} missing {int(round(vec[idx + 2]))} | {told_s}{more_s}")
        idx += 20

    # 5. Exchanges
    n_ex = int(round(vec[idx]))
    idx += 1
    lines.append(f"last {n_ex} exchanges, newest first: age, outcome, reply, decided, waited")
    for _ in range(MAX_EXCHANGES):
        if vec[idx] > 0.5:
            trig = _RES_TRIGGERS[int(np.argmax(vec[idx + 2 : idx + 4]))]
            rep = _EX_REPLIES[int(np.argmax(vec[idx + 4 : idx + 7]))]
            cl = " (clamped)" if vec[idx + 9] > 0.5 else ""
            lines.append(
                f"  {vec[idx + 1]:.1f} s ago {trig} {rep} "
                f"{vec[idx + 7]:.3f} s waited {vec[idx + 8]:.3f} s{cl}"
            )
        idx += 10

    return "\n".join(lines)


def verify_roundtrip(state_text: str) -> np.ndarray:
    """Parse `state_text` and assert character-for-character lossless round-trip on the body."""
    vec = parse_state_text(state_text)
    expected_body = "\n".join(_strip_legend(state_text.splitlines()))
    reconstructed = render_from_vector(vec)
    if reconstructed != expected_body:
        raise ValueError(f"Round-trip mismatch:\nEXPECTED:\n{expected_body}\nGOT:\n{reconstructed}")
    return vec
