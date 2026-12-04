#!/usr/bin/env python3
"""Identity check for headroom2.py's splice arithmetic (not part of the production CLI,
which refuses seeds outside dev 71-80 -- this script calls the internals directly on a
TRAINING seed, 1-70, so it can set `HEADROOM2_SELF_DONOR=1` and donor == seed, making the
whole blind swap a no-op re-anchoring of a seed's own schedule onto its own clock).

If `apply_blind_swap`'s arithmetic is exact, a --blind run with donor forced to the SAME
seed must score IDENTICALLY to the plain (non-blind) run of that seed: every "future"
event it splices in is that seed's own, re-anchored onto its own t0, i.e. the identity
map plus a superfluous rebuild of `engine.heap`/`engine.timeline`.

Usage: HEADROOM2_SELF_DONOR=1 python3 -B headroom2_proof_identity.py [seed] [stream]
(this script sets the env var itself; HEADROOM2_SELF_DONOR is read for emphasis only)
"""
import os
import sys

os.environ["HEADROOM2_SELF_DONOR"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.normpath(os.path.join(HERE, "..", "common"))
sys.path.insert(0, COMMON)
import headroom2 as H2  # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 5
stream = int(sys.argv[2]) if len(sys.argv) > 2 else 0
assert H2.DONOR_LO <= seed <= H2.DONOR_HI, "identity check needs a training seed (1-70)"

H2.DEV = [seed]  # bypass the dev-seed-only guard in run_one; this is a local-only script


def run(blind):
    return H2.run_one((seed, stream, 4, blind))


plain = run(False)
blind = run(True)
print("plain:", plain["score_ms"], "n_short/mid/long:",
      plain["n_short"], plain["n_mid"], plain["n_long"])
print("blind (self-donor):", blind["score_ms"], "n_short/mid/long:",
      blind["n_short"], blind["n_mid"], blind["n_long"])
assert plain["score_ms"] == blind["score_ms"], (plain["score_ms"], blind["score_ms"])
assert plain["n_short"] == blind["n_short"]
assert plain["n_mid"] == blind["n_mid"]
assert plain["n_long"] == blind["n_long"]
print("IDENTITY OK: self-donor blind reproduces the plain LA_F_J4 score exactly.")
