"""Loads M_v2_full (evidence/26's ensemble of five small neural nets) as a poll decider for the live engine.

`build` is the factory the loader calls. It checks that the exact bytes of
every file the imports below loaded, and of the weight file passed in, are
the ones evidence/26 scored and ticket 13 recorded, then constructs the
decider and hands back an object with the three methods the engine calls.
M answers every resolution synchronously, so no delaying wrapper is needed
for it; one is still available, through `fakes.wrap`, for a run that wants
to exercise the deferred path with M's own answers rather than a constant.

The decider class is evidence/26's `m_v2_decider.Mv2Decider`, run from its
committed bytes unchanged: predict.py's s12m stage uses the same class
through `load`, so the node and the prediction run one piece of code.
"""
import sys
import os
# 2026-11-27: node processes run as root and are started with only PYTHONPATH in
# their environment (no PYTHONDONTWRITEBYTECODE), so without this flag root would
# leave __pycache__ directories in a checkout its own owner cannot delete.
sys.dont_write_bytecode = True

# The 800 scored rows and the 1,735 live-seam decisions were all computed with one
# BLAS thread. A thread count only takes effect if it is set before numpy is first
# imported, so a process that already holds numpy is refused rather than silently
# run under a thread count that was never compared.
if "numpy" in sys.modules:
    raise RuntimeError("mdecider: numpy was imported before mdecider; its BLAS thread "
                       "count can no longer be pinned to 1")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.dirname(HERE)
# The checkout root: evidence/25 -> evidence -> semindex-stage2 -> wayfinder -> docs -> root.
ROOT = os.path.normpath(os.path.join(HERE, *[os.pardir] * 5))
MODEL_REL = "26/m_r1_full_128.npz"

for _d in ("22", "26"):
    _p = os.path.join(EVID, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

_IMPORT_T0 = time.perf_counter()
import port  # noqa: E402

# evidence/26's two files import `eval_harness` for two names only: REPO_ROOT, where
# feat_v2 looks for evidence/24/features.py, and ARMS. The real eval_harness resolves
# REPO_ROOT from a fixed list that starts at /home/lab_shared/wt/semindex-ev25, so in
# any other checkout it would load another tree's features.py, and it imports the
# replay's whole scoring stack on top. A module holding just those two names, with
# REPO_ROOT set to this checkout, keeps the two committed files byte-identical to what
# was scored while every byte they read comes from this checkout. A real eval_harness
# loaded earlier is left in place, and _check_pins refuses to build on it, wherever it
# was loaded from.
_shim = types.ModuleType("eval_harness")
_shim.REPO_ROOT = ROOT
_shim.ARMS = tuple(port.ARMS)
sys.modules.setdefault("eval_harness", _shim)

import m_v2_decider  # noqa: E402
import feat_v2  # noqa: E402
# feat_v2 imports evidence/24/features.py lazily, on the first extraction; it is
# pulled in here so the pin check below sees it, and so it is never resolved through
# feat_v2's hard-coded fallback path on another machine.
_F24 = feat_v2._get_f24()
IMPORT_S = time.perf_counter() - _IMPORT_T0

# Measured by scanning sys.modules for a __file__ under EVID right after the
# imports above, in this checkout, on this date. If the import chain ever
# changes, this table and the measurement disagree and _check_pins below is
# what notices: a pinned entry that is no longer loaded is refused as stale,
# and a newly loaded file with no entry is refused as unpinned.
PINS = {
    # Hash-equal on this machine and on the GPU machine (evidence/26
    # inventory_local.txt and inventory_hpc.txt); the 800 rows of
    # eval_m_v2_full.csv were reproduced from these bytes (verify/resim.log).
    "26/m_v2_decider.py": "9c57887ac927fafb5875ade7b4c20191ba8889a87d9633cef550a484da0ba4d8",
    "26/feat_v2.py": "bdc317f0f175977e97b4a6b5d6543f29e628292bc6d9a1417de59a6d089451c0",
    MODEL_REL: "2f9323ae997b46ecb4d2585eedc7f56f810ab345f5827db991d68b6e18df683d",
    # The files the scored decider read through feat_v2, observe and port; the
    # same digests the earlier linear decider's scoring recorded.
    "24/features.py": "437e840b04d10d6e58ff28513f994cb85c63c135bc0baee2b230592b30e7b80e",
    "22/observe.py": "9a5808bb40ddfd0f827fa04ff3aa7ad3c2c9c69243104b9651bb7e4da90056c2",
    "22/port.py": "5f74617a04b43d71f2a29153e26251e357cd44436925ecb9fa6b596fc53cca07",
    "22/score.py": "24743e3547ed877cec0a35c8925f12f20c2ed6941d4d805268701fbd0e0f3e49",
    "24/charges.py": "39c9b8669488b5e848e49e97781988f285245ecbe728b1526f70a5e41e8c0c40",
    "13/replay.py": "f689d3a82fb3740f2aedf4a6b523329c971de05b4947f103f2c0bb882b58f49d",
    # No scoring run recorded a digest for these: port and features load them
    # all the same, so what this part of the table enforces is only that every
    # run of this comparison loads the same bytes as every other run.
    "13/trickle.py": "df86f490433b61f7a6529da20b408e47b947a3a5e02cf0079d6d1c9915b647eb",
    "14/after.py": "27325358afb2ed0c1fe171174953f7d17df306efc7ff7c2a628084253f28236f",
    "14/workload.py": "71f6ad01f9a8cafa6ae7a90702fb837b4461e1e2856c92c14f10dd7d9c5c466e",
    "15/onoff.py": "8daa6322fd68d514800eb348e3e03ff5410c6c1b0e28bbb6dc8a654aa60ddc6d",
    "18/bound.py": "564b2cd6cc7fe4fab5dc9e82cf6881d841bf5b784ef261c9cde7371532d739bf",
}


def _sha256_file(path):
    """Return the sha256 hex digest of the file at `path`, read fresh off disk."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _check_pins(model):
    """Refuse to run on anything but the exact bytes evidence/26 scored.

    Seven separate failures, each a different way the checkout could have
    drifted from what the table above describes: `model` is not the pinned
    weight file, features.py came from outside this checkout, eval_harness is
    not this file's stand-in, a file was
    loaded that the table does not know about, a pinned file has a bytecode
    cache that may have run in its place, a pinned file's bytes changed, or a
    pinned `.py` entry names a file the imports no longer load at all.
    """
    want_model = os.path.join(EVID, MODEL_REL)
    if os.path.realpath(model) != os.path.realpath(want_model):
        raise RuntimeError("mdecider: model %s is not %s" % (model, want_model))
    if os.path.realpath(_F24.__file__) != os.path.realpath(os.path.join(EVID, "24", "features.py")):
        raise RuntimeError("mdecider: features.py loaded from %s" % _F24.__file__)
    # The scan below sees only files under EVID, so an eval_harness imported earlier from
    # anywhere else would hand m_v2_decider its ARMS unseen.
    if sys.modules.get("eval_harness") is not _shim:
        raise RuntimeError("mdecider: eval_harness is %r, not this file's stand-in"
                           % sys.modules.get("eval_harness"))

    loaded = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f is None:
            continue
        rf = os.path.realpath(f)
        if rf.startswith(os.path.realpath(EVID) + os.sep) and \
                not rf.startswith(os.path.realpath(HERE) + os.sep):
            loaded[os.path.relpath(rf, os.path.realpath(EVID))] = rf

    for rel in loaded:
        if rel not in PINS:
            raise RuntimeError("mdecider: unpinned file loaded: %s" % rel)

    # 2026-11-27: the pins are over source bytes, and Python runs a bytecode cache in a
    # source file's place whenever one exists whose header matches the source's time
    # and size. So a pinned file that HAS a cache is refused: what ran may not be what
    # was hashed.
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f is None or os.path.relpath(os.path.realpath(f), os.path.realpath(EVID)) not in loaded:
            continue
        cached = getattr(mod, "__cached__", None)
        if cached and os.path.exists(cached):
            raise RuntimeError("mdecider: a bytecode cache exists for a pinned file: %s" % cached)

    for rel, expected in PINS.items():
        path = model if rel == MODEL_REL else os.path.join(EVID, rel)
        actual = _sha256_file(path)
        if actual != expected:
            raise RuntimeError("mdecider: %s expected sha256 %s, got %s" % (rel, expected, actual))

    for rel in PINS:
        if rel.endswith(".py") and rel not in loaded:
            raise RuntimeError("mdecider: pinned file %s was not loaded; the table is stale" % rel)


def load(model):
    """The weights of `model` as the dict `Mv2Decider` takes, after the pin check.

    One dict serves any number of deciders: `Mv2Decider` only reads it, and each
    instance keeps its own per-pair memory and counters.
    """
    _check_pins(model)
    import numpy as np
    with np.load(model, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


class MDecider:
    """Adapts `Mv2Decider` (a callable) to the engine's `decide`/`collect`/`close` protocol.

    M answers synchronously, so collect() never has anything to return and
    close() has no state to release.
    """

    def __init__(self, m):
        """Wrap the constructed `Mv2Decider` instance `m`."""
        self._m = m

    def decide(self, obs):
        """Answer `obs` by calling M directly; M itself is synchronous."""
        return self._m(obs)

    def collect(self):
        """M never defers, so there is never anything to release."""
        return []

    def close(self):
        """Nothing to flush or close."""
        pass


def build(node, model, record_dir=None, delay_s=None):
    """Factory for the loader's `factory` key: build M, pinned, and wrap it if asked.

    `record_dir` and `delay_s` are both optional, and importing `fakes` is
    deferred to this call and skipped entirely when neither is given, so a
    plain run never pays for or depends on that module.
    """
    build_t0 = time.perf_counter()
    inner = MDecider(m_v2_decider.Mv2Decider(load(model)))
    build_s = time.perf_counter() - build_t0
    if record_dir is None and delay_s is None:
        return inner
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import fakes
    return fakes.wrap(inner, node=node, record_dir=record_dir, delay_s=delay_s,
                      meta={"inner": "mdecider", "model": model, "import_s": IMPORT_S,
                            "build_s": build_s, "pins": len(PINS)})
