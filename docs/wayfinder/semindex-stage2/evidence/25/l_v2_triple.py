#!/usr/bin/env python3
"""L_v2's repeat triple on seed 71's k 72 row, read out twice in a process of its own.

    cd $ROOT && env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$ROOT/repo/src \
        ./.venv/bin/python -B repo/docs/wayfinder/semindex-stage2/evidence/25/l_v2_triple.py \
        $ROOT --adapter ADAPTER_DIR > l_v2_triple.txt

The tuning of L_v2 archived no triple in ../23/tune.txt's form, so lserver.py's start-up
check and lpredict.py's reference read-out need one to hold their own read-out to.  This
is that number: ../23/decider.py's `readout`, batch 1, on the same row and with the same
prompt lserver.py renders, read twice and refused unless the two passes are equal.
What it shows is that the read-out repeats across processes.  That the adapter is the one
evidence/26 scored rests on the two adapter digests, printed here and pinned in lserver.py.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.pycache_prefix = os.devnull

HERE = os.path.dirname(os.path.abspath(__file__))
_EV23 = os.path.join(os.path.dirname(HERE), "23")
if _EV23 not in sys.path:
    sys.path.insert(0, _EV23)
import prefill as P    # noqa: E402  first: thread caps, offline HF, ROOT, sys.path
import decider as D    # noqa: E402

import gzip            # noqa: E402
import json            # noqa: E402


def main():
    adapter = sys.argv[sys.argv.index("--adapter") + 1]
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        print("%s sha256 %s" % (name, D.sha_of(os.path.join(adapter, name))))
    with gzip.open(P.LABELS, "rt") as fh:
        row = next(r for r in map(json.loads, fh) if int(r["seed"]) == 71 and int(r["k"]) == 72)
    import torch
    tok = D.load_tokenizer()
    model = D.attach_adapter(D.load_base(), adapter, "l_v2_triple")
    text = D.text_of(row["state"], row["resolved"], row["history"], row["ts_ms"],
                     row["neighbor"], "l_v2_triple repeat row")
    prompt = P.chat_text(tok, text)
    cand_ids = torch.tensor(D.candidate_ids(tok, prompt), device=D.DEV)
    first = D.readout(model, tok, cand_ids, prompt)
    second = D.readout(model, tok, cand_ids, prompt)
    D.check_repeat(first, second, D.pick(first)[0], D.pick(second)[0], "l_v2_triple")
    print("prompt tokens %d, two passes equal" % len(P.ids_of(tok, prompt)))
    print("triple L_v2 seed 71 k 72 %s" % json.dumps(list(first)))


if __name__ == "__main__":
    main()
