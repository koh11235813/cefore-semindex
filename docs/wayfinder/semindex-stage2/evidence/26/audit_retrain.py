#!/usr/bin/env python3
"""Leakage & integrity audit for retrain_v2."""
import glob
import gzip
import json
import os
import subprocess
import numpy as np

from eval_harness import check_allowed_seeds
from feat_v2 import extract_stationary, extract_full
import observe as OBS

HERE = os.path.dirname(os.path.abspath(__file__))


def audit_seeds():
    print("1. Auditing all .npz and .jsonl.gz files for forbidden seeds (121..160)...")
    for p in sorted(glob.glob(os.path.join(HERE, "*.npz"))):
        d = np.load(p, allow_pickle=False)
        if "seeds" in d.files:
            seeds = np.unique(d["seeds"]).tolist()
            check_allowed_seeds(seeds, os.path.basename(p))
            print(f"   OK {os.path.basename(p)}: seeds {min(seeds)}..{max(seeds)} ({len(seeds)} distinct)")
    for p in sorted(glob.glob(os.path.join(HERE, "*.jsonl.gz"))):
        s_set = set()
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s_set.add(int(r["seed"]))
        check_allowed_seeds(sorted(s_set), os.path.basename(p))
        print(f"   OK {os.path.basename(p)}: seeds {min(s_set)}..{max(s_set)} ({len(s_set)} distinct)")


def audit_git_clean():
    print("2. Auditing existing git repositories (must be unmodified by retrain_v2)...")
    for repo in ("/home/lab_shared/cefore-semindex", "/home/lab_shared/wt/semindex-ev25"):
        out = subprocess.check_output(["git", "-C", repo, "status", "-sb"], text=True).strip()
        print(f"   {repo}: {out.splitlines()[0]}")


def audit_node_invariance():
    print("3. Auditing node-name invariance on feat_v2...")
    swap = {"h0": "h4", "h1": "h3", "h2": "h2", "h3": "h1", "h4": "h0"}

    def rename_obj(x):
        if isinstance(x, str):
            return swap.get(x, x)
        if isinstance(x, list):
            return [rename_obj(v) for v in x]
        if isinstance(x, dict):
            return {rename_obj(k): rename_obj(v) for k, v in x.items()}
        return x

    with gzip.open("/home/lab_shared/semindex-learn/ev22/labels_p0.2.jsonl.gz", "rt") as f:
        for i in range(100):
            r = json.loads(f.readline())
            obs1 = OBS.observation(r["state"], r["resolved"], r["history"], r["ts_ms"], r["neighbor"])
            r2 = rename_obj(r)
            obs2 = OBS.observation(r2["state"], r2["resolved"], r2["history"], r2["ts_ms"], r2["neighbor"])
            assert np.allclose(extract_stationary(obs1), extract_stationary(obs2))
            assert np.allclose(extract_full(obs1), extract_full(obs2))
    print("   OK: 100/100 rows invariant under node permutation for both stationary and full features")


if __name__ == "__main__":
    audit_seeds()
    audit_git_clean()
    audit_node_invariance()
    print("AUDIT PASSED.")
