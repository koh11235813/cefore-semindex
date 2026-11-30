#!/usr/bin/env python3
"""Pure-NumPy inference decider for M-v2 (single MLP or ensemble).

Contract:
- Reads ONLY observe.observation(state, resolved, history, now, neighbor).
- Send-time: returns pair's stored interval (ARMS[1]=6.0 before first resolution), no model call.
- Resolution-time: extracts feat_v2 vector, normalizes, runs pure-numpy MLP(s), picks argmin/argmax.
"""
import numpy as np
from eval_harness import ARMS
from feat_v2 import extract
import observe as OBS


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layernorm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def forward_mlp_single(x, weights, prefix=""):
    """Run one MLP in pure numpy. Supports Linear + optional LayerNorm + SiLU."""
    h = x
    idx = 0
    while f"{prefix}W{idx}" in weights:
        W = weights[f"{prefix}W{idx}"]
        b = weights[f"{prefix}b{idx}"]
        h = h @ W.T + b
        if f"{prefix}ln_g{idx}" in weights:
            h = _layernorm(h, weights[f"{prefix}ln_g{idx}"], weights[f"{prefix}ln_b{idx}"])
            h = _silu(h)
        elif f"{prefix}W{idx + 1}" in weights:
            h = _silu(h)
        idx += 1
    return h


class Mv2Decider:
    """Port-compatible decider backed by .npz weights (single or ensemble)."""

    def __init__(self, weights_dict):
        self.weights = weights_dict
        self.mode = str(weights_dict["mode"].item()) if hasattr(weights_dict["mode"], "item") else str(weights_dict["mode"])
        self.mu = weights_dict["mu"].astype(np.float32)
        self.sigma = weights_dict["sigma"].astype(np.float32)
        self.n_models = int(weights_dict["n_models"].item()) if "n_models" in weights_dict else 1
        self.mem = {}
        self.reads = 0
        self.sends = 0
        self.ties = 0
        self.arms = {a: 0 for a in ARMS}

    @classmethod
    def from_npz(cls, path):
        data = np.load(path, allow_pickle=False)
        return cls({k: data[k] for k in data.files})

    def predict_logits(self, x_raw):
        x = (x_raw - self.mu) / self.sigma
        if self.n_models == 1 and "W0" in self.weights:
            return forward_mlp_single(x, self.weights, prefix="")
        logits = np.zeros(3, dtype=np.float32)
        for m in range(self.n_models):
            logits += forward_mlp_single(x, self.weights, prefix=f"m{m}_")
        return logits / float(self.n_models)

    def __call__(self, obs):
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            self.sends += 1
            return self.mem.get(pair, ARMS[1])
        self.reads += 1
        record = OBS.observation(obs["state"], obs["resolved"], obs["history"],
                                 w["ts_ms"], w["neighbor"])
        x_raw = extract(record, mode=self.mode)
        logits = self.predict_logits(x_raw)
        mx = float(np.max(logits))
        best_idx = 0
        max_cnt = 0
        for i in range(3):
            if float(logits[i]) == mx:
                max_cnt += 1
        for i in range(3):
            if float(logits[i]) == mx:
                best_idx = i
                break
        if max_cnt > 1:
            self.ties += 1
        arm = ARMS[best_idx]
        self.arms[arm] += 1
        self.mem[pair] = arm
        return arm


def make_mv2_factory(npz_path):
    """Return a picklable factory callable for multiprocessing eval_harness."""
    data = np.load(npz_path, allow_pickle=False)
    w = {k: data[k] for k in data.files}
    return _Mv2Factory(w)


class _Mv2Factory:
    def __init__(self, weights):
        self.weights = weights

    def __call__(self):
        return Mv2Decider(self.weights)
