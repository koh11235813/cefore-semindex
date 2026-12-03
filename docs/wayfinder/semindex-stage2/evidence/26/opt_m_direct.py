#!/usr/bin/env python3
"""Direct episode-score optimization (Antithetic Evolution Strategies) on port.sim (seeds 1..70 ONLY).

Warm-starts from a trained single MLP .npz and directly minimizes multi-pair replay score
on mini-batches of seeds 1..70, validating on seeds 71..80 (40 streams).
"""
import argparse
import multiprocessing as mp
import os
import statistics
import time
import numpy as np

for _name, _value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
                      ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(_name, _value)

from eval_harness import ARMS, check_allowed_seeds, evaluate_decider, LBL, PORT, R, SCORE, summarize_rows  # noqa: E402
from m_v2_decider import Mv2Decider  # noqa: E402


def flatten_params(weights_dict):
    """Extract trainable linear/ln arrays into a flat float64 vector + metadata."""
    keys = []
    shapes = []
    parts = []
    idx = 0
    while f"W{idx}" in weights_dict:
        for k in (f"W{idx}", f"b{idx}", f"ln_g{idx}", f"ln_b{idx}"):
            if k in weights_dict:
                arr = weights_dict[k].astype(np.float64)
                keys.append(k)
                shapes.append(arr.shape)
                parts.append(arr.ravel())
        idx += 1
    return np.concatenate(parts), keys, shapes


def unflatten_to_dict(theta, base_dict, keys, shapes):
    out = dict(base_dict)
    pos = 0
    for k, shp in zip(keys, shapes):
        sz = int(np.prod(shp))
        out[k] = theta[pos:pos + sz].reshape(shp).astype(np.float32)
        pos += sz
    return out


_G_BASE = None
_G_KEYS = None
_G_SHAPES = None
_G_RUN_CACHE = {}


def _es_init(base_dict, keys, shapes):
    global _G_BASE, _G_KEYS, _G_SHAPES, _G_RUN_CACHE
    _G_BASE = base_dict
    _G_KEYS = keys
    _G_SHAPES = shapes
    _G_RUN_CACHE = {}


def _eval_candidate_batch(args):
    theta, seed_rep_pairs = args
    w_dict = unflatten_to_dict(theta, _G_BASE, _G_KEYS, _G_SHAPES)
    scores = []
    for seed, rep in seed_rep_pairs:
        if seed not in _G_RUN_CACHE:
            _G_RUN_CACHE[seed] = LBL.run_dict(0.2, seed)
        run_base = _G_RUN_CACHE[seed]
        dec = Mv2Decider(w_dict)
        run = dict(run_base, decider=dec)
        base = R.rep_seed("pairlag:s6b10p043", 0.2, seed, rep)
        events, _ = PORT.sim(run, None, base, base)
        t = SCORE.terms(events, run["t0"])
        scores.append(SCORE.delay(t) + LBL.WEIGHT * t[4])
    return float(statistics.fmean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="Single-model .npz to warm-start from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--pop", type=int, default=16, help="Number of antithetic pairs (total evals = 2*pop)")
    ap.add_argument("--batch-runs", type=int, default=10, help="Runs per candidate per iter")
    ap.add_argument("--sigma", type=float, default=0.015)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--l2-anchor", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    raw = np.load(args.init, allow_pickle=False)
    base_dict = {k: raw[k] for k in raw.files}
    if int(base_dict["n_models"].item()) != 1:
        raise SystemExit("opt_m_direct requires a single-model .npz (n_models=1)")

    theta0, keys, shapes = flatten_params(base_dict)
    theta = theta0.copy()
    dim = len(theta)
    print(f"ES init from {args.init}: dim={dim}, pop={2*args.pop}, batch_runs={args.batch_runs}")

    train_seeds = check_allowed_seeds(list(range(1, 71)), "opt_m_direct_train")
    val_seeds = check_allowed_seeds(list(range(71, 81)), "opt_m_direct_val")
    val_streams = list(range(40))

    # Baseline val
    best_dict = unflatten_to_dict(theta, base_dict, keys, shapes)
    np.savez(args.out, **best_dict)
    from m_v2_decider import make_mv2_factory
    v0 = summarize_rows(evaluate_decider("init", make_mv2_factory(args.out), val_seeds, val_streams, n_workers=args.workers))
    best_val = v0["mean_score_ms"]
    print(f"Iter  0: val_score={best_val:.3f} ms  polls={v0['mean_polls']:.3f}  delay={v0['mean_delay_ms']:.3f}")

    # Adam state for ES
    m_adam = np.zeros(dim, dtype=np.float64)
    v_adam = np.zeros(dim, dtype=np.float64)
    rng = np.random.default_rng(args.seed)

    with mp.Pool(processes=args.workers, initializer=_es_init, initargs=(base_dict, keys, shapes)) as pool:
        for it in range(1, args.iters + 1):
            t0 = time.time()
            # Sample mini-batch of (seed, stream) from seeds 1..70
            b_seeds = rng.choice(train_seeds, size=args.batch_runs, replace=True).tolist()
            b_reps = rng.integers(0, 40, size=args.batch_runs).tolist()
            batch = list(zip(b_seeds, b_reps))

            sigma_it = args.sigma * (0.5 + 0.5 * np.cos(np.pi * it / args.iters))
            eps = rng.standard_normal((args.pop, dim))
            tasks = []
            for p_i in range(args.pop):
                tasks.append((theta + sigma_it * eps[p_i], batch))
                tasks.append((theta - sigma_it * eps[p_i], batch))

            fits = np.array(pool.map(_eval_candidate_batch, tasks), dtype=np.float64)
            f_pos = fits[0::2]
            f_neg = fits[1::2]
            # Lower score is better -> negate for ascent, rank-normalize differences
            adv = -(f_pos - f_neg)
            std_adv = float(np.std(adv))
            if std_adv > 1e-9:
                adv = adv / std_adv
            grad = (adv[:, None] * eps).mean(axis=0) / max(sigma_it, 1e-6)
            grad -= args.l2_anchor * (theta - theta0)

            # Adam ascent
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            m_hat = m_adam / (1.0 - 0.9 ** it)
            v_hat = v_adam / (1.0 - 0.999 ** it)
            theta += args.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            dt = time.time() - t0
            print(f"Iter {it:2d} ({dt:.1f}s): batch_mean={fits.mean():.2f} min={fits.min():.2f} sigma={sigma_it:.4f}", flush=True)

            if it % args.val_every == 0 or it == args.iters:
                cur_dict = unflatten_to_dict(theta, base_dict, keys, shapes)
                tmp_path = args.out + ".tmp.npz"
                np.savez(tmp_path, **cur_dict)
                vs = summarize_rows(evaluate_decider(f"it{it}", make_mv2_factory(tmp_path), val_seeds, val_streams, n_workers=args.workers))
                v_sc = vs["mean_score_ms"]
                mark = ""
                if v_sc < best_val:
                    best_val = v_sc
                    os.replace(tmp_path, args.out)
                    mark = " *NEW BEST*"
                else:
                    os.remove(tmp_path)
                print(f"  -> VAL(71..80): score={v_sc:.3f} ms  polls={vs['mean_polls']:.3f}  delay={vs['mean_delay_ms']:.3f}{mark}", flush=True)

    print(f"Best val_score={best_val:.3f} ms saved to {args.out}")


if __name__ == "__main__":
    main()
