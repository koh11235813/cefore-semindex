#!/usr/bin/env python3
"""Train M-v2-logs: Nonlinear Fitted Q-Iteration on pure s11a emulator logs (seeds 1..70 ONLY).

Uses ONLY s11a real-emulator logs (no replay labels). Uses feat_v2 stationary features (108-dim)
to avoid clock-drift overfitting, and exports -Q(x, a) as logits to .npz for Mv2Decider.
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import ARMS, check_allowed_seeds, REPO_ROOT, evaluate_decider, summarize_rows
from feat_v2 import extract_stationary
from m_v2_decider import make_mv2_factory
from train_m_v2 import MLP, export_mlp_to_dict

EV24 = os.path.join(REPO_ROOT, "docs/wayfinder/semindex-stage2/evidence/24")
if not os.path.isfile(os.path.join(EV24, "rows24.py")):
    EV24 = "/home/yamakawa/Development/semindex-learn/repo24/docs/wayfinder/semindex-stage2/evidence/24"
if EV24 not in sys.path:
    sys.path.insert(0, EV24)

import charges as CH  # noqa: E402
import features as FE  # noqa: E402
import rows24 as R24  # noqa: E402

ARM_TO_IDX = {a: i for i, a in enumerate(ARMS)}


def load_s11a_transitions():
    built = R24.build_all()
    fit_rows = built["b"]["fit"]
    check_allowed_seeds(sorted({int(r["seed"]) for r in fit_rows}), "train_m_logs")
    X_cur, X_nxt, A_idx, C_arr, Tau_arr, P_arr = [], [], [], [], [], []
    for r in fit_rows:
        nxt = r["chain"][r["next_pos"]]
        X_cur.append(extract_stationary(FE.unvector(r["vec"])))
        X_nxt.append(extract_stationary(FE.unvector(nxt["vec"])))
        A_idx.append(ARM_TO_IDX[float(r["arm"])])
        C_arr.append(float(r["c"]))
        Tau_arr.append(float(r["tau"]))
        P_arr.append(r["p"])

    return (
        np.stack(X_cur).astype(np.float32),
        np.stack(X_nxt).astype(np.float32),
        np.array(A_idx, dtype=np.int64),
        np.array(C_arr, dtype=np.float32),
        np.array(Tau_arr, dtype=np.float32),
        np.array(P_arr),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fqi-iters", type=int, default=8)
    ap.add_argument("--epochs-per-iter", type=int, default=15)
    ap.add_argument("--hidden", default="128,64")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    X_cur, X_nxt, A_idx, C_arr, Tau_arr, P_arr = load_s11a_transitions()
    print(f"Loaded {len(X_cur)} s11a transitions (seeds 1..70) in {time.time()-t0:.1f}s")

    mu = X_cur.mean(axis=0).astype(np.float32)
    sigma = X_cur.std(axis=0).astype(np.float32)
    sigma[sigma < 1e-6] = 1.0
    X_cur_n = ((X_cur - mu) / sigma).astype(np.float32)
    X_nxt_n = ((X_nxt - mu) / sigma).astype(np.float32)

    # Empirical average cost rates per p cell
    rho_map = {}
    for p_str in ("0.2", "0.4"):
        m = P_arr == p_str
        rho_map[p_str] = float(C_arr[m].sum() / Tau_arr[m].sum())
    rho_arr = np.array([rho_map[p] for p in P_arr], dtype=np.float32)
    print(f"Empirical R_fit: p0.2={rho_map['0.2']:.3f}, p0.4={rho_map['0.4']:.3f}")

    hidden = tuple(int(x) for x in args.hidden.split(","))
    q_net = MLP(X_cur_n.shape[1], hidden=hidden, dropout=0.1, use_ln=True).to(device)
    q_tgt = MLP(X_cur_n.shape[1], hidden=hidden, dropout=0.1, use_ln=True).to(device)
    q_tgt.load_state_dict(q_net.state_dict())

    xt = torch.from_numpy(X_cur_n).to(device)
    xnt = torch.from_numpy(X_nxt_n).to(device)
    at = torch.from_numpy(A_idx).to(device)
    ct = torch.from_numpy(C_arr).to(device)
    taut = torch.from_numpy(Tau_arr).to(device)
    rhot = torch.from_numpy(rho_arr).to(device)

    val_seeds = list(range(71, 81))
    val_streams = list(range(40))
    best_val = float("inf")

    for k in range(args.fqi_iters):
        q_tgt.eval()
        with torch.no_grad():
            q_next_all = q_tgt(xnt)
            if k == 0:
                # k=0: evaluate logging policy (uniform 1/3)
                v_next = q_next_all.mean(dim=-1)
            else:
                v_next = q_next_all.min(dim=-1).values
            # Center v_next to fix gauge freedom in average-cost MDP
            v_next = v_next - v_next.mean()
            target = ct - rhot * taut + 0.98 * v_next  # slight discount 0.98 stabilizes FQI

        opt = torch.optim.AdamW(q_net.parameters(), lr=args.lr, weight_decay=args.wd)
        n = len(xt)
        bs = 256
        for ep in range(args.epochs_per_iter):
            q_net.train()
            perm = torch.randperm(n, device=device)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                q_pred = q_net(xt[idx])[torch.arange(len(idx), device=device), at[idx]]
                loss = F.smooth_l1_loss(q_pred, target[idx], beta=50.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
                opt.step()

        q_tgt.load_state_dict(q_net.state_dict())

        # Export -Q as logits (since Mv2Decider picks argmax)
        out_dict = {
            "mode": np.array("stationary"),
            "mu": mu,
            "sigma": sigma,
            "n_models": np.array(1, dtype=np.int32),
        }
        w_dict = export_mlp_to_dict(q_net, prefix="")
        # Negate last layer W and b so logits = -Q
        last_idx = 0
        while f"W{last_idx + 1}" in w_dict:
            last_idx += 1
        w_dict[f"W{last_idx}"] = -w_dict[f"W{last_idx}"]
        w_dict[f"b{last_idx}"] = -w_dict[f"b{last_idx}"]
        out_dict.update(w_dict)

        tmp_path = args.out + ".tmp.npz"
        np.savez(tmp_path, **out_dict)
        vs = summarize_rows(evaluate_decider(f"fqi{k}", make_mv2_factory(tmp_path), val_seeds, val_streams, n_workers=args.workers))
        sc = vs["mean_score_ms"]
        mark = ""
        if sc < best_val:
            best_val = sc
            os.replace(tmp_path, args.out)
            mark = " *BEST*"
        else:
            os.remove(tmp_path)
        print(f"FQI iter {k}: VAL(71..80) score={sc:.3f} polls={vs['mean_polls']:.3f} delay={vs['mean_delay_ms']:.3f} arms={[round(x,3) for x in vs['arm_shares']]}{mark}", flush=True)

    print(f"Best M-v2-logs val_score={best_val:.3f} ms saved to {args.out}")


if __name__ == "__main__":
    main()
