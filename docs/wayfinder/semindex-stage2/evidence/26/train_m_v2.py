#!/usr/bin/env python3
"""Train M-v2 (cost-sensitive + soft-KL MLP) on hpc-debian or locally, export .npz."""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import check_allowed_seeds


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(128, 64), dropout=0.1, use_ln=True):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if use_ln:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def export_mlp_to_dict(model, prefix=""):
    d = {}
    idx = 0
    modules = list(model.net)
    i = 0
    while i < len(modules):
        m = modules[i]
        if isinstance(m, nn.Linear):
            d[f"{prefix}W{idx}"] = m.weight.detach().cpu().numpy().astype(np.float32)
            d[f"{prefix}b{idx}"] = m.bias.detach().cpu().numpy().astype(np.float32)
            if i + 1 < len(modules) and isinstance(modules[i + 1], nn.LayerNorm):
                ln = modules[i + 1]
                d[f"{prefix}ln_g{idx}"] = ln.weight.detach().cpu().numpy().astype(np.float32)
                d[f"{prefix}ln_b{idx}"] = ln.bias.detach().cpu().numpy().astype(np.float32)
            idx += 1
        i += 1
    return d


def load_datasets(paths, mode="stationary", p_filter="all"):
    Xs, Ss, Seeds, Ps = [], [], [], []
    for path in paths:
        d = np.load(path, allow_pickle=False)
        X = d["X"]
        if mode == "stationary":
            X = X[:, :108]
        elif mode == "full":
            X = X[:, :369]
        else:
            raise ValueError(mode)
        scores = d["scores"]
        seeds = d["seeds"]
        ps = d["ps"]
        check_allowed_seeds(np.unique(seeds).tolist(), f"load_datasets({path})")
        if p_filter != "all":
            target_p = float(p_filter)
            mask = np.isclose(ps, target_p)
            X, scores, seeds, ps = X[mask], scores[mask], seeds[mask], ps[mask]
        Xs.append(X)
        Ss.append(scores)
        Seeds.append(seeds)
        Ps.append(ps)
    return (
        np.concatenate(Xs, axis=0).astype(np.float32),
        np.concatenate(Ss, axis=0).astype(np.float32),
        np.concatenate(Seeds, axis=0).astype(np.int32),
        np.concatenate(Ps, axis=0).astype(np.float32),
    )


def train_one(X_tr, adv_tr, X_va, adv_va, hidden, dropout, lr, wd, epochs, batch_size,
              w_ec, w_kl, tau_kl, t_ec, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = X_tr.shape[1]
    model = MLP(in_dim, hidden=hidden, dropout=dropout, use_ln=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    xt = torch.from_numpy(X_tr).to(device)
    at = torch.from_numpy(adv_tr).to(device)
    xv = torch.from_numpy(X_va).to(device)
    av = torch.from_numpy(adv_va).to(device)

    best_regret = float("inf")
    best_state = None
    best_ep = 0
    n = len(X_tr)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = xt[idx]
            ab = at[idx]
            logits = model(xb)
            probs_ec = F.softmax(logits / t_ec, dim=-1)
            loss_ec = (probs_ec * (ab / 100.0)).sum(dim=-1).mean()
            target_p = F.softmax(-ab / tau_kl, dim=-1)
            log_p = F.log_softmax(logits, dim=-1)
            loss_kl = F.kl_div(log_p, target_p, reduction="batchmean")
            loss = w_ec * loss_ec + w_kl * loss_kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = model(xv)
            pred = vl.argmax(dim=-1)
            val_regret = float(av[torch.arange(len(av), device=device), pred].mean().item())
            if val_regret < best_regret:
                best_regret = val_regret
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_regret, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val-data", default=None, help="Optional separate val npz (default: seeds 71..80 from first data)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="stationary", choices=["stationary", "full"])
    ap.add_argument("--p-filter", default="all")
    ap.add_argument("--hidden", default="128,64")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--w-ec", type=float, default=1.0)
    ap.add_argument("--w-kl", type=float, default=0.5)
    ap.add_argument("--tau-kl", type=float, default=150.0)
    ap.add_argument("--t-ec", type=float, default=0.5)
    ap.add_argument("--n-ensemble", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    hidden = tuple(int(x) for x in args.hidden.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_all, sc_all, seeds_all, _ = load_datasets(args.data, mode=args.mode, p_filter=args.p_filter)
    tr_mask = (seeds_all >= 1) & (seeds_all <= 70)
    X_tr = X_all[tr_mask]
    sc_tr = sc_all[tr_mask]

    if args.val_data:
        X_v, sc_v, seeds_v, _ = load_datasets([args.val_data], mode=args.mode, p_filter="0.2")
        va_mask = (seeds_v >= 71) & (seeds_v <= 80)
        X_va, sc_va = X_v[va_mask], sc_v[va_mask]
    else:
        va_mask = (seeds_all >= 71) & (seeds_all <= 80)
        X_va, sc_va = X_all[va_mask], sc_all[va_mask]

    adv_tr = sc_tr - sc_tr.min(axis=1, keepdims=True)
    adv_va = sc_va - sc_va.min(axis=1, keepdims=True)

    mu = X_tr.mean(axis=0).astype(np.float32)
    sigma = X_tr.std(axis=0).astype(np.float32)
    sigma[sigma < 1e-6] = 1.0

    X_tr_n = ((X_tr - mu) / sigma).astype(np.float32)
    X_va_n = ((X_va - mu) / sigma).astype(np.float32)

    t0 = time.time()
    out_dict = {
        "mode": np.array(args.mode),
        "mu": mu,
        "sigma": sigma,
        "n_models": np.array(args.n_ensemble, dtype=np.int32),
    }

    ens_logits = np.zeros((len(X_va_n), 3), dtype=np.float32)
    xv_t = torch.from_numpy(X_va_n).to(device)
    for m in range(args.n_ensemble):
        model, br, bep = train_one(
            X_tr_n, adv_tr, X_va_n, adv_va, hidden, args.dropout,
            args.lr, args.wd, args.epochs, args.batch_size,
            args.w_ec, args.w_kl, args.tau_kl, args.t_ec, args.seed + m * 17, device
        )
        with torch.no_grad():
            ens_logits += model(xv_t).cpu().numpy()
        prefix = "" if args.n_ensemble == 1 else f"m{m}_"
        out_dict.update(export_mlp_to_dict(model, prefix=prefix))
        print(f"  model {m}: best_ep={bep}, val_regret={br:.3f} ms")

    ens_logits /= float(args.n_ensemble)
    ens_pred = ens_logits.argmax(axis=1)
    ens_regret = float(adv_va[np.arange(len(adv_va)), ens_pred].mean())
    arm_counts = [int((ens_pred == i).sum()) for i in range(3)]
    print(f"Done in {time.time()-t0:.1f}s: train={len(X_tr)}, val={len(X_va)}, "
          f"ens_val_regret={ens_regret:.3f} ms, val_arms={arm_counts}")

    np.savez(args.out, **out_dict)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
