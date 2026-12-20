"""evidence/33: the pre-declared reading of the ok-period curve and its crossing with wire bytes.

    python3 -B curve33.py results/wire_by_run.csv > results/curve33.out

Input is wire33.py's wire_by_run.csv for the 20 production stages and seeds 201-240; the script
stops unless every (stage, seed) is present with a full wire record, so nothing is judged on a
partial sweep.

Statistics (spec.md, fixed before any run on seeds 201-240), at 100 kbps:
  R_f(p)  = sum n_ok / sum n_targets over the seeds, family f, period p (D = 20 s primary).
  R(p)    = (R_u10(p) + R_e10(p)) / 2, the pooled curve.
  W(p)    = mean over the two families of sum wire_tx_bytes / sum n_h0_created_window.
  Every interval: 2000 resamples of the 40 seeds, one index draw shared by both families, all
  periods and both deadlines, numpy default_rng(20261221), two-sided 2.5 / 97.5 percentiles.

PRIMARY: S_all, the OLS slope of R(p) on p over the ten periods (ok per second; negative means a
shorter period gives more ok).
  O1 gain below 1.4 s     the interval lies below 0
  O2 no material gain     the interval contains 0 and lies inside [-0.05, +0.05]
  O3 shorter hurts        the interval lies above 0
  inconclusive            anything else
GATED, judged only under O1: S_L (0.5-0.9 s), S_H (1.0-1.4 s), D_HL = S_H - S_L, and a hinge fit
R(p) = c + b * max(0, p - k), b <= 0, with k on 0.50, 0.55, ..., 1.40 by least squares (ties
go to the shorter k, so 1.35 and 1.40 can never be chosen and the effective upper end is 1.30). "Knee located in
[k_lo, k_hi]" only if k_lo > 0.5, D_HL's interval lies below 0 and k_hi - k_lo <= 0.3.
TRAFFIC CROSSING (an estimate with an interval, no pass/fail): the pooled R is made monotone
non-increasing in p (pool-adjacent-violators); g(p) and c(p) rescale that curve and W(p) to 0 at
1.4 s and 1 at 0.5 s; T* is the period that maximises g - c (ties go to the longer period). A
resample where the monotone curve is flat (no gain to rescale) has no T* and is counted. T* is read
only under O1: without a shown gain the monotone fit of noise still yields a T*, which then means
nothing. Everything else is descriptive.
"""

import argparse
import csv
import sys

import numpy as np

N_BOOT = 2000
RNG_SEED = 20261221
SEEDS = list(range(201, 241))
FAMILIES = ("u10", "e10")
PERIODS = np.round(np.arange(5, 15) / 10, 1)
PNAME = [f"{int(round(p * 10)) // 10}p{int(round(p * 10)) % 10}" for p in PERIODS]
O2_MARGIN = 0.05
K_GRID = np.round(np.arange(50, 141, 5) / 100, 2)
KNEE_MAX_WIDTH = 0.3


def load(path: str) -> dict[str, np.ndarray]:
    """Arrays [family, seed, period] of n_ok/n_targets for D20 and D30, wire bytes and h0 records."""
    rows = {(r["stage"], int(r["seed"])): r for r in csv.DictReader(open(path, newline=""))}
    keys = ("n_ok_D20", "n_targets_D20", "n_ok_D30", "n_targets_D30", "wire_tx_bytes", "n_h0_created_window")
    out = {k: np.zeros((len(FAMILIES), len(SEEDS), len(PERIODS))) for k in keys}
    missing = []
    for f, fam in enumerate(FAMILIES):
        for s, seed in enumerate(SEEDS):
            for p, pn in enumerate(PNAME):
                r = rows.get((f"s33{fam}t{pn}k100", seed))
                if r is None or r.get("skip_reason") or r.get("wire_ok") not in ("1", "True", "true"):
                    missing.append(f"s33{fam}t{pn}k100/{seed}")
                    continue
                for k in keys:
                    out[k][f, s, p] = float(r[k])
    if missing:
        sys.exit(f"curve33: {len(missing)} (stage, seed) missing or without a full wire record, e.g. {missing[:3]}")
    return out


def pooled(d: dict[str, np.ndarray], idx: np.ndarray, dl: str) -> np.ndarray:
    """R(p): mean over families of the ratio-of-sums ok rate over the resampled seeds."""
    ok = d[f"n_ok_{dl}"][:, idx, :].sum(axis=1)
    t = d[f"n_targets_{dl}"][:, idx, :].sum(axis=1)
    return (ok / t).mean(axis=0)


def per_family(d: dict[str, np.ndarray], idx: np.ndarray, dl: str) -> np.ndarray:
    """R_f(p) as an array [family, period]."""
    return d[f"n_ok_{dl}"][:, idx, :].sum(axis=1) / d[f"n_targets_{dl}"][:, idx, :].sum(axis=1)


def wire(d: dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    """W(p): mean over families of wire bytes per h0 record over the resampled seeds."""
    return (d["wire_tx_bytes"][:, idx, :].sum(axis=1) / d["n_h0_created_window"][:, idx, :].sum(axis=1)).mean(axis=0)


def slope(y: np.ndarray, x: np.ndarray) -> float:
    """OLS slope of y on x."""
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def hinge_k(y: np.ndarray) -> float:
    """The k on K_GRID minimising the squared error of y = c + b * max(0, p - k)."""
    best_k, best_sse = None, None
    for k in K_GRID:
        x = np.maximum(0.0, PERIODS - k)
        if np.allclose(x, 0):
            sse = float(((y - y.mean()) ** 2).sum())
        else:
            b = slope(y, x)
            if b > 0:
                # The hinge is flat then falling: a rising fit is replaced by the constant, the
                # best fit under b <= 0.
                sse = float(((y - y.mean()) ** 2).sum())
            else:
                c = y.mean() - b * x.mean()
                sse = float(((y - c - b * x) ** 2).sum())
        if best_sse is None or sse < best_sse - 1e-15:
            best_k, best_sse = float(k), sse
    return best_k


def monotone_down(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators fit of y, non-increasing in the period, equal weights."""
    blocks = [[float(v), 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0] - 1e-15:
            m = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [m, blocks[i][1] + blocks[i + 1][1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.array([v for v, n in blocks for _ in range(n)])


def crossing(r: np.ndarray, w: np.ndarray) -> float | str:
    """T*: the period maximising rescaled gain minus rescaled wire cost, or "no-gain" / "no-cost"."""
    iso = monotone_down(r)
    gain = iso[0] - iso[-1]
    cost = w[0] - w[-1]
    if gain <= 1e-12:
        return "no-gain"
    if cost <= 0:
        return "no-cost"
    score = (iso - iso[-1]) / gain - (w - w[-1]) / cost
    best = np.flatnonzero(score >= score.max() - 1e-12)
    return float(PERIODS[best[-1]])


def ci(v) -> tuple[float, float]:
    """Two-sided 95 % percentile interval."""
    lo, hi = np.percentile(np.asarray(v, dtype=float), [2.5, 97.5])
    return float(lo), float(hi)


def main(argv: list[str] | None = None) -> int:
    """Print the primary verdict, the gated reads, the traffic crossing and the descriptive table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wire_by_run")
    a = ap.parse_args(argv)
    d = load(a.wire_by_run)
    rng = np.random.default_rng(RNG_SEED)
    n = len(SEEDS)
    full = np.arange(n)
    draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]

    low, high = PERIODS <= 0.9, PERIODS >= 1.0
    stats = {}
    for dl in ("D20", "D30"):
        r0 = pooled(d, full, dl)
        bs = [pooled(d, i, dl) for i in draws]
        stats[dl] = (r0, bs)

    r0, bs = stats["D20"]
    w0 = wire(d, full)
    wbs = [wire(d, i) for i in draws]
    s_all = slope(r0, PERIODS)
    s_all_b = [slope(b, PERIODS) for b in bs]
    lo, hi = ci(s_all_b)
    if hi < 0:
        verdict = "O1 gain below 1.4 s"
    elif lo > 0:
        verdict = "O3 shorter hurts"
    elif lo >= -O2_MARGIN and hi <= O2_MARGIN:
        verdict = "O2 no material gain in 0.5-1.4 s"
    else:
        verdict = "inconclusive"
    print("PRIMARY (100 kbps, D = 20 s, pooled u10 + e10, seeds 201-240)")
    print(f"  S_all = {s_all:+.4f} ok/s [{lo:+.4f}, {hi:+.4f}]; gain 1.4 -> 0.5 s = {-0.9 * s_all:+.4f}"
          f" [{-0.9 * hi:+.4f}, {-0.9 * lo:+.4f}]")
    print(f"  verdict: {verdict}")

    s_l = slope(r0[low], PERIODS[low])
    s_h = slope(r0[high], PERIODS[high])
    s_l_b = [slope(b[low], PERIODS[low]) for b in bs]
    s_h_b = [slope(b[high], PERIODS[high]) for b in bs]
    d_b = [h - l for h, l in zip(s_h_b, s_l_b)]
    k0 = hinge_k(r0)
    k_b = [hinge_k(b) for b in bs]
    k_lo, k_hi = ci(k_b)
    dlo, dhi = ci(d_b)
    print("GATED (judged only under O1)")
    print(f"  S_L (0.5-0.9) = {s_l:+.4f} [{ci(s_l_b)[0]:+.4f}, {ci(s_l_b)[1]:+.4f}]")
    print(f"  S_H (1.0-1.4) = {s_h:+.4f} [{ci(s_h_b)[0]:+.4f}, {ci(s_h_b)[1]:+.4f}]")
    print(f"  D_HL = S_H - S_L = {s_h - s_l:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
    print(f"  hinge k = {k0:.2f} [{k_lo:.2f}, {k_hi:.2f}]")
    if not verdict.startswith("O1"):
        print("  knee: not judged (primary is not O1)")
    elif k_lo > 0.5 and dhi < 0 and round(k_hi - k_lo, 6) <= KNEE_MAX_WIDTH:
        print(f"  knee: located in [{k_lo:.2f}, {k_hi:.2f}] s")
    elif k0 <= 0.5:
        print("  knee: none in range (ok falls throughout 0.5-1.4 s)")
    else:
        print("  knee: ok changes across 0.5-1.4 s, the knee is not located")

    t0 = crossing(r0, w0)
    t_b = [crossing(b, wb) for b, wb in zip(bs, wbs)]
    t_ok = [t for t in t_b if not isinstance(t, str)]
    print("TRAFFIC CROSSING (estimate; rescaled monotone ok gain vs rescaled wire bytes; read only under O1)")
    if not verdict.startswith("O1"):
        print("  primary is not O1: T* below is printed for the record and is not read")
    if isinstance(t0, str):
        print(f"  T* undefined on the full data ({t0})")
    else:
        line = f"  T* = {t0:.1f} s"
        if t_ok:
            tl, th = ci(t_ok)
            line += f" [{tl:.1f}, {th:.1f}]"
        print(line)
    print(f"  resamples without T*: no ok gain {sum(t == 'no-gain' for t in t_b)}, no wire rise"
          f" {sum(t == 'no-cost' for t in t_b)}, of {N_BOOT}")
    if t_ok:
        vals, counts = np.unique(np.round(t_ok, 1), return_counts=True)
        print("  T* share over resamples: " + ", ".join(f"{v:.1f} s {c / N_BOOT:.3f}" for v, c in zip(vals, counts)))
    iso = monotone_down(r0)
    print("  monotone ok gain per extra KB of wire bytes per h0, period step (longer -> shorter):")
    for i in range(len(PERIODS) - 1, 0, -1):
        dw = (w0[i - 1] - w0[i]) / 1000
        print(f"    {PERIODS[i]:.1f} -> {PERIODS[i - 1]:.1f} s: d_ok {iso[i - 1] - iso[i]:+.4f}, d_wire {dw:+.3f} KB,"
              f" ok per KB {(iso[i - 1] - iso[i]) / dw if dw > 0 else float('nan'):+.4f}")

    print("DESCRIPTIVE")
    print("  period | R D20 pooled [95 %] | R_u10 | R_e10 | R D30 pooled [95 %] | wire B/h0 [95 %]")
    rf = per_family(d, full, "D20")
    r30, bs30 = stats["D30"]
    for p in range(len(PERIODS)):
        a20 = ci([b[p] for b in bs])
        a30 = ci([b[p] for b in bs30])
        aw = ci([b[p] for b in wbs])
        print(f"  {PERIODS[p]:.1f} | {r0[p]:.3f} [{a20[0]:.3f}, {a20[1]:.3f}] | {rf[0, p]:.3f} | {rf[1, p]:.3f} |"
              f" {r30[p]:.3f} [{a30[0]:.3f}, {a30[1]:.3f}] | {w0[p]:,.0f} [{aw[0]:,.0f}, {aw[1]:,.0f}]")
    s30 = slope(r30, PERIODS)
    print(f"  S_all D30 = {s30:+.4f} [{ci([slope(b, PERIODS) for b in bs30])[0]:+.4f},"
          f" {ci([slope(b, PERIODS) for b in bs30])[1]:+.4f}]")
    for f, fam in enumerate(FAMILIES):
        sf = [slope(per_family(d, i, 'D20')[f], PERIODS) for i in draws]
        print(f"  S_all D20 {fam} = {slope(rf[f], PERIODS):+.4f} [{ci(sf)[0]:+.4f}, {ci(sf)[1]:+.4f}]")
    print("  adjacent pooled differences, D20 (shorter - longer; reported, not tested):")
    for p in range(len(PERIODS) - 1):
        dd = [b[p] - b[p + 1] for b in bs]
        print(f"    {PERIODS[p]:.1f} - {PERIODS[p + 1]:.1f}: {r0[p] - r0[p + 1]:+.4f} [{ci(dd)[0]:+.4f}, {ci(dd)[1]:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
