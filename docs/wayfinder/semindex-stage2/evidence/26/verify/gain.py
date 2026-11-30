"""Recompute retrain_v2 headline numbers on seeds 81..100 with ticket 12's gain definition."""
import csv, math
import numpy as np
EV = "/home/lab_shared/wt/semindex-ev25/docs/wayfinder/semindex-stage2/evidence"
RV = "/home/lab_shared/semindex-learn/retrain_v2"
SEEDS = list(range(81, 101))
COLS = ("n4", "c4", "lat_ms", "polls")

def load(path, name):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["decider"] == name and 81 <= int(r["seed"]) <= 100:
            out[(int(r["seed"]), int(r["stream"]))] = r
    assert len(out) == 800, (path, name, len(out))
    return out

SRC = {"const3.695": (EV + "/23/eval.csv", "const3.695"), "const6.000": (EV + "/23/eval.csv", "const6.000"),
       "const10.043": (EV + "/23/eval.csv", "const10.043"), "F": (EV + "/23/eval.csv", "F"),
       "L_orig(b)": (EV + "/23/eval.csv", "b"), "M_orig(a)": (EV + "/24/eval24.csv", "a"),
       "M_v2_full": (RV + "/eval_m_v2_full.csv", "M_v2_full"), "M_v2_stat": (RV + "/eval_m_v2_stat.csv", "M_v2_stat"),
       "M_v2_logs": (RV + "/eval_m_v2_logs.csv", "M_v2_logs"), "L_v2": (RV + "/eval_l_v2.csv", "L_v2")}
ROWS = {k: load(*v) for k, v in SRC.items()}
ARMS = ("const3.695", "const6.000", "const10.043")
RULES = ("F", "M_orig(a)", "L_orig(b)", "M_v2_logs", "M_v2_stat", "M_v2_full", "L_v2")

# evidence/20/predict.py vals, interp, ci, word; evidence/25/predict.py gain (transcribed)
def vals(m):
    n4, c4, lat, polls = m.sum(0)
    return lat / n4, polls / len(m), c4 / (n4 + c4)
def interp(pts, x):
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            w = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + w * (math.log(y1) - math.log(y0)))
    return None
def ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5]); return 100 * lo, 100 * hi
def word(lo, hi):
    return "seen" if lo > 0 else ("reversed" if hi < 0 else "not-seen")
def gain(mats, rule, idx=None):
    def v(n):
        return vals(mats[n] if idx is None else mats[n][idx])
    arms = [(v(a)[1], v(a)[0]) for a in ARMS]
    o = sorted(arms)
    if not all(y0 > y1 for (_, y0), (_, y1) in zip(o, o[1:])):
        return None
    d, p, _ = v(rule); f = interp(arms, p)
    return None if f is None else 1 - d / f

def mat_stream(name, rep):
    return np.array([[float(ROWS[name][(s, rep)][c]) for c in COLS] for s in SEEDS])
def mat_pooled(name):
    return np.array([[sum(float(ROWS[name][(s, r)][c]) for r in range(40)) for c in COLS] for s in SEEDS])

print("== mean score_ms over 800 runs")
for k in ROWS:
    print("  %-12s %.3f" % (k, np.mean([float(r["score_ms"]) for r in ROWS[k].values()])))

print("\n== ticket 12 form: gain per stream over 20 seeds, rng 20261128, median over 40 streams")
idx = np.random.default_rng(20261128).integers(0, 20, size=(2000, 20))
quant = [(r, (r,)) for r in RULES] + [("M_v2_full - L_v2", ("M_v2_full", "L_v2")), ("L_v2 - M_orig(a)", ("L_v2", "M_orig(a)"))]
for q, parts in quant:
    pts, tally, dropped = [], {"seen": 0, "not-seen": 0, "reversed": 0, "no line": 0}, 0
    for rep in range(40):
        mats = {k: mat_stream(k, rep) for k in ARMS + parts}
        point = [gain(mats, p) for p in parts]
        boot = []
        for row in idx:
            g = [gain(mats, p, row) for p in parts]
            if any(x is None for x in g):
                dropped += 1; continue
            boot.append(g[0] if len(g) == 1 else g[0] - g[1])
        if any(x is None for x in point) or not boot:
            tally["no line"] += 1; continue
        lo, hi = ci(boot); pv = point[0] if len(point) == 1 else point[0] - point[1]
        pts.append((100 * pv, lo, hi)); tally[word(lo, hi)] += 1
    a = np.array(pts)
    print("  %-18s median %+7.2f  [%+6.2f..%+6.2f]  streams %s  dropped %d" % (
        q, np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), tally, dropped))

print("\n== pooled form (40 streams summed per seed), as agy's REPORT")
for seed in (20261122, 20261128):
    idxp = np.random.default_rng(seed).integers(0, 20, size=(2000, 20))
    mats = {k: mat_pooled(k) for k in ROWS}
    for r in RULES:
        b = [g for g in (gain(mats, r, row) for row in idxp) if g is not None]
        lo, hi = ci(b)
        print("  rng %d %-10s %+6.2f%% [%+6.2f, %+6.2f] kept %d" % (seed, r, 100 * gain(mats, r), lo, hi, len(b)))

print("\n== paired per-seed score diffs (mean of 40 streams per seed)")
def per_seed(k):
    return np.array([np.mean([float(ROWS[k][(s, r)]["score_ms"]) for r in range(40)]) for s in SEEDS])
for seed in (20261122, 20261128):
    for a, b in (("M_v2_full", "F"), ("L_v2", "F"), ("L_v2", "L_orig(b)"), ("M_v2_full", "M_orig(a)"),
                 ("L_v2", "M_orig(a)"), ("M_v2_stat", "F"), ("M_v2_logs", "F"), ("L_v2", "M_v2_full")):
        d = per_seed(a) - per_seed(b)
        bi = np.random.default_rng(seed).integers(0, 20, size=(2000, 20))
        bm = d[bi].mean(1)
        print("  rng %d %-22s %+10.3f [%+10.3f, %+10.3f] a lower in %d/20" % (
            seed, a + " - " + b, d.mean(), np.percentile(bm, 2.5), np.percentile(bm, 97.5), int((d < 0).sum())))
