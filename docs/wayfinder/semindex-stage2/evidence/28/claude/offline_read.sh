cd /tmp && /tmp/ev28/.venv/bin/python -B - <<'PY'
import json, numpy as np
S = json.load(open("/tmp/ev28/claude/offline/sample.json")); rows = S["rows"]
C = np.array([r["costs"] for r in rows], float); mn = C.min(1); n = len(rows)
regf = C - mn[:, None]; Rc = regf.mean(0).min(); jc = int(regf.mean(0).argmin())
best = C.argmin(1)
a = np.load("/tmp/ev28/claude/offline/a4a.rows.npz")["chosen"]; RA = (C[np.arange(n), a] - mn).mean()
gap = np.sort(C,1)[:,1]-mn  # cost gap between best and 2nd best
print(f"R_const {Rc:.1f} (arm {jc})  R_A4a {RA:.1f}  oracle-best shares {np.bincount(best,minlength=3)/n}")
print(f"median best-vs-2nd gap {np.median(gap):.0f} ms; rows with gap>500ms {np.mean(gap>500):.3f}")
big = gap > 500
for nm in ("a4a","d1_base","d1_A3","d1_C3","d1_A1"):
    z = np.load(f"/tmp/ev28/claude/offline/{nm}.rows.npz"); ch = z["chosen"]
    rx = C[np.arange(n), ch] - mn
    keys = list(z.keys())
    p = z["probs"] if "probs" in keys else None
    ps = "" if p is None else " p_std " + " ".join(f"{s:.3f}" for s in p.std(0))
    print(f"{nm:8s} R {rx.mean():6.1f} h {(Rc-rx.mean())/(Rc-RA):5.2f} agreeA4a {np.mean(ch==a):.3f} hitbest {np.mean(ch==best):.3f} "
          f"R|gap>500 {rx[big].mean():6.1f} shares {np.bincount(ch,minlength=3)/n}{ps}")
PY
