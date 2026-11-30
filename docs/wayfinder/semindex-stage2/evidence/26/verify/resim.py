"""Re-simulate agy's CPU models on seeds 81..100 with ticket 12's replay and compare rows."""
import csv, sys, time
RV = "/home/lab_shared/semindex-learn/retrain_v2"
sys.path.insert(0, RV)
import eval_harness as EH
from m_v2_decider import make_mv2_factory
OUT = sys.argv[1]
print("repo root used:", EH.REPO_ROOT, "port file:", EH.PORT.__file__, flush=True)
seeds, streams = list(range(81, 101)), list(range(40))
t0 = time.time()
f = EH.summarize_rows(EH.evaluate_decider("F", EH.make_f, seeds, streams, n_workers=4))
c6 = EH.summarize_rows(EH.evaluate_decider("const6.000", EH.make_const_6000, seeds, streams, n_workers=4))
print("gate F %.3f const6 %.3f (%.0fs)" % (f["mean_score_ms"], c6["mean_score_ms"], time.time() - t0), flush=True)
if ("%.3f" % f["mean_score_ms"], "%.3f" % c6["mean_score_ms"]) != ("36150.829", "37035.920"):
    sys.exit("GATE FAILED")
COLS = ("n4", "c4", "lat_ms", "censored_ms", "polls", "delay_ms", "score_ms", "score_dropped_ms",
        "reads", "sends", "ties", "n_short", "n_mid", "n_long")
for name, npz, csvf in (("M_v2_full", "m_r1_full_128.npz", "eval_m_v2_full.csv"),
                        ("M_v2_stat", "m_direct_stat.npz", "eval_m_v2_stat.csv"),
                        ("M_v2_logs", "m_logs_v2.npz", "eval_m_v2_logs.csv")):
    t0 = time.time()
    rows = EH.evaluate_decider(name, make_mv2_factory(RV + "/" + npz), seeds, streams, n_workers=4)
    EH.write_eval_csv("%s/%s.csv" % (OUT, name), rows)
    old = {(int(r["seed"]), int(r["stream"])): r for r in csv.DictReader(open(RV + "/" + csvf))}
    ndiff, maxd = 0, {c: 0.0 for c in COLS}
    for r in rows:
        o = old[(r["seed"], r["stream"])]
        bad = False
        for c in COLS:
            d = abs(float(r[c]) - float(o[c]))
            maxd[c] = max(maxd[c], d)
            bad |= d != 0.0
        ndiff += bad
    s = EH.summarize_rows(rows)
    print("%s rows %d old %d differing %d mean %.3f (%.0fs) maxdiff %s" % (
        name, len(rows), len(old), ndiff, s["mean_score_ms"], time.time() - t0,
        {c: v for c, v in maxd.items() if v}), flush=True)
