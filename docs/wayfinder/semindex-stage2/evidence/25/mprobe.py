"""M_v2_full at the live seam, through the node's own class, on every emulator run recorded so far.

    cd <this directory> && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<worktree>/src \
        /home/lab_shared/cefore-semindex/.venv/bin/python3 -B mprobe.py

For each run of /home/lab_shared/t25rec (all seed 1, recorded under the old deciders and the
fixed 6.0 s arm) and each node, one mdecider.build decider is fed every recorded decision in
recorded order.  At each resolution its answer is compared with M_v2_full's arm on two
records: the one the recorder handed the old decider (features.record_from_port_obs), and
the one the replay rebuilds from the run's events.jsonl (features.records_from_logged_rows,
joined on (neighbor, poll_epoch_ms) as parity.py joins them).  What it shows is that the
node's class reads the live inputs as the scored decider reads the replay's; it says nothing
about M_v2_full's own trajectory on the emulator, since these runs were driven by others.

Where the two records differ, the differing decisions are compared, as sets, with the ones
parity.py's check_node excuses as an overlap of two answers of one pair: a difference
outside that set would be one parity.py does not explain.
"""
import json, os, sys
EV = "/home/lab_shared/wt/semindex-ev25/docs/wayfinder/semindex-stage2/evidence"
sys.path.insert(0, EV + "/25")
import mdecider as MD          # first: it refuses a process that already holds numpy
import numpy as np
import features as FE
import feat_v2
import parity as PA
ARMS = MD.port.ARMS
print("mdecider", MD.__file__, "| features", FE.__file__, "| eval_harness", sys.modules["eval_harness"].__dict__.get("__file__", "shim"))
tot = {"decisions": 0, "joined": 0, "feat_diff": 0, "arm_vs_logged": 0, "arm_vs_recorded": 0,
       "feat_diff_not_excused": 0, "excused_without_feat_diff": 0}
for stage in sorted(os.listdir("/home/lab_shared/t25rec")):
    run = "/home/lab_shared/t25store/%s/p0.2/1" % stage
    if not os.path.isdir(run):
        continue
    st = {"decisions": 0, "joined": 0, "feat_diff": 0, "arm_vs_logged": 0, "arm_vs_recorded": 0,
          "feat_diff_not_excused": 0, "excused_without_feat_diff": 0}
    for node in ("h0", "h1", "h2", "h3", "h4"):
        dec = MD.build(node, os.path.join(MD.EVID, MD.MODEL_REL))
        inner = dec._m
        rows = [json.loads(l) for l in open(os.path.join(run, "debug/node_dirs", node, "semindex/events.jsonl")) if l.strip()]
        resch = PA.logged_reschedule_rows(rows)
        excused = set()
        for line in PA.check_node(node, run, "/home/lab_shared/t25rec/%s" % stage)[0]:
            f = dict(x.split("=", 1) for x in line.split()[1:6])
            if f["class"] == "overlap":
                excused.add((f["neighbor"], f["poll_epoch_ms"]))
        differing = set()
        logged = {(nb, r["action"]["poll_epoch_ms"]): rec
                  for r, (nb, rec) in zip(resch, FE.records_from_logged_rows(rows))}
        for line in open("/home/lab_shared/t25rec/%s/%s.jsonl" % (stage, node)):
            e = json.loads(line)
            if e.get("rec") != "decide":
                continue
            obs = e["obs"]
            arm = dec.decide(obs)
            w = obs["where"]
            if w["kind"] != "state_poll_reschedule":
                continue
            st["decisions"] += 1
            res = obs.get("resolved")
            key = (w.get("neighbor"), res.get("poll_epoch_ms") if res else None)
            x_rec = feat_v2.extract(FE.record_from_port_obs(obs), mode="full")
            st["arm_vs_recorded"] += int(ARMS[int(np.argmax(inner.predict_logits(x_rec)))] != arm)
            if key in logged:
                st["joined"] += 1
                x_log = feat_v2.extract(logged[key], mode="full")
                st["arm_vs_logged"] += int(ARMS[int(np.argmax(inner.predict_logits(x_log)))] != arm)
                if x_log.tobytes() != x_rec.tobytes():
                    differing.add((str(key[0]), str(key[1])))
        st["feat_diff"] += len(differing)
        st["feat_diff_not_excused"] += len(differing - excused)
        st["excused_without_feat_diff"] += len(excused - differing)
    print(stage, st, flush=True)
    for k in tot:
        tot[k] += st[k]
print("TOTAL", tot)
