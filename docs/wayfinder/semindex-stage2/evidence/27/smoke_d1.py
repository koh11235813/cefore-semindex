"""Load d1-2B on CPU and answer the arm question for two rendered decisions from seed 81."""
import os, sys, time
sys.argv = [sys.argv[0]]
import eval_d1 as E
t = time.time(); m = E.load_d1("cpu"); print("loaded cpu fp32 in %.1f s" % (time.time() - t))
import observe as OBS
run = E.LBL.run_dict(0.2, 81)
texts = []
def grab(prompt):
    texts.append(prompt)
    t = time.time(); three = E.read_three(m, prompt); print("three", [round(x, 4) for x in three], "%.0f ms" % ((time.time() - t) * 1e3)); 
    if len(texts) >= 3: raise SystemExit(0)
    return three
dec = E.D.L(grab, tok=None)
base = E.R.rep_seed(E.LAG_PREFIX, 0.2, 81, 0)
try:
    E.PORT.sim(dict(run, decider=dec), None, base, base)
except SystemExit:
    pass
print("---- first rendered state ----"); print(texts[0][:1200])
out = m.system_one(texts[0], E.QUESTION); print(out)
print("repeat equal:", E.read_three(m, texts[0]) == E.read_three(m, texts[0]))
