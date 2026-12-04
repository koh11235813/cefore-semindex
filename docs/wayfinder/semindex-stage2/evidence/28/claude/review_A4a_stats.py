import sys, csv, numpy as np
E="/home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence/28"
sys.path.insert(0, E+"/common"); import gain_dev as G
D=E+"/common/dev"; seeds=list(range(71,81))
src={"c3":(D+"/const3.695.csv","const3.695"),"c6":(D+"/const6.000.csv","const6.000"),"c10":(D+"/const10.043.csv","const10.043"),
 "M":(D+"/M_v2_full.csv","M_v2_full"),"L":(D+"/L_v2.csv","L_v2"),"A3":(E+"/claude/dev/d1_A3.csv","d1_A3"),"A4a":(E+"/agy/dev/A4a.csv","A4a")}
R={k:G.load(p,d,seeds) for k,(p,d) in src.items()}
arms=("c3","c6","c10")
def pergain(lab, seedidx=None):
    out=[]
    for rep in range(40):
        mats={k:G.mat_stream(R[k],seeds,rep) for k in set(arms)|{lab}}
        out.append(G.gain(mats,arms,lab,seedidx))
    return np.array(out,float)
g={k:pergain(k) for k in ("M","L","A3","A4a")}
rng=np.random.default_rng(1)
for b in ("M","L","A3"):
    d=100*(g["A4a"]-g[b]); print("\n=== A4a -",b,"per-stream point diffs (gain pts)")
    print(" mean %.2f median %.2f sd %.2f min %.2f max %.2f  pos %d/40"%(d.mean(),np.median(d),d.std(ddof=1),d.min(),d.max(),(d>0).sum()))
    print(" sorted:",np.round(np.sort(d),1).tolist())
    # drop top-k streams
    s=np.sort(d); print(" median after dropping top 5/10 streams: %.2f %.2f; trimmed mean 10%%: %.2f"%(np.median(s[:-5]),np.median(s[:-10]),s[4:-4].mean()))
    # sign test
    from math import comb
    k=(d>0).sum(); n=40; p=sum(comb(n,i) for i in range(k,n+1))/2**n*2; print(" two-sided sign test p=%.2g"%min(1,p))
    # stream-level bootstrap CI of the median of point diffs (streams as units)
    bs=[np.median(rng.choice(d,40)) for _ in range(5000)]; print(" stream-bootstrap 95%% CI of median: [%.2f..%.2f]"%tuple(np.percentile(bs,[2.5,97.5])))
    # leave-one-seed-out median
    loso=[]
    for drop in range(10):
        idx=np.array([i for i in range(10) if i!=drop])
        loso.append(100*np.median(pergain("A4a",idx)-pergain(b,idx)))
    print(" leave-one-seed-out medians:",np.round(loso,2).tolist())
    # per-run score diff
    sd=np.array([[float(R["A4a"][(s,r)]["score_ms"])-float(R[b][(s,r)]["score_ms"]) for r in range(40)] for s in seeds])
    print(" score_ms A4a-%s: mean %.1f (rel %.2f%%), runs A4a lower %d/400, ties %d"%(b,sd.mean(),100*sd.mean()/np.mean([float(x["score_ms"]) for x in R[b].values()]),(sd<0).sum(),(sd==0).sum()))
    print(" per-seed mean score diff:",[round(x,0) for x in sd.mean(1)], " seeds A4a better: %d/10"%(sd.mean(1)<0).sum())
    print(" per-stream mean score diff (over seeds) A4a better: %d/40"%(sd.mean(0)<0).sum())
    # seed-level paired t on per-seed means
    m=sd.mean(1); t=m.mean()/(m.std(ddof=1)/np.sqrt(10)); print(" seed-level paired t=%.2f (df 9)"%t)
    # seed cluster bootstrap on mean score diff
    bm=[sd[rng.integers(0,10,10)].mean() for _ in range(5000)]; print(" seed-bootstrap 95%% CI mean score diff: [%.1f..%.1f]"%tuple(np.percentile(bm,[2.5,97.5])))
# component check: delay, polls, censor
for k in ("M","L","A3","A4a"):
    rows=list(R[k].values()); n4=sum(float(r["n4"]) for r in rows); c4=sum(float(r["c4"]) for r in rows)
    print("%-4s lat/n4 %.1f  polls/run %.2f  c4 frac %.4f  delay_ms mean %.1f"%(k,sum(float(r["lat_ms"]) for r in rows)/n4,np.mean([float(r["polls"]) for r in rows]),c4/(n4+c4),np.mean([float(r["delay_ms"]) for r in rows])))
