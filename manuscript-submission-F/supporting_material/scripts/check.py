"""Quick check of a parameter set: python check.py '{"p_direct": 0.015}' <runs> 0,1,2,3   (0 = no cleaning)"""
import sys, json, numpy as np
from dataclasses import replace
from multiprocessing import Pool
from ginf import gi
def one(args):
    params, seed, freqs = args
    cfg = replace(gi.SimulationConfig(), **params)
    w = gi.build_world(cfg, seed)
    out=[]
    for f in freqs:
        m = gi.cleaning_mask(f, 0, cfg)
        r = gi.simulate_run(cfg, w, m, 1.0 if f else 0.0)
        out.append(r.summary["final_infected_fraction"])
    return out
if __name__=="__main__":
    params=json.loads(sys.argv[1]); n=int(sys.argv[2]); freqs=[None if x=="0" else float(x) for x in sys.argv[3].split(",")]
    with Pool(2) as p: res=np.array(p.map(one,[(params, 777000+i, freqs) for i in range(n)]))
    for j,f in enumerate(freqs):
        c=res[:,j]; print(f, "mean %.1f%% max %.0f%% pass %d/%d"%(100*c.mean(),100*c.max(),(c<=0.5+1e-12).sum(),n))
