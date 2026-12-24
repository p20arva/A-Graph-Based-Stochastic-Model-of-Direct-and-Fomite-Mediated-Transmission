"""Step 1: collect the per-run outputs of the five primary batches (graph_inf_v16.1) into data/.

    python collect.py [folder with batch_1 ... batch_5]      default: ../results/primary
"""
import glob, os, json, sys
import numpy as np, pandas as pd
from pathlib import Path
DATA=Path(__file__).resolve().parent/'data'; DATA.mkdir(exist_ok=True)
ROOT=sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).resolve().parents[1]/'results'/'primary')
batches=sorted(glob.glob(ROOT+'/batch_*'))
assert batches, 'no batch_* folders in '+ROOT
KEYS=['baseline','f1_o0','f2_o0','f2_o-1','f2_o-2','f2_o-3','f3_o0']
def folder(b,key):
    if key=='baseline': return b+'/baseline'
    for s in ('passed','failed'):
        p=f'{b}/{s}/{key}'
        if os.path.isdir(p): return p
    ss=pd.read_csv(b+'/search_summary.csv')
    assert ss.loc[ss.status=='best','schedule'].item()==key, (b,key)
    return b+'/best'
rows=[]
for bi,b in enumerate(batches):
    for k in KEYS:
        f=folder(b,k)
        rs=pd.read_csv(f+'/run_summary.csv'); rf=pd.read_csv(f+'/r_fixed_summary.csv')
        m=rs.merge(rf,on='run_id'); m['batch']=bi; m['schedule']=k
        rows.append(m)
    c=pd.read_csv(b+'/best/confirmation.csv'); ss=pd.read_csv(b+'/search_summary.csv')
    c['batch']=bi; c['schedule']='confirm_'+ss.loc[ss.status=='best','schedule'].item()
    rows.append(c)
df=pd.concat(rows,ignore_index=True)
df.to_csv(DATA/'per_run.csv',index=False)
# curves
cur={}
for k in KEYS:
    mats=[pd.read_csv(folder(b,k)+'/step_aggregate.csv') for b in batches]
    cur[k]={c:np.mean([m[c].values for m in mats],axis=0).tolist() for c in ['day','mean_infected_fraction','mean_active_infected_subjects','mean_removed_subjects','mean_mean_object_viral_load','mean_mean_object_viral_load_pre_cleaning','mean_new_subjects','cleaning_applied']}
    # per-run ever infected curves from overall
json.dump(cur,open(DATA/'curves.json','w'))
print(df.groupby('schedule').agg(n=('final_infected_fraction','size'),mean=('final_infected_fraction','mean'),sd=('final_infected_fraction','std'),mn=('final_infected_fraction','min'),mx=('final_infected_fraction','max'),passed=('passed','sum')).round(3))
