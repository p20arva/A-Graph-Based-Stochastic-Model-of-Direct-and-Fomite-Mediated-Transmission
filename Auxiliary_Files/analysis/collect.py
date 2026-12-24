"""Step 1: collect the per-run outputs of the reference experiment (graph_inf_v16.1) into data/.

    python collect.py [experiment folder]      default: ../results/reference

Everything is read from the full_output.zip of the experiment.
"""
import io, json, sys, zipfile
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'; DATA.mkdir(exist_ok=True)
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent/'results'/'reference'
z=zipfile.ZipFile(ROOT/'full_output.zip')
def read(name): return pd.read_csv(io.BytesIO(z.read(name)))
ss=read('search_summary.csv')
rows=[]; cur={}
for key,status in zip(ss.schedule,ss.status):
    f=status if status in ('baseline','best') else f'{status}/{key}'
    m=read(f+'/run_summary.csv').merge(read(f+'/r_fixed_summary.csv'),on='run_id'); m['schedule']=key
    rows.append(m)
    a=read(f+'/step_aggregate.csv')
    cur[key]={c:a[c].tolist() for c in ['day','mean_infected_fraction','mean_active_infected_subjects','mean_removed_subjects','mean_mean_object_viral_load','mean_mean_object_viral_load_pre_cleaning','cleaning_applied']}
c=read('best/confirmation.csv'); c['schedule']='confirm_'+ss.loc[ss.status=='best','schedule'].item(); rows.append(c)
df=pd.concat(rows,ignore_index=True)
df.to_csv(DATA/'per_run.csv',index=False)
json.dump(cur,open(DATA/'curves.json','w'))
print(df.groupby('schedule').agg(n=('final_infected_fraction','size'),mean=('final_infected_fraction','mean'),sd=('final_infected_fraction','std'),mn=('final_infected_fraction','min'),mx=('final_infected_fraction','max'),passed=('passed','sum')).round(3))
