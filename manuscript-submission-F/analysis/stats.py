"""Step 2 (after collect.py): pooled statistics of the primary analysis -> data/stats.json"""
import json, numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from pathlib import Path
DATA=Path(__file__).resolve().parent/'data'; DATA.mkdir(exist_ok=True)
df=pd.read_csv(DATA/'per_run.csv')
def cp(k,n,a=0.05):
    lo=stats.beta.ppf(a/2,k,n-k+1) if k>0 else 0.0
    hi=stats.beta.ppf(1-a/2,k+1,n-k) if k<n else 1.0
    return lo,hi
out={}
main=df[~df.schedule.str.startswith('confirm')]
for k,g in main.groupby('schedule'):
    n=len(g); p=int(g.passed.sum()); lo,hi=cp(p,n)
    pz=g.patient_zero_secondary; ni=g.new_infections
    out[k]=dict(n=n,passed=p,cp_lo=lo,cp_hi=hi,mean=g.final_infected_fraction.mean()*100,sd=g.final_infected_fraction.std()*100,
      med=g.final_infected_fraction.median()*100,q1=g.final_infected_fraction.quantile(.25)*100,q3=g.final_infected_fraction.quantile(.75)*100,
      mn=g.final_infected_fraction.min()*100,mx=g.final_infected_fraction.max()*100,
      s2s=g.subject_to_subject_transmissions.mean(),s2o=g.subject_to_object_transmissions.mean(),o2s=g.object_to_subject_transmissions.mean(),
      share_obj=g.via_object.sum()/g.new_infections.sum(),pz=pz.mean(),pz_sd=pz.std(),pz_share=(pz.sum()/ni.sum()),
      r0e=g.R0_empirical.mean(),r0e_sd=g.R0_empirical.std(),r0e_med=g.R0_empirical.median(),early_day=g.early_cases_last_day.mean(),
      auc=g.object_load_auc_load_x_days.mean(),peak_act=g.peak_active_infected_subjects.mean(),peak_day=g.peak_active_infected_day.mean(),
      removed=g.removed_subjects.mean(),never_inf=g.removed_never_infectious.mean(),ncl=g.n_cleanings.mean(),
      rho_pz=stats.spearmanr(pz,g.final_infected_fraction).statistic if g.final_infected_fraction.std()>0 else None)
for k,v in out.items(): print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()})
c=df[df.schedule.str.startswith('confirm')]
print('confirm',len(c),c.passed.sum(),cp(int(c.passed.sum()),len(c)),c.final_infected_fraction.mean()*100,c.final_infected_fraction.std()*100,c.final_infected_fraction.max())
print('10/10 CP',cp(10,10),'32/50',cp(32,50),'49/50',cp(49,50),'50/50',cp(50,50), '100/100',cp(100,100))
# paired
piv=main.pivot_table(index=['batch','run_id'],columns='schedule',values='final_infected_fraction')
pairs=[('f2_o-1','f2_o0'),('f2_o-2','f2_o0'),('f2_o-3','f2_o0'),('f1_o0','f2_o0'),('f2_o0','f3_o0'),('f2_o0','baseline')]
rng=np.random.default_rng(1)
P={}
for a,b in pairs:
    # whole percentage points (N = 100): rounding keeps the ties exact, otherwise floating-point
    # noise breaks them and changes the Wilcoxon ranks
    d=((piv[a]-piv[b])*100).round(6)
    w=stats.wilcoxon(d,zero_method='wilcox') if (d!=0).any() else None
    bs=[rng.choice(d.values,len(d)).mean() for _ in range(10000)]
    P[f'{a}-{b}']=dict(mean=d.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),p=w.pvalue if w else None,nz=int((d!=0).sum()),pos=int((d>0).sum()),neg=int((d<0).sum()))
    print(a,b,{x:(round(y,4) if isinstance(y,float) else y) for x,y in P[f'{a}-{b}'].items()})
# Friedman across four offsets
fr=stats.friedmanchisquare(*[piv[k] for k in ['f2_o0','f2_o-1','f2_o-2','f2_o-3']]); print('friedman',fr)
# monotonicity violations per seed: baseline>=f1>=f2>=f3
v=((piv['f1_o0']>piv['baseline']).sum()+(piv['f2_o0']>piv['f1_o0']).sum()+(piv['f3_o0']>piv['f2_o0']).sum()); print('mono viol',v,'of',3*len(piv))
# sigmoid on pooled mean curves
cur=json.load(open(DATA/'curves.json'))
def lg(t,K,r,tm): return K/(1+np.exp(-r*(t-tm)))
fits={}
for k in cur:
    t=np.array(cur[k]['day']); y=np.array(cur[k]['mean_infected_fraction'])
    best=None
    for K0 in (y.max(),1.0):
        try:
            p,_=curve_fit(lg,t,y,p0=[K0,.2,15],bounds=([1e-6,1e-4,-80],[1,50,400]),maxfev=20000)
            s=((y-lg(t,*p))**2).sum()
            if best is None or s<best[0]: best=(s,p)
        except Exception as e: pass
    s,p=best; r2=1-s/((y-y.mean())**2).sum()
    fits[k]=dict(K=p[0],r=p[1],tm=p[2],td=np.log(2)/p[1],r2=r2,final=y[-1])
    print('fit',k,np.round(p,3),round(r2,4),'td',round(np.log(2)/p[1],2),'final',round(y[-1],3))
    # peak active and day from pooled mean
    a=np.array(cur[k]['mean_active_infected_subjects']); print('   peak active pooled',a.max(),t[a.argmax()], 'mean obj load',np.mean(cur[k]['mean_mean_object_viral_load']),np.mean(cur[k]['mean_mean_object_viral_load_pre_cleaning']))
json.dump(dict(out=out,pairs=P,fits=fits),open(DATA/'stats.json','w'),default=float,indent=1)
