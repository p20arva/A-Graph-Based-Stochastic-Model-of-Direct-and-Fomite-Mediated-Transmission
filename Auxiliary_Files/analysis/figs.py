"""Step 3 (after stats.py): figures of the reference experiment (file names follow the figure numbers of the manuscript) -> figures/"""
import json, numpy as np, pandas as pd, math
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
DATA=Path(__file__).resolve().parent/'data'; DATA.mkdir(exist_ok=True)
FIG=Path(__file__).resolve().parent/'figures'; FIG.mkdir(exist_ok=True); OUT=str(FIG)+'/'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,
  'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#444','ytick.color':'#444','legend.frameon':False,'lines.linewidth':1.8,'savefig.dpi':300,'font.family':'DejaVu Sans'})
C={'baseline':'#8a8f98','f0.5_o0':'#6a4ce2','f1_o0':'#f47230','f2_o0':'#257de0','f3_o0':'#00b894'}
MAIN=['baseline','f0.5_o0','f1_o0','f2_o0','f3_o0']
L={'baseline':'No cleaning','f1_o0':'1/day (24 h)','f2_o0':'2/day (12 h)','f3_o0':'3/day (8 h)','f0.5_o0':'0.5/day (48 h)','f0.5_o-1':'48 h, −1 h','f0.5_o-2':'48 h, −2 h','f0.5_o-3':'48 h, −3 h'}
cur=json.load(open(DATA/'curves.json')); S=json.load(open(DATA/'stats.json'))
df=pd.read_csv(DATA/'per_run.csv')
def lg(t,K,r,tm): return K/(1+np.exp(-r*(t-tm)))

# Fig 2 model curves
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
t=np.linspace(0,40,801); thr=0.05
ax[0].axvspan(18,22,color='#ec4647',alpha=0.10,lw=0); ax[0].text(17.5,0.82,'removal\nwindow\n(18–22 d)',ha='right',fontsize=7,color='#9b2c2c')
for k,ls,lab in [(0.25,':', 'k = 0.25'),(0.40,'-','k = 0.40'),(0.55,'--','k = 0.55')]:
    ax[0].plot(t,1/(1+np.exp(-k*(t-21))),ls=ls,color='#257de0',label=lab)
ax[0].axhline(thr,color='#444',lw=0.9,ls='--'); ax[0].text(0.5,thr+0.02,'threshold 0.05',fontsize=7,color='#444')
ax[0].set_xlabel('Days since infection'); ax[0].set_ylabel('Subject viral load V(t)'); ax[0].set_ylim(0,1.02); ax[0].legend(loc='upper left',fontsize=7)
ax[0].set_title('(a) Within-host viral load (t0 = 21 d)',fontsize=9,loc='left')
t=np.linspace(0,60,601)
for (m,lam),c in zip({'steel':0.06,'plastic':0.08,'cardboard':0.22,'fabric':0.30}.items(),['#257de0','#00b894','#f47230','#6a4ce2']):
    ax[1].plot(t,np.exp(-lam*t),color=c,label=f'{m} (λ={lam}, {math.log(20)/lam:.0f} d)')
ax[1].axhline(thr,color='#444',lw=0.9,ls='--')
ax[1].set_xlabel('Days since contamination'); ax[1].set_ylabel('Surface load L(t), L0 = 1'); ax[1].legend(fontsize=7); ax[1].set_ylim(0,1.02)
ax[1].set_title('(b) Surface decay by material',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig(OUT+'fig2_model_curves.png'); plt.close()

# Fig 4 spread
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for k in MAIN:
    d=np.array(cur[k]['day']); y=100*np.array(cur[k]['mean_infected_fraction']); f=S['fits'][k]
    ax[0].plot(d,y,color=C[k],label=L[k])
    ax[0].plot(d[::24],100*lg(d[::24],f['K'],f['r'],f['tm']),ls='none',marker='o',ms=2.2,color=C[k],alpha=0.7)
    ax[1].plot(d,np.array(cur[k]['mean_active_infected_subjects']),color=C[k],label=L[k])
ax[0].axhline(50,color='#ec4647',lw=1,ls='--'); ax[0].text(1,52,'target ≤ 50%',ha='left',fontsize=7,color='#9b2c2c')
ax[0].set_xlabel('Day'); ax[0].set_ylabel('Ever infected (% of N)'); ax[0].set_ylim(0,102); ax[0].set_xlim(0,80)
ax[0].set_title('(a) Cumulative infections (dots: logistic fit)',fontsize=9,loc='left'); ax[0].legend(fontsize=7,loc='upper left')
ax[1].set_xlabel('Day'); ax[1].set_ylabel('Active infected subjects'); ax[1].set_xlim(0,80); ax[1].set_ylim(0,None)
ax[1].set_title('(b) Active (infected, not removed)',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig(OUT+'fig4_spread.png'); plt.close()

# Fig 7 object load
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={'width_ratios':[1.25,1]})
for k in MAIN:
    v=np.array(cur[k]['mean_mean_object_viral_load_pre_cleaning']).reshape(80,24).mean(axis=1); ax[0].plot(np.arange(80)+0.5,v,color=C[k],lw=1.6,label=L[k])
ax[0].set_yscale('log'); ax[0].set_ylim(1e-5,0.3); ax[0].set_xlim(0,80); ax[0].set_xlabel('Day'); ax[0].set_ylabel('Mean object load (daily mean)')
ax[0].legend(fontsize=7,loc='upper right',ncol=2); ax[0].set_title('(a) Mean load over all 60 objects (log scale)',fontsize=9,loc='left')
k='f0.5_o0'; d=np.array(cur[k]['day']); pre=np.array(cur[k]['mean_mean_object_viral_load_pre_cleaning']); post=np.array(cur[k]['mean_mean_object_viral_load']); m=np.array(cur[k]['cleaning_applied'])>0.5
x=[];y=[]
for h in range(len(d)):
    x.append(d[h]); y.append(pre[h])
    if m[h]: x.append(d[h]); y.append(post[h])
x=np.array(x);y=np.array(y); sel=(x>=10)&(x<=24)
ax[1].plot(x[sel],1000*y[sel],color=C[k],lw=1.4)
ax[1].set_xlabel('Day'); ax[1].set_ylabel('Mean object load (×10⁻³)'); ax[1].set_title('(b) Every 48 h, hourly, days 10–24',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig(OUT+'fig7_object_load.png'); plt.close()

# Fig 5 final distribution
order=['baseline','f0.5_o0','f0.5_o-1','f0.5_o-2','f0.5_o-3','f1_o0','f2_o0','f3_o0']
fig,ax=plt.subplots(figsize=(7.2,3.0))
rng=np.random.default_rng(3)
for i,k in enumerate(order):
    v=100*df[df.schedule==k].final_infected_fraction.values
    col=C.get(k,'#6a4ce2')
    ax.boxplot([v],positions=[i],widths=0.5,showfliers=False,medianprops=dict(color='#222'),boxprops=dict(color='#777'),whiskerprops=dict(color='#777'),capprops=dict(color='#777'))
    ax.scatter(i+rng.uniform(-0.22,0.22,len(v)),v,s=3,color=col,alpha=0.35,edgecolor='none',zorder=1)
    o=S['out'][k]; ax.text(i,104,f"{o['passed']}/{o['n']}",ha='center',fontsize=7.5,color='#222')
ax.axhline(50,color='#ec4647',lw=1,ls='--'); ax.set_xticks(range(len(order))); ax.set_xticklabels([L[k] for k in order],fontsize=8)
ax.set_ylabel('Ever infected at day 80 (%)'); ax.set_ylim(0,114); ax.set_xlim(-0.6,len(order)-0.4)
ax.text(-0.55,109.5,'Runs passing:',ha='left',fontsize=7,color='#555')
fig.tight_layout(); fig.savefig(OUT+'fig5_final_distribution.png'); plt.close()

# Fig 6 paired differences
P=S['pairs']; items=[('f0.5_o-1-f0.5_o0','48 h: −1 h vs 0 h'),('f0.5_o-2-f0.5_o0','48 h: −2 h vs 0 h'),('f0.5_o-3-f0.5_o0','48 h: −3 h vs 0 h'),('f2_o0-f3_o0','12 h vs 8 h'),('f1_o0-f2_o0','24 h vs 12 h'),('f0.5_o0-f1_o0','48 h vs 24 h')]
fig,ax=plt.subplots(figsize=(7.2,2.4))
for i,(key,lab) in enumerate(items):
    p=P[key]; col='#257de0' if 'o-' in key else '#f47230'
    ax.errorbar(p['mean'],i,xerr=[[p['mean']-p['lo']],[p['hi']-p['mean']]],fmt='o',color=col,ms=5,capsize=3,lw=1.4)
    pv=p['p']; ax.text(5.9,i,('p < 0.001' if pv<0.001 else f'p = {pv:.2f}'),va='center',fontsize=7.5,color='#222')
ax.axvline(0,color='#444',lw=0.9); ax.set_yticks(range(len(items))); ax.set_yticklabels([b for a,b in items],fontsize=8)
ax.set_xlim(-1,6.8); ax.invert_yaxis(); ax.set_xlabel('Paired difference in final ever-infected (percentage points), mean and 95% bootstrap CI')
fig.tight_layout(); fig.savefig(OUT+'fig6_paired_differences.png'); plt.close()

# Fig 8 patient zero
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for k in MAIN[1:]:
    g=df[df.schedule==k]; r=S['out'][k]['rho_pz']
    ax[0].scatter(g.patient_zero_secondary,100*g.final_infected_fraction,s=6,color=C[k],alpha=0.45,edgecolor='none',label=f"{L[k]} (ρ = {r:.2f})")
ax[0].set_xlabel('Secondary infections attributed to patient zero'); ax[0].set_ylabel('Ever infected at day 80 (%)'); ax[0].legend(fontsize=7)
ax[0].set_title('(a) Index-case output vs final size',fontsize=9,loc='left')
ks=MAIN; x=np.arange(len(ks)); w=0.36
a=[100*S['out'][k]['pz_share'] for k in ks]; b=[100*S['out'][k]['share_obj'] for k in ks]
ax[1].bar(x-w/2-0.01,a,w,color='#257de0',label='caused by patient zero'); ax[1].bar(x+w/2+0.01,b,w,color='#f47230',label='acquired via an object')
for xi,(ai,bi) in enumerate(zip(a,b)):
    ax[1].text(xi-w/2,ai+1.5,f'{ai:.0f}',ha='center',fontsize=7); ax[1].text(xi+w/2,bi+1.5,f'{bi:.0f}',ha='center',fontsize=7)
ax[1].set_xticks(x); ax[1].set_xticklabels([L[k].replace(' (','\n(') for k in ks],fontsize=7); ax[1].set_ylabel('% of secondary infections'); ax[1].set_ylim(0,110)
ax[1].legend(fontsize=7,loc='upper right'); ax[1].set_title('(b) Attribution of new infections',fontsize=9,loc='left'); ax[1].grid(axis='x',visible=False)
fig.tight_layout(); fig.savefig(OUT+'fig8_attribution.png'); plt.close()
print('ok')
