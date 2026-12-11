import json
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('blend_sweep')
panels=[('recipe_mainA','report_seed_A'),('recipe_mainB','report_seed_B'),('mech_confirmC','report_seed_C')]
raw=[sum([json.loads((root/f'{k}_blend_sweep.json').read_text())['rows'] for k in s],[]) for s in panels]
dose=(0,5,10,30,50,70,100)
assert all(len(q)==5*2*2*10*7 for q in raw)
R={}
for j,q in enumerate(raw):
 for r in q:
  k=(j,r['seed'],r['k'],r['rep'],r['g'],int(r['arm'][1:]))
  assert k not in R;R[k]=r
seeds=[sorted({r['seed'] for r in ss}) for ss in raw]
assert all(len(s)==5 for s in seeds)
rng=np.random.default_rng(440991); boot=rng.integers(5,size=(3,20000,5))
def get(g,a,metric,mode=None):
 f=lambda r:(r['causal']>=.02 and r['phase']>=.02) if metric=='pass' else r[metric]
 return np.array([[mean(f(R[i,s,k,q,g,a]) for k in ((1,7) if mode is None else (mode,)) for q in (0,1)) for s in pool] for i,pool in enumerate(seeds)])
def ci(x):
 y=np.mean([np.mean(v[ir],axis=1) for v,ir in zip(x,boot)],axis=0)
 return [float(x.mean()),*map(float,np.quantile(y,[.025,.975]))]
def stat(g,a,mode=None):
 o={k:ci(get(g,a,k,mode)) for k in ('accuracy','causal','pass')}
 o['accuracy_delta_pp']=ci(100*(get(g,a,'accuracy',mode)-get(g,0,'accuracy',mode)))
 o['causal_delta']=ci(get(g,a,'causal',mode)-get(g,0,'causal',mode))
 return o
O={g:{a:{'pool':stat(g,a),'1':stat(g,a,1),'7':stat(g,a,7)} for a in dose} for g in range(1,11)}
G=O[10]
for a,o in G.items():
 v=o['pool']; v['passes']=sum(r['causal']>=.02 and r['phase']>=.02 for zz in raw for r in zz if int(r['arm'][1:])==a and r['g']==10)
 v['passes_balance_rule']=v['accuracy_delta_pp'][0]>=-2 and v['causal_delta'][0]>=.1
 v['accuracy_pp_vs_5']=ci(100*(get(10,a,'accuracy')-get(10,5,'accuracy')))
 v['causal_vs_5']=ci(get(10,a,'causal')-get(10,5,'causal'))
 v['split_accuracy']=(get(10,a,'accuracy').mean(1)*100).tolist()
 v['split_causal']=get(10,a,'causal').mean(1).tolist()
(root/'SUMMARY.json').write_text(json.dumps(O,indent=2),encoding='utf8')
fs=lambda x,d=2:f'{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]'
rows=['# Founder probability sweep: ten additional recursive handoffs','',
'Each packet contains the same five training pairs. All doses use 100 child updates. No weights are copied. The three fixed splits contribute five independent seed blocks each; two modes and two fresh starts are averaged within a block. Intervals are paired 95% seed-bootstrap intervals conditional on these splits.',
'',
'| Founder weight | Arithmetic % | Inherited-mode ablation, nats | Arithmetic change vs 0%, pp | Causal change vs 0%, nats | Mode checks |',
'|---:|---:|---:|---:|---:|---:|']
for a,o in G.items():
 m=o['pool']; rows.append(f"| {a}% | {fs([100*v for v in m['accuracy']])} | {fs(m['causal'],3)} | {fs(m['accuracy_delta_pp'])} | {fs(m['causal_delta'],3)} | {m['passes']}/60 |")
rows+=['','Points meeting the pooled preset balance rule (no more than 2 pp arithmetic loss and at least +0.10 causal nats): '+
 ', '.join(str(a)+'%' for a,m in G.items() if m['pool']['passes_balance_rule'])+'.',
 '','## By founder mode','',
 '| Founder weight | Mode 1 arithmetic % | Mode 1 causal nats | Mode 7 arithmetic % | Mode 7 causal nats |',
 '|---:|---:|---:|---:|---:|']
for a in dose:rows.append(f"| {a}% | {fs([v*100 for v in G[a]['1']['accuracy']])} | {fs(G[a]['1']['causal'],3)} | {fs([v*100 for v in G[a]['7']['accuracy']])} | {fs(G[a]['7']['causal'],3)} |")
(root/'RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
 'figure.facecolor':'#F8FAFA','axes.facecolor':'#F8FAFA','axes.grid':True,'axes.axisbelow':True,'grid.alpha':.22})
fig,ax=plt.subplots(2,2,figsize=(11,8.2),layout='constrained')
fig.suptitle('Founder probability dose-response',fontsize=20,weight='bold')
for a,key,sc,lab in [(ax[0,0],'accuracy',100,'Held-out arithmetic (%)'),(ax[0,1],'causal',1,'Causal mode contrast (nats)')]:
 for m,col in [('pool','#263D49'),('1','#007388'),('7','#B35628')]:
  y=sc*np.array([G[i][m][key] for i in dose])
  a.errorbar(dose,y[:,0],yerr=np.maximum(0,[y[:,0]-y[:,1],y[:,2]-y[:,0]]),fmt='o-',capsize=3,lw=1.6,c=col,label='Pooled' if m=='pool' else 'Mode '+m)
 a.set(xlabel='Founder weight in each probability vector (%)',ylabel=lab,xticks=dose);a.legend(frameon=False)
for d,col in [(0,'#585C63'),(5,'#008575'),(10,'#087EBA'),(30,'#8A509D'),(50,'#BD722A'),(70,'#AA3D54'),(100,'#152739')]:
 plot=np.array([O[g][d]['pool']['causal'] for g in range(1,11)])
 ax[1,0].plot(range(1,11),plot[:,0],'o-',ms=2.8,color=col,label=f'{d}%')
ax[1,0].set(xlabel='Additional fresh-weight handoff',ylabel='Causal mode contrast (nats)',xticks=range(1,11))
ax[1,0].legend(frameon=False,ncol=2,fontsize=8)
b=ax[1,1]
for a in dose:
 m=G[a]['pool']; b.scatter(m['accuracy_delta_pp'][0],m['causal_delta'][0],c='#007F78' if m['passes_balance_rule'] else '#60757B')
 b.annotate(str(a)+'%',(m['accuracy_delta_pp'][0],m['causal_delta'][0]),xytext=(4,3),textcoords='offset points',fontsize=9)
b.axhline(.1,ls=':',c='gray');b.axvline(-2,ls=':',c='gray');b.set(xlabel='Arithmetic difference vs live only (pp)',ylabel='Causal gain vs live only (nats)')
fig.savefig(root/'Founder_Blend_Sweep.png',dpi=180)
fig.savefig(root/'Founder_Blend_Sweep.pdf')
print('\n'.join(rows[:14]))
for a,o in G.items(): print(a,o['pool']['accuracy_pp_vs_5'],o['pool']['causal_vs_5'],o['pool']['passes_balance_rule'])
