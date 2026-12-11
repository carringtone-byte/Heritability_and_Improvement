"""Readonly aggregation of the frozen runs plus one appended seed per panel."""
from pathlib import Path
import json,random
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

P=Path('report')
def J(p):return json.loads(Path(p).read_text(encoding='utf8'))
def ci(groups):
    # Resample equally many paired seed blocks within each static split.
    g=[np.array(x,dtype=float) for x in groups]
    assert all(len(x)==5 for x in g),[len(x) for x in g]
    rr=np.random.default_rng(89199)
    q=np.mean([v[rr.integers(len(v),size=(20000,len(v)))].mean(1) for v in g],axis=0)
    return [mean(v.mean() for v in g),*np.percentile(q,[2.5,97.5])]
def v(x,m=1):return f'{m*x[0]:.3f} [{m*x[1]:.3f}, {m*x[2]:.3f}]' if m==1 else f'{m*x[0]:.1f} [{m*x[1]:.1f}, {m*x[2]:.1f}]'
e1=[Path('runs/main31'),Path('runs/report_seed_exp1')]
e2=[[Path('runs/recipe_mainA'),Path('runs/report_seed_A')],[Path('runs/recipe_mainB'),Path('runs/report_seed_B')]]
arms=('adaptive','local_random','global_random','frozen_search','fixed')
x1={}
for g in range(1,11):
 allr={}
 for p in e1:
    r=J(p/f'g{g:02d}.json')
    for key,o in zip(r['arms'],r['trace'][-1]['rows']):allr[tuple(key)]=o
 seeds=sorted({s for s,k in allr});assert seeds==list(range(1,6))
 a={'soft_accuracy':[],'spectral':[],'causal':[]}
 for s in seeds:
    zz=lambda k,f:allr[s,k][f]
    a['soft_accuracy'].append(mean(zz(k,'test') for k in ('soft1','soft7')))
    for m,key in [('spectral','score'),('causal','causal_score')]:
        a[m].append((zz('soft1',key)-zz('soft7',key))-(zz('shuffle1',key)-zz('shuffle7',key)))
 x1[g]={k:ci([vv]) for k,vv in a.items()}
 x1[g]['seed_rows']=a
x2={}
panels=[sum((J(p/'test_audit.json')['series'] for p in []),[]) for group in e2]
def recipeseeds(g,arm,m,group):
    log=[J(p/'test_audit.json')['series'][g-1]['arms'][arm] for p in group]
    aa=sum(log,[])
    return [mean(r[m] for r in aa if r['seed']==s) for s in sorted({r['seed'] for r in aa})]
for g in range(1,11):
 x2[g]={a:ci([recipeseeds(g,a,'accuracy',p) for p in e2]) for a in arms}
x2delta={}
for b in arms[1:]:
 groups=[[u-w for u,w in zip(recipeseeds(10,'adaptive','accuracy',p),recipeseeds(10,b,'accuracy',p))] for p in e2]
 x2delta[b]={'diff':ci(groups),'positive':sum(i>1e-8 for p in groups for i in p),'blocks':groups}
x2delta['g10_minus_g1']={'diff':ci([[u-w for u,w in zip(recipeseeds(10,'adaptive','accuracy',p),recipeseeds(1,'adaptive','accuracy',p))] for p in e2])}
factor={}
for mode in (1,7):
 factor[mode]={}
 for key in ('accuracy','causal','phase'):
    ds=[]
    for group in e2:
      rr=[r for p in group for r in J(p/'factorial.json')['rows'] if r['mode']==mode]
      ds.append([mean(r[key] for r in rr if r['seed']==s and r['live'])-mean(r[key] for r in rr if r['seed']==s and not r['live']) for s in sorted({r['seed'] for r in rr})])
    factor[mode][key]=ci(ds)
raw=sum((J(Path('mech')/f)['rows'] for f in ('mech_confirmC_chain_light.json','report_seed_C_chain_light.json')),[])
gmax=max(r['g'] for r in raw); seeds=sorted({r['seed'] for r in raw}); assert seeds==list(range(31,36))
names=('live','blend05','blend10','floor165','floor190','floor225','late_floor225','late_rival225','founder')
def repair(g,a,key,mode=None):
    rows=[r for r in raw if r['g']==g and r['arm']==a and (mode is None or r['k']==mode)]
    f=lambda r:(r['phase']>=.02 and r['causal']>=.02) if key=='gate' else r[key]
    return [mean(f(r) for r in rows if r['seed']==s) for s in seeds]
s3={}
for g in range(1,gmax+1):
 s3[g]={a:{m:{key:ci([repair(g,a,key,None if m=='all' else int(m))]) for key in ('accuracy','causal','gate')} for m in ('1','7','all')} for a in names}
s3delta={a:{key:ci([[u-w for u,w in zip(repair(10,a,key),repair(10,'live',key))]]) for key in ('accuracy','causal','gate')} for a in names}
s3counts={a:sum(r['phase']>=.02 and r['causal']>=.02 for r in raw if r['g']==10 and r['arm']==a) for a in names}
(P/'EXPANDED_SEED_RESULTS.json').write_text(json.dumps(dict(e1=x1,e2=x2,e2delta=x2delta,factor=factor,repair=s3,repair_delta=s3delta,repair_gate_counts=s3counts),indent=2))
lines=[
'### A.1. Transmission: original split, five paired seed blocks',
'Each interval is a 95% paired seed percentile interval. Spectral scores are dimensionless; causal differences are in nats.',
'| Generation | Soft accuracy % [95% interval] | Spectral soft − shuffle [95% interval] | Causal soft − shuffle [95% interval] |',
'|---|---|---|---|',
*[f"| {g} | {v(r['soft_accuracy'],100)} | {v(r['spectral'])} | {v(r['causal'])} |" for g,r in x1.items()],
'### A.2. Fixed-budget arithmetic: five seeds on each of two splits',
'Accuracy values are percentages, with stratified 95% seed intervals. G10 contrasts are computed within paired blocks, not by subtracting the endpoints of arm-level error bars.',
'| Gen. | Adaptive | Local random | Global random | Frozen search | Fixed founder |','|---|---|---|---|---|---|',
*[f"| {g} | "+" | ".join(v(r[a],100) for a in arms)+" |" for g,r in x2.items()],
'| Adaptive G10 comparison | Difference, pp [95% interval] | Positive blocks |','|---|---|---|',
*[f"| {b.replace('_',' ')} | {v(r['diff'],100)} | {r.get('positive','not tabulated')}{'/10' if 'positive' in r else ''} |" for b,r in x2delta.items()],
'### A.3. Matched live-teacher minus founder effect, expanded',
'All factorial cells are averaged within the same seed before stratified resampling; arithmetic changes are percentage points.',
'| Mode | Arithmetic difference, pp | Phase-score difference | Causal difference, nats |','|---|---|---|---|',
*[f"| {k} | {v(r['accuracy'],100)} | {v(r['phase'])} | {v(r['causal'])} |" for k,r in factor.items()],
'### A.4. Repair after ten further handoffs: five independent seed blocks',
'Accuracy and causal contrast pool both modes within the five seed blocks. Gate counts are descriptive across 20 mode-by-seed-by-restart children, not 20 independent bootstrap units.',
'| Repair | Arithmetic % | Signed causal contrast | Passes | Paired change, pp | Paired causal change |','|---|---|---|---|---|---|',
*[f"| {a} | {v(s3[10][a]['all']['accuracy'],100)} | {v(s3[10][a]['all']['causal'])} | {s3counts[a]}/20 | {v(s3delta[a]['accuracy'],100)} | {v(s3delta[a]['causal'])} |" for a in names],
'| Repair | Mode 1 accuracy % | Mode 1 causal | Mode 7 accuracy % | Mode 7 causal |','|---|---|---|---|---|',
*[f"| {a} | {v(s3[10][a]['1']['accuracy'],100)} | {v(s3[10][a]['1']['causal'])} | {v(s3[10][a]['7']['accuracy'],100)} | {v(s3[10][a]['7']['causal'])} |" for a in names],
'### A.5. Display conventions',
'The two expanded-uncertainty figures use within-split seed blocks; markers are means, bars are percentile intervals. The following five-page mechanism atlas is the earlier first-edition figure set and retains original sample counts in captions.',
]
(P/'FIVE_SEED_SUPPLEMENT.md').write_text('\n\n'.join([])+'\n'.join(lines)+'\n',encoding='utf8')
print('G10 original-study expansion:',x1[10],x2[10],x2delta)
print('Factorial changes:',factor)
for a in ('live','blend05','blend10'):print(a,s3[10][a]['all'],s3counts[a],s3delta[a])

plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#F8FAFA','axes.facecolor':'#F8FAFA','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.23,'font.size':10})
with PdfPages(P/'Expanded_Seed_Error_Bars.pdf') as pdf:
    f,ax=plt.subplots(1,3,figsize=(12,5),layout='constrained')
    f.suptitle('Expanded transmission and recipe search | paired seed uncertainty')
    gg=np.arange(1,11)
    for a,m,label in [(ax[0],'spectral','Spectral lineage effect'),(ax[1],'causal','Causal lineage effect (nats)')]:
       yy=np.array([x1[g][m] for g in gg]); a.errorbar(gg,yy[:,0],yerr=np.maximum(0,[yy[:,0]-yy[:,1],yy[:,2]-yy[:,0]]),c='#006B82',fmt='o-',capsize=3)
       a.axhline(0,color='grey',ls=':');a.set(ylabel=label,xlabel='Generation',xticks=gg)
    for b,c in [('adaptive','#006B82'),('global_random','#A34B20'),('frozen_search','#747081')]:
       yy=100*np.array([x2[g][b] for g in gg]);ax[2].errorbar(gg,yy[:,0],yerr=np.maximum(0,[yy[:,0]-yy[:,1],yy[:,2]-yy[:,0]]),fmt='o-',ms=3,capsize=3,c=c,label=b.replace('_',' '))
    ax[2].set(ylabel='Held-out arithmetic (%)',xlabel='Generation',xticks=gg);ax[2].legend(frameon=False)
    pdf.savefig(f);f.savefig(P/'Expanded_Seed_Transmission.png',dpi=165);plt.close(f)
    f,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained');f.suptitle('Repair after ten further handoffs | five paired seed blocks')
    cc=['live','blend05','blend10','floor190','founder']
    for a,mt,scale,lab in [(ax[0],'accuracy',100,'Arithmetic (%)'),(ax[1],'causal',1,'Matched minus rival ablation (nats)')]:
       for j,mode in enumerate(('1','7')):
         yy=scale*np.array([s3[10][b][mode][mt] for b in cc]);a.errorbar(np.arange(len(cc))+(j-.5)*.16,yy[:,0],yerr=np.maximum(0,[yy[:,0]-yy[:,1],yy[:,2]-yy[:,0]]),fmt='o',capsize=4,label=f'Mode {mode}',c=['#006B82','#A34B20'][j])
       a.set(ylabel=lab,xticks=range(len(cc)),xticklabels=['Live','5% blend','10% blend','Floor 1.90','Founder'])
       a.legend(frameon=False)
    pdf.savefig(f);f.savefig(P/'Expanded_Seed_Repair.png',dpi=165);plt.close(f)
