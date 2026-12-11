"""Analyze full parity results; no fitted decoder, no tuning or held-out selection."""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_parity import HERE, SPLITS, SEEDS, FREQ, PAT, BIT, REGULAR

data={}
aud=None
for d in SPLITS:
    inp=json.loads((HERE/f'raw_{d}.json').read_text())
    aud=inp['audit']
    rows=inp['result']['rows']
    data[d]={(r['seed'],r['g'],r['arm'],tuple(r['pattern'])):r for r in rows}
    assert len(data[d])==1400
rng=np.random.default_rng(302713)
idx=rng.integers(0,len(SEEDS),(len(SPLITS),30000,len(SEEDS)))
def estimate(a):
    a=np.asarray(a)
    assert a.shape==(len(SPLITS),len(SEEDS))
    a0=a[np.arange(len(SPLITS))[:,None,None],idx].mean(axis=(0,2))
    lo,hi=np.quantile(a0,[.025,.975])
    return {'mean':float(a.mean()),'lo':float(lo),'hi':float(hi)}

def get(g,arm,field):
    return np.array([[[data[d][s,g,arm,tuple(p)][field] for p in PAT] for s in SEEDS] for d in SPLITS])

def metric(h,kind):
    if kind=='parity':
        v=np.prod(np.sign(h),axis=-1)*BIT
        return (.5+.5*v).mean(axis=-1)
    if kind=='product':
        return (np.prod(h,axis=-1)*BIT).mean(axis=-1)
    if kind.startswith('component'):
        if len(kind)>10: raise ValueError(kind)
        i=int(kind[-1])
        return (.5+.5*np.sign(h[...,i])*PAT[:,i]).mean(axis=-1)
    if kind.startswith('leak'):
        i,j=map(int,kind[4:])
        return (.5+.5*np.sign(h[...,i])*np.sign(h[...,j])*BIT).mean(axis=-1) if i!=j else (
                .5+.5*np.sign(h[...,i])*BIT).mean(axis=-1)
    raise ValueError(kind)

metrics=['parity','product']+[f'component{i}' for i in range(3)]+[f'leak{i}{j}' for i in range(3) for j in range(i,3)]
out={'source_audit':aud,'primary':{},'analytical_positive':{},'curves':{},'causal':{}}
for g in range(1,11):
    out['curves'][g]={}
    for arm in REGULAR:
        out['curves'][g][arm]={}
        for field in ('held','packet','triad','held_logits'):
            v=get(g,arm,field)
            out['curves'][g][arm][field]={name:estimate(metric(v,name)) for name in metrics}
        for field in ('accuracy','ce'):
            out['curves'][g][arm][field]=estimate(get(g,arm,field).mean(axis=-1))
for field in ('held','packet','triad','held_logits'):
    for g in (1,5,10):
        live=metric(get(g,'live',field),'parity')
        era=metric(get(g,'source_erased',field),'parity')
        assert np.all(era==.5), (field,g,era)
        out['primary'][f'g{g}_{field}_live_minus_erased']=estimate(live-era)
v = get(1,'live','held')
for i,k in enumerate(FREQ):
    out['analytical_positive'][k] = estimate((PAT[:,i]*v[...,i]).mean(axis=-1))
for fam in ('live','static'):
    sham=get(6,'live' if fam=='live' else 'static_sham','held')
    for arm in ('target','off'):
        v=get(6,f'{fam}_{arm}','held')
        out['causal'][f'{fam}_{arm}']={
            'toward_donor_k11':estimate((-PAT[:,2]*(v[...,2]-sham[...,2])).mean(axis=-1)),
            'parity_vs_orig':estimate(metric(v,'parity')),
            'parity_change':estimate(metric(v,'parity')-metric(sham,'parity'))}
    t,o=get(6,f'{fam}_target','held'),get(6,f'{fam}_off','held')
    out['causal'][f'{fam}_target_minus_off_toward_donor']=estimate((-PAT[:,2]*(t[...,2]-o[...,2])).mean(axis=-1))
# Labels are analysis-side only: training is exactly the same in every null assignment.
# 4/4 random label assignments in each block preserve pooled packets and powers exactly.
# They do not preserve the observed parity-conditioned one/two-way marginals draw by draw.
codes=np.full((70,8),-1,dtype=int)
for i, pos in enumerate(combinations(range(8),4)):
    codes[i,list(pos)]=1
def exact_null(v):
    signs=np.sign(v).prod(axis=-1).reshape(-1,8).astype(int)
    counts=(8+signs@codes.T).astype(int) # half-correct count in units of 1/2
    convolved=np.array([1.])
    for c in counts:
        convolved=np.convolve(convolved,np.bincount(c,minlength=17)/70)
    observed=int((8+signs@BIT).sum())
    return {'mean_expected':.5,'score':observed/(2*signs.size),
            'right_tail':float(convolved[observed:].sum()),
            'two_sided':float(convolved[np.abs(np.arange(len(convolved))-signs.size)>=abs(observed-signs.size)].sum()),
            'duplicated_label_blind_null':.5}
out['relabel_null']={f'g{g}_{arm}':exact_null(get(g,arm,'held')) for g in (1,5,10) for arm in REGULAR}

# Exploratory matched no-carrier reference, simulated independently with no labels.
ref_raw=[json.loads((HERE/f'ref_{d}.json').read_text(encoding='utf8')) for d in SPLITS]
out['reference_exploratory']={}
for g in range(1,11):
    ref=np.array([r[str(g)] for r in ref_raw])
    out['reference_exploratory'][g]={}
    for arm in REGULAR:
        out['reference_exploratory'][g][arm]={}
        for fi,field in enumerate(('held','held_logits','packet','triad')):
            h=get(g,arm,field)-ref[:,:,None,3*fi:3*fi+3]
            out['reference_exploratory'][g][arm][field]={name:estimate(metric(h,name)) for name in metrics}

(HERE/'SUMMARY.json').write_text(json.dumps(out,indent=2),encoding='utf8')

def printable(a, pct=True):
    s=100 if pct else 1
    fs='.2f' if pct else '.6f'
    return f"{a['mean']*s:{fs}} [{a['lo']*s:{fs}}, {a['hi']*s:{fs}}]"
table=['| Generation | Live held-out parity % | Static held-out parity % | Source-erased % | Live train-packet parity % | Live arithmetic % |',
  '|---:|---:|---:|---:|---:|---:|']
for g,x in out['curves'].items():
    vs=[x[a]['held']['parity'] for a in REGULAR]+[x['live']['packet']['parity'],x['live']['accuracy']]
    table.append(f"| {g} | "+' | '.join(printable(q) for q in vs)+' |')
print('\n'.join(table))
print(json.dumps(out['causal'],indent=2))

colors = dict(live='#007f72',static='#3b5db0',source_erased='#637382')
labels = dict(live='Recursive, unedited',static='Static founder replay',source_erased='Third coordinate erased at source')
fig, ax=plt.subplots(1,3,figsize=(13.5,4.8),layout='constrained')
fig.suptitle("Three-mode Fourier parity under fresh-weight handoffs",fontsize=19,weight='bold')
gen=list(out['curves'])
for i,(f,t) in enumerate([('held','A. Raw outputs on unseen sums'),('packet','B. Raw outputs on teaching rows'),('triad','C. Baseline-adjusted weight readout')]):
    for arm in REGULAR:
        family = out['reference_exploratory'] if f=='triad' else out['curves']
        r=np.array([[family[g][arm][f]['parity'][k] for k in ('mean','lo','hi')] for g in gen])*100
        ax[i].plot(gen,r[:,0],marker='o',label=labels[arm],color=colors[arm], lw=2)
        ax[i].fill_between(gen,r[:,1],r[:,2],alpha=.15,color=colors[arm])
    ax[i].set(xlabel='Fresh-weight generation',ylabel='Parity recovery (%)',title=t,ylim=(35,103),xticks=gen)
    ax[i].grid(alpha=.21)
    ax[i].spines[['top','right']].set_visible(False)
ax[2].legend(frameon=False,fontsize=8,loc='lower right')
for ext in ('png','pdf'):
    fig.savefig(HERE/f'PARITY_TRAJECTORY.{ext}',dpi=200)
(HERE/'RESULTS_TABLE.md').write_text('\n'.join(table)+'\n',encoding='utf8')

