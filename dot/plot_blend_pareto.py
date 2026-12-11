from pathlib import Path
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent / "blend_sweep"
panels = [('recipe_mainA', 'report_seed_A'), ('recipe_mainB', 'report_seed_B'),
          ('mech_confirmC', 'report_seed_C')]
doses = np.array([0, 5, 10, 30, 50, 70, 100])
blocks = []
for panel in panels:
    rows = [r for name in panel for r in json.loads(
        (root / f'{name}_blend_sweep.json').read_text())['rows'] if r['g'] == 10]
    ids = sorted({r['seed'] for r in rows})
    assert len(ids) == 5
    selected = {(r['seed'], int(r['arm'][1:]), r['k'], r['rep']): r for r in rows}
    assert len(selected) == len(rows) == 140
    blocks.append([[[np.mean([selected[s, d, k, j][m] for k in (1, 7) for j in (0, 1)])
                     for m in ('accuracy', 'causal')] for d in doses] for s in ids])
z = np.array(blocks) * [100, 1]
mu = z.mean(axis=(0, 1))
rng = np.random.default_rng(440991)
ix = rng.integers(5, size=(3, 20000, 5))
bs = z[np.arange(3)[:, None, None], ix].mean(axis=(0, 2))
rel = bs - bs[:, :1]
delta = mu - mu[:1]
def frontier(a):
    dominates = ((a[..., :, None, :] >= a[..., None, :, :]).all(axis=-1)
                 & (a[..., :, None, :] > a[..., None, :, :]).any(axis=-1))
    return ~dominates.any(axis=-2)
nd = frontier(mu)
freq = frontier(bs).mean(axis=0)
ci = np.quantile(bs, [.025, .975], axis=0)
ci_rel = np.quantile(rel, [.025, .975], axis=0)
preset = (rel[..., 0] >= -2) & (rel[..., 1] >= .10)
summary = json.loads((root / 'SUMMARY.json').read_text())['10']
for i, d in enumerate(doses):
    expected = summary[str(d)]['pool']
    for est, key, scale in [(np.r_[mu[i,0], ci[:,i,0]],'accuracy',100),
                            (np.r_[mu[i,1], ci[:,i,1]],'causal',1),
                            (np.r_[delta[i,0], ci_rel[:,i,0]],'accuracy_delta_pp',1),
                            (np.r_[delta[i,1], ci_rel[:,i,1]],'causal_delta',1)]:
        np.testing.assert_allclose(est, np.array(expected[key])*scale, atol=1e-10)
with (root / 'Founder_Blend_Pareto.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['founder_weight_pct','accuracy_pct','accuracy_lo','accuracy_hi','causal_nats',
                'causal_lo','causal_hi','delta_accuracy_pp','delta_acc_lo','delta_acc_hi',
                'delta_causal_nats','delta_causal_lo','delta_causal_hi','on_mean_frontier',
                'bootstrap_frontier_fraction','bootstrap_preset_pass_fraction'])
    for i, d in enumerate(doses):
        vals = [mu[i,0], *ci[:,i,0], mu[i,1], *ci[:,i,1],
                delta[i,0], *ci_rel[:,i,0], delta[i,1], *ci_rel[:,i,1]]
        w.writerow([d, *[f'{v:.9f}' for v in vals], bool(nd[i]), freq[i], preset[:,i].mean()])
print('Dose | accuracy | causal | mean frontier | bootstrap frontier | bootstrap gate')
for i,d in enumerate(doses):
    print(d, *mu[i].round(5), nd[i], freq[i], preset[:,i].mean())
pair = bs[:,2]-bs[:,1]
print('10 vs 5: mean, 95%:', mu[2]-mu[1], np.quantile(pair,[.025,.975],axis=0))

ink, muted, teal, blue, bg = '#172c3c', '#62798a', '#00846f', '#2e5c9a', '#ffffff'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10, 'text.color':ink,
    'axes.labelcolor':ink,'axes.edgecolor':'#a8b8c0','xtick.color':muted,'ytick.color':muted,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
    'grid.color':'#e5edf0','pdf.fonttype':42})
fig, axs = plt.subplots(1, 2, figsize=(11.8, 5.15), facecolor=bg)
fig.subplots_adjust(left=.092, right=.976, bottom=.23, top=.74, wspace=.31)
fig.text(.09,.928,'The accuracy–preservation frontier',size=23,weight='bold')
fig.text(.092,.86,'Mod-31 addition   /   Seven founder weights   /   After 10 fresh-weight handoffs',
         size=11,color=muted)
a,b=axs
a.set_title('A   Measured outcomes',loc='left',weight='bold',pad=13)
b.set_title('B   Paired change vs. 0% founder',loc='left',weight='bold',pad=13)
a.set(xlim=(84.0,97.2),ylim=(.045,.48),xlabel='Held-out arithmetic accuracy (%)',
      ylabel='Causal reliance on inherited mode (nats)')
b.set(xlim=(-11.0,1.75),ylim=(-.029,.387),xlabel='Change in arithmetic accuracy (pp)',
      ylabel='Change in causal reliance (nats)')
b.axvspan(-2,1.75,ymin=(.10+.029)/(.387+.029),color='#e5f5ed',zorder=0)
b.axhline(.10,c='#6c9885',lw=.9,ls=':',zorder=1)
b.axvline(-2,c='#6c9885',lw=.9,ls=':',zorder=1)
b.text(.975,.95,'Preset balance region',ha='right',va='top',transform=b.transAxes,
       color='#267763',size=9)
for ax in axs: ax.grid(True, lw=.8)
sel=np.flatnonzero(nd)
sel=sel[np.argsort(mu[sel,0])]
a.plot(*mu[sel].T,color=blue,ls=(0,(3,3)),lw=1.15,label='Frontier of measured means',zorder=2)
offsets=[(8,-8),(10,3),(9,4),(8,7),(7,11),(-3,15),(-7,12)]
for ax, ys, intervals in [(a,mu,ci),(b,delta,ci_rel)]:
    for i,d in enumerate(doses):
        point=ys[i]
        color = teal if d in (5,10) else (muted if d==0 else blue)
        err = np.maximum(0,np.stack([point-intervals[0,i],intervals[1,i]-point]))
        ax.errorbar(*point,xerr=err[:,0:1],yerr=err[:,1:2],fmt='none',ecolor=color,
                    alpha=.60,capsize=2,elinewidth=1,zorder=3)
        ax.scatter(*point,s=62 if d in (5,10) else 46,facecolor='white' if d==0 else color,
                   edgecolor=color if d==0 else 'white',linewidth=1.1,zorder=4)
        ox,oy=offsets[i]
        ax.annotate(f'{d}%',point,xytext=(ox,oy),textcoords='offset points',
                    ha='right' if ox<0 else 'left',va='center',fontsize=9,color=color,
                    weight='bold' if d in (5,10) else 'normal',zorder=5)
a.legend(loc='lower left',frameon=False,labelcolor=muted,fontsize=9,borderpad=0)
fig.text(.092,.103,'Bars: marginal 95% bootstrap intervals. Right panel pairs doses within each seed block.',
         color=muted,size=9)
fig.text(.092,.06,'15 paired seed blocks across 3 fixed splits. Frontier segments connect tested doses only; they do not imply interpolation.',
         color=muted,size=9)
for ext in ('png','pdf'):
    fig.savefig(root / f'Founder_Blend_Pareto.{ext}',dpi=220)


