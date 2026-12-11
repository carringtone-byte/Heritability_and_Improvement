"""Render staged competence results. Score intervals are conditional on each task bank."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results'
d=json.loads((R/'competence_locked_ridge_summary.json').read_bytes())
fmt=lambda a:f'{a[0]:+.5f} [{a[1]:+.5f}, {a[2]:+.5f}]'
pct=lambda x:f'{100*x:.2f}%'
t=['# Competence-controlled RSI-3 follow-up','',
   'This staged report covers completed locked scales only. The earlier negative run and the exploratory five-root pilot are separate. Bootstrap intervals resample paired independent updater roots, conditional on the fixed arithmetic task banks.','',
   '| Modulus | Roots | Fixed-recipe accuracy | G10 policy accuracy | G10−G0 common-stock gain (95% CI) | G10−fixed meta | Competence and improvement gate | Strong gate |',
   '|--:|--:|--:|--:|:--|:--|:--|:--|']
for r in d:
 t.append(f"|{r['modulus']}|{r['n']}|{pct(r['competence_reference']['accuracy'])}|{pct(r['terminal_policy']['accuracy'][0])}|{fmt(r['primary'])}|{fmt(r['beats']['fixed_meta'])}|{'pass' if r['gate'] else 'not met'}|{'pass' if r['strong_gate'] else 'not met'}|")
for r in d:
 t.extend(['',f"## Mod {r['modulus']}",'',
   f"- Common-stock G0 gain: {fmt(r['baseline_gain'])}; G10: {fmt(r['terminal_gain'])}. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.",
   f"- Against shuffled meta feedback: {fmt(r['beats']['shuffled_meta'])}.",
   f"- On freshly updated stock, G10 vs G0 accuracy (fraction): {fmt(r['outer_delta']['accuracy'])}; signed Fourier ablation effect (nats): {fmt(r['outer_delta']['causal_nats'])}; joint success probabilities: {fmt(r['outer_delta']['joint_success'])}.",
   f"- Change in spending to achieve the joint goal, with failures charged full horizon: {fmt(r['outer_delta']['cost_incl_failure'])}. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time."])
 if 'component_advantage' in r:
  t+=['- **Swap controls** (G10 minus each counterfactual): '+', '.join(f'{a}: {fmt(x)}' for a,x in r['component_advantage'].items())+'.']
 if 'transfer_31' in r['beats']:
  t+=['- Target-retrained G10 minus frozen transferred mod-31 G10: '+fmt(r['beats']['transfer_31'])+'.']
 t+=['- **Probe scaling** (G10 minus G0): '+', '.join(f"{q}: {fmt(z['recursive'])}" for q,z in r['probe_scaling'].items())+'.']
t+=['','## Interpretation','',
    'The strong gate separates a reversal versus the updater’s founder from a distinctive advantage of self-application over an externally fixed, equally fed meta-update. Even a strong result is bounded to this arithmetic family and finite premeasured recipe bank. A result below the fixed-recipe competence floor is not evidence about learning at that scale in the competent regime. No scaling exponent is inferred from censored outcomes.']
(R/'RSI3_Competence_Staged_Report.md').write_text('\n'.join(t)+'\n',encoding='utf8')
fig,axs=plt.subplots(1,2,figsize=(11.4,4.2),layout='constrained')
ps=[x['modulus'] for x in d]
for k,color in [('recursive','#304fa5'),('fixed_meta','#2e866c'),('shuffled_meta','#cf664f')]:
 x=[r['primary'] if k=='recursive' else r['beats'][k] for r in d]
 a=[z[0] for z in x]
 axs[0].errorbar(ps,a,yerr=[[z[0]-z[1] for z in x],[z[2]-z[0] for z in x]],label=('G10 − G0' if k=='recursive' else 'G10 − '+k.replace('_',' ')),marker='o',capsize=3,color=color)
axs[0].axhline(0,color='.65',lw=1);axs[0].set_xscale('log');axs[0].set_xticks(ps,labels=ps);axs[0].set(xlabel='Modulus',ylabel='Common-stock utility gain difference');axs[0].legend(fontsize=8)
for p,r in zip(ps,d):
 qs=[int(q) for q in r['probe_scaling']]
 x=[v['recursive'] for v in r['probe_scaling'].values()]
 line=axs[1].plot(qs,[z[0] for z in x],marker='o',label=f'mod {p}')[0]
 axs[1].fill_between(qs,[z[1] for z in x],[z[2] for z in x],alpha=.14,color=line.get_color())
axs[1].axhline(0,color='.65',lw=1);axs[1].set_xscale('log',base=2);axs[1].set_xticks([2,4,8,16,32],labels=[2,4,8,16,32]);axs[1].set(xlabel='Paired feedback probes',ylabel='G10 − G0');axs[1].legend(fontsize=8)
fig.savefig(R/'RSI3_Competence_Scaling.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(len(d),1,figsize=(7,3.3*len(d)),squeeze=False,layout='constrained')
for r,(a,) in zip(d,ax):
 for label,marker in [('recursive','o'),('fixed_meta','^'),('first_order','s'),('shuffled_meta','d')]:
  z=[f for f in r['frontier'] if f['arm']==label and f['g']==10]
  a.scatter([j['accuracy'] for j in z],[j['causal_nats'] for j in z],c=[j['spend'] for j in z],
            s=[110 if j['pareto'] else 46 for j in z],edgecolors=['k' if j['pareto'] else 'none' for j in z],
            cmap='cividis',vmin=.125,vmax=1.,marker=marker,label=label.replace('_',' '))
 a.set(title=f"Mod {r['modulus']}: color = fraction of training budget",xlabel='Expected held-out accuracy',ylabel='Fourier reliance (nats)');a.legend(fontsize=8,loc='best')
fig.colorbar(ax[0,0].collections[0],ax=ax, label='Fraction of assigned horizon spent')
fig.savefig(R/'RSI3_Competence_Pareto.png',dpi=180)


# Additional absolute-step Pareto analysis with paired uncertainty.
from pareto_efficiency import main as render_efficiency
render_efficiency()

from weight_inventory import main as inventory_weights
inventory_weights()
