"""Turn the phase-lineage assay and trained-only repair manipulation into a report and figure."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'transformer_runs'/'transformer_full_interp'
P=D/'decoder'
q=pd.read_csv(P/'decoder_phase_repair.csv')
c=pd.read_json(P/'channel_forks'/'results.json')
f=pd.read_json(P/'phase_lineage'/'results.json')
assert len(q)==120 and len(c)==50 and len(f)==40
boot=np.array(list(__import__('itertools').product(range(5),repeat=5)))
pv=lambda x: f'{x:.1%}'
def contrast(g,edited,base):
    u=(g.groupby('root')[edited].mean()-g.groupby('root')[base].mean()).values
    assert len(u)==5
    lo,hi=np.quantile(u[boot].mean(1),[.025,.975])
    return f'{100*u.mean():+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]'
p=c[c.variant=='counterfactual_phase']
l=pd.concat([p.assign(g=10,foil_accuracy=p.counterfactual_accuracy)[['root','k','g','foil_accuracy']],f[f.arm=='counterfactual_phase'][['root','k','g','foil_accuracy']]],ignore_index=True)
s=l.groupby('g').foil_accuracy.mean()
edit=q[q.arm=='counterfactual_phase']
root=edit.groupby(['root','g'])[['native','estimated_output','estimated_input_A','reverse_control_output']].mean().reset_index()
checks=edit[['root','k','g','est','tgt']].drop_duplicates()
phase=f.groupby(['arm','g']).val_phase.mean()
L=['# Repairing the inherited answer offset without retraining','','A one-time G10 packet phase shift supplied a known wrong-answer rule. The two next students were trained from scratch on correct hard labels and the normal immediate-parent packet, with no further phase shifts. The separate diagnostic below estimates the offset from the final student’s training packet only. It then edits either one operand’s input Fourier plane or just the output harmonic at inference. The opposite-direction readout edit has the same angle magnitude and serves as a directional control.','','| Generation | Shifted answer chosen | True answer, unedited | True answer, train-estimated readout correction | True answer, train-estimated operand correction | Opposite-direction readout control | Readout rescue vs native (95% descriptive) |','|---|---|---|---|---|---|---|']
for g,group in root.groupby('g'):
    u=group.mean(numeric_only=True)
    L.append(f'| {g} | {pv(s[g])} | {pv(u.native)} | {pv(u.estimated_output)} | {pv(u.estimated_input_A)} | {pv(u.reverse_control_output)} | {contrast(group,"estimated_output","native")} |')
L+=['',f'The training-derived offset matched the injected offset in {int((checks.est==checks.tgt).sum())}/{len(checks)} checkpoint-mode endpoints. Accuracy is evaluated on frozen models and original validation pairs only. Two new-wording templates per mode are aggregated inside each root. This is a diagnostic repair, not an autonomous detection result: estimation uses known correct training answers and the candidate Fourier index.',
    '', 'The joint shift-and-rescue result tests whether training created a broken arithmetic solver or a functioning solver with a translated answer convention. It does not imply the rest of the internal circuit, its weights or its adaptation process were inherited. The same strongly weighted engineered target can anchor clean or wrong behavior; the result is conditional on that channel and loss.',
    '','![Persistence and reversibility of a one-time packet phase shift](08_Phase_pulse_and_repair.png)']
(D/'Decoder_Phase_Repair.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold'})
fig,ax=plt.subplots(1,2,figsize=(12.4,4.4),layout='constrained')
seq=root.groupby('g').mean(numeric_only=True)
ax[0].plot(s.index,100*s,'o-',label='Wrong branch: predicted shifted answer',color='#D87535')
ax[0].plot(seq.index,100*seq.native,'o-',label='Wrong branch: true answer',color='#6951A2')
clean=q[q.arm=='analytic_matched'].groupby('g').native.mean()
ax[0].plot(clean.index,100*clean,'o-',label='Unshifted control: true answer',color='#076D80')
ax[0].set_title('One phase pulse persists without another edit',loc='left');ax[0].set_xticks((10,11,12));ax[0].set_xlabel('Generation');ax[0].set_ylabel('Validation accuracy (%)');ax[0].legend(frameon=False,loc='center left',fontsize=9)
for key,col,mk in [('estimated_output','#076D80','o'),('estimated_input_A','#228F62','s'),('reverse_control_output','#D87535','^')]:
    ax[1].plot(seq.index,100*seq[key],marker=mk,label=key.replace('_',' '),color=col)
ax[1].set_title('Estimate offset on train, undo on validation',loc='left');ax[1].set_xticks((10,11,12));ax[1].set_xlabel('Generation');ax[1].set_ylabel('True validation accuracy (%)');ax[1].legend(frameon=False,loc='center left',fontsize=9)
for a in ax:a.set_ylim(-2,105);a.grid(alpha=.2)
fig.savefig(D/'08_Phase_pulse_and_repair.png',dpi=150);plt.close(fig)
print('\n'.join(L))

