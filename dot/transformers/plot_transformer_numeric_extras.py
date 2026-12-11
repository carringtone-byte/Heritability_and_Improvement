"""Render numeric full-validation scale and matched teacher/updater figures."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformer_numeric_causal_census import OUT

def figures():
    rr=json.loads((OUT/'numeric_full_validation_rank.json').read_bytes())
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    p=[31,61,127,251,499,997]
    def pooled(g,group,name):
        return [np.mean([r[group][name] for r in rr if r['p']==i and r['generation']==g and not r['family'].endswith('12k')]) for i in p]
    for axis,field in zip(axs[:2],['top1','top20']):
        for g in [1500,3000,6000]:
            axis.plot(p,np.maximum(.00004,pooled(g,'validation',field)),marker='o',label=f'{g:,} updates')
        axis.plot(p,pooled(6000,'validation_label_shuffle',field),color='.4',linestyle='--',label='Shuffled labels (6k)')
        axis.legend(fontsize=8)
        axis.set(yscale='log',ylabel='Fraction of validation rows',title=f'{field.title()} accuracy')
    for metric,name in [('phase_cos_native','Top-1 phase proximity'),('phase_cos_fft','Output harmonic phase')]:
        axs[2].plot(p,pooled(6000,'validation',metric),marker='o',label=name)
        axs[2].plot(p,pooled(6000,'validation_label_shuffle',metric),color='.5',linestyle='--')
    axs[2].set(ylabel='Mean phase cosine',title='Phase coherence at 6k')
    axs[2].legend(fontsize=8)
    for a in axs: a.set(xscale='log',xlabel='Modulus');a.set_xticks(p,[str(z) for z in p]);a.grid(alpha=.2)
    fig.savefig(OUT/'Numeric_Scaling_Validation_Rank.png',dpi=180);plt.close(fig)
    data=json.loads((OUT/'numeric_paired_contrasts.json').read_bytes())
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    labels=['Native accuracy','Target-only accuracy','Target phase redirection','Dynamic routing sensitivity']
    e2=[data['contrasts'][k] for k in ['e2_recent_teacher_acc','e2_recent_teacher_target_readout','e2_recent_teacher_shift','e2_recent_teacher_routing']]
    v=np.array([[d[x] for x in ['mean','low','high']] for d in e2])*100
    es=data['e5_learned_minus_frozen']
    u=np.array([es[w] for w in ['accuracy','target_only','KV','routing_dependence']])*100
    for a,arr,title in zip(axs,[v,u],['E2: recent vs founder teacher (4 roots)','E5: learned vs frozen updater policy (5 roots)']):
        colors=['#185c75' if v>0 else '#b93631' for v in arr[:,0]]
        i=np.arange(4)
        a.barh(i,arr[:,0],color=colors,alpha=.85)
        a.errorbar(arr[:,0],i,xerr=[arr[:,0]-arr[:,1],arr[:,2]-arr[:,0]],fmt='none',color='.22',capsize=4)
        a.axvline(0,color='.3',lw=1)
        a.set_yticks(i,labels);a.set(xlabel='Matched validation difference (percentage points)',title=title)
        a.grid(alpha=.2,axis='x');a.invert_yaxis()
    fig.savefig(OUT/'Numeric_Teacher_Updater_Tradeoff.png',dpi=180);plt.close(fig)
    print('numeric rank and teacher/updater figures generated')

if __name__=='__main__':figures()

