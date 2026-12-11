"""Report copied-gate and phase-mediation interventions; evidence bundle."""
from collections import defaultdict,Counter
from pathlib import Path
import json, zipfile, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_transformer_numeric_causal_census import OUT,BASE,paired,fnum,pp,contrast,means
def gacc(n):return lambda r:r[n][0]
def gcontrast(l,r):return lambda row:gacc(l)(row)-gacc(r)(row)
def phase(i,k='selected'):return lambda r:np.mean([x['accuracy'][i] for x in r['phase_'+k]])
def main():
    rows=[json.loads(s) for s in (OUT/'numeric_gate_borrowing.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows)==278
    names=['same_sum','same_difference','neither']
    banks=defaultdict(list)
    for r in rows:banks[(r['family'],r['generation'],r['arm'])].append(r)
    packet='p31_packet_g10'; live='early_live'; replay='early_replay'; cont='continuous_live'; sh='early_shuffle'; p61='e1_scale_p61_confirm'; p127='e1_scale_p127_dev_half_indep'
    specs=[(packet,0,'founder'),*[(packet,10,a) for a in [live,cont,replay,sh]],*[(p61,10,a) for a in ['hard','soft','replay','shuffle']],
           *[(p127,1,a) for a in ['hard','soft','replay','shuffle']]]
    rows_for = {key:banks[key] for key in specs}
    a0=lambda r:r['native_acc']
    estimates={}
    lines=['# When can a Transformer borrow its arithmetic gates?',
    '',
    f'{len(rows)} audited-by-census checkpoint paths; frozen weights and original validation examples only. No retraining or held-out rescoring.',
    '',
    'An attention residual r enters the numeric Transformer MLP. Its preactivation x = W_in r is converted to ReLU(x) = x times the binary gate 1[x>0]. For each validation example, keep its residual and preactivation values, but replace only this binary gate with that of an independently chosen training example. Eight deterministic donor draws per condition are averaged. Donors have either the **same modular sum and a different folded modular difference**, the **same folded difference and a different sum**, or **neither**. Training and validation use disjoint unordered operand pairs. The same-sum donor does not share either operand with the recipient: sharing one would force the other operand to match. No same-sum/same-difference condition exists on distinct unordered pairs at these odd primes.',
    '',
    'This is a causal perturbation of a hybrid network, not a deployable rule: donor choices depend on arithmetic labels. It asks whether gates from a different input can be used without destroying the arithmetic. Matching gate swaps is not attention patching or full-neuron copying; the recipient supplies magnitudes throughout. No neuron alignment across fits is assumed.',
    '',
    '| Family / stage | Arm | Native | Same-sum gate | Same-difference gate | Neither | Same-sum minus neither, root-paired |',
    '|---|---|---:|---:|---:|---:|---:|']
    for key,r in rows_for.items():
        fam,g,arm=key
        vals=[means(r,a0)]+[means(r,gacc(n)) for n in names]
        pair=paired(r,gcontrast('same_sum','neither'))
        estimates['/'.join(map(str,key))]=dict(sum_vs_neither=pair,
            sum_vs_diff=paired(r,gcontrast('same_sum','same_difference')),
            same_diff_vs_neither=paired(r,gcontrast('same_difference','neither')))
        lines.append(f'| {fam} / {g} | {arm} | '+' | '.join(map(fnum,vals))+f' | {contrast(pair)} |')
    # Equality of masks is unnecessary: test whether the distinct replacement pattern is useful.
    lines.extend(['','### Phase edit: move magnitudes or move gates?','',
    'Rotate the strongest training-selected input Fourier plane of one operand before K and V. Let r0,x0,g0 denote the original attention residual, preactivation and gate, and r1,x1,g1 those under the rotation. Compile all four counterfactuals:',
    '',
    '- **Both move:** r1,x1,g1 (normal shifted computation).',
    '- **Gates fixed:** r1,x1,g0.',
    '- **Gates only move:** r0,x0,g1.',
    '- **Neither moves:** r0,x0,g0.',
    '',
    'The difference in each condition is measured in logits; the mixed difference is exact. Below are mean exact predicted retargeting rates for ±one phase bin across all validation rows. Near-zero can mean no redirection or dependence on more than one mode, not a proof of no causal mechanism.',
    '',
    '| Family / stage | Arm | Both move | Gates fixed | Gates only move | Neither moves |',
    '|---|---|---:|---:|---:|---:|'])
    for key,r in rows_for.items():
        fam,g,arm=key
        lines.append(f'| {fam} / {g} | {arm} | '+' | '.join(fnum(means(r,phase(i))) for i in range(4))+' |')
    g0=banks[packet,0,'founder'];g10=banks[packet,10,live]
    rp=banks[p61,10,'replay'];soft=banks[p61,10,'soft']
    a=paired(g0,gcontrast('same_sum','neither'));b=paired(g10,gcontrast('same_sum','neither'))
    d=paired(rp,gacc('same_sum'),soft)
    retained=paired(g0,lambda r:phase(1)(r)-phase(0)(r))
    lines.extend(['','### What the controls say','',
      f'- Numeric founders retain almost all phase retargeting when their original ReLU gates are held fixed ({fnum(means(g0,phase(1)))} versus {fnum(means(g0,phase(0)))} normally; difference {contrast(retained)}). Changing only gates yields {fnum(means(g0,phase(2)))}. Their counterfactual phase motion travels through preactivation amplitudes and residual, not through a required gate-pattern flip. This is compatible with gates still being important for solving the original nonlinearity.',
      f'- Same-sum gate borrowing beats wrong-sum/unmatched donor borrowing by {contrast(a)} in numeric founders and {contrast(b)} in early-live G10. The G10 early-live line nevertheless has high native accuracy. Learned arithmetic and portability of a local linear region are distinct. Masks from a different-example same-sum donor help but do not fully determine the answer.',
      f'- At mod 61, borrowing same-sum gates is {contrast(d)} more effective in G10 founder-replay than the immediate-parent soft branch. The arithmetic path can preserve a preference while becoming less tolerant to substitutions in its local nonlinear gate pattern.',
      '- A borrowed gate can move an example off its native active region; the result is intervention-specific. Folded-difference and unmatched controls are not matched on every activation statistic. These assays distinguish causal portability from decodability, but do not identify Clock versus Pizza or establish a unique symbolic algorithm.',
      '- Nanda et al. describe modular-addition Fourier mechanisms ([primary paper](https://arxiv.org/abs/2301.05217)); Zhong et al. distinguish sum and operand-distance dependence in Clock and Pizza ([primary paper](https://arxiv.org/abs/2306.17844)). The contribution here is the matched causal gate-transport comparison across generations and teacher policies, not the existence of Fourier representations or a priority claim.',''])
    (OUT/'Numeric_Transformer_Gate_Borrowing.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'numeric_gate_contrasts.json').write_text(json.dumps(estimates,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
    selected=[(packet,0,'founder'),(packet,10,live),(packet,10,replay),(p61,10,'soft'),(p61,10,'replay'),(p127,1,'soft')]
    labels=['p31 G0','p31 G10 early','p31 G10 replay','p61 G10 live','p61 G10 replay','p127 G1 live']
    x=np.arange(len(selected));w=.2
    for i,(name,f) in enumerate([('native',a0)]+[(n,gacc(n)) for n in names]):
        axs[0].bar(x+(i-1.5)*w,[100*means(banks[k],f) for k in selected],w,label=name)
    axs[0].set_xticks(x,labels,rotation=32,ha='right');axs[0].set(ylabel='Arithmetic accuracy (%)',title='A  Exchange ReLU gating across examples');axs[0].legend(fontsize=7)
    for i,name in enumerate(['Both','Gates fixed','Gates only']):
        axs[1].bar(x+(i-1)*.24,[100*means(banks[k],phase(i)) for k in selected],.24,label=name)
    axs[1].set_xticks(x,labels,rotation=32,ha='right');axs[1].set(ylabel='Predicted redirection (%)',title='B  Can phase move without gate flips?');axs[1].legend(fontsize=7)
    for arm in [live,cont,replay,sh]:
        g=[1,2,5,10];q=[100*means(banks[packet,i,arm],gcontrast('same_sum','neither')) for i in g]
        axs[2].plot(g,q,marker='o',label=arm)
    axs[2].axhline(100*a['mean'],color='.5',ls='--',label='founder mean')
    axs[2].set(xlabel='Generation',ylabel='Same-sum gate advantage (pp)',title='C  Nonlinear portability through the lineage');axs[2].legend(fontsize=7)
    for ax in axs:ax.grid(alpha=.2,axis='y')
    fig.savefig(OUT/'Numeric_Transformer_Gate_Borrowing.png',dpi=180);plt.close(fig)
    scripts=['transformer_numeric_causal_census.py','report_transformer_numeric_causal_census.py','transformer_numeric_gate_borrowing.py','report_transformer_numeric_gate_borrowing.py','transformer_numeric_validation_rank.py','plot_transformer_numeric_extras.py','transformer_numeric_shortlist_phase.py','transformer_numeric_module_transplant.py']
    outputs=['Numeric_Transformer_Causal_Census.md','Numeric_Transformer_Causal_Census.png','Numeric_Transformer_Gate_Borrowing.md','Numeric_Transformer_Gate_Borrowing.png','numeric_counts.json','numeric_per_model.csv','numeric_full.jsonl','numeric_paired_contrasts.json','numeric_gate_borrowing.jsonl','numeric_gate_contrasts.json','Numeric_Scaling_Validation_Rank.md','Numeric_Scaling_Validation_Rank.png','numeric_full_validation_rank.json','Numeric_Teacher_Updater_Tradeoff.png','Numeric_Shortlist_Phase_Interventions.md','Numeric_Shortlist_Phase_Interventions.png','numeric_shortlist_phase.json','Numeric_Shared_Prefix_Module_Transplant.md','Numeric_Shared_Prefix_Module_Transplant.png','numeric_module_transplant.json','NUMERIC_EVIDENCE_README.md']
    check={}
    zpath=OUT/'Numeric_Transformer_Interp_Evidence.zip'
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f,rel in [(OUT/name,name) for name in outputs]+[(BASE.parent/name,'code/'+name) for name in scripts]:
            z.write(f,rel);check[rel]=hashlib.sha256(f.read_bytes()).hexdigest()
        z.writestr('artifact_hashes.json',json.dumps(check,indent=2))
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in check.items())
    print('validated gates, census, code and figure evidence',zpath,len(rows),zpath.stat().st_size)
    print('founder/native gates held',means(g0,phase(0)),means(g0,phase(1)))
    print('same sum vs neither',a,b)
    print('p61 replay minus soft gate accuracy',d)
if __name__=='__main__':main()

