"""Render archived numeric causal census without touching model/test files."""
from pathlib import Path
from collections import defaultdict, Counter
import json, math, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformer_numeric_causal_census import OUT,BASE

def load(path):return json.loads(path.read_bytes())
def means(rows,f):return float(np.mean([f(r) for r in rows]))
A=lambda k: lambda r:r['accuracy'][k]
P=lambda k: lambda r:r['phase'][k][0]
K=lambda branch: lambda r:float(np.mean([s[0] for s in r['kv'][branch]]))
D=lambda left,right: lambda r: A(left)(r)-A(right)(r)
best1=lambda r:max(r['coalition_accuracy']['values'][i] for i in [1,2,4,8])
best2=lambda r:max(r['coalition_accuracy']['values'][i] for i in [3,5,6,9,10,12])
high=lambda r:sum(r['coalition_phase']['order_abs'][1:])/max(sum(r['coalition_phase']['order_abs']),1e-10)
best3=lambda r:max(r['coalition_accuracy']['values'][i] for i in [7,11,13,14])
normloss=lambda name:lambda r:(math.log(r['p'])-r['ce'][name])/math.log(r['p'])
coef=lambda r:abs(P('pre')(r))/max(abs(P('mlp')(r))+abs(P('pre')(r)),1e-10)
def rootmetric(rows,f):
    by=defaultdict(list)
    for r in rows:by[r['root']].append(f(r))
    return {r:float(np.mean(v)) for r,v in by.items()}
def interval(vals):
    v=np.array(list(vals)); n=len(v); g=np.random.default_rng(273918)
    return (float(v.mean()),*[float(x) for x in np.quantile(v[g.integers(n,size=(20000,n))].mean(1),[.025,.975])])
def paired(rows,f,other=None):
    a=rootmetric(rows,f)
    if other is not None:
        b=rootmetric(other,f); assert a.keys()==b.keys()
        a={k:a[k]-b[k] for k in a}
    mu,lo,hi=interval(a.values());return dict(mean=mu,low=lo,high=hi,roots=a)
def flatten(r):return [r['family'],r['p'],r['root'],r['mode'],r['generation'],r['arm'],r['n'],r['path'],r['sha256'],r['verified_archival_hash'],r['dominant'],r['target']]+[r['accuracy'][k] for k in ['full','pre','mlp','frozen','uniform','target_only']]+[r['phase'][k][0] for k in ['pre','mlp','full','frozen']]+[K(k)(r) for k in ['target_K','target_V','target_KV','rival_KV']]+[best1(r),best2(r),best3(r),high(r)]
def fnum(x):return f"{100*x:.1f}%"
def pp(x):return f"{100*x:+.1f} pp"
def contrast(x):return f"{pp(x['mean'])} [{pp(x['low'])}, {pp(x['high'])}]"
def render():
    rows=[json.loads(s) for s in (OUT/'numeric_full.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows)==len({r['path'] for r in rows})
    by=defaultdict(list)
    for r in rows:by[(r['family'],r['generation'],r['arm'])].append(r)
    get=lambda fam,g,arm:by[(fam,g,arm)]
    packet='p31_packet_g10'; l='early_live'; c='continuous_live'; rp='early_replay'; sh='early_shuffle'
    families=Counter(r['family'] for r in rows)
    (OUT/'numeric_counts.json').write_text(json.dumps(families,indent=2),encoding='utf-8')
    with (OUT/'numeric_per_model.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow('family p root intended_mode stage arm validation_n path sha256 verified_archive dominant chosen_mode full pre MLP frozen uniform target_only phase_pre phase_mlp phase_full phase_frozen K V KV rival_KV oracle_best1 oracle_best2 oracle_best3 phase_high_order_share'.split())
        w.writerows(flatten(r) for r in rows)
    bank='e5_sixhour_bank'; pol=load(BASE/bank/'locked_policy.json')
    rr={(r['root'],r['mode'],int(r['arm'][6:])):r for r in rows if r['family']==bank}
    eps=defaultdict(list)
    measures=[A('full'),A('frozen'),A('target_only'),K('target_K'),K('target_V'),K('target_KV'),D('full','frozen')]
    for ep in pol['episodes']:
        r,k=ep['root'],ep['mode']; q=np.asarray(ep['weights']); vals=np.array([[f(rr[r,k,j]) for f in measures] for j in range(8)])
        assert np.allclose(q.sum(-1),1)
        eps[r].append(q@vals)
    e5={r:np.mean(x,axis=0) for r,x in eps.items()}
    e5mu=np.mean(list(e5.values()),axis=0)
    e5diff={name:interval([mat[2,i]-mat[1,i] for mat in e5.values()]) for i,name in enumerate(('accuracy','frozen','target_only','K','V','KV','routing_dependence'))}
    e2='e2_sixhour_pilot'; fac=[r for r in rows if r['family']==e2 and r['generation']==11]
    src0=[r for r in fac if r['arm'][-1]=='0'];src1=[r for r in fac if r['arm'][-1]=='1']
    stats={'p31_early_full_minus_frozen':paired(get(packet,10,l),D('full','frozen')),
      'p31_continuous_frozen_minus_uniform':paired(get(packet,10,c),D('frozen','uniform')),
      'p31_early_rival_minus_target_shift':paired(get(packet,10,l),lambda r:K('rival_KV')(r)-K('target_KV')(r)),
      'p31_early_full_minus_mlp':paired(get(packet,10,l),D('full','mlp')),
      'p31_continuous_full_minus_pre':paired(get(packet,10,c),D('full','pre')),
      'p31_early_replay_minus_live_target_only':paired(get(packet,10,rp),A('target_only'),get(packet,10,l)),
      'p31_replay_minus_early_route_reliance':paired(get(packet,10,rp),D('full','frozen'),get(packet,10,l)),
      'e2_recent_teacher_acc':paired(src1,A('full'),src0),'e2_recent_teacher_target_readout':paired(src1,A('target_only'),src0),
      'e2_recent_teacher_shift':paired(src1,K('target_KV'),src0),'e2_recent_teacher_routing':paired(src1,D('full','frozen'),src0),
      'e3_live70_minus_live100_acc':paired(get('e3_sixhour',1,'live_70'),A('full'),get('e3_sixhour',1,'live_100')),
      'e3_live70_minus_live100_target_only':paired(get('e3_sixhour',1,'live_70'),A('target_only'),get('e3_sixhour',1,'live_100')),
      'p31_timing_early_minus_late_acc':paired(get('p31_packet_timing',9000,'early'),A('full'),get('p31_packet_timing',9000,'late')),
      'p31_timing_early_minus_late_target_only':paired(get('p31_packet_timing',9000,'early'),A('target_only'),get('p31_packet_timing',9000,'late')),
      'p31_timing_early_minus_late_routing':paired(get('p31_packet_timing',9000,'early'),D('full','frozen'),get('p31_packet_timing',9000,'late'))}
    (OUT/'numeric_paired_contrasts.json').write_text(json.dumps(dict(contrasts=stats,e5_learned_minus_frozen=e5diff,e5_root_arrays={r:v.tolist() for r,v in e5.items()}),indent=2),encoding='utf-8')
    records=['# Numeric Transformer causal census','',
     f'{len(rows):,} checkpoint files across {len(families)} archived run directories, {sum(r["verified_archival_hash"] for r in rows):,} independently matched to a previously recorded checkpoint hash; SHA-256 recorded for every analyzed file. All interventions are frozen-weight, original validation only. For larger runs one fixed seed-keyed sample of up to 1,024 validation pairs is used, paired across that root’s checkpoints and conditions. No retraining or held-out rescoring.',
     '',
     '## Questions and interventions','',
     '1. **Does attention calculate the sum or route representations for the MLP?** Decompose the actual output exactly into tied-readout attention-residual and MLP terms, then freeze each head to symmetric training-mean slot weights (readout slot retains its mean). With fixed gates the pre-MLP logits are exactly additive across operands; the nonlinear MLP can still combine them. Uniform attention is a separate, stronger perturbation. Comparing native and frozen does not estimate a local attribution: freezing moves the MLP off its native input distribution.',
     '2. **Are heads individually useful or a causal coalition?** Exhaust all 16 head masks; decompose native-minus-no-head output utility and aligned real Fourier coefficient by exact Möbius/Shapley. Report strongest one/two-head performance descriptively (selected on validation), and the share of absolute phase interaction mass above order one. Mask interactions are not unique natural attributions and accuracy interactions can arise at argmax even with additive logits.',
     '3. **Is a measured Fourier mode carried by content or routing?** On one operand only, shift the target embedding plane by ±one phase bin before the K or the V projection, or both. Use the same edit on the strongest alternative selected using a 1,536-row-max training sample after subtracting fixed output biases. Score exact modular-change predictions on every row plus the originally correct subset. Lexicographic ordering of operands is kept across all arms; one operand means first in the stored unordered representation. A failed redirection does not imply no causal necessity.',
     '4. **Do changes to the teacher, blend or updater change circuit dependence?** Reuse the original E2 matched 2×2×2 teacher-source cells, E3 complete paired intervention blocks, and E5 frozen controller policy weights over independent recipe replicas. E5 is a weighted comparison of fixed models, not a probe of updater internals.',
     '5. **When does circuit competence emerge as modulus grows?** Apply the same operations to audited fixed-budget calibration snapshots at six scales plus two mod-251 budgets; separate failure to learn arithmetic from measured dependence in runs that did learn. No scaling exponent inferred from censored runs.',
     '',
     '## Packet G10: matched validation comparison','',
     '| Arm | Native | Pre-MLP only | MLP only | Mean route | Uniform route | Target readout alone | Target K / V / both | Rival both | Oracle best one / two / three heads |',
     '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in [l,c,rp,sh]:
        r=get(packet,10,arm)
        vals=[means(r,A(x)) for x in ['full','pre','mlp','frozen','uniform','target_only']]
        kv=[means(r,K('target_'+x)) for x in ['K','V','KV']]
        records.append('| '+arm+' | '+' | '.join(fnum(x) for x in vals)+' | '+' / '.join(map(fnum,kv))+' | '+fnum(means(r,K('rival_KV')))+' | '+fnum(means(r,best1))+' / '+fnum(means(r,best2))+' / '+fnum(means(r,best3))+' |')
    records.extend(['','Differences use independent root blocks (mode and replicate rows within blocks are pooled). Percentile bootstrap intervals are descriptive, especially for two- and three-root comparisons. Selection of the best head mask and post hoc contrasts are exploratory.',''])
    records.extend(f'- **{k.replace("_"," ")}:** {contrast(v)} ({len(v["roots"])} roots).' for k,v in stats.items())
    records.extend(['','## Prior E1 branches, earlier dose and timing','',
      '| Archive / stage | Arm | Fits | Native | Frozen route | MLP only | Target alone | V / KV redirection |',
      '|---|---|---:|---:|---:|---:|---:|---:|'])
    for fam,g in [('e1_locked',10),('e1_mod31_hard_correction',10),('e1_scale_p61_confirm',10),('e1_scale_p127_dev_half_indep',1),('e1_scale_p127_dev_split_wd',1),('p31_dose_duration',9000),('p31_packet_timing',9000)]:
        for arm in sorted(a for fa,gg,a in by if fa==fam and gg==g):
            r=get(fam,g,arm)
            records.append(f'| {fam} / {g} | {arm} | {len(r)} | '+ ' | '.join(fnum(means(r,A(x))) for x in ['full','frozen','mlp','target_only'])+' | '+' / '.join(fnum(means(r,K('target_'+x))) for x in ['V','KV'])+' |')
    records.extend(['','## E5: where do controller gains come from?','',
      'Expected outcomes under originally locked policy distributions, evaluated on replica-1 validation, not on the probe replica or the outer test. Roots, not contextual episodes, determine the uncertainty.','',
      '| Policy | Arithmetic | Fixed route | Target readout alone | Target joint K/V | Routing dependence |','|---|---:|---:|---:|---:|---:|'])
    for i,name in enumerate(pol['arms']):
        records.append('| '+name+' | '+' | '.join(fnum(e5mu[i,j]) for j in [0,1,2,5,6])+' |')
    records.extend(['','Learned G10 minus frozen G0: '+ '; '.join(f'{k} {pp(mu)} [{pp(lo)}, {pp(hi)}]' for k,(mu,lo,hi) in e5diff.items())+'.','',
      '## Scaling: stage-6000 fixed budget and mod-251 extension','',
      '| Mod | Steps | Validation sample / seed | Accuracy | MLP only | Mean route | Uniform route | Utility above chance (fraction of uniform CE) |',
      '|---:|---:|---:|---:|---:|---:|---:|---:|'])
    scale=[r for r in rows if r['arm']=='arithmetic']
    for p in [31,61,127,251,499,997]:
        for g in ([6000,12000] if p==251 else [6000]):
            r=[s for s in scale if s['p']==p and s['generation']==g and (g!=6000 or not s['family'].endswith('12k'))]
            records.append(f'| {p} | {g} | {r[0]["n"]} | '+' | '.join(fnum(means(r,A(x))) for x in ['full','mlp','frozen','uniform'])+' | '+fnum(means(r,normloss('full')))+' |')
    records.extend(['','## Interpretation limits','',
      '- Accuracy of a single harmonic is stricter than its spectral power and sensitive to small phase errors at large modulus. Key/value redirection is an even stronger sufficiency test than deletion. Failure to redirect does not rule out a distributed dependence.',
      '- Train-mean routing retains a constant role-specific gate, not all learned routing. The projection controls used in the sentence models are absent from this numeric analysis; the two architectures are not statistically pooled.',
      '- G1 replay and early-live are byte-identical fit aliases in the archive; roots, not path or mode count, support inference. All compatible G10 packet cells are shown. Hard control after G1 comes exclusively from the corrected run; mislabeled originals are excluded.',
      '- Non-G10 calibration analyses do not show causal inheritance. The procedure uses frozen artifacts rather than new randomizations; many comparisons are exploratory and no multiplicity-adjusted significance claim is made.',
      '',
      '## Artifacts','',
      '- Raw JSONL has all 16 coalition scores, Möbius coefficients and Shapley values; signed complex phase statistics and both directional rotation tests; paths, digests and sample counts.',
      '- CSV gives model-level numerical summaries. JSON gives paired contrasts and individual root estimates. Figure shows intervention trajectories and scaling.',
      ''])
    (OUT/'Numeric_Transformer_Causal_Census.md').write_text('\n'.join(records),encoding='utf-8')
    plt.rcParams.update({'font.size':9})
    fig,axs=plt.subplots(2,3,figsize=(13,7.9),layout='constrained')
    for arm in [l,c,rp,sh]:
        xx=list(range(1,11))
        for ax,f in [(axs[0,0],A('full')),(axs[0,1],A('target_only')),(axs[0,2],D('full','frozen'))]:
            ax.plot(xx,[100*means(get(packet,g,arm),f) for g in xx],marker='.',label=arm)
    axs[0,0].set(ylabel='Validation accuracy (%)',title='A  Numeric packet competence');axs[0,0].legend(fontsize=7)
    axs[0,1].set(ylabel='Target-only accuracy (%)',title='B  Intended output harmonic')
    axs[0,2].set(ylabel='Native minus fixed-route (pp)',title='C  Dependence on dynamic routing')
    for a in axs[0]:a.set(xlabel='Generation')
    x=np.arange(4);w=.16
    for j,(name,f) in enumerate([('K only',K('target_K')),('V only',K('target_V')),('K and V',K('target_KV')),('Alternative K+V',K('rival_KV'))]):
        axs[1,0].bar(x+(j-1.5)*w,[100*means(get(packet,10,a),f) for a in [l,c,rp,sh]],width=w,label=name)
    axs[1,0].set_xticks(x,['early','cont.','replay','shuffle']);axs[1,0].legend(fontsize=7);axs[1,0].set(ylabel='Predicted shift (%)',title='D  G10: where does phase travel?')
    for arm in [l,c,rp,sh]:
        r=get(packet,10,arm)
        axs[1,1].plot([0,1,2,3,4],[100*means(r,f) for f in [best1,best2,best3,A('full'),A('mlp')]],marker='o',label=arm)
    axs[1,1].set_xticks([0,1,2,3,4],['Best 1','Best 2','Best 3','All 4','MLP logit']);axs[1,1].set(ylabel='Validation accuracy (%)',title='E  Sparse masks vs native MLP readout')
    m=[31,61,127,251,499,997]
    for name in ['full','mlp','frozen','uniform']:
        q=[]
        for p in m:
            rr=[u for u in scale if u['p']==p and u['generation']==6000 and not u['family'].endswith('12k')]
            q.append(100*means(rr,A(name)))
        axs[1,2].plot(m,q,marker='o',label=name)
    axs[1,2].set_xscale('log',base=2);axs[1,2].set_xticks(m,[str(p) for p in m]);axs[1,2].legend(fontsize=7);axs[1,2].set(xlabel='Modulus',ylabel='Validation accuracy (%)',title='F  Circuit competence at fixed budget')
    for a in axs.flat:a.grid(alpha=.22)
    fig.savefig(OUT/'Numeric_Transformer_Causal_Census.png',dpi=180);plt.close(fig)
    print(len(rows),len(families),OUT)
    for k,v in stats.items(): print(k,contrast(v),flush=True)
    print('E5 G10-G0',e5diff)
if __name__=='__main__':render()

