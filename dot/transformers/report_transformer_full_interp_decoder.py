"""Generate exact paired summaries, figures and the decoder report section."""
from pathlib import Path
import json,itertools
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'transformer_runs'/'transformer_full_interp'
P=D/'decoder'
COLORS={'transport':'#076D80','guided':'#D87535','codec':'#6951A2','shuffled':'#737981','founder':'#222222'}
ARMS=tuple(COLORS)[:-1]
PHASES=('A','B','cancel','double','unequal')
WIND=('A','B','cancel','double')
ROOT='root'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
                    'axes.labelcolor':'#293C44','figure.facecolor':'white','axes.facecolor':'white','grid.alpha':.25})

def pct(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.1f} pp'
def avg(df,col='acc'):return float(df[col].mean())
def test(a,b,col='acc'):
    x=a.groupby(ROOT)[col].mean()-b.groupby(ROOT)[col].mean()
    v=x.dropna().values
    assert len(v)==5,(x,)
    m=np.array(list(itertools.product(range(5),repeat=5)))
    lo,hi=np.quantile(v[m].mean(axis=1),[.025,.975])
    return f'{pp(v.mean())} [{pp(lo)}, {pp(hi)}]',v.tolist()
def condition(z,f,s,a='transport'):
    return z[(z.family==f)&(z.condition==s)&(z.arm==a)]
def sec_table(z,f,rows,cols=ARMS):
    return tab(['Intervention',*cols],[[lbl,*[pct(avg(condition(z,f,c,a))) for a in cols]] for c,lbl in rows])
def tab(h,rows):
    return '\n'.join(['| '+' | '.join(map(str,h))+' |','|'+'|'.join(['---']*len(h))+'|',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
def fig(name,f):
    f.tight_layout();f.savefig(D/(name+'.png'),dpi=150,bbox_inches='tight');plt.close(f)
def bars(ax,lbl,vals,colors='#076D80'):
    pos=np.arange(len(lbl));ax.bar(pos,np.asarray(vals)*100,color=colors)
    ax.set_xticks(pos,lbl,rotation=18,ha='right');ax.set_ylim(0,105);ax.set_ylabel('Accuracy (%)');ax.grid(axis='y')
def forks(d):
    if not d.exists():return pd.DataFrame()
    a=pd.read_json(d)
    rs=[]
    for row in a.to_dict('records'):
        rr=row.get('score',row.get('native')); ref=row['reference'] if 'reference' in row else row['ref']
        rs.append(dict(row,**{'acc':rr['acc'],'strong':bool(rr['strong']),'lex_shift':rr['lex_shift'],'output_shift':rr['shift'],'refacc':ref['acc']}))
    return pd.DataFrame(rs)
def main():
    a=pd.read_json(P/'decoder_audit.jsonl',lines=True);c=pd.read_json(P/'decoder_stress.jsonl',lines=True)
    w=pd.read_json(P/'decoder_winding.jsonl',lines=True)
    assert len(a[['root','k','g','arm']].drop_duplicates())==410
    for dx in (c,w):assert len(dx[['root','k','g','arm']].drop_duplicates())==130
    t=forks(P/'forks'/'results.json');d=forks(P/'channel_forks'/'results.json')
    l=pd.read_json(P/'phase_lineage'/'results.json')
    assert len(t)==50 and len(d)==50 and len(l)==40
    z=a[(a.g==10)&(a.wording=='new')].copy()
    s=c[(c.g==10)&(c.wording=='new')].copy()
    ww=w[(w.g==10)&(w.wording=='new')].copy()
    q=[]
    def add(x=''):q.append(x)
    add('# Sentence decoder: how an inherited Fourier mode becomes an answer')
    add(f'This post-hoc mechanistic audit uses only the original validation operand pairs and training data where stated. The prior held-out test was not rerun. There are 410 audited-frozen checkpoints, {len(a):,} condition-by-template rows in the main intervention census, {len(c):,} phase/radius/transplant rows, {len(w):,} continuous-phase rows, and 140 fresh matched validation-only endpoint forks. Independent unit: five roots; modes and templates are averaged within each root for paired contrasts. Small-sample bootstrap intervals are descriptive, not a confirmatory population claim.')
    add('## Q1. Is the mode computing on both operands, or only identifying a chosen answer?')
    ph=[('A/1','A +1 bin'),('B/1','B +1 bin'),('cancel/1','A +1, B −1'),('double/1','A +1, B +1'),('unequal/3','A +3, B −6'),('A/8','A +8 bins'),('cancel/8','A +8, B −8'),('double/8','A +8, B +8')]
    add(sec_table(z,'phase',ph))
    add('Each phase bin is mapped to a modular increment using the inverse mode index; the ground-truth counterfactual is y plus the sum of the two perturbation increments. The original words never change. A and B equality is expected from the positionless model and matched operand orientations, not independent replication. Sham/no-edit and rival-mode controls distinguish predictable phase shifts from generic input damage. Actual word substitution is compared only where the edited pair is also in the validation split.')
    for code in ['A/1','cancel/1','double/1']:
        stat,v=test(condition(z,'phase',code),condition(z,'phase',code,'codec'))
        add(f'- {code}, transport minus codec: **{stat}**; paired root effects {", ".join(pp(x) for x in v)}.')
    add('## Q2. Do the transported coefficients combine continuously, even between words?')
    wtab=ww[(ww.radius_a==1)&(ww.radius_b==1)]
    add(tab(['Branch / path','Winding match','Winding + amplitude floor','Within half answer bin'],
        [[branch+' / '+path,*[pct(avg(wtab[(wtab.arm=='transport')&(wtab.branch==branch)&(wtab.path==path)],j)) for j in ('winding_match','robust_winding','angular_accuracy')]] for branch in ('full','fixed_keys','bilin','r+relu+sq_nonbilin') for path in WIND]))
    add('We sweep 64 evenly spaced angles per loop on 32 fixed validation prompts per root/mode/template, with trajectories (1,0), (0,1), (1,−1), and (1,1). Expected winding in the Fourier convention used here is −1, −1, 0, and −2. The amplitude floor requires the minimum to exceed 10% of the original prompt’s native coefficient magnitude. A loop with the right winding can still be inaccurate or pass dangerously near zero. These off-token manipulations are probes, not language generalization or an analytic proof.')
    add('## Q3. Does attention carry phase through key routing or through values?')
    add(sec_table(z,'routes',[(f'{q}/{r}',f'{q}: {r.replace("_"," ")}') for q in ('A','double') for r in ('neither','keys_only','values_only')]))
    add(sec_table(z,'overwrite_attention',[('flat_all','Flat all tokens'),('flat_operands','Flat only operands'),('mean_same_template','Mean by template'),('A_only','Only operand A'),('non_operands','Non-operands only')]))
    hd=z[(z.family=='headmask')&(z.arm=='transport')].copy();hd['retained']=hd.condition.astype(int).map(int.bit_count)
    add(tab(['Heads retained','Average across coalitions','Best per checkpoint (post hoc)'],
        [[n,pct(avg(hd[hd.retained==n])),pct(hd[hd.retained==n].groupby(['root','k','template']).acc.max().mean())] for n in range(5)]))
    stat,_=test(condition(z,'routes','A/values_only'),condition(z,'routes','A/keys_only'))
    add(f'- Values-only minus keys-only for one shifted operand: **{stat}**. Q comes from the final word and is unchanged by editing two earlier operands in this one-block architecture; the split intervenes on attention weights versus the tensors they mix.')
    add('## Q4. Is there a literal operand interaction in the MLP, and is it sufficient?')
    groups=[('r','Attention residual only'),('r+relu','Residual + ReLU'),('r+sq','Residual + square'),('bilin','A×B square cross-term only, no readout bias'),('r+relu+sq_nonbilin','All except the pure A×B square term'),('r+both','Intact')]
    add(sec_table(z,'branches',groups))
    add('With native weights fixed, split the pre-MLP vector into c + a + b (ordinary context and the two weighted value contributions). The square units decompose exactly into the three self-squares and three pair products. Removing only 2a·b in square-unit coordinates is not the same edit as deleting the square branch, and the isolated term is not a full circuit. ReLU interactions are not assigned to a unique operand pair.')
    for branch in ('bilin','r+relu','r+both'):
        v=condition(z,'branches',branch)
        add(f'- {branch}: variance uniquely explained by the sum harmonic after other regressors, {pct(avg(v,"sum_partial"))}; by the difference harmonic, {pct(avg(v,"diff_partial"))}. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.')
    add('## Q5. Why do the weaker transmission arms fail, and is the working circuit radius-invariant?')
    f=s[s.family=='phase_calibration']
    accs=['native','target_numeric','target_plus_native_constant','phase_aligned_native','calibrate_aligned_phase_target','target_no_prior','phase_coherence']
    add(tab(['Assay',*ARMS],[[m.replace('_',' '),*[pct(avg(f[f.arm==a],m)) for a in ARMS]] for m in accs]))
    v=s[(s.family=='radius')&(s.condition=='reciprocal')&(s.arm=='transport')]
    add(tab(['A radius × B radius','Native routes','Frozen routes'],
        [[f'{j:g} × {1/j:g}',*[pct(avg(v[(v.dose==j)&(v.edit==e)])) for e in ('native_keys','fixed_keys')]] for j in (.25,.5,1.,2.,4.)]))
    add('Train-only phase alignment uses a single circular offset; it cannot fix pair-dependent phase error. Reciprocal radius scaling leaves the product of radii constant, so an isolated homogeneous complex multiplier predicts invariant output phase. The whole circuit is not assumed to be that multiplier merely because phase composition works at native radii.')
    add('## Q6. Is there a reusable lexical interface across model generations?')
    u=s[(s.family=='transplant')&(s.arm=='transport')]
    add(tab(['Donor','One operand, no phase edit','Both operands, no phase edit','One operand, +1 bin'],
        [[do,*[pct(avg(u[(u.donor==do)&(u.place==pl)&(u.bin==j)])) for pl,j in (('A',0),('both',0),('A',1))]] for do in ('immediate','same_founder','other_founder')]))
    add('The alignment is fit to 16 fixed numeral identities, not answers, via a single orthogonal map and scalar norm match. The opposite-mode founder is a negative control using its own 2-D plane. The experiment tests interchange of this representation, not interchangeable full weights or neuron-by-neuron identity.')
    add('## Q7. Which dependencies are frozen accidents, and what information did the parent actually provide?')
    add(tab(['Matched G10 architectural fork','New wording','Lexical shift','Strong gate','Vs native replay (95% descriptive)'],
        [[nm,pct(avg(v)),pct(avg(v,'lex_shift')),f'{v.strong.sum()}/10',test(v,t[t['mode']=='native_replay'])[0]] for nm,v in t.groupby('mode',sort=False)]))
    add(f'Maximum outgoing-logit discrepancy between native replay and archived originals: {t.original_packet_maxdiff.max():.3g}. The fixed route uses a numeral-token mask and therefore explicitly knows which tokens to average. A lesion at inference and a model retrained with that lesion ask different questions; repeatability at this budget does not rule out compensation with longer optimization.')
    add(tab(['G10 parent-channel fork','True arithmetic','Packet counterfactual','Strong gate','Vs original (95% descriptive)'],
        [[nm,pct(avg(v)),pct(avg(v,'counterfactual_accuracy')),f'{v.strong.sum()}/10',test(v,v.rename(columns={'acc':'ignore_acc','refacc':'acc'}))[0]] for nm,v in d.groupby('variant',sort=False)]))
    kstats=d[d.variant=='analytic_matched']
    opp=d[d.variant=='other_parent']; oppguide=d[d.variant=='guide_only_other']
    add(f'- Compared with the same-frequency canonical cosine, the outgoing parent kernel differs by mean RMSE {kstats.packet_rmse_from_analytic.mean():.3g} at amplitude 5; its mean power fraction in the selected Fourier mode is {pct(kstats.packet_mode_fraction.mean())}.')
    add(f'- Switching to the opposite-frequency parent switched the decoder’s dominant output mode to the donor for {int((opp.delivered_dominant==opp.guide).sum())}/10 lineages; the guide-only opposite-mode control did so for {int((oppguide.delivered_dominant==oppguide.guide).sum())}/10.')
    add('- The training helper receives class ordering and known sums. The transported one-frequency kernel has at most phase, amplitude, and frequency before normalization; amplitude is fixed. A matched analytic substitute tests how much parent information is needed, not whether the earlier lineage handoffs were fraudulent. A shifted-phase packet tests whether the child will inherit a systematic wrong answer even with correct hard labels present. It is not a deployed intervention.')
    add('## Q8. If a deliberately wrong phase is inherited, does it self-correct?')
    add(tab(['Starting packet','Generation','Original labels','Original shifted target'],
        [[arm,g,pct(avg(v,'accuracy')),pct(avg(v,'foil_accuracy'))] for (arm,g),v in l.groupby(['arm','g'])]))
    add('The G11 and G12 students start with fresh weights and get correct hard labels; the channel processes their immediate parent normally, with no further phase shift inserted. The only deliberate edit occurred in the G10 training packet. The analytic branch controls for training at the same horizon. This is a separately named counterfactual branch, not an extension or rescoring of the original frozen G10 result.')
    add('## Scope and provenance')
    add('This is an exploratory follow-up to the frozen four-arm mod-31 experiment. Fourier composition in arithmetic models is not itself novel: see [Nanda et al.](https://arxiv.org/abs/2301.05217), [Zhong et al.](https://arxiv.org/abs/2306.17844), and [Kantamneni and Tegmark](https://arxiv.org/abs/2502.00873). The useful contribution here is the longitudinal causal comparison, continuous phase winding versus radius stress, and matched parent-payload substitutions, not a first-ever claim. No inference about unrestricted language, persistent safety properties, or recursive self-improvement follows.')
    add('All quoted new scores use validation; reported baseline here need not equal the prior held-out baseline. Equivalent wording variations and mirrored operands are paired observations, not independent seeds. Acute lesions can be off distribution. The numeric validation assays and decoder assays use separate models and should not be pooled. No scaling past mod 31 on the sentence decoder was run. Original checkpoints were SHA-checked before each analysis; new fork entries carry their own digests and parent/reference digests.')
    (D/'Decoder_Mechanistic_Audit.md').write_text('\n\n'.join(q)+'\n',encoding='utf-8')
    f,ax=plt.subplots(1,2,figsize=(11.5,4))
    for ind,arm in enumerate(ARMS):
        vals=[avg(condition(z,'phase',nm+'/1',arm)) for nm in PHASES]
        ax[0].bar(np.arange(len(PHASES))+(ind-1.5)*.18,np.array(vals)*100,.18,label=arm,color=COLORS[arm])
        rr=z[(z.family=='baseline')&(z.arm==arm)]
        seq=a[(a.family=='phase')&(a.condition=='cancel/1')&(a.wording=='new')&(a.arm==arm)].groupby('g').acc.mean()
        ax[1].plot(seq.index,100*seq,marker='o',label=arm,color=COLORS[arm])
    ax[0].set_xticks(range(len(PHASES)),PHASES);ax[0].set_title('G10 | Counterfactual answers from operand edits')
    ax[1].set_title('Opposite phase shifts cancel across generations');ax[1].set_xlabel('Generation')
    for aa in ax:aa.set_ylim(0,105);aa.set_ylabel('Validation accuracy (%)');aa.grid(axis='y')
    ax[0].legend(frameon=False,ncol=2);fig('01_Operand_phase_algebra',f)
    f,ax=plt.subplots(1,2,figsize=(11.5,4))
    for i,b in enumerate(('full','fixed_keys','bilin','r+relu+sq_nonbilin')):
        u=wtab[(wtab.arm=='transport')&(wtab.branch==b)].groupby('path').mean(numeric_only=True).reindex(WIND)
        for aa,j in zip(ax,('robust_winding','angular_accuracy')):aa.bar(np.arange(4)+(i-1.5)*.18,100*u[j],.18,label=b)
    for aa,ttl in zip(ax,('Correct winding plus amplitude floor','Continuous angle within half of a bin')):
        aa.set_xticks(range(4),WIND);aa.set_title(ttl);aa.set_ylabel('Validation paths / angles (%)');aa.set_ylim(0,105);aa.grid(axis='y')
    ax[0].legend(frameon=False,fontsize=8);fig('02_Continuous_winding',f)
    f,ax=plt.subplots(1,2,figsize=(11.8,4))
    bars(ax[0],['None','Keys','Values','Both'],[avg(condition(z,'routes','A/'+j)) for j in ('neither','keys_only','values_only')]+[avg(condition(z,'phase','A/1'))])
    bars(ax[1],[b for a,b in groups],[avg(condition(z,'branches',a)) for a,b in groups])
    ax[0].set_title('One operand phase edit: route vs values');ax[1].set_title('Frozen removal and isolated interaction');fig('03_Circuit_factorial',f)
    f,ax=plt.subplots(1,2,figsize=(11.5,4))
    for e in ('native_keys','fixed_keys'):
        b=v[v.edit==e].groupby('dose').acc.mean()
        ax[0].plot(b.index,100*b,marker='o',label=e.replace('_',' '))
    ax[0].set_xscale('log');ax[0].set_xlabel('A radius multiplier; B gets its reciprocal');ax[0].set_ylabel('Accuracy (%)');ax[0].legend(frameon=False);ax[0].set_title('Fixed radial product does not preserve calculation')
    u=s[(s.family=='transplant')&(s.arm=='transport')&(s.bin==0)]
    for j,pl in enumerate(('A','both')):
        dou=('immediate','same_founder','other_founder')
        ax[1].bar(np.arange(3)+(j-.5)*.28,[100*avg(u[(u.donor==do)&(u.place==pl)]) for do in dou],.28,label=pl)
    ax[1].set_title('Transplanting aligned lexical subspaces');ax[1].set_xticks(range(3),['G9 parent','G0 same mode','G0 other mode']);ax[1].set_ylabel('Accuracy (%)');ax[1].legend(frameon=False)
    for aa in ax:aa.set_ylim(0,105);aa.grid(axis='y')
    fig('04_Radius_and_transplant',f)
    f,ax=plt.subplots(1,2,figsize=(12,4.25))
    a=t.groupby('mode',sort=False).acc.mean()
    labels=['Native replay','Flat routing','No square units','Flat / no square','Labels only']
    bars(ax[0],labels,a.tolist());ax[0].set_title('Matched fresh architectures at G10')
    dt=d.groupby('variant',sort=False)[['acc','counterfactual_accuracy']].mean()
    ix=np.arange(len(dt));ax[1].bar(ix-.17,100*dt.acc,.34,label='True label',color='#076D80');ax[1].bar(ix+.17,100*dt.counterfactual_accuracy,.34,label='Packet target',color='#D87535')
    ax[1].set_xticks(ix,['Analytic','Phase only','Shifted phase','Other parent','Other guide only'],rotation=18,ha='right')
    ax[1].set_ylim(0,105);ax[1].set_ylabel('Accuracy (%)');ax[1].set_title('What lives in the parent packet?');ax[1].legend(frameon=False);ax[1].grid(axis='y')
    fig('05_Training_forks_and_channel',f)
    print(D/'Decoder_Mechanistic_Audit.md')
if __name__=='__main__':main()

