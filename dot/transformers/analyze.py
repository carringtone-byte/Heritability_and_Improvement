from pathlib import Path
import itertools,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from controller import D,MODS,WS,SEEDS,ARMS,G,NQUERIES
R=D/'results'
def J(name):return json.loads((R/name).read_text(encoding='utf8'))
rr={p:J(f'scores_{p}.json')['rows'] for p in MODS}
pr={p:J(f'probe_scaling_{p}.json')['rows'] for p in MODS}
idx={(p,r['seed'],r['weight'],r['arm'],r['g']):r for p,rs in rr.items() for r in rs}
assert len(idx)==6*5*3*4*11
def mat(arm,g,w,key):
    return np.array([[idx[p,s,w,arm,g][key] for s in SEEDS] for p in MODS])
boot=np.random.default_rng(5910431).integers(5,size=(6,20000,5))
def ci(q):
    sample=q[np.arange(6)[:,None,None],boot].mean(axis=(0,2))
    return [float(q.mean()),*np.quantile(sample,(.025,.975)).tolist()]
primary=.25
rt=lambda g,k:mat('recursive',g,primary,k)
one=rt(10,'updater_gain')-rt(0,'updater_gain')
ref=rt(10,'updater_gain')-rt(10,'fixed_gain')
ext=rt(10,'updater_gain')-mat('fixed_meta',10,primary,'updater_gain')
assert np.array_equal(mat('first_order',10,primary,'updater_gain'),mat('first_order',0,primary,'updater_gain'))
assert np.array_equal(mat('frozen',10,primary,'utility'),mat('frozen',0,primary,'utility'))
st=dict(updater_G10_minus_G0=ci(one),updater_G10_minus_fixed_reference=ci(ref),updater_G10_minus_fixed_meta=ci(ext),
        policy_accuracy_G10_minus_G0_pp=ci(100*(rt(10,'accuracy')-rt(0,'accuracy'))),
        policy_utility_G10_minus_G0=ci(rt(10,'utility')-rt(0,'utility')),
        self_policy_minus_first_order_utility=ci(rt(10,'utility')-mat('first_order',10,primary,'utility')),
        positive_moduli=[p for p,x in zip(MODS,one.mean(1)) if x>0],
        fit_student_count=6*3*10*12,queries_per_lineage=NQUERIES*G)
st['updater_gate_pass']=st['updater_G10_minus_G0'][1]>0 and st['updater_G10_minus_fixed_reference'][1]>0 and len(st['positive_moduli'])>=4
st['stronger_exclusivity_gate_pass']=st['updater_gate_pass'] and st['updater_G10_minus_fixed_meta'][1]>0
pareto=[]
with (R/'Pareto_Points.csv').open('w',newline='',encoding='utf8') as f:
    wri=csv.writer(f);wri.writerow(['modulus','arm','weight','mean_acc_pct','mean_causal_nats','mean_CE','matched_oracle_exposures','on_frontier'])
    for i,p in enumerate((*MODS,'pooled')):
        rows=[]
        for a,w in itertools.product(ARMS,WS):
            def m(k):
                v=mat(a,10,w,k)
                return float(v.mean()) if p=='pooled' else float(v[i].mean())
            rows.append((a,w,m('accuracy')*100,m('causal'),m('ce')))
        z=np.array([[r[2],r[3]] for r in rows])
        dom=((z[:,None]>=z[None,:]).all(-1)&(z[:,None]>z[None,:]).any(-1)).any(axis=0)
        for row,dm in zip(rows,dom):
            item=(p,*row,NQUERIES*G,not bool(dm))
            pareto.append(item);wri.writerow(item)
st['per_scale']=[dict(p=p,policy_accuracy_G0=rt(0,'accuracy')[i].tolist(),policy_accuracy_G10=rt(10,'accuracy')[i].tolist(),
                         updater_delta=one[i].tolist(),fixed_ref_delta=ref[i].tolist(),matched_fixed_meta_delta=ext[i].tolist()) for i,p in enumerate(MODS)]
scales=(1,2,4,8,16,32)
probe_rows=[];probe={}
for a in ('recursive_G0','recursive_G10','fixed_meta_G10','fixed_reference'):
    probe[a]={}
    for n in scales:
        g=np.array([[np.mean([r['gain'] for r in pr[p] if r['arm']==a and r['n']==n and r['seed']==s]) for s in SEEDS] for p in MODS])
        probe[a][n]=g
        probe_rows.append(dict(arm=a,probe_pairs=n,score_exposures=2*n*4*12,gain=ci(g)))
st['probe_summary']=probe_rows
(R/'RSI3_SUMMARY.json').write_text(json.dumps(st,indent=2),encoding='utf8')
def F(z,n=3,m=1):
    a,b,c=[v*m for v in z];return f'{a:+.{n}f} [{b:+.{n}f}, {c:+.{n}f}]'
A=['# Recursive improvement of the updater: first bounded test','',
   '**Result:** '+('The locked updater test passed.' if st['updater_gate_pass'] else 'The locked updater test did not pass.')+
   ' The experiment tests a learned update map acting on itself in a finite recipe bank, not arbitrary algorithm rewriting.','',
   'The teacher got better at picking recipes, but the later update rule was worse at improving a fresh policy. The mean reduction held in all six tested moduli and the later rule also underperformed a fixed mathematical reference. This is a negative test of level three, not a failed run.','',
   '## The three levels','',
   '- Better outputs: later recipe policies can yield better arithmetic students.',
   '- Neural contribution: learned policy and updater determine how the next policy is built.',
   '- Better improvement process: at fixed starting policy and matched feedback, the newer updater must cause a larger held-out gain. Only the common-policy assay measures this third level. Changing updater weights is not sufficient.','',
   '## Locked primary contrasts','',
   '| Paired comparison, alignment weight 0.25 | Mean and paired 95% bootstrap interval |','|---|---:|']
for lab,k,d in [('G10 − G0 own policy arithmetic (percentage points)','policy_accuracy_G10_minus_G0_pp',2),
                 ('G10 − G0 own teaching-policy utility','policy_utility_G10_minus_G0',5),
                 ('G10 − G0 updater efficacy, common stock policy','updater_G10_minus_G0',6),
                 ('G10 updater − fixed map, common stock policy','updater_G10_minus_fixed_reference',6),
                 ('G10 self-updated map − G10 externally updated map','updater_G10_minus_fixed_meta',6),
                 ('G10 own policy utility − first-order-only control','self_policy_minus_first_order_utility',6)]:
    A.append(f"| {lab} | {F(st[k],d)} |")
A+=['',f"Positive updater-gain differences in {len(st['positive_moduli'])}/6 preset moduli ({', '.join(map(str,st['positive_moduli'])) or 'none'}). "
        'The gate requires a positive paired interval for G10 versus G0, positive estimates at four or more scales, and a positive paired interval versus the fixed mathematical map. '
        'The equally fed fixed meta-updater controls for generic meta-optimization.','',
    '## Modulus and probe-budget scaling','',
    '| Modulus | Expected held-out arithmetic G0 → G10 | G10 − G0 stock gain (×1,000) | G10 − fixed stock gain (×1,000) |',
    '|---:|---:|---:|---:|']
for a in st['per_scale']:
    A.append(f"| {a['p']} | {np.mean(a['policy_accuracy_G0'])*100:.2f}% → {np.mean(a['policy_accuracy_G10'])*100:.2f}% | {1000*np.mean(a['updater_delta']):+.3f} | {1000*np.mean(a['fixed_ref_delta']):+.3f} |")
A+=['','Bank students have a prescribed modulus-dependent fit budget; this is not a matched-FLOP exponent. The secondary query sweep changes only antithetic probe count on the same stock policies. Eight probes exactly reproduce the locked primary scores. We do not impose a power law.','',
    '| Probe pairs | Recipe readouts | G0 stock gain (×1,000) | G10 stock gain (×1,000) | G10 − G0 paired (×1,000) |','|---:|---:|---:|---:|---:|']
for n in scales:
    g0,g1=[probe[a][n] for a in ('recursive_G0','recursive_G10')]
    A.append(f"| {n} | {2*n*4*12:,} | {1000*g0.mean():.3f} | {1000*g1.mean():.3f} | {F(ci(g1-g0),3,1000)} |")
diag=J('multistep_diagnostic.json')
A+=['','### Does the deficit disappear over longer horizons?',
    f"The G10 map still lagged G0 after five matched update rounds on independent stock-policy tests: {F(diag['held_out']['5']['new_minus_old'],3,1000)} utility ×1,000. In a separate diagnostic with support and evaluation drawn from disjoint subsets of the training bank, the one-step difference was {F(diag['training_bank_internal']['1']['new_minus_old'],3,1000)} in the same units. The shortfall is therefore not confined to the final test bank or the one-step horizon. This diagnostic was added after the primary protocol and is not part of its decision gate."]
A+=['','## Matched-budget Pareto tradeoff',
    f'All plotted G10 policies were charged {NQUERIES*G:,} logical recipe readouts per lineage. Axes are expected arithmetic accuracy and signed causal Fourier reliance, scored on the locked held-out bank. A point is on the measured frontier if no tested point is at least as good on both axes and strictly better on one. Pareto_Points.csv records the pooled grid and each modulus separately.',
    '', '| Pooled frontier: arm | Preservation weight | Mean accuracy (%) | Mean causal reliance (nats) |','|---|---:|---:|---:|']
for p,a,w,acc,ca,ce,cnt,front in pareto:
    if p=='pooled' and front:A.append(f'| {a} | {w:g} | {acc:.3f} | {ca:.4f} |')
A+=['','## What was learned and what remains fixed',
    'Separate arrays store a context-conditioned recipe policy and a neural map that weights experimental update directions. The parent map uses paired measured advantages to update the next scorer and the next copy of itself. The harness fixes proposal directions, trust radii, the arithmetic oracle and common budget. In the fixed-meta control the recipe policy still uses the evolved map, but the map itself is updated by a fixed mathematical rule. No student weights are copied.',
    '',f'The physical bank contains **{st["fit_student_count"]:,}** actual width-48 arithmetic students: 12 recipes × 10 tasks × 3 banks × 6 moduli. Exposures are charged for every accessed recipe value, including rejected candidates; the same cache is reused across arms. The expected accuracy describes a distribution over training recipes, not the accuracy of a model ensemble.',
    '','Five root seeds per scale govern controller lineages. Twelve stock trials per seed are averaged within each seed. A globally reserved test-orbit panel is excluded from every arithmetic student’s training, including swapped pairs; controller evolution reads only its training bank. The scorer verifies disjoint task IDs and bank hashes. Intervals resample seeds within each fixed modulus and weight scales equally. They are conditional on the measured task bank.',
    '','## Interpretation',
    'Better arithmetic, better recipe scores, and modified updater weights do not by themselves demonstrate improvement of an updater. A next test should give the updater a wider choice of context-specific directions, then challenge it with independently generated task families under equal query budgets. No empirical result for that extension is assumed here.',
    '','Figure 1 reports seed-bootstrap intervals in panels A and C, observed seed ranges in panel B, and mean points in panel D. Figure 2 shows each modulus separately. Circles, squares and diamonds correspond to preservation weights 0, 0.25 and 1. The plotted lines only connect tested nondominated points.', '', 'Reproduce with measure_bank.py, controller.py train, controller.py test, scale_probes.py, analyze.py. Saved traces contain every G0–G10 recipe policy and updater.']
(R/'RSI3_First_Bounded_Test.md').write_text('\n'.join(A)+'\n',encoding='utf8')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'pdf.fonttype':42})
fig,ax=plt.subplots(2,2,figsize=(11.8,8.0),layout='constrained')
fig.suptitle('Can a learned updater improve its own successor?',fontsize=20,fontweight='bold',color='#183244')
blue,teal,orange,gray='#2566a4','#008570','#be592d','#687780'
C=dict(recursive=teal,fixed_meta=blue,first_order=orange,frozen=gray)
a,b,c,d=ax.ravel()
a.set_title('A   Teaching policy performance by generation',loc='left',weight='bold')
for arm,col in C.items():
    v=np.array([ci(mat(arm,g,primary,'accuracy')*100) for g in range(11)])
    a.plot(range(11),v[:,0],marker='o',ms=3,c=col,label=arm.replace('_',' '))
    a.fill_between(range(11),v[:,1],v[:,2],color=col,alpha=.11)
a.set(xlabel='Generation',ylabel='Expected held-out accuracy (%)');a.legend(frameon=False,ncol=2)
b.set_title('B   Does the new updater beat the old one?',loc='left',weight='bold')
for vv,col,name in [(one,teal,'G10 − G0'),(ref,blue,'G10 − fixed rule')]:
    avg=vv.mean(1)*1000
    n=vv.min(1)*1000;h=vv.max(1)*1000
    b.errorbar(MODS,avg,np.stack([avg-n,h-avg]),fmt='o-',c=col,capsize=3,label=name)
b.set_xscale('log',base=2);b.set_xticks(MODS,[str(p) for p in MODS]);b.axhline(0,c=gray,ls=':')
b.set(xlabel='Modulus',ylabel='Common-policy gain difference (×1,000)');b.legend(frameon=False)
c.set_title('C   Feedback scaling at a fixed starting policy',loc='left',weight='bold')
for k,col in [('recursive_G0',orange),('recursive_G10',teal),('fixed_reference',gray)]:
    z=np.array([ci(probe[k][n]) for n in scales])*1000
    c.plot(scales,z[:,0],marker='o',c=col,label=k.replace('_',' '))
    c.fill_between(scales,z[:,1],z[:,2],color=col,alpha=.14)
c.set_xscale('log',base=2);c.set_xticks(scales,[str(n) for n in scales])
c.set(xlabel='Antithetic probe pairs (96 recipe readouts per pair)',ylabel='One-step held-out gain (×1,000)');c.legend(frameon=False)
d.set_title('D   Measured G10 Pareto frontier',loc='left',weight='bold')
for p,a0,w,ac,ca,ce,cost,fr in pareto:
    if p!='pooled':continue
    d.scatter(ac,ca,c=C[a0],marker={0.:'o',.25:'s',1.:'D'}[w],alpha=1 if fr else .4,edgecolor='black' if fr else 'none')
front=sorted((ac,ca) for p,a0,w,ac,ca,ce,cost,fr in pareto if p=='pooled' and fr)
if len(front)>1:d.plot(*np.array(front).T,ls=':',c=gray,lw=1)
for arm,col in C.items():d.scatter([],[],c=col,label=arm.replace('_',' '))
d.set(xlabel='Mean held-out arithmetic accuracy (%)',ylabel='Signed Fourier reliance (nats)');d.legend(frameon=False,ncol=2,fontsize=8,loc='best')
fig.savefig(R/'RSI3_Results.pdf')
fig.savefig(R/'RSI3_Results.png',dpi=190)
print(json.dumps({k:v for k,v in st.items() if k not in ('per_scale','probe_summary')},indent=2))


fig2,axes=plt.subplots(2,3,figsize=(12.5,7.2),layout='constrained')
fig2.suptitle('Accuracy–preservation frontiers by modulus',fontsize=19,fontweight='bold',color='#183244')
for p,d in zip(MODS,axes.ravel()):
    front=[]
    for mod,arm,w,ac,ca,ce,cost,fr in pareto:
        if mod!=p:continue
        d.scatter(ac,ca,c=C[arm],marker={0.:'o',.25:'s',1.:'D'}[w],alpha=1 if fr else .32,edgecolor='black' if fr else 'none')
        if fr:front.append((ac,ca))
    if len(front)>1:d.plot(*np.asarray(sorted(front)).T,ls=':',c=gray,lw=1)
    d.set_title(f'Mod {p}',weight='bold',loc='left')
    d.set_xlabel('Expected held-out accuracy (%)')
    d.set_ylabel('Causal reliance (nats)')
axes.ravel()[0].legend(handles=[plt.Line2D([0],[0],color=col,marker='o',ls='',label=k.replace('_',' ')) for k,col in C.items()],fontsize=8,frameon=False)
fig2.savefig(R/'RSI3_Pareto_By_Modulus.pdf')

