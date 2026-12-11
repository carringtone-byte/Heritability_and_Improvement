from pathlib import Path
from collections import Counter
from hashlib import sha256
import csv, json, subprocess, zipfile, re
import numpy as np

D=Path(__file__).resolve().parent
R=D/'results'
O=R/'full_report'
O.mkdir(exist_ok=True)
def obj(p):return json.loads(p.read_bytes())
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def csvrows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
S=obj(R/'competence_locked_ridge_summary.json')
B=obj(R/'RSI3_Weight_Checkpoint_Index.json')
H=csvrows(R/'RSI3_hypervolume.csv')
P=csvrows(R/'RSI3_absolute_steps_pareto.csv')
J=csvrows(R/'RSI3_joint_target_efficiency.csv')
MOD=[31,61,127,251,499,997]; BUD=[1536,2048,4096,8192,16384,32768]
assert [x['modulus'] for x in S]==MOD and all(x['n']==16 for x in S)
assert sorted(x['p'] for x in B['verified'])==MOD
assert all(x['checkpoints']==1728 and x['max_delta']==0 for x in B['verified'])
for row in B['files']:
    f=D/row['path']
    assert f.stat().st_size==row['bytes'] and digest(f)==row['sha256'],f
seed_sign={}
for x in S:
    p=x['modulus']
    f=R/f'competence_locked_ridge_{p}_scores.json'
    assert digest(f)==x['scores_sha256']
    q=obj(f); st=obj(R/f'competence_locked_ridge_{p}_state.json')
    for part,expected in [('train',st['train_sha']),('adapt',q['adapt_sha']),('test',q['test_sha'])]:
        assert digest(D/'bank'/'competence'/f'{part}_{p}.json')==expected
    for row in obj(R/f'competence_verified_{p}.json')['manifest']:
        key='bank/competence/'+row['path']
        assert next(b['sha256'] for b in B['files'] if b['path']==key)==row['sha256']
    roots={}
    for v in q['rows']:
        if v['q']==8 and v['w']==.25 and v['g'] in (0,10) and v['arm'] in ('recursive','fixed_meta'):
            roots.setdefault(v['seed'],{})[(v['arm'],v['g'])]=v['updater']
    seed_sign[p]=[sum(v['recursive',10]>v[a,g] for v in roots.values()) for a,g in [('recursive',0),('fixed_meta',10)]]
    assert len(roots)==16

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
palette=['#005f73','#2a8e84','#3c5a99','#96534e','#b16925','#754578']
fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for ax,fun,keys,xlab in [
    (axes[0],lambda s,k:s['generation_curve'][str(k)],list(range(11)),'Updater generation'),
    (axes[1],lambda s,k:s['probe_scaling'][str(k)]['recursive'],[2,4,8,16,32],'Antithetic probe pairs')]:
    for s,c in zip(S,palette):
        a=np.array([fun(s,k) for k in keys])*1000
        ax.plot(keys,a[:,0],'-o',markersize=3,color=c,label=f"mod {s['modulus']}")
        ax.fill_between(keys,a[:,1],a[:,2],color=c,alpha=.08)
    ax.axhline(0,color='#718094',lw=.6)
    ax.set(xlabel=xlab,ylabel='Gain over founder (utility × 1,000)',xticks=keys)
axes[0].set_title('Generation trajectory at eight probe pairs')
axes[1].set_title('G10 feedback budget sweep')
axes[1].set_xscale('log',base=2)
from matplotlib.ticker import FixedLocator, FixedFormatter
axes[1].xaxis.set_major_locator(FixedLocator([2,4,8,16,32]))
axes[1].xaxis.set_major_formatter(FixedFormatter(['2','4','8','16','32']))
axes[0].legend(ncols=2,frameon=False,fontsize=8)
fig.savefig(O/'RSI3_Generation_and_Probe_Scaling.png',dpi=190);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
for ax,key,fac,label in [(axes[0],'accuracy',100,'Accuracy difference (percentage points)'),(axes[1],'causal_nats',1,'Signed ablation difference (nats)')]:
    for j,(s,c) in enumerate(zip(S,palette)):
        m,l,u=np.array(s['outer_delta'][key])*fac
        ax.errorbar(j,m,yerr=[[m-l],[u-m]],fmt='o',color=c,capsize=4)
    ax.axhline(0,color='#718094',lw=.7);ax.set(xticks=range(6),xticklabels=MOD,xlabel='Modulus',ylabel=label)
axes[0].set_title('Accuracy rises on matched fresh policies')
axes[1].set_title('Fourier reliance need not rise with accuracy')
fig.savefig(O/'RSI3_Matched_Accuracy_Marker.png',dpi=190);plt.close(fig)

import shutil
for f in ['RSI3_Absolute_Steps_Pareto.png','RSI3_Competence_Scaling.png']:
    shutil.copyfile(R/f,O/f)

def ci(v,f=1,d=3):
    return f'{v[0]*f:+.{d}f} [{v[1]*f:+.{d}f}, {v[2]*f:+.{d}f}]'
def table(head,rows):
    return '\n'.join(['| '+' | '.join(map(str,head))+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])
pages=[]
def pg(s):pages.append(s.strip())
def row(p,arm,w,source=P):
    return next(r for r in source if int(r['modulus'])==p and r['arm']==arm and float(r['w'])==w and (source is P or (float(r['accuracy_floor']),float(r['causal_floor']))==(.8,.05)))
def pct(x):return f'{100*float(x):.2f}%'
def zero(x):return f'{max(0,float(x)):.6f}'
def cost(r):return f"{float(r['steps']):,.0f}"
pg('''
# Does a better recipe imply a better updater?
## Six-scale experimental report on recursive self-improvement and Fourier inheritance
**RSI-3 research branch | Final locked results | 7 December 2026 UTC / 8 December in Nairobi**

### Abstract
A lineage can learn to choose better training recipes without becoming better at improving a new recipe policy. We separated these outcomes by giving generation-0 (G0) and generation-10 (G10) updater states identical fresh recipe policies, adaptation feedback, and held-out evaluation tasks. We ran the locked experiment at prime moduli 31, 61, 127, 251, 499, and 997 with 16 paired updater roots each. Students were independently initialized and trained on modular addition; a five-example soft packet specified a Fourier mode without changing the arithmetic target.

The G10 update map delivered a larger held-out utility gain than its founder at **all six scales**, reversing the sign of the original short-budget assay under a revised, separately locked design. At the primary feedback budget, the advantage peaked at **+0.05867 utility at mod 61** and fell to **+0.02380 at mod 997**. However, G10 did not reliably beat the equally fed fixed meta-update at any modulus. Its paired interval overlapped zero at 31 and 61 and favored the fixed rule at 127, 251, 499 and 997. The two largest scales also failed the 80% arithmetic competence threshold.

In a separate efficiency analysis, the learned policies added a small amount to the empirical three-objective Pareto frontier at moduli 31 through 251. At 499 and 997 their observed contribution was zero. On fresh stock the accuracy gain was positive everywhere, but signed Fourier reliance significantly weakened at four scales, improved at one, and was unresolved at one. This is a **bounded positive result about the learned updater**, not evidence of a distinct advantage from recursive self-application over fixed meta-optimization.

### Reading guide
- **1-2:** Scientific question, controls, data splits, architecture and locked thresholds.
- **3-4:** Matched-start outcomes, generational trajectory, query-budget scaling and transfer.
- **5-7:** Fourier intervention, Pareto frontiers and absolute-cost comparisons.
- **8-9:** Original negative result, scope of inference, evidence and reproducibility.
- **Appendix:** Full secondary contrasts, uncertainty conventions and files.
''')
pg('''
## 1. What counts as recursive self-improvement?
**Level 1: better students.** A mature recipe policy may train a more accurate student. This alone says nothing about whether the procedure that found the policy improved.

**Level 2: the model contributes to writing its successor.** Here each updater state changes a recipe policy and, in the recursive arm, proposes a change in its own 11 parameters. Fresh arithmetic students receive training recipes and a tiny soft packet, not inherited student weights.

**Level 3: a better improvement process.** Hold the starting policy, observations and score evaluator fixed. Compare the held-out gain caused by the newer update map with the gain caused by the founder. Then compare against a fixed meta-update that can learn updater parameters from the same feedback without applying the learned rule to itself. The first contrast tests whether the map improved; the second tests whether self-application provides a distinctive advantage in this implementation.

### The four arms
''' + table(['Arm','Recipe update','Updater-parameter update'],[
('Recursive','Learned local ridge map','Same current learned map acts on itself'),
('Fixed meta','Same recipe-update family','Fixed reference geometry and step map; current parameters still adapt'),
('First order','Uses the founder map','Parameters held fixed'),
('Shuffled meta','Same as recursive','Meta-feedback permuted across directions')
])+'''
The fixed-meta arm is not a frozen updater. It is an equally fed, externally specified rule for learning the parameters of the recipe updater. The first-order arm isolates the benefit of changing that updater over time. Shuffling is a directional-information control, not a strong practical optimizer.

### Assay and decision rules
The held-out gain of a map is U(updated stock) minus U(initial stock). The primary contrast pairs G10 and G0 gains by updater root, averages over 24 fresh stock policies per root, and uses preservation weight 0.25 and eight antithetic pairs. A stock policy is not the lineage's own inherited recipe policy. All arms see matched stock inputs and directions at assessment. Twenty thousand percentile bootstrap resamples of the 16 roots give the 95% intervals, conditional on the fixed student banks. Contexts, stock policies, student checkpoints and generations are not independent seeds.

**Competence and improvement gate:** lower interval endpoint above zero for G10 minus G0, and at least 80% held-out accuracy for the recipe selected for accuracy on the training bank at its last checkpoint. **Strong gate:** also require positive lower endpoints against both fixed-meta and shuffled-meta. This is a finite decision rule, not a general definition of RSI. Individual intervals are not simultaneous intervals across the six scales.
''')
pg('''
## 2. Student task, inheritance and controller
Each student maps a pair (a,b) to class (a+b) mod p. Both operands use the same 48-column embedding E; their elementwise product is decoded by U, with logits 2(E[a] * E[b])U. The forward rule is symmetric. We sample unordered pairs including the diagonal, so a commuted version of a training input cannot reappear as an independent test input. A deterministic split reserves the outer 20% of those pairs; the locked test uses up to 512 from that reserve, shared across test contexts at a modulus. No student training includes it. Train, adaptation and test banks have distinct context seeds and initializations, but their training subsets come from the same development pool and need not be pairwise disjoint. This is not a test of cross-domain transfer.

At each modulus: 12 contexts per split; 12 recipes per context; four checkpoints per recipe. Contexts vary by sample density, full/half horizon and mode (1 or 7). The train count is min(16p or 48p, floor(0.64 × p(p+1)/2)). The recipe grid crosses three learning rates (0.006, 0.015, 0.035), two L2 coefficients (0.0008, 0.008, each scaled by 31/p) and two packet weights (0.05, 0.55). Student minibatch size is 96. The Adam-style optimizer uses moment rates 0.9 and 0.98. Readouts are at 1/8, 1/4, 1/2 and all of each assigned horizon.

The packet uses five training pairs with distinct correct sums. Its teacher distribution at class c is softmax over 2.5 cos(2πm(s−c)/p), with correct sum s and designated mode m. Its argmax is still the correct sum. Packet soft cross-entropy is temperature-scaled and combined with hard-label arithmetic cross-entropy. The signal here is a preferred internal mechanism, not a deliberately incorrect answer or a claim about human values.

The policy maps four context features to 48 choices (recipe × checkpoint). A product orthonormal basis encodes recipe, time and their interactions. Ten learned prior coordinates reweight groups in a ridge-regularized fit to directional derivatives; the eleventh controls the update radius. The same map applies to recipe logits and updater parameters. The meta-score asks how proposed updater parameters improve other stock policies using distinct six-context support and score subsets of the development bank at each generation. The harness, utility, architecture and task family do not evolve.

**Utility** = accuracy − 0.12 × cross-entropy / log(p) + 0.22 × w × tanh(signed ablation / 0.3) − 0.14 × fraction of assigned horizon. Cross-entropy and signed ablation are in nats; w is 0, 0.25 or 1. These are preference weights, not separate samples of the primary test. A positive utility delta is not an accuracy delta.

''' + table(['Modulus']+MOD,[['Maximum steps']+[f'{x:,}' for x in BUD],['Half horizon']+[f'{x//2:,}' for x in BUD]])+'''
The updater consumes logical feedback from premeasured neural scores. Each pair has two signed evaluations per stock policy; these are not new student trainings or measurements of end-to-end FLOPs.
''')
pg('''
## 3. Primary outcome: G10 improved on fresh starting policies
All figures below use w = 0.25 and eight probe pairs unless stated otherwise. Gain differences are shown in **thousandths of utility** (e.g. 42.36 means 0.04236). Terminal G10 accuracy refers to the lineage's own mature recipe policy, not the fresh-policy updater assay.
''' + table(['Mod','Fixed recipe','G10 policy','G10 - G0 gain [95%]','G10 - fixed meta [95%]','Competence'],[
(s['modulus'],pct(s['competence_reference']['accuracy']),pct(s['terminal_policy']['accuracy'][0]),ci(s['primary'],1000,2),ci(s['beats']['fixed_meta'],1000,2),'Pass' if s['gate'] else 'Below floor') for s in S
])+'''

''' + table(['Mod','G0 gain [95%]','G10 gain [95%]','G10 > G0 roots','G10 > fixed roots'],[
(s['modulus'],ci(s['baseline_gain'],1000,2),ci(s['terminal_gain'],1000,2),f"{seed_sign[s['modulus']][0]}/16",f"{seed_sign[s['modulus']][1]}/16") for s in S
])+'''
**Four scales supported the competence-and-improvement result; none passed the strong gate.** At two scales the difference versus fixed meta is unresolved, not an equivalence result. At four scales the paired interval favored fixed meta. This pattern rules out interpreting the founder reversal alone as evidence that recursive application is superior to conventional meta-learning.

The post-251 decline co-occurs with a collapse in the arithmetic competence of the training-selected recipe. More steps were allotted, but data coverage, compute per step, the output class count and policy fit geometry also change with p. The failure boundary is specific to the tested grid and horizons. The result does not show that arithmetic at 499 or 997 is intrinsically unlearnable, or that the same trend holds when performance is matched across scales.
''')
pg('''
## 4. Probe scaling, generation trajectories and frozen transfer
![Paired generational trajectories and probe budgets](RSI3_Generation_and_Probe_Scaling.png)

**Figure 1.** Paired gain relative to the founder. Left uses one matched update at eight probe pairs for each saved generation. Right reports G10, using nested prefixes of a common set of probes. Shading is pointwise, root-bootstrap uncertainty. Curves describe the finite measured range; they are not fitted laws.

''' + table(['Mod','2 pairs','4 pairs','8 pairs','16 pairs','32 pairs','Native - frozen mod 31 [95%]'],[
(s['modulus'],*[f"{1000*s['probe_scaling'][str(q)]['recursive'][0]:.2f}" for q in (2,4,8,16,32)],ci(s['beats']['transfer_31'],1000,2) if 'transfer_31' in s['beats'] else 'Source') for s in S
])+'''
Values are in thousandths of utility. More probes generally increased the *difference* between G10 and G0. Mod 31 flattened between 16 and 32 pairs; this is not a test of an exact saturation law. More probes do not necessarily deliver better end-to-end efficiency, and the strong gate was assessed at eight, not at the most favorable budget.

The transfer arm freezes only the mod-31 G10 update parameters and applies them to target-scale stock and feedback. It does not carry arithmetic weights, a learned policy, or target information. Native retraining had a clear advantage at 499 and 997. At 61, 127 and 251 the comparison remained unresolved, including a near-zero point estimate at 251. Importantly, the native advantage on these two large scales is against the frozen source updater, not against the fixed-meta comparator. No global modulus exponent is warranted from these data.
''')
pg('''
## 5. Mechanism: did better arithmetic preserve the inherited mode?
We remove the two-dimensional sine/cosine subspace for mode 1 or 7 from the embedding E and recompute held-out cross-entropy without retraining or changing U. The signed ablation effect is loss after removing the designated mode minus loss after removing the alternative. The corresponding output-spectrum marker is the difference between expected correctness-centered cosines under the temperature-2 predicted distribution, signed so positive favors the designated mode. These measures differ: the former intervenes on the representation, the latter is observational. Neither demonstrates exclusive reliance on one mode.

![Matched accuracy and signed ablation outcomes](RSI3_Matched_Accuracy_Marker.png)

**Figure 2.** G10 minus G0 effects on the same fresh policies. Positive signed ablation differences mean the newer updater increases relative reliance on the inherited mode, not merely that it selects a model with a visible Fourier peak.

''' + table(['Mod','Accuracy (pp)','Signed ablation (nats)','Output marker','Joint success (pp)'],[
(s['modulus'],ci(s['outer_delta']['accuracy'],100,2),ci(s['outer_delta']['causal_nats']),ci(s['outer_delta']['packet']),ci(s['outer_delta']['joint_success'],100,2)) for s in S
])+'''
The accuracy and joint-target gains coexist with weaker **average** mode reliance at 61, 127, 251 and 499. Mod 31 improves on both. At 997 the signed-ablation interval narrowly spans zero. A threshold-crossing probability and a mean signed ablation score need not move together; a more accurate mixture can pass both cutoffs more often while its mean causal score falls. The experiment identifies tradeoffs induced by recipe selection from this bank, not proof of a particular circuit substitution.
''')
pg('''
## 6. Three-objective Pareto frontier
**Objectives:** maximize held-out accuracy and signed Fourier ablation, minimize expected absolute student optimizer steps. A point is dominated if another tested point is at least as good on all three objectives and strictly better on one. Endpoint candidates are the four arms at each w, the common founder, and two fixed recipes selected only on the train bank. This is a comparison to the measured candidate set, not an exhaustive search over all nonrecursive policies.

![Absolute-step Pareto projections](RSI3_Absolute_Steps_Pareto.png)

**Figure 3.** Accuracy versus student steps. Marker sizes encode positive signed mode reliance (clipped for display); black outlines use three-dimensional non-domination, not the projected two-dimensional frontier. Axes vary by panel. This is expected cost of the recipe, not full experiment compute.

''' + table(['Mod','Recursive frontier points','Added normalized volume','95% resample interval','Positive resamples'],[
(h['modulus'],sum(r['modulus']==h['modulus'] and r['arm']=='recursive' and r['pareto']=='True' for r in P),zero(h['extra_recursive_volume']),f"[{zero(h['extra_lo'])}, {zero(h['extra_hi'])}]",pct(h['extra_boot_freq'])) for h in H
])+'''
Volume uses a unit-cube transformation: accuracy; tanh(max(0, signed effect)/0.5); one minus steps divided by the full horizon. All raw frontier comparisons use signed ablation and actual steps. Negative floating-point traces in theoretically nonnegative volumes are displayed as zero. Adding points can never shrink dominated volume, so the positive-resample share is descriptive, not a p-value. These normalized volumes are not an absolute compute scale across moduli.
''')
pg('''
## 7. Cost at a fixed accuracy and preservation target
A sampled recipe succeeds if accuracy is at least 80%, signed ablation is at least +0.05 nats and the output marker is positive. Failure is charged its entire available context horizon, rather than being omitted. The table contrasts the mature recursive policy at w = 0.25 with the static recipe selected **on the training bank** to maximize joint success, then minimize its selection cost. The fixed choice is not optimized on test. The training selection code charges the full-modulus horizon to failures for its tie-break; the reported test costs use each context's own horizon.

''' + table(['Mod','Recursive success','Recursive charged steps','Fixed joint success','Fixed charged steps'],[
(p,pct(row(p,'recursive',.25,J)['success']),f"{float(row(p,'recursive',.25,J)['charged_steps']):,.0f}",pct(row(p,'fixed_recipe_joint',-1,J)['success']),f"{float(row(p,'fixed_recipe_joint',-1,J)['charged_steps']):,.0f}") for p in MOD
])+'''
For a different question, compare endpoint arithmetic, mode reliance and ordinary expected steps without a success requirement. Below, the recursion setting is w = 1 and the static baseline is the training-selected fixed accuracy recipe.
''' + table(['Mod','Recursive accuracy / nats / steps','Fixed accuracy / nats / steps'],[
(p,*[f"{pct(a['accuracy'])} / {float(a['causal_nats']):.3f} / {cost(a)}" for a in (row(p,'recursive',1),row(p,'fixed_recipe_accuracy',-1))]) for p in MOD
])+'''
The mod-251 marker-weighted policy is meaningfully different from the accuracy-first fixed recipe; it is cheaper and has a stronger signed ablation effect, but gives away substantial accuracy. That is the kind of niche a Pareto analysis can reveal even when the updater fails the strong gate. At 499 and 997 the measured recursive endpoints provide no frontier extension.

Absolute step counts do not price wider logits, increased data, recipe-bank generation, development selection, or logical feedback. The raw CSV includes root-bootstrap intervals for learned policies and four target pairs (80%/+0.05, 90%/+0.05, 95%/+0.10, 90%/+0.30). A static policy has no updater-root variance on the fixed bank; its displayed degenerate interval is not evidence of zero sampling error over new arithmetic contexts. Report charged cost together with success, never as a stand-alone speedup number.
''')
pg('''
## 8. Reversal of the earlier negative result, and its limits
The first bounded assay had five roots per scale and much lower arithmetic competence. The lineage's own expected accuracy rose from 5.52% to 15.80%, while the same-stock update effect **fell** by 0.004225 utility (paired 95% interval −0.007278 to −0.001785), with negative means at every modulus. Its G10 also lost to the fixed reference. This is the clearest empirical counterexample in the project to treating a better sequence of models as proof of a better improvement process.

The later design changed both student budgets and the updater, so the sign reversal is not a causal estimate of either change alone. The five-root mod-31 pilot is developmental: its adaptation and scoring use the same pilot bank, and it does not contribute to the locked intervals. The main test began with mod 31 and opened larger banks only after its competence-and-improvement gate cleared. This internal stage gate is not a cross-lab replication.

### What the interventions establish
- **Matched stock:** The later gain cannot be explained solely by a more favorable inherited starting policy. It is a one-step, within-task improvement of the update map itself.
- **Shuffled feedback:** Correctly aligned feedback about how to improve the updater matters relative to that shuffle control at every measured scale.
- **Parameter swaps:** G10 outperformed both the learned-step-only and learned-prior-only swaps, as well as the largest permitted fixed step on founder geometry, at the primary budget. Neither component alone reproduces the endpoint. That is not a formal factorial interaction estimate and does not prove that each group within the geometry is necessary.
- **Fixed meta:** A non-self-applying learning rule with matched feedback can account for the positive gains and can do better. The study does not establish an autonomous acceleration effect or open-ended algorithm improvement.
- **Fourier intervention:** Relative reliance can shift while accuracy improves. A single engineered marker is not an alignment guarantee, a normative target, or a proxy for robustness outside this arithmetic family.

### Next experiment, if the goal remains a strong RSI test
First obtain competent, approximately matched student banks at 499 and 997 without opening new test outputs to recipe selection. Then lock an independent test panel and ablate student-budget changes versus updater changes. Equalize logical feedback and account for end-to-end compute. Test multiple unseen bank draws, a tuned fixed meta-rule, and repeated matched updates on fresh starting policies. Report a separate alignment-retention curve, not just a scalar utility. These are suggested follow-up controls, not outcomes of the current work.
''')
pg('''
## 9. Evidence audit and reproducibility
''' + table(['Evidence','Verified coverage'],[
('Locked student checkpoints','10,368 = 6 × 3 splits × 12 contexts × 12 recipes × 4 checkpoints'),
('Readout verification','1,728 states per scale; max metric difference 0.0 across all six'),
('Indexed student states',f"{B['coverage']['student_checkpoints']:,} including 576 pilot states"),
('Indexed updater snapshots',f"{B['coverage']['updater_snapshots']:,} including 220 pilot states"),
('Manifest audit',f"{len(B['files'])} files; SHA-256 and byte sizes rechecked for this report"),
('Assay input audit','Train, adaptation, test and locked score hashes checked at all six scales')
])+'''
The student verifier reconstructs each context and recomputes arithmetic accuracy, cross-entropy, signed intervention, and output-spectrum marker from saved E and U. A metric replay is not retraining and it is not an independent replication. The checkpoint index stores every saved measurement state and emitted updater state for the competence assay, not every optimizer step. The seven indexed updater files contain both recipe-policy and updater parameters. Prior experiments reside in their own artifacts and are not included in these counts.

The large scales used rolling recovery snapshots every 2,048 steps plus exact minibatch-draw regeneration. Recovery snapshots store both student parameter tensors, both moment buffers, the completed readouts and the current step. The signature binds task seeds, horizons, recipes, device and Torch version. Interrupted shards were resumed rather than redefined. The pipeline kept completed weight/score shard pairs and the locked scores; the report does not move or overwrite them.

### How to reproduce on the project machine
- Repository: RSI_dot/rsi3; experiment tree at **227c188** before this report builder. Locked plan: REVERSAL_PROTOCOL.md. Student banks are under bank/competence; results, source record and figures are under results.
- Pipeline: competence_bank.py → competence_updater.py locked → verify_competence.py → competence_analysis.py locked → render_competence.py. The PowerShell runner implements that order and skips existing verified work. The verifier requires CUDA as written. Re-rendering needs no new training.
- Full report builder: build_rsi3_full_report.py. It reads the six locked summary/score/state files, all bank scores, the weight manifest, verification files and Pareto tables. It fails on a source hash mismatch. The output bundle is evidence and documentation, not an archive of all checkpoint binaries.
- Mod 251 chronology is recorded separately with UTC file timestamps and hashes. These are provenance records, not third-party attestation or a determination of hackathon eligibility. Mod 997 completed at 21:13:55 UTC on 7 December (00:13:55 on 8 December in Nairobi).
''')
pg('''
## Appendix A. Controls and uncertainty
Values are differences in **thousandths of utility**, except the last column, which is a percentage-point change in the fraction of horizon charged to attain the joint target. All contrasts use paired root intervals, w = 0.25 and eight probe pairs. Negative cost is favorable, but it is not wall-clock time. G10 minus first-order equals the G10 minus G0 estimate here because the first-order map remains frozen at the founding state.
''' + table(['Mod','G10 - shuffled','G10 - step only','G10 - prior only'],[
(s['modulus'],ci(s['beats']['shuffled_meta'],1000,2),ci(s['component_advantage']['step_only'],1000,2),ci(s['component_advantage']['prior_only'],1000,2)) for s in S
])+'''

''' + table(['Mod','G10 - max founder step','Charge change (pp)'],[
(s['modulus'],ci(s['component_advantage']['fixed_max_step'],1000,2),ci(s['outer_delta']['cost_incl_failure'],100,2)) for s in S
])+'''
The bootstrap unit is a paired root. For reproducibility, the locked seed set is 81,091 + 541j for j = 0,...,15; the analysis uses a 20,000-draw percentile bootstrap at seed 470121. Pareto intervals and inclusion shares use 4,000 paired draws at seed 13429 + p. Per-scale and per-probe estimates are not independent measures of trend. The intervals are not over new task banks, optimized recipe grids, or different random draws of the universal test set.

## Appendix B. Evidence files
- **competence_locked_ridge_summary.json:** complete locked estimates, generation curves, probe contrasts, swaps and per-weight endpoint data.
- **RSI3_absolute_steps_pareto.csv:** point coordinates, marginal intervals, non-domination and frontier frequencies.
- **RSI3_joint_target_efficiency.csv:** success and charged steps at all four target pairs, including paired-root uncertainty.
- **RSI3_hypervolume.csv:** incremental volumes and resample summaries.
- **RSI3_Weight_Checkpoint_Index.json and competence_verified_*.json:** paths relative to the experiment root, counts, hashes and replay diagnostics.
- **RSI3_First_Bounded_Test.md:** separately locked negative assay. **REVERSAL_PROTOCOL.md:** plan for the follow-up, not a revision of the first assay. **RSI3_Mod251_Chronology.md:** run provenance.

**Bottom line:** The direction of improvement in an updater must be measured, not inferred from its descendants. Here it improved over its founder, but a fixed meta-rule remained at least as credible across the tested scales. Arithmetic competence and retention of an inherited mechanism are distinct constraints.
''')
md=O/'RSI3_Exhaustive_Research_Report.md'
md.write_text('\n\n<!-- page -->\n\n'.join(pages)+'\n',encoding='utf-8')

from html import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
fontdir=Path(matplotlib.get_data_path())/'fonts'/'ttf'
for name,fil in [('Deja','DejaVuSans.ttf'),('DejaBold','DejaVuSans-Bold.ttf'),('DejaItalic','DejaVuSans-Oblique.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fontdir/fil)))
pdfmetrics.registerFontFamily('Deja',normal='Deja',bold='DejaBold',italic='DejaItalic',boldItalic='DejaBold')
ink='#223247'; navy='#112b43'; accent='#005F73'; light='#E6F1F3'
def sty(name,typ,sz,lead,after=7,before=0,color=ink):
    return ParagraphStyle(name,fontName=typ,fontSize=sz,leading=lead,spaceBefore=before,spaceAfter=after,textColor=colors.HexColor(color),splitLongWords=1)
prose=sty('body','Deja',9.65,13.7)
bullet=sty('list','Deja',9.5,13.4,5); bullet.leftIndent=12; bullet.firstLineIndent=-9
h1=sty('title','DejaBold',30,35,15,9,navy)
h2=sty('heading','DejaBold',19,23,15,0,navy)
h3=sty('subhead','DejaBold',11.4,14.5,5,7,accent)
tc=sty('cell','Deja',8.0,10.8,0); th=sty('thead','DejaBold',8.0,10.8,0,color='#FFFFFF')
tcap=sty('caption','Deja',8.6,12.4,8)
def inline(t):
    t=escape(t.replace('−','-').replace('–','-').replace('—','-'))
    t=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',t)
    t=re.sub(r'(?<!\*)\*([^*\n]+)\*(?!\*)',r'<i>\1</i>',t)
    return t
def decorate(c,d):
    W,H=A4
    c.setTitle('Does a better recipe imply a better updater?')
    c.setSubject('RSI-3: six-scale modular-arithmetic and Fourier-inheritance experiment')
    c.setFont('DejaBold',7.4);c.setFillColor(colors.HexColor(accent)); c.drawString(40,H-26,'RESEARCH REPORT  /  RSI-3')
    c.setFont('Deja',7.4);c.drawRightString(W-40,H-26,'LOCKED SIX-SCALE STUDY')
    c.setStrokeColor(colors.HexColor('#bfd3db'));c.line(40,H-34,W-40,H-34)
    c.line(40,37,W-40,37)
    c.setFillColor(colors.HexColor('#526275'));c.drawString(40,24,'MODULAR ADDITION  /  FOURIER INHERITANCE')
    c.drawRightString(W-40,24,f'{d.page:02d}')
pdf=O/'RSI3_Exhaustive_Research_Report.pdf'
doc=SimpleDocTemplate(str(pdf),pagesize=A4,topMargin=51,bottomMargin=46,leftMargin=40,rightMargin=40)
story=[]
from PIL import Image as PILImage
width=doc.width-12
for page_no,s in enumerate(pages):
    if page_no:story.append(PageBreak())
    ls=s.splitlines();i=0
    while i<len(ls):
        v=ls[i].strip()
        if not v:i+=1;continue
        if v.startswith('|'):
            arr=[]
            while i<len(ls) and ls[i].strip().startswith('|'):
                arr.append([t.strip() for t in ls[i].strip().strip('|').split('|')]);i+=1
            cols=len(arr[0])
            rows=[arr[0]]+arr[2:]
            weights=[max(8,min(36,max(len(r[c]) for r in rows)))**.65 for c in range(cols)]
            wide=[x/sum(weights)*width for x in weights]
            cells=[[Paragraph(inline(x),th if j==0 else tc) for x in r] for j,r in enumerate(rows)]
            t=Table(cells,colWidths=wide,hAlign='LEFT',repeatRows=1)
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(navy)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#edf4f6'),colors.white]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),('LINEBELOW',(0,-1),(-1,-1),.45,colors.HexColor('#b9ccd4'))]))
            story.extend((Spacer(1,3),t,Spacer(1,8)));continue
        if v.startswith('!['):
            f=O/v.rsplit('(',1)[1].rstrip(')')
            with PILImage.open(f) as pim:w,h=pim.size
            scale=min(width/w,(318 if 'Pareto' in f.name else 192)/h)
            story.append(Image(str(f),w*scale,h*scale,hAlign='CENTER'))
            story.append(Spacer(1,6))
        elif v.startswith('# '):story.append(Paragraph(inline(v[2:]),h1))
        elif v.startswith('## '):story.append(Paragraph(inline(v[3:]),h2))
        elif v.startswith('### '):story.append(Paragraph(inline(v[4:]),h3))
        elif v.startswith('- '):story.append(Paragraph(inline('• '+v[2:]),bullet))
        else:story.append(Paragraph(inline(v),tcap if v.startswith('**Figure') else prose))
        i+=1
doc.build(story,onFirstPage=decorate,onLaterPages=decorate)

import fitz
with fitz.open(pdf) as check:
    print('pages',len(check),'expected',len(pages))
    preview=O/'preview';preview.mkdir(exist_ok=True)
    tiles=[]
    for n,page in enumerate(check,1):
        png=preview/f'{n:02d}.png'
        page.get_pixmap(matrix=fitz.Matrix(.8,.8),alpha=False).save(png)
        txt=page.get_text()
        assert len(txt)>500 and '\ufffd' not in txt,(n,len(txt),txt[:50])
        tiles.append(png)
    assert len(check)==len(pages),'section overflow'
with PILImage.open(tiles[0]) as tile:
    w0,h0=tile.size
from PIL import ImageOps
sheet=PILImage.new('RGB',(4*230,((len(tiles)+3)//4)*327),'#dde5ee')
for k,png in enumerate(tiles):
    with PILImage.open(png) as tile:
        img=ImageOps.contain(tile,(224,321));sheet.paste(img,((k%4)*230+3,(k//4)*327+3))
sheet.save(O/'RSI3_preview_contact.png')
path=O/'RSI3_Report_Evidence.zip'
supp=['competence_locked_ridge_summary.json','RSI3_absolute_steps_pareto.csv','RSI3_joint_target_efficiency.csv','RSI3_hypervolume.csv','RSI3_Weight_Checkpoint_Index.json','RSI3_First_Bounded_Test.md','RSI3_Mod251_Chronology.md','RSI3_Competence_Staged_Report.md','RSI3_Pareto_Efficiency.md']+[f'competence_verified_{p}.json' for p in MOD]
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in [md,pdf,*sorted(O.glob('*.png'))]:
        if 'preview' not in f.name:z.write(f,f.name)
    for f in supp:z.write(R/f,'evidence/'+f)
    for p in MOD:
        f=R/f'competence_locked_ridge_{p}_scores.json'
        z.write(f,'evidence/root_scores/'+f.name)
    for f in ('REVERSAL_PROTOCOL.md','build_rsi3_full_report.py'):z.write(D/f,'protocol/'+f)
    z.writestr('README.txt','The PDF and editable Markdown describe the same locked six-scale assay. Figures beside the Markdown use relative links.\nThe evidence directory contains machine-readable scores, Pareto data and replay digests. Large checkpoint binaries remain in the local experiment repository; verify them against the included index. The report builder is meant to run at that repository root.\n')
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None
    print('bundle entries',len(z.namelist()))
print('verified',len(B['files']),'files, locked signs',seed_sign)
