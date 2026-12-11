import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent
S=json.loads((p/'ORDER_SUMMARY.json').read_text('utf8'))
W=json.loads((p/'WALSH_SUMMARY.json').read_text('utf8'))
order=S['results']; factorial=W['summary']
carrier=json.loads((p/'CARRIER_SUMMARY.json').read_text('utf8'))
from order_experiment import PANELS
sources=[json.loads((p/f'{n}_order.json').read_text()) for ns in PANELS for n in ns]
assert sum(len(z['rows']) for z in sources)==30*(11*8+6)
mx=max(z['crossover_identical_weight_max_abs_diff'] for z in sources)
C=lambda j,g,tag:j[str(g)]['causal'][tag]
def fm(x,d=4):
    return f'{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]'
def status(x):
    return x[1]>0 or x[2]<0
non=C(order,8,'nonadditive')
donor=C(order,9,'raw')
raw=C(order,8,'raw')
passed=status(non) and abs(non[0])>=.02
retained=passed and status(donor) and raw[0]*donor[0]>0
fig,ax=plt.subplots(1,2,figsize=(11,4.6),sharey=True,layout='constrained')
fig.suptitle('Does teaching order survive fresh-weight handoffs?',fontsize=17,weight='bold')
for i, (axes,data,kinds,title,s) in enumerate((
    (ax[0],order,['raw','additive','nonadditive'],'A  |  Single-pulse timing control',4),
    (ax[1],factorial,['raw','linear','cubic'],'B  |  Full 16-history decomposition',4))):
    axes.axhline(0,color='#6a7c87',lw=0.9)
    axes.axvspan(4.5,8.35,color='#e9f4f2',zorder=0)
    for j,(tag,col,mark) in enumerate(zip(kinds,('#233d62','#ac562a','#008269'),('o','s','D'))):
        g=np.arange(4,9)
        x=np.array([C(data,i,tag) for i in g])
        axes.errorbar(g+0.075*(j-1),x[:,0],yerr=np.maximum(0,np.stack((x[:,0]-x[:,1],x[:,2]-x[:,0]))),
                      color=col,ls='-' if j!=1 else '--',marker=mark,ms=4,capsize=2,label=tag.title())
    axes.set(ylim=(-.026,.077),xticks=np.arange(4,9),xlabel='Handoff (last pulse at 4)',title=title)
    axes.spines[['right','top']].set_visible(False)
    axes.legend(frameon=False,fontsize=9)
    axes.grid(alpha=.18)
ax[0].set_ylabel('ABBA minus BAAB causal contrast (nats)')
fig.savefig(p/'Order_Memory.png',dpi=185)
fig.savefig(p/'Order_Memory.pdf')
accuracy=np.array(order['8']['accuracy']['raw'])*100
phase=order['8']['phase']['raw']
sstr=', '.join(f'{x:+.4f}' for x in S['g8_splits'])
txt=f"""# Teaching-order experiment: ABBA versus BAAB

**Decision.** The locked G8 criterion against the isolated-pulse additive null {'passed' if passed else 'did not pass'}. The additional donor-retention criterion {'passed' if retained else 'did not pass'}. The timing contrast persists, but its interpretation depends on the null: additive single pulses in otherwise silent histories underestimate it; the continuously active factorial does not find a robust cubic causal contribution at G8. These are fixed-recipe mod-31 inheritance tests, not tests of open-ended behavior.

At G8 (four fresh-weight handoffs after the last edit), the raw ABBA-minus-BAAB difference was **{fm(raw)} nats**; single-pulse timing predicted **{fm(C(order,8,'additive'))} nats**. The primary residual was **{fm(non)} nats**, compared to the predeclared 0.02-nat minimum and the two-sided sign-flip reference p={S['primary_sign_flip_p']:.4f}. Split-specific residual means (A, B, C) were {sstr} nats. The paired difference in arithmetic was {fm(accuracy,2)} pp.

The block is the root seed, not the model or arithmetic example. There are 5 seed blocks per fixed split, two starting founder modes per block, and 20,000 paired bootstrap draws conditional on splits. Intervals are marginal 95% bootstrap intervals, not equivalence tests. A pulse changes only the conditional wrong-class distribution while leaving right-class mass unchanged. A and B used residue-permuted mode-1 and mode-7 targets; their intervention probability weight, pulse count and mean timing match. Because additive recency need not be linear in slot index, the single-pulse control measures each letter at every slot.

| Stage | Raw contrast (nats) | Single-pulse prediction | Residual beyond single pulses |
|---|---|---|---|
"""
for g in range(4,9):
    txt+=f"| G{g} | {fm(C(order,g,'raw'))} | {fm(C(order,g,'additive'))} | {fm(C(order,g,'nonadditive'))} |\n"
txt+=f"""
**G9 packet crossover.** Training children with the two real G8 donor packets yielded {fm(donor)} nats of separation at the next unedited handoff. Swapping ABBA/BAAB packet provenance while holding the child recipe, data and initialization fixed transferred donor-dependent outcomes. Matched packets across the two logical host labels, including the shared probability average, yielded matching scores and weights to CUDA numerical precision (max weight-element difference {mx:.3g}). Host labels carry no training input; the clamp checks implementation, not extra evidence for a latent path outside the handoff.

**Saturated factorial.** Training all 16 four-pulse histories separately verifies an exact algebraic result: because ABBA and BAAB are complementary in all four slots, their contrast is the sum of degree-one and degree-three Walsh contributions. Even degrees cancel. The degree-one estimate is averaged over other A/B pulses and is not the same null as the single-pulse response measured in otherwise silent histories.

| Stage | Raw (nats) | Degree-one | Degree-three |
|---|---|---|---|
"""
for g in range(4,9):
    txt+=f"| G{g} | {fm(C(factorial,g,'raw'))} | {fm(C(factorial,g,'linear'))} | {fm(C(factorial,g,'cubic'))} |\n"
txt+=f"""
At G8 the packet-side degree-three contribution (intended frequency-1 minus frequency-7 probability moment) was {fm(factorial['8']['packet_moment']['cubic'])}. This is a secondary output-state diagnostic, not a model-weight readout. Exact Walsh reconstruction error was below 1e-12, and the duplicate ABBA/BAAB runs agreed in causal nats within {W['max_primary_causal_discrepancy']:.3g}. The two recency controls target different causal quantities; they should not be pooled or presented as interchangeable replications. All timing comparisons reuse the existing three dataset partitions, so they do not establish cross-dataset transport.

**Same-cadence neutral-carrier check (exploratory).** We also measured all eight one-slot comparisons with the other slots using a neutral midpoint of A and B at the same 30% blend. This matches the active pulse cadence without supplying a directional preference on the other slots. This single-slot superposition predicts {fm(carrier['8']['carrier'])} nats at G8; the remaining observed-minus-predicted contrast is {fm(carrier['8']['residual'])}. This adjustment narrows but does not erase the gap to the observed mean. A simple mechanism explains why the nulls can disagree: even if the inherited-state update is x_next = M[(1-alpha) x + alpha u] with linear M, a later active blend multiplies the older contribution by (1-alpha); an untreated update does not have that extra attenuation. Neither neutral midpoint nor factorial average is proof of the specific mechanism, but the all-active factorial provides little G8 support for a large nonlinear causal order component. The bounded interpretation is a persistent, packet-borne order/timing effect with baseline-dependent departures from additivity. 

**Reproduce:** from the project root run order_experiment.py, factorial.py, carrier.py, then order_report.py (all under followups/order) using the project CUDA-enabled Python. The six original starting-parent cohorts are read-only. ORDER_SUMMARY.json, WALSH_SUMMARY.json and CARRIER_SUMMARY.json expose the complete generationwise effects; the cohort JSONs contain raw terminal and trajectory scores, and the original primary outputs also include the G8 donor packets. Figure: Order_Memory.pdf.
"""
(p/'ORDER_RESULTS.md').write_text(txt,encoding='utf-8')
print(txt)

