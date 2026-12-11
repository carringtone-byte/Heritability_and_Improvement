from pathlib import Path
from statistics import mean
import json
import numpy as np
D=Path(__file__).resolve().parent
J=lambda k:json.loads((D/k).read_text(encoding='utf8'))
C=J('CHECKPOINT_MANIFEST.json')
R=J('MECH_SUMMARY.json');rr=R[-1]
blocks=lambda v:[mean(v[j:j+2]) for j in (0,2,4)]
def fmt(z,sc=1,d=3):
    a=np.array(blocks(z))*sc
    return f'{a.mean():.{d}f} [{a.min():.{d}f}, {a.max():.{d}f}]'
def pct(a):return 100*mean([v[0] for v in a])
def ra(v):return f"{min(v):.0f}–{max(v):.0f}" if min(v)!=max(v) else f"{min(v):.0f}"
x=J('exclude_duration_997.json')
i=[n for n,(s,a) in enumerate(x['labels']) if a.startswith('live')]
j=[n for n,(s,a) in enumerate(x['labels']) if a.startswith('shuffle')]
sl=lambda q: pct([x['finite_never'][v] for v in q])
count=lambda q:sum(x['metrics_exact_never_trained'][v][0]==1 for v in q)
rows=[f"""# Mechanistic audit of the six-modulus scaling study

**Model-weight recovery, exact circuit extraction and controlled interventions · December 2026**

## What changed after opening the models
**The apparent hidden exact solver was an averaging artifact at large moduli.** At mod 997, the exact arithmetic-symmetric projection ranked the correct answer first in all six live G10 models. A finite implementation using 2,048 translated queries reached **{pct(rr['unrestricted_finite']):.2f}%** on the audited pairs. But if every query that translated onto a training pair was rejected, accuracy fell to **{pct(rr['stricter_finite']):.2f}%**, and even the exact arithmetic average over all never-trained pairs ranked the correct residue only **{ra(rr['g10_never_ranks'])}**. Removing just the five packet rows did not remove the peak. This was mostly a sharp contribution from labeled training pairs, not an exact solver generalizing beneath noisy logits.

**Longer training produces a different result.** At mod 997, after 8,192 G1 updates, the true residue ranked first in the never-trained exact profile in **{count(i)}/6 live models**; 2,048 attempted translated queries with training pairs rejected yielded **{sl(i):.2f}%**. The shuffled comparison yielded **{count(j)}/6** for the exact profile and **{sl(j):.2f}%** for finite averaging. Thus longer training gives an exploitable coarse arithmetic signal away from training pairs, though the model's own raw G1 top-1 remains 0.89%. These are G1 results, not evidence for long-budget G10 retention or exclusive reliance on the founder. In the separate hard-only 32,768-update run, the never-trained exact profile ranked the correct answer first in all three mod-997 seeds, despite only 19.47% raw arithmetic. A training-independent arithmetic peak can emerge without inherited soft outputs; the distinction is how early and strongly it emerges.

## 1. Checkpoint archive and scope
All **{C['models']:,} saved model states** were reconstructed from the recorded recipes: {C['by_kind']['lineage']:,} lineage, {C['by_kind']['data']} hard data-tier, {C['by_kind']['extend']} hard continuation, and {C['by_kind']['duration']} duration-control states. This covers every recorded scaling measurement, including overlapping checkpoints in independently rerun panels. The {C['files']} shards occupy {C['bytes']/1024**2:.1f} MiB and save float32 E and U arrays, seed/condition labels, and input/outgoing packets where available. They are analysis/restore weights, not an archive of every optimizer update or optimizer-state restart files.

Every original logged metric was reproduced; the maximum absolute difference was **{C['replayed_metrics_max_diff']:.3g}**. Original metrics were not overwritten. The manifest records each shard's SHA-256, dimensions recoverable from the payload, and all model identifiers. Raw fit metrics are scored on the original full held-out partition; this audit's multi-intervention scores use the first 512 randomly ordered test orbits, or all available when fewer. Finite averaging uses the first 64. Small differences in raw accuracy between tables reflect scoring subset size. Three independent seed blocks per scale, two modes per block, and matched controls: variation ranges in tables are descriptive seed ranges, not confidence claims.

## 2. From packet to whole output
For the normalized three-dimensional DFT, the exact arithmetic coefficient at (k,k,−k) is twice the sum over features of Ehat(k) squared times Uhat(−k). The resulting one-dimensional residual profile is the orthogonal projection onto logits that depend only on a+b−c. Global centered-logit variance is computed exactly by contractions of the input and output Gram matrices, with no dense p-cubed tensor. Percentages below distinguish the fraction of **all** centered logit energy on arithmetic triads, from the fraction of the **arithmetic** subspace assigned to the founder's frequency.

| Modulus | G10 arithmetic share of total logit energy (%) | Founder mode share within arithmetic triads (%) | Target cosine amplitude | Full-test-subset G10 accuracy (%) |
|---:|---:|---:|---:|---:|"""]
for q in R:
    rows.append(f"| {q['p']} | {fmt(q['triad_share'],100,4)} | {fmt(q['target_share'],100,2)} | {fmt(q['target_amplitude'],1,4)} | {fmt(q['original_acc'],100,2)} |")
rows.append(f"""
At mod 997, the founder frequency carries **{100*mean(rr['target_share']):.2f}%** of arithmetic-triad energy, but the whole arithmetic subspace explains only **{100*mean(rr['triad_share']):.4f}%** of centered logit energy. A near-pure arithmetic spectrum within that subspace is not a statement about the entire computation. The founder harmonic alone ranked the true output first in {sum(v==1 for v in rr['target_rank'])}/6 projected live models; the complementary projected modes alone ranked it first in {sum(v==1 for v in rr['all_other_rank'])}/6. The very small complementary energy matters for the exact position of the peak. A reconstruction based on a dominant frequency by itself is insufficient.

Packet-local readouts and operand-local weight differences tell a different story. At 997, the ten distinct packet operands occupy 1.0% of embedding rows, but account for **{100*mean(rr['localization_fraction']):.2f}%** of squared live-versus-shuffle embedding changes, a **{mean(rr['localization_multiple']):.2f}×** concentration relative to per-row uniformity. This is a matched-weights diagnostic, not a claim that changing those rows causes all downstream differences. The direct packet loss addresses only packet operand rows in E, but the shared readout U and later clean-example gradients can spread its influence. Held-out outputs sharing zero, one, or two packet operands are tabulated separately in the audit JSON; at large p the two-operand cells are too sparse for reliable population comparisons.

### Causal interventions
The exact input bilinear decomposition partitions the output into target×target, complement×complement and two cross terms. Input mode removal and output triad removal are different interventions. For the norm-matched control, remove the same embedding Frobenius norm in the intended, rival, or mode-3 subspace, within each model, then score with unchanged readout. We also remove all exact arithmetic triads, isolate the designated triad, and swap the full arithmetic projection between paired live and shuffled logits without altering the receiving model's other components.

| Modulus | Norm-matched target deletion ΔCE | Rival deletion ΔCE | Mode-3 deletion ΔCE | Raw shuffled output with live triads grafted: accuracy (%) |
|---:|---:|---:|---:|---:|""")
for q in R:
    ds=list(zip(*q['normmatched']))
    rows.append(f"| {q['p']} | {fmt(ds[0],1,5)} | {fmt(ds[1],1,5)} | {fmt(ds[2],1,5)} | {fmt(q['exact_donor_swap_acc'],100,2)} |")
rows.append("""
These ablations measure dependence of test logits on specific components, not that the component is sufficient for top-1 accuracy. The unit for uncertainty remains the paired seed. When the removed component was small, a full Fourier readout can still show a signature even if matched ablations show a small CE effect.

## 3. Why an apparently perfect projection was misleading
Let z be the original model output. The average of z(a+s,b+t,c+s+t) over uniform s and t is exactly the arithmetic-subspace projection. This identity follows from character orthogonality: only Fourier terms with input frequencies equal to minus the output frequency survive. The finite implementation shifts operands, looks up logits, shifts the classes back, and averages. It gets no answer label at inference; however, it uses the known symmetry of addition and can send a held-out query to a pair the model was trained on. This is an intervention on inference, not a claim that the unmodified network solves the problem.

To separate the two sources, evaluate the learned logits on every training orbit, with multiplicity two for off-diagonal unordered pairs. Subtract this exact sum from the all-orbit Fourier result and divide by the number of never-trained ordered pairs. The remaining projected residual profile is exact, not a noisy Monte Carlo estimate. The finite test also rejects any translated operand pair in that specific model's clean training set. Both ordinary and commuted versions are rejected. A separate null removes only the five packet pairs to test whether the exact projection can be explained by those.

| Modulus | All-orbit true-residue rank, live | Never-trained rank, live | Never-trained rank, shuffle | Finite with all queries (%) | Finite excluding training (%) |
|---:|---:|---:|---:|---:|---:|""")
for q in R:
    rows.append(f"| {q['p']} | {ra(q['g10_trainlike_ranks'])} | {ra(q['g10_never_ranks'])} | {ra(q['g10_never_shuffle'])} | {pct(q['unrestricted_finite']):.2f} | {pct(q['stricter_finite']):.2f} |")
rows.append(f"""
At 997, the projected true-answer margin was **{mean(rr['all_margins']):+.5f}** logits over all pairs, **{mean(rr['train_margins']):+.5f}** on training pairs, but **{mean(rr['never_margins']):+.5f}** on never-trained pairs. The latter still has a positive intended cosine amplitude of {mean(rr['never_amplitudes']):.5f}; the inherited broad shape survives after the exact-answer spike disappears. As a separate diagnostic, retaining only 1% of the non-arithmetic residual restores 98.70% on the audited subset, but still relies on the full-orbit projection. It does not bypass the training-pair confound. The finite tests share proposed shifts; the filtered estimator uses fewer accepted shifts, but the **exact** filtered result removes any sample-count explanation for the loss of the correct peak.

## 4. Mechanistic conclusion and next discriminator
There are three separable outcomes: a packet can reproduce the teacher's probability shape, the model can contain a globally detectable low-frequency circuit, and the entire learned system can reliably rank the correct answer first away from training data. These do not scale together. Short-budget mod 997 passes the first and has a weak version of the second; it fails the third. At longer G1 budget, many of the projected never-trained profiles have a correct peak, but the raw network still performs poorly. This separates **inherited coarse Fourier structure**, **memorized exact peaks**, and **generalizing exact peaks**.

The next clean discriminator is to rotate the five teaching pairs across fresh handoffs while holding the number of transmitted probabilities and clean minibatches fixed, then measure rank on a deliberately untouched orbit population. That would test if operand coverage promotes the broad inherited signal into a genuinely generalizing computation rather than amplifying the score on the original five examples. No empirical result for that extra experiment is claimed here.

## 5. Evidence and rerun map
The scaling/mech folder contains checkpoint shards, JSON readouts for every model and all ablation variants, six-scale paired summaries, per-harmonic ranks, independent replay differences and the figure. Run reconstruct.py first; then audit.py and localize.py; audit.py --live generates the required live-history files for harmonic.py; then twirl.py, exclude_training.py, population.py (lineage, duration, and extend --mod 997), manifest.py, summarize.py and build_report.py. Original base code and files are not modified by reconstruction. The formulas for coefficient extraction and bilinear partition were checked by independently enumerating operand pairs at fixed residuals and by recombining logit components. The PDF atlas shows variance share, the source of the spike, true-residue rank, and finite averaging with the strict training exclusion.
""")
(D/'Fourier_Scaling_Mechanistic_Audit.md').write_text('\n'.join(rows).strip()+'\n',encoding='utf8')

