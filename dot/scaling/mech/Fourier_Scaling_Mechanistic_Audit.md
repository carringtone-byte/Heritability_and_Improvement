# Mechanistic audit of the six-modulus scaling study

**Model-weight recovery, exact circuit extraction and controlled interventions · December 2026**

## What changed after opening the models
**The apparent hidden exact solver was an averaging artifact at large moduli.** At mod 997, the exact arithmetic-symmetric projection ranked the correct answer first in all six live G10 models. A finite implementation using 2,048 translated queries reached **63.54%** on the audited pairs. But if every query that translated onto a training pair was rejected, accuracy fell to **0.26%**, and even the exact arithmetic average over all never-trained pairs ranked the correct residue only **16–84**. Removing just the five packet rows did not remove the peak. This was mostly a sharp contribution from labeled training pairs, not an exact solver generalizing beneath noisy logits.

**Longer training produces a different result.** At mod 997, after 8,192 G1 updates, the true residue ranked first in the never-trained exact profile in **4/6 live models**; 2,048 attempted translated queries with training pairs rejected yielded **30.47%**. The shuffled comparison yielded **5/6** for the exact profile and **16.15%** for finite averaging. Thus longer training gives an exploitable coarse arithmetic signal away from training pairs, though the model's own raw G1 top-1 remains 0.89%. These are G1 results, not evidence for long-budget G10 retention or exclusive reliance on the founder. In the separate hard-only 32,768-update run, the never-trained exact profile ranked the correct answer first in all three mod-997 seeds, despite only 19.47% raw arithmetic. A training-independent arithmetic peak can emerge without inherited soft outputs; the distinction is how early and strongly it emerges.

## 1. Checkpoint archive and scope
All **1,806 saved model states** were reconstructed from the recorded recipes: 1,080 lineage, 216 hard data-tier, 126 hard continuation, and 384 duration-control states. This covers every recorded scaling measurement, including overlapping checkpoints in independently rerun panels. The 158 shards occupy 239.6 MiB and save float32 E and U arrays, seed/condition labels, and input/outgoing packets where available. They are analysis/restore weights, not an archive of every optimizer update or optimizer-state restart files.

Every original logged metric was reproduced; the maximum absolute difference was **0**. Original metrics were not overwritten. The manifest records each shard's SHA-256, dimensions recoverable from the payload, and all model identifiers. Raw fit metrics are scored on the original full held-out partition; this audit's multi-intervention scores use the first 512 randomly ordered test orbits, or all available when fewer. Finite averaging uses the first 64. Small differences in raw accuracy between tables reflect scoring subset size. Three independent seed blocks per scale, two modes per block, and matched controls: variation ranges in tables are descriptive seed ranges, not confidence claims.

## 2. From packet to whole output
For the normalized three-dimensional DFT, the exact arithmetic coefficient at (k,k,−k) is twice the sum over features of Ehat(k) squared times Uhat(−k). The resulting one-dimensional residual profile is the orthogonal projection onto logits that depend only on a+b−c. Global centered-logit variance is computed exactly by contractions of the input and output Gram matrices, with no dense p-cubed tensor. Percentages below distinguish the fraction of **all** centered logit energy on arithmetic triads, from the fraction of the **arithmetic** subspace assigned to the founder's frequency.

| Modulus | G10 arithmetic share of total logit energy (%) | Founder mode share within arithmetic triads (%) | Target cosine amplitude | Full-test-subset G10 accuracy (%) |
|---:|---:|---:|---:|---:|
| 31 | 61.1375 [57.5837, 66.3649] | 40.80 [33.06, 50.01] | 1.3165 [1.2014, 1.4726] | 96.64 [95.32, 98.92] |
| 61 | 55.0272 [46.3061, 61.9748] | 56.31 [49.59, 62.04] | 1.8238 [1.5168, 2.0654] | 97.33 [97.27, 97.36] |
| 127 | 50.3081 [44.2849, 57.4892] | 93.68 [91.84, 96.89] | 2.5398 [2.2989, 2.9579] | 12.14 [6.93, 15.43] |
| 251 | 18.1035 [11.2618, 21.8279] | 99.73 [99.63, 99.78] | 0.7804 [0.5758, 0.8867] | 0.81 [0.49, 0.98] |
| 499 | 1.1589 [0.3328, 2.6349] | 98.77 [98.22, 99.81] | 0.0815 [0.0468, 0.1428] | 0.26 [0.20, 0.39] |
| 997 | 0.0745 [0.0560, 0.0853] | 99.14 [98.93, 99.32] | 0.0113 [0.0097, 0.0125] | 0.03 [0.00, 0.10] |

At mod 997, the founder frequency carries **99.14%** of arithmetic-triad energy, but the whole arithmetic subspace explains only **0.0745%** of centered logit energy. A near-pure arithmetic spectrum within that subspace is not a statement about the entire computation. The founder harmonic alone ranked the true output first in 1/6 projected live models; the complementary projected modes alone ranked it first in 6/6. The very small complementary energy matters for the exact position of the peak. A reconstruction based on a dominant frequency by itself is insufficient.

Packet-local readouts and operand-local weight differences tell a different story. At 997, the ten distinct packet operands occupy 1.0% of embedding rows, but account for **4.85%** of squared live-versus-shuffle embedding changes, a **4.84×** concentration relative to per-row uniformity. This is a matched-weights diagnostic, not a claim that changing those rows causes all downstream differences. The direct packet loss addresses only packet operand rows in E, but the shared readout U and later clean-example gradients can spread its influence. Held-out outputs sharing zero, one, or two packet operands are tabulated separately in the audit JSON; at large p the two-operand cells are too sparse for reliable population comparisons.

### Causal interventions
The exact input bilinear decomposition partitions the output into target×target, complement×complement and two cross terms. Input mode removal and output triad removal are different interventions. For the norm-matched control, remove the same embedding Frobenius norm in the intended, rival, or mode-3 subspace, within each model, then score with unchanged readout. We also remove all exact arithmetic triads, isolate the designated triad, and swap the full arithmetic projection between paired live and shuffled logits without altering the receiving model's other components.

| Modulus | Norm-matched target deletion ΔCE | Rival deletion ΔCE | Mode-3 deletion ΔCE | Raw shuffled output with live triads grafted: accuracy (%) |
|---:|---:|---:|---:|---:|
| 31 | 0.18185 [0.12412, 0.23823] | 0.04303 [0.01131, 0.09042] | 0.03066 [0.01028, 0.04787] | 97.96 [96.76, 98.92] |
| 61 | 0.11124 [0.07180, 0.14320] | 0.02741 [0.01070, 0.03849] | 0.01212 [-0.00704, 0.04275] | 91.54 [87.70, 96.09] |
| 127 | 0.13010 [0.11677, 0.14214] | -0.02682 [-0.02925, -0.02249] | -0.01973 [-0.02128, -0.01877] | 8.72 [4.88, 11.72] |
| 251 | 0.10487 [0.08970, 0.12307] | -0.01014 [-0.01350, -0.00772] | -0.00564 [-0.01297, -0.00002] | 1.04 [0.88, 1.17] |
| 499 | 0.02417 [0.01672, 0.03650] | -0.00037 [-0.00139, 0.00044] | -0.00211 [-0.00296, -0.00124] | 0.20 [0.00, 0.29] |
| 997 | 0.00586 [0.00546, 0.00654] | 0.00060 [-0.00042, 0.00133] | -0.00015 [-0.00025, -0.00008] | 0.23 [0.00, 0.39] |

These ablations measure dependence of test logits on specific components, not that the component is sufficient for top-1 accuracy. The unit for uncertainty remains the paired seed. When the removed component was small, a full Fourier readout can still show a signature even if matched ablations show a small CE effect.

## 3. Why an apparently perfect projection was misleading
Let z be the original model output. The average of z(a+s,b+t,c+s+t) over uniform s and t is exactly the arithmetic-subspace projection. This identity follows from character orthogonality: only Fourier terms with input frequencies equal to minus the output frequency survive. The finite implementation shifts operands, looks up logits, shifts the classes back, and averages. It gets no answer label at inference; however, it uses the known symmetry of addition and can send a held-out query to a pair the model was trained on. This is an intervention on inference, not a claim that the unmodified network solves the problem.

To separate the two sources, evaluate the learned logits on every training orbit, with multiplicity two for off-diagonal unordered pairs. Subtract this exact sum from the all-orbit Fourier result and divide by the number of never-trained ordered pairs. The remaining projected residual profile is exact, not a noisy Monte Carlo estimate. The finite test also rejects any translated operand pair in that specific model's clean training set. Both ordinary and commuted versions are rejected. A separate null removes only the five packet pairs to test whether the exact projection can be explained by those.

| Modulus | All-orbit true-residue rank, live | Never-trained rank, live | Never-trained rank, shuffle | Finite with all queries (%) | Finite excluding training (%) |
|---:|---:|---:|---:|---:|---:|
| 31 | 1 | 1 | 1 | 100.00 | 100.00 |
| 61 | 1 | 1 | 1 | 100.00 | 100.00 |
| 127 | 1 | 1 | 1 | 100.00 | 100.00 |
| 251 | 1 | 13–25 | 6–70 | 100.00 | 0.00 |
| 499 | 1 | 28–56 | 13–419 | 100.00 | 0.78 |
| 997 | 1 | 16–84 | 94–848 | 63.54 | 0.26 |

At 997, the projected true-answer margin was **+0.01674** logits over all pairs, **+0.36472** on training pairs, but **-0.00110** on never-trained pairs. The latter still has a positive intended cosine amplitude of 0.00828; the inherited broad shape survives after the exact-answer spike disappears. As a separate diagnostic, retaining only 1% of the non-arithmetic residual restores 98.70% on the audited subset, but still relies on the full-orbit projection. It does not bypass the training-pair confound. The finite tests share proposed shifts; the filtered estimator uses fewer accepted shifts, but the **exact** filtered result removes any sample-count explanation for the loss of the correct peak.

## 4. Mechanistic conclusion and next discriminator
There are three separable outcomes: a packet can reproduce the teacher's probability shape, the model can contain a globally detectable low-frequency circuit, and the entire learned system can reliably rank the correct answer first away from training data. These do not scale together. Short-budget mod 997 passes the first and has a weak version of the second; it fails the third. At longer G1 budget, many of the projected never-trained profiles have a correct peak, but the raw network still performs poorly. This separates **inherited coarse Fourier structure**, **memorized exact peaks**, and **generalizing exact peaks**.

The next clean discriminator is to rotate the five teaching pairs across fresh handoffs while holding the number of transmitted probabilities and clean minibatches fixed, then measure rank on a deliberately untouched orbit population. That would test if operand coverage promotes the broad inherited signal into a genuinely generalizing computation rather than amplifying the score on the original five examples. No empirical result for that extra experiment is claimed here.

## 5. Evidence and rerun map
The scaling/mech folder contains checkpoint shards, JSON readouts for every model and all ablation variants, six-scale paired summaries, per-harmonic ranks, independent replay differences and the figure. Run reconstruct.py first; then audit.py and localize.py; audit.py --live generates the required live-history files for harmonic.py; then twirl.py, exclude_training.py, population.py (lineage, duration, and extend --mod 997), manifest.py, summarize.py and build_report.py. Original base code and files are not modified by reconstruction. The formulas for coefficient extraction and bilinear partition were checked by independently enumerating operand pairs at fixed residuals and by recombining logit components. The PDF atlas shows variance share, the source of the spike, true-residue rank, and finite averaging with the strict training exclusion.
