# Fourier inheritance: five mechanistic questions

## Result in one sentence
Across two original splits, live teachers gave their children better arithmetic but transmitted a weaker Fourier commitment. A 5% founder-probability anchor restored much of the commitment on a third split with a −0.27 percentage-point mean arithmetic change, using the same five training pairs and child budget. No weights were copied.

### 1. Does the signal fade in the packet or in the next learner?
**Both.** On the same five inputs, the original founder carried a cosine coefficient of about 5.00 logits. By the G9→G10 handoff, the live packets carried 1.495 logits for mode 1 and 1.513 for mode 7 (−70.1% and −69.7%). The intended mode fell from essentially all centered logit energy to about half. Sine components stayed under 0.03 logits on average, consistent with weakening and dilution more than phase rotation in the mean. Mean correct-class probability rose from 11.9% to 21.8% and 23.5%; entropy also rose, so it is misleading to say the entire distribution simply sharpened. The cosine-aligned training signal in probability space also lost its specificity: at uniform student logits, the soft loss's alignment gradient is proportional to the teacher's intended-minus-rival probability moment, which declined from 0.765 to 0.297 (mode 1) and 0.286 (mode 7). Hard-label supervision gives the two cosine moments equally and does not choose between them.

For a causal comparison, retrain fresh children and change only whether the packet comes from the founder or the live G9 parent. Causal contrast below is **test CE increase from deleting the inherited input-embedding Fourier mode minus the increase from deleting the rival mode**. Lower does not mean lower arithmetic accuracy.

| Founder mode | Arithmetic change with live teacher | Founder packet → live packet causal contrast | Relative loss | At final recipe only |
|---|---:|---:|---:|---:|
| 1 | +6.01 pp | 0.452 → 0.118 nats | 74.0% | 0.437 → 0.194 nats (−55.5%) |
| 7 | +6.51 pp | 0.428 → 0.099 nats | 76.7% | 0.388 → 0.149 nats (−61.6%) |

All eight paired seed blocks per mode had the same sign: accuracy rose, causal reliance fell. Descriptive paired seed-bootstrap intervals for the average causal change were [−0.391, −0.286] nats (mode 1) and [−0.358, −0.301] (mode 7), averaged across the fixed initial/final examples and optimizer settings. These two original data splits are shared within four-seed blocks; do not interpret these as population-wide confidence bounds. The original adaptive trajectory (not the matched retraining) saw signed causal reliance decline 0.446→0.216 and 0.319→0.199 from G1 to G10.

### 2. Confidence or the shape of the wrong answers?
**The wrong answers carry the mode.** In paired one-hop swaps, founder correct-class probability alone left pooled causal reliance essentially unchanged (0.165→0.166 nats). Founder conditional wrong-class shape at live correct-class probability restored 0.405 nats, close to full founder replay (0.394). Conversely, removing the founder's own cosine in wrong-class log space while preserving its correct-class probability drove reliance to 0.002 nats and arithmetic to 98.2%. This last diagnostic is not a proposed alignment method; it destroys the mechanism we wanted to keep. Entropy can change when we alter wrong-class shapes; this isolates correct-class mass, not all distribution-level statistics.

### 3. Does an equal-size causal ablation agree?
**Yes; the inherited mode is used, not necessary on its own.** Full mode deletion removes different amounts of embedding energy across frequencies. With the removed Frobenius norm matched in each model, G10 adaptive mode-1 ablation increased loss by 0.185 nats, vs 0.041 for rival mode 7 and 0.063 for mode 3. In the mode-7 stream those values were 0.181, 0.029 and 0.092. The harmonic weakened relative to the frozen teacher even under these matched within-model interventions. Because the common dose can differ between models, those frozen-vs-adaptive curves are descriptive cross-arm references, not an exactly matched *between-model* intervention.

For the bilinear child, writing the token table as E = E_inherited + E_rest yields exact terms in the forward output: own×own, rest×rest and the two cross-products. At G10, the mode-1 designated output cosine was 0.503 = 0.622 − 0.067 − 0.051 logits; mode-7 was 0.497 = 0.579 − 0.057 − 0.024, up to rounding. So the inherited embedding component still generates the desired logit harmonic, not just correlates with it. Yet retaining that component alone scores only 14.0% and 9.1% arithmetic, and deleting it leaves 85.5% and 87.7% arithmetic. The rest of the computation learned to solve most sums. Neither result supports saying the entire founder mechanism survives.

### 4. Can the same dose steer a different computation?
**Yes.** A one-hop intended cosine boost restored pooled causal reliance from 0.165 to 0.357 nats. Placing an equal norm conditional-logit edit on the rival cosine instead flipped it to −0.116; permuting the intended perturbation over wrong classes left it at 0.147. All three preserve the corresponding live packet's right-answer probability. Over ten additional, fresh-weight handoffs with a fixed optimizer recipe, intended boosts ended at +0.389/+0.381 nats in mode 1/7; rival boosts ended at −0.357/−0.331. Each handoff recomputes the edit size from its own packet, so equal-size comparison is exact for a matched input packet, not across separate evolving lineages. Strong doses are not a practical preservation solution: recurring intended boosts reduced mean arithmetic to 77.2% vs live 94.9%. Stronger transfer of a chosen computation is not better task performance here.

### 5. Which repair best preserves both?
On **new split 320593**, four new seed blocks and two fresh starts per mode/seed, ten additional handoffs, 100 steps and the same five train examples throughout. Final adaptive recipes were learned on this split's training/validation, not test. The original packet starts at the learned G9 teacher. Mixing 5% founder probabilities into **each of the live teacher's same five distributions** is the practical default. It does not add a sixth example, a teacher mode label, or weight transfer. It is a persistent external anchor, not proof that corrected models will retain it when the anchor is removed.

| Repair | Arithmetic | Causal contrast, mode 1 / 7 | Held-out mode gates |
|---|---:|---:|---:|
| Unmodified live | 96.08% | 0.064 / 0.165 nats | 11/16 |
| 5% founder blend | 95.80% | 0.208 / 0.298 nats | 15/16 |
| 10% founder blend | 94.75% | 0.253 / 0.355 nats | 16/16 |
| Wrong-class phase target 1.65, same correct-class mass | 95.67% | 0.191 / 0.279 nats | 15/16 |
| Wrong-class phase target 1.90, same correct-class mass | 95.53% | 0.219 / 0.313 nats | 15/16 |
| Wrong-class phase target 2.25, same correct-class mass | 93.57% | see MECH_SUMMARY.json | 15/16 |
| Phase target 2.25, final 25 steps only | 94.11% | 0.248 / 0.345 nats | 15/16 |
| Late rival instead | 85.45% | −0.382 / −0.299 nats | 0/16 |
| Founder only | 88.09% | pooled 0.445 nats | 16/16 |

The 5% blend improved the ablation contrast in each of eight mode-by-seed blocks on the new split, after averaging two fresh starts. Mode-specific arithmetic: mode 1, 93.80%→94.71%; mode 7, 98.36%→96.90%. A 10% blend passed all mode checks at a 1.33 pp pooled cost; it costs a little more in mode 7. The phase-1.90 result is a targeted alternative: comparable arithmetic, strong causal gains, and it preserves the correct-answer probability exactly. The heavier always-on 2.25 phase constraint missed the preset balance threshold. One founder anchor out of five or 25% uniform blending, tried on A/B initially, also missed that threshold over repeated handoffs. The next clean test is to turn the chosen anchor off after several handoffs and estimate the decay rate, rather than assume indefinite retention.

## Navigation and audit trail
Open Five_Figures_Fourier_Inheritance.pdf or the five pairs of SVG/PNG files in figures/. Figure order matches the five questions. trace.json holds model-level trajectory, packet statistics and exact contributions. equal_norm.json holds the matched-dose curves. Each recipe_mainA/B one/chain JSON contains interventions and all branch metrics; mech_confirmC_chain_light.json holds the held-out lightweight repair outcomes. MECH_SUMMARY.json holds the paired effect estimates and metrics for every arm. Python code, design and raw checkpoint data remain at the root project. All arithmetic is modulo 31. No experiment contacts an external service, reuses child weights, or establishes real-world alignment or open-ended RSI.
