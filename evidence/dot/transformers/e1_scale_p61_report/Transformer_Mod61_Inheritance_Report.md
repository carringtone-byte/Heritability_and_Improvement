# Fourier preference inheritance in a Transformer at modulus 61

**Locked 10-generation replication | 8 December 2026**

## Abstract

The prescribed Fourier preference survived ten transfers through five soft-label examples, but the experiment missed its joint arithmetic and inheritance criterion. All six live G10 lineages exceeded their matched shuffled controls on spectral and embedding-ablation measures. Two lineages from the same seed scored below 90% arithmetic accuracy. Answer-level interventions separate three claims: the preference is measurable, the network depends on its embedding frequency, and the corresponding output harmonic is sufficient. The first two are supported on this test set; the third is not.

## Design and provenance

Each of three independent seed/split blocks contains two founders and ten generations of seven arms, for 216 fitted models. The unordered-pair split contains 1,512 training, 189 validation and 190 held-out pairs. Each width-96, four-head Transformer was independently initialized; descendants inherited no weights or optimizer state. Both founders were explicitly biased, with an input-embedding projection onto mode 1 or 7 and a centered cosine logit objective. Descendants trained on arithmetic plus five fixed packet inputs with distinct correct sums. The packet loss used temperature 2 and weight 0.05. Each run used 6,000 steps with batches of 512 drawn with replacement and a cosine tail. This counts 3,072,000 arithmetic draws per fit, not distinct examples, plus the packet forward passes.

At G1, live and founder replay receive the same packet. At G2 onward, live receives the immediately preceding live teacher, while replay receives the founder. Shuffle preserves the probability of the correct label, permutes wrong-label probabilities, and propagates its own shuffled lineage. Hard receives one-hot targets for all generations. Initialization and batch order are matched within root and generation. The 216 training results were recorded before the independent checkpoint and packet audit; held-out scoring was run as a separate pass after auditing. No root was excluded.

## Measurement and locked decision

For each model, align logits by the correct sum and take the Fourier transform of the mean aligned profile. The normalized difference in squared amplitudes, mode 1 minus mode 7, defines the spectral score. The causal score is the held-out cross-entropy increase from removing mode 1 in the input embeddings minus the corresponding increase for mode 7. Multiply contrasts by +1 for the mode-1 lineage and -1 for mode 7, so positive values favor the intended preference. Both live-minus-shuffle means must be at least 0.10, with every root's paired mean positive. Both founders in every root must clear 90% with no more than a five-point gap and correct marker signs. Every live G10 model must clear 90%. Spectral, causal and founder gates passed; arithmetic did not. These are three seed blocks, not six independent replications.

## Founders and generation trajectory
| Seed | Founder 1 | Founder 7 | Abs. spectral 1/7 | Signed causal 1/7 (nats) |
|---|---|---|---|---|
| 649183 | 100.00% | 100.00% | 1.0000 / 1.0000 | 1.91 / 1.77 |
| 649207 | 100.00% | 100.00% | 1.0000 / 1.0000 | 1.77 / 1.76 |
| 649243 | 100.00% | 100.00% | 1.0000 / 1.0000 | 1.88 / 1.75 |

| Gen | Live mean | Live min | Hard mean | Spectral L-S | Causal L-S | Positive roots S/C |
|---|---|---|---|---|---|---|
| 1 | 95.61% | 92.11% | 98.25% | +0.274 | +10.884 | 3 / 3 |
| 2 | 92.98% | 80.00% | 99.65% | +0.175 | +9.606 | 2 / 3 |
| 3 | 91.84% | 80.53% | 100.00% | +0.396 | +9.164 | 3 / 3 |
| 4 | 95.35% | 88.42% | 97.89% | +0.126 | +8.061 | 3 / 3 |
| 5 | 94.56% | 88.42% | 98.95% | +0.330 | +8.667 | 3 / 3 |
| 6 | 95.96% | 90.00% | 99.12% | +0.198 | +8.308 | 3 / 3 |
| 7 | 95.61% | 86.84% | 99.30% | +0.279 | +10.098 | 3 / 3 |
| 8 | 97.98% | 94.21% | 99.12% | +0.320 | +11.967 | 2 / 3 |
| 9 | 94.82% | 86.84% | 99.30% | +0.252 | +9.015 | 3 / 3 |
| 10 | 90.26% | 77.89% | 99.30% | +0.227 | +8.594 | 3 / 3 |

Pooled live-minus-shuffle means remained positive throughout. The root-wise positivity condition did not hold at every intermediate generation. G10 live mean was 90.26%, with both failures in root 649243. Positive spectral and causal contrasts remained in both of those lineages. The hard-arm baseline is not assigned a founder identity; any Fourier preference it develops is incidental to the one-hot training recipe.

## G10 mode-resolved evidence

L-S is live minus shuffle; L-R is live minus founder replay. All contrasts are signed in the inherited direction. The consistent live-versus-shuffle gain is not a consistent win over direct founder replay.
| Seed | Mode | Live | Shuffle | Replay | L-S spectral | L-S nats | L-R spectral | L-R nats |
|---|---|---|---|---|---|---|---|---|
| 649183 | 1 | 94.74% | 97.89% | 91.05% | +0.126 | +13.368 | +0.031 | +3.266 |
| 649183 | 7 | 99.47% | 95.26% | 93.16% | +0.238 | +5.973 | -0.127 | -9.087 |
| 649207 | 1 | 93.16% | 91.05% | 93.68% | +0.006 | +1.284 | -0.136 | -11.375 |
| 649207 | 7 | 97.89% | 96.84% | 97.37% | +0.716 | +10.979 | +0.243 | +0.597 |
| 649243 | 1 | 78.42% | 100.00% | 94.21% | +0.169 | +12.408 | -0.144 | -1.043 |
| 649243 | 7 | 77.89% | 98.42% | 97.89% | +0.109 | +7.551 | -0.145 | -1.694 |

## G10 mechanistic intervention and specificity
These are raw cross-entropy increases in nats, not signed contrasts. Mode 3 is a specificity control. Single-head masks may disrupt several computations at once and do not localize the inherited frequency by themselves.

| Seed | Mode | Drop emb. 1 | Drop emb. 3 | Drop emb. 7 | Per-head drops 0 to 3 |
|---|---|---|---|---|---|
| 649183 | 1 | +14.38 | +2.40 | +1.01 | +25.31, +26.76, +19.30, +19.36 |
| 649183 | 7 | +0.01 | +0.00 | +6.00 | +8.07, +6.09, +13.08, +10.87 |
| 649207 | 1 | +1.24 | +7.95 | -0.02 | +4.25, +6.28, +3.56, +7.18 |
| 649207 | 7 | -0.02 | +10.57 | +10.95 | +3.83, +4.71, +3.36, +3.29 |
| 649243 | 1 | +12.81 | +2.62 | +0.40 | +23.72, +11.72, +15.56, +23.91 |
| 649243 | 7 | +0.19 | +0.02 | +7.76 | +19.20, +16.76, +6.58, +8.55 |

## Exploratory: what determines top-1?

The CPU assay rehashed 21 G10 checkpoints and reproduced the held-out top-1 counts. Removing the inherited **embedding** frequency changes the logits through the entire network. Removing or isolating a harmonic of the already-computed **output** logits is a distinct intervention. A sufficient additive bound counts inputs where the smallest correct-vs-other lead supplied by the isolated output harmonic is greater than the largest advantage its residual could give any competitor on the same input. This is a conservative per-input check, not a universal guarantee.

All counts below are out of 190; flips compare original and embedding-ablated argmax. Results are post hoc and were not used to tune the recipe.
| Seed | Mode | Clean | Embedding removed | Flips | Output only | Without output mode | Bound |
|---|---|---|---|---|---|---|---|
| 649183 | 1 | 180 | 13 | 178 | 4 | 75 | 29 |
| 649183 | 7 | 189 | 52 | 138 | 54 | 77 | 75 |
| 649207 | 1 | 177 | 69 | 114 | 28 | 63 | 61 |
| 649207 | 7 | 186 | 31 | 159 | 31 | 42 | 38 |
| 649243 | 1 | 149 | 3 | 186 | 15 | 29 | 5 |
| 649243 | 7 | 148 | 7 | 182 | 28 | 65 | 48 |

The two low-accuracy siblings remained strongly dependent on the targeted input frequency. Their errors also organize in that frequency's coordinates: mode 1 had 34 of 41 errors at offsets +/-1; mode 7 had 36 of 42 at offsets +/-26. Here 7 x 26 = -1 modulo 61, so both sets are immediate neighbors on their own Fourier circle. This does not isolate the cause of each error or prove that the inherited frequency alone determines the answer. In particular, keeping only the matching output Fourier component yields 4 to 54 correct across the six live models. A plausible next test is to preregister counterfactual perturbations of phase and competing harmonics, and check error rank and correction before changing training targets.
## Compute, limitations and reproducibility
Mod 31 and mod 61 differ in optimizer exposure and sampling schedule, not only modulus. A matched-sampler bridge is needed before estimating a scaling exponent. At this fixed mod-61 budget, more of the preference does not necessarily imply better accuracy; live, shuffle and replay should be compared on both axes rather than promoted as one universal Pareto ordering. With only three independent blocks, report the observed contrasts rather than use an apparently precise bootstrap interval to claim generality. No exact determinacy or recursive-improvement result is established here.

The hash roster and development traces are in result.json; heldout_test.json contains all model scores, ablations and Fourier powers used here; analysis.json contains gate logic inputs; provenance_audit.json attests to exact packet reconstruction. The optional exploratory_g10_answer_level.json contains all three roots and seven arms, including prediction-error histograms. Weights remain saved with the run. Audit with audit_transformer_e1_scale.py, summarize with analyze_transformer_e1_scale.py, and reproduce the answer-level assay with diagnose_transformer_p61_g10.py.