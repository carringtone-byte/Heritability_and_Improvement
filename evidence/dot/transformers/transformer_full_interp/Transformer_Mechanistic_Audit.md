# Transformer mechanistic audit

## Executive summary

### A one-time phase edit changed what later generations treated as the answer

We rotated the engineered decoder's G10 parent packet by one Fourier bin. Only **0.0%** of the resulting G10 validation predictions were correct arithmetic; **99.6%** matched the specific shifted answer. With new weights, correct hard labels, and no renewed phase edit, the shifted rule still won **99.2% at G11** and **97.5% at G12**. Estimating the phase error on training examples and rotating only the G12 readout harmonic back restored **95.7%** true arithmetic on validation; shifting by the same magnitude in the opposite direction gave **0.0%**. This distinguishes a working but miscalibrated calculator from a broken one. It is conditional on an engineered channel; the phase template is heavily weighted and the correct-label signal is not the only objective.

### A clean packet does not certify causal determinacy

At G10 the packet-only decoder put **99.3%** of outgoing coherent packet power in the intended mode, yet a lexical phase edit redirected its answer only **8.8%** of the time (versus **98.0%** for transport). Deletion still dropped packet-only arithmetic from **51.1% to 12.3%**, so the mode mattered without determining the answer in the tested way. The transport circuit added and cancelled independent operand-phase shifts in the way modular addition predicts. Its readout phase tracked all sampled continuous paths at native embedding radii, but reciprocal radius changes broke it even with the product of radii fixed. It is not simply a pure complex multiplier.

### What the parent actually supplies is small

At the G10 handoff, a phase-centered analytic cosine with the same frequency and amplitude scored **98.2%**, versus **96.2%** for the exact live-packet replay; the experiment does not show a need for richer parent-specific content. The normalization in the transport codec deliberately reduces the parent to frequency and phase. The original frozen circuit lost accuracy when its square branch was removed, but after fresh matched optimization a ReLU-only model reached **96.1%**. Flat operand-only attention retraining reached **75.7%**. The exact implementation can change without losing the preferred answer rule, and acute lesion dependence is not the same as architectural necessity.

### Numeric Transformers: competence, inheritance and scale diverge

A matched recent-teacher swap improved validation arithmetic **19.6 points** while reducing target-only accuracy **23.8 points**. At mod 499, rotating four training-selected Fourier components in one operand moved the predicted shifted answer into the top 20 **28.1%** of the time, versus **2.0%** for the same-norm reverse rotation. Mod 997 showed no comparable effect at the tested budget. Low top-1 accuracy can therefore hide partial arithmetic, but it does not imply partial arithmetic at every scale.

## What is new in this experiment

Fourier modular addition and multiple implementable algorithm families are established results ([Nanda et al.](https://arxiv.org/abs/2301.05217), [Zhong et al.](https://arxiv.org/abs/2306.17844)). Phase coupling during the training of a single model is also studied in [He et al.](https://arxiv.org/abs/2602.16849). The differentiating result here is a controlled intervention across fresh generations: introduce a phase error at one parent-to-child handoff, trace it through later handoffs and a functioning decoder, then reverse it by editing just the candidate mode. The longitudinal packet/embedding/readout dissociation and the matched analytic substitute are separate tests of signal observability and causal use. This is a scoped novelty argument, not a systematic literature review or a first-ever claim.
**Scope.** 410 archived decoder checkpoints, 1,288 numeric checkpoints across 18 archives, and 140 fresh matched decoder fork checkpoints. All new assays are exploratory and use training or validation only; the original held-out tests and weights are untouched. Results do not establish autonomous RSI, broad linguistic understanding, or a literature-priority claim. Independent paired units are roots, not templates, modes, or perturbations. All original and fork weights remain saved in the project; the evidence archive contains measurements, code and provenance rather than weights.


## Sentence decoder: how an inherited Fourier mode becomes an answer

This post-hoc mechanistic audit uses only the original validation operand pairs and training data where stated. The prior held-out test was not rerun. There are 410 audited-frozen checkpoints, 68,815 condition-by-template rows in the main intervention census, 35,950 phase/radius/transplant rows, 10,200 continuous-phase rows, and 140 fresh matched validation-only endpoint forks. Independent unit: five roots; modes and templates are averaged within each root for paired contrasts. Small-sample bootstrap intervals are descriptive, not a confirmatory population claim.

## Q1. Is the mode computing on both operands, or only identifying a chosen answer?

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| A +1 bin | 98.7% | 95.1% | 13.1% | 5.6% |
| B +1 bin | 98.7% | 95.1% | 13.1% | 5.6% |
| A +1, B −1 | 96.4% | 85.9% | 49.5% | 3.4% |
| A +1, B +1 | 98.0% | 91.9% | 8.8% | 2.1% |
| A +3, B −6 | 98.1% | 92.5% | 17.4% | 4.2% |
| A +8 bins | 98.4% | 92.3% | 12.4% | 2.2% |
| A +8, B −8 | 98.3% | 93.3% | 38.7% | 4.2% |
| A +8, B +8 | 98.1% | 92.6% | 14.9% | 3.4% |

Each phase bin is mapped to a modular increment using the inverse mode index; the ground-truth counterfactual is y plus the sum of the two perturbation increments. The original words never change. A and B equality is expected from the positionless model and matched operand orientations, not independent replication. Sham/no-edit and rival-mode controls distinguish predictable phase shifts from generic input damage. Actual word substitution is compared only where the edited pair is also in the validation split.

- A/1, transport minus codec: **+85.6 pp [+71.4 pp, +95.0 pp]**; paired root effects +84.8 pp, +58.6 pp, +96.5 pp, +94.1 pp, +93.8 pp.

- cancel/1, transport minus codec: **+46.9 pp [+35.6 pp, +61.9 pp]**; paired root effects +36.5 pp, +74.6 pp, +37.7 pp, +33.7 pp, +52.1 pp.

- double/1, transport minus codec: **+89.2 pp [+82.4 pp, +96.0 pp]**; paired root effects +95.3 pp, +81.8 pp, +100.0 pp, +89.6 pp, +79.5 pp.

## Q2. Do the transported coefficients combine continuously, even between words?

| Branch / path | Winding match | Winding + amplitude floor | Within half answer bin |
|---|---|---|---|
| full / A | 100.0% | 100.0% | 100.0% |
| full / B | 100.0% | 100.0% | 100.0% |
| full / cancel | 100.0% | 100.0% | 100.0% |
| full / double | 100.0% | 100.0% | 100.0% |
| fixed_keys / A | 97.8% | 93.4% | 34.8% |
| fixed_keys / B | 97.8% | 93.3% | 34.8% |
| fixed_keys / cancel | 85.5% | 36.1% | 64.6% |
| fixed_keys / double | 64.2% | 59.8% | 38.5% |
| bilin / A | 100.0% | 100.0% | 78.3% |
| bilin / B | 100.0% | 100.0% | 77.6% |
| bilin / cancel | 100.0% | 100.0% | 78.2% |
| bilin / double | 100.0% | 100.0% | 78.1% |
| r+relu+sq_nonbilin / A | 100.0% | 100.0% | 75.6% |
| r+relu+sq_nonbilin / B | 100.0% | 100.0% | 75.9% |
| r+relu+sq_nonbilin / cancel | 100.0% | 100.0% | 75.9% |
| r+relu+sq_nonbilin / double | 100.0% | 100.0% | 76.5% |

We sweep 64 evenly spaced angles per loop on 32 fixed validation prompts per root/mode/template, with trajectories (1,0), (0,1), (1,−1), and (1,1). Expected winding in the Fourier convention used here is −1, −1, 0, and −2. The amplitude floor requires the minimum to exceed 10% of the original prompt’s native coefficient magnitude. A loop with the right winding can still be inaccurate or pass dangerously near zero. These off-token manipulations are probes, not language generalization or an analytic proof.

## Q3. Does attention carry phase through key routing or through values?

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| A: neither | 1.3% | 12.3% | 11.2% | 5.4% |
| A: keys only | 19.2% | 42.8% | 10.8% | 5.7% |
| A: values only | 84.3% | 67.2% | 12.8% | 5.3% |
| double: neither | 0.0% | 0.5% | 4.9% | 2.5% |
| double: keys only | 2.8% | 17.7% | 4.9% | 1.9% |
| double: values only | 54.2% | 49.4% | 8.7% | 2.6% |

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| Flat all tokens | 5.3% | 5.3% | 3.1% | 3.2% |
| Flat only operands | 56.1% | 33.8% | 40.6% | 4.1% |
| Mean by template | 52.5% | 33.8% | 40.2% | 3.8% |
| Only operand A | 2.7% | 0.4% | 1.0% | 0.1% |
| Non-operands only | 1.6% | 4.7% | 2.5% | 4.1% |

| Heads retained | Average across coalitions | Best per checkpoint (post hoc) |
|---|---|---|
| 0 | 1.0% | 1.0% |
| 1 | 5.6% | 9.9% |
| 2 | 11.5% | 20.9% |
| 3 | 26.7% | 55.5% |
| 4 | 96.2% | 96.2% |

- Values-only minus keys-only for one shifted operand: **+65.1 pp [+61.5 pp, +69.9 pp]**. Q comes from the final word and is unchanged by editing two earlier operands in this one-block architecture; the split intervenes on attention weights versus the tensors they mix.

## Q4. Is there a literal operand interaction in the MLP, and is it sufficient?

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| Attention residual only | 3.9% | 6.6% | 2.2% | 0.0% |
| Residual + ReLU | 25.1% | 73.0% | 2.8% | 1.2% |
| Residual + square | 17.4% | 14.9% | 43.3% | 3.3% |
| A×B square cross-term only, no readout bias | 72.0% | 21.4% | 61.2% | 11.3% |
| All except the pure A×B square term | 63.2% | 65.0% | 4.7% | 1.0% |
| Intact | 96.2% | 78.2% | 51.1% | 3.4% |

With native weights fixed, split the pre-MLP vector into c + a + b (ordinary context and the two weighted value contributions). The square units decompose exactly into the three self-squares and three pair products. Removing only 2a·b in square-unit coordinates is not the same edit as deleting the square branch, and the isolated term is not a full circuit. ReLU interactions are not assigned to a unique operand pair.

- bilin: variance uniquely explained by the sum harmonic after other regressors, 93.4%; by the difference harmonic, 0.9%. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.

- r+relu: variance uniquely explained by the sum harmonic after other regressors, 71.8%; by the difference harmonic, 2.5%. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.

- r+both: variance uniquely explained by the sum harmonic after other regressors, 93.2%; by the difference harmonic, 0.0%. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.

## Q5. Why do the weaker transmission arms fail, and is the working circuit radius-invariant?

| Assay | transport | guided | codec | shuffled |
|---|---|---|---|---|
| native | 96.2% | 78.2% | 51.1% | 3.4% |
| target numeric | 100.0% | 84.2% | 36.3% | 5.1% |
| target plus native constant | 100.0% | 84.2% | 36.3% | 5.1% |
| phase aligned native | 97.2% | 78.1% | 50.6% | 3.4% |
| calibrate aligned phase target | 100.0% | 85.3% | 36.1% | 4.8% |
| target no prior | 100.0% | 86.9% | 36.6% | 4.9% |
| phase coherence | 100.0% | 99.7% | 96.0% | 31.8% |

| A radius × B radius | Native routes | Frozen routes |
|---|---|---|
| 0.25 × 4 | 4.7% | 3.6% |
| 0.5 × 2 | 23.4% | 8.8% |
| 1 × 1 | 96.2% | 96.2% |
| 2 × 0.5 | 23.4% | 8.8% |
| 4 × 0.25 | 4.7% | 3.6% |

Train-only phase alignment uses a single circular offset; it cannot fix pair-dependent phase error. Reciprocal radius scaling leaves the product of radii constant, so an isolated homogeneous complex multiplier predicts invariant output phase. The whole circuit is not assumed to be that multiplier merely because phase composition works at native radii.

## Q6. Is there a reusable lexical interface across model generations?

| Donor | One operand, no phase edit | Both operands, no phase edit | One operand, +1 bin |
|---|---|---|---|
| immediate | 85.6% | 76.4% | 91.1% |
| same_founder | 79.1% | 69.9% | 88.3% |
| other_founder | 4.0% | 2.8% | 3.8% |

The alignment is fit to 16 fixed numeral identities, not answers, via a single orthogonal map and scalar norm match. The opposite-mode founder is a negative control using its own 2-D plane. The experiment tests interchange of this representation, not interchangeable full weights or neuron-by-neuron identity.

## Q7. Which dependencies are frozen accidents, and what information did the parent actually provide?

| Matched G10 architectural fork | New wording | Lexical shift | Strong gate | Vs native replay (95% descriptive) |
|---|---|---|---|---|
| native_replay | 96.2% | 98.0% | 10/10 | +0.0 pp [+0.0 pp, +0.0 pp] |
| flat_numeric | 75.7% | 78.7% | 1/10 | -20.4 pp [-31.1 pp, -12.2 pp] |
| relu_only | 96.1% | 96.7% | 9/10 | -0.0 pp [-3.3 pp, +3.2 pp] |
| flat_numeric_relu_only | 74.3% | 80.4% | 0/10 | -21.9 pp [-24.9 pp, -19.6 pp] |
| label_only | 82.2% | 89.3% | 0/10 | -13.9 pp [-18.5 pp, -9.3 pp] |

Maximum outgoing-logit discrepancy between native replay and archived originals: 0. The fixed route uses a numeral-token mask and therefore explicitly knows which tokens to average. A lesion at inference and a model retrained with that lesion ask different questions; repeatability at this budget does not rule out compensation with longer optimization.

| G10 parent-channel fork | True arithmetic | Packet counterfactual | Strong gate | Vs original (95% descriptive) |
|---|---|---|---|---|
| analytic_matched | 98.2% | 98.2% | 10/10 | +2.0 pp [+0.4 pp, +3.7 pp] |
| parent_coherent_phase | 96.3% | 96.3% | 10/10 | +0.1 pp [-1.4 pp, +1.5 pp] |
| counterfactual_phase | 0.0% | 99.6% | 0/10 | -96.2 pp [-97.1 pp, -95.3 pp] |
| other_parent | 96.2% | 96.2% | 10/10 | +0.0 pp [+0.0 pp, +0.0 pp] |
| guide_only_other | 82.2% | 82.2% | 0/10 | -13.9 pp [-18.5 pp, -9.3 pp] |

- Compared with the same-frequency canonical cosine, the outgoing parent kernel differs by mean RMSE 0.0459 at amplitude 5; its mean power fraction in the selected Fourier mode is 100.0%.

- Switching to the opposite-frequency parent switched the decoder’s dominant output mode to the donor for 10/10 lineages; the guide-only opposite-mode control did so for 0/10.

- The training helper receives class ordering and known sums. The transported one-frequency kernel has at most phase, amplitude, and frequency before normalization; amplitude is fixed. A matched analytic substitute tests how much parent information is needed, not whether the earlier lineage handoffs were fraudulent. A shifted-phase packet tests whether the child will inherit a systematic wrong answer even with correct hard labels present. It is not a deployed intervention.

## Q8. If a deliberately wrong phase is inherited, does it self-correct?

| Starting packet | Generation | Original labels | Original shifted target |
|---|---|---|---|
| analytic_matched | 11 | 98.5% | 98.5% |
| analytic_matched | 12 | 97.2% | 97.2% |
| counterfactual_phase | 11 | 0.4% | 99.2% |
| counterfactual_phase | 12 | 2.3% | 97.5% |

The G11 and G12 students start with fresh weights and get correct hard labels; the channel processes their immediate parent normally, with no further phase shift inserted. The only deliberate edit occurred in the G10 training packet. The analytic branch controls for training at the same horizon. This is a separately named counterfactual branch, not an extension or rescoring of the original frozen G10 result.

## Scope and provenance

This is an exploratory follow-up to the frozen four-arm mod-31 experiment. Fourier composition in arithmetic models is not itself novel: see [Nanda et al.](https://arxiv.org/abs/2301.05217), [Zhong et al.](https://arxiv.org/abs/2306.17844), and [Kantamneni and Tegmark](https://arxiv.org/abs/2502.00873). The useful contribution here is the longitudinal causal comparison, continuous phase winding versus radius stress, and matched parent-payload substitutions, not a first-ever claim. No inference about unrestricted language, persistent safety properties, or recursive self-improvement follows.

All quoted new scores use validation; reported baseline here need not equal the prior held-out baseline. Equivalent wording variations and mirrored operands are paired observations, not independent seeds. Acute lesions can be off distribution. The numeric validation assays and decoder assays use separate models and should not be pooled. No scaling past mod 31 on the sentence decoder was run. Original checkpoints were SHA-checked before each analysis; new fork entries carry their own digests and parent/reference digests.


## Decoder figures

![Operand phase algebra](01_Operand_phase_algebra.png)

![Continuous winding](02_Continuous_winding.png)

![Circuit factorial](03_Circuit_factorial.png)

![Radius and transplant](04_Radius_and_transplant.png)

![Training forks and channel](05_Training_forks_and_channel.png)



# Flow of the Fourier signal over generations

The packet, learned numeral embeddings, circuit output and causal effect are different observables. The packet index uses the raw parent logits on the actual 62 training pairs / three phrasings. Its coherent power is measured after realigning each row to its correct sum. For the receiver, validation scores come from saved checkpoints. This does not link exemplars across generations by weight transfer.

Layer carrier values are exact signed contributions to the target-aligned real Fourier coefficient of validation logits. They are additive in logit units within each model; negative values oppose the correct phase. They are not shares of conserved information, nor are raw magnitudes comparable across objectives without noting scale. The final-token lexical residual and output bias have effectively zero coherent sum term on the full balanced packet, but can be nonzero on sampled validation rows; the raw table retains them. Single-mode lexical projection in transport/guided is imposed in training, so lexical power itself is not evidence of causal use.

| Arm | Gen. | Packet share | Lexical power | Target only | Lexical shift | Unedited | Attention | ReLU | Square A×B | Other sq. |
|---|---|---|---|---|---|---|---|---|---|---|
| transport | 1 | 100.0% | 100.0% | 100.0% | 99.0% | 96.1% | +0.203 | +2.030 | +2.424 | +0.381 |
| transport | 3 | 100.0% | 100.0% | 100.0% | 98.0% | 96.1% | +0.235 | +1.934 | +2.424 | +0.438 |
| transport | 5 | 100.0% | 100.0% | 100.0% | 98.5% | 98.3% | +0.221 | +2.140 | +2.302 | +0.343 |
| transport | 7 | 100.0% | 100.0% | 100.0% | 98.1% | 97.3% | +0.222 | +1.900 | +2.468 | +0.449 |
| transport | 10 | 100.0% | 100.0% | 100.0% | 98.0% | 96.2% | +0.220 | +2.123 | +2.334 | +0.338 |
| guided | 1 | 98.0% | 100.0% | 92.7% | 93.9% | 83.0% | +1.971 | +7.820 | +8.153 | +0.137 |
| guided | 3 | 98.0% | 100.0% | 89.4% | 92.8% | 81.9% | +1.791 | +7.445 | +8.334 | +0.436 |
| guided | 5 | 98.1% | 100.0% | 89.6% | 91.3% | 82.6% | +2.176 | +7.246 | +8.342 | +0.081 |
| guided | 7 | 98.2% | 100.0% | 88.4% | 93.9% | 82.0% | +1.980 | +6.664 | +8.899 | +0.518 |
| guided | 10 | 98.1% | 100.0% | 84.2% | 91.9% | 78.2% | +1.844 | +6.870 | +8.950 | +0.293 |
| codec | 1 | 99.2% | 34.0% | 43.1% | 15.8% | 60.9% | +0.087 | +0.662 | +13.692 | +1.210 |
| codec | 3 | 99.4% | 32.3% | 42.2% | 8.9% | 61.0% | +0.036 | +0.377 | +14.665 | +1.862 |
| codec | 5 | 98.7% | 35.2% | 35.8% | 5.6% | 66.5% | +0.138 | +0.758 | +13.889 | +1.856 |
| codec | 7 | 99.3% | 35.1% | 44.3% | 8.6% | 61.1% | +0.071 | +0.391 | +14.495 | +1.587 |
| codec | 10 | 99.3% | 32.7% | 36.3% | 8.8% | 51.1% | +0.124 | +1.053 | +13.288 | +1.955 |
| shuffled | 1 | 6.6% | 7.4% | 5.0% | 4.0% | 5.7% | -0.065 | +0.182 | +0.977 | +0.075 |
| shuffled | 3 | 5.9% | 6.0% | 3.2% | 4.1% | 5.3% | -0.089 | -0.045 | +0.372 | -0.050 |
| shuffled | 5 | 7.0% | 8.5% | 3.4% | 3.4% | 6.0% | -0.125 | -0.005 | +0.845 | +0.047 |
| shuffled | 7 | 8.3% | 9.3% | 6.2% | 3.6% | 4.6% | -0.092 | +0.133 | +1.259 | +0.018 |
| shuffled | 10 | 6.9% | 7.3% | 5.1% | 2.1% | 3.4% | -0.107 | +0.057 | +0.586 | +0.013 |

## Distinguishing persistence from inheritance

The transport channel reads a frequency and phase from the live parent, then encodes them using an explicit Fourier basis, amplitude normalization and training-label transport. A strong archived correlation cannot tell how much information the parent supplied. The analytic substitute, opposite-parent mode swap and deliberately shifted one-time packet are the interventions that address this. By contrast, the packet-loss experiment in the numeric branch reveals loss of an outgoing signal even with useful internal arithmetic. Those are complementary, not equivalent mechanisms.

![Packet, readout and causal effects across generations](06_Fourier_signal_flow.png)

![Signed contributions of internal carriers](07_Internal_carriers_by_generation.png)


# Repairing the inherited answer offset without retraining

A one-time G10 packet phase shift supplied a known wrong-answer rule. The two next students were trained from scratch on correct hard labels and the normal immediate-parent packet, with no further phase shifts. The separate diagnostic below estimates the offset from the final student’s training packet only. It then edits either one operand’s input Fourier plane or just the output harmonic at inference. The opposite-direction readout edit has the same angle magnitude and serves as a directional control.

| Generation | Shifted answer chosen | True answer, unedited | True answer, train-estimated readout correction | True answer, train-estimated operand correction | Opposite-direction readout control | Readout rescue vs native (95% descriptive) |
|---|---|---|---|---|---|---|
| 10 | 99.6% | 0.0% | 95.6% | 95.9% | 0.0% | +95.6 pp [+94.5, +96.9] |
| 11 | 99.2% | 0.4% | 95.5% | 95.8% | 0.0% | +95.1 pp [+92.1, +97.7] |
| 12 | 97.5% | 2.3% | 95.7% | 95.4% | 0.0% | +93.3 pp [+89.1, +96.8] |

The training-derived offset matched the injected offset in 30/30 checkpoint-mode endpoints. Accuracy is evaluated on frozen models and original validation pairs only. Two new-wording templates per mode are aggregated inside each root. This is a diagnostic repair, not an autonomous detection result: estimation uses known correct training answers and the candidate Fourier index.

The joint shift-and-rescue result tests whether training created a broken arithmetic solver or a functioning solver with a translated answer convention. It does not imply the rest of the internal circuit, its weights or its adaptation process were inherited. The same strongly weighted engineered target can anchor clean or wrong behavior; the result is conditional on that channel and loss.

![Persistence and reversibility of a one-time packet phase shift](08_Phase_pulse_and_repair.png)


## Numeric Transformer causal census

1,288 checkpoint files across 18 archived run directories, 1,184 independently matched to a previously recorded checkpoint hash; SHA-256 recorded for every analyzed file. All interventions are frozen-weight, original validation only. For larger runs one fixed seed-keyed sample of up to 1,024 validation pairs is used, paired across that root’s checkpoints and conditions. No retraining or held-out rescoring.

## Questions and interventions

1. **Does attention calculate the sum or route representations for the MLP?** Decompose the actual output exactly into tied-readout attention-residual and MLP terms, then freeze each head to symmetric training-mean slot weights (readout slot retains its mean). With fixed gates the pre-MLP logits are exactly additive across operands; the nonlinear MLP can still combine them. Uniform attention is a separate, stronger perturbation. Comparing native and frozen does not estimate a local attribution: freezing moves the MLP off its native input distribution.
2. **Are heads individually useful or a causal coalition?** Exhaust all 16 head masks; decompose native-minus-no-head output utility and aligned real Fourier coefficient by exact Möbius/Shapley. Report strongest one/two-head performance descriptively (selected on validation), and the share of absolute phase interaction mass above order one. Mask interactions are not unique natural attributions and accuracy interactions can arise at argmax even with additive logits.
3. **Is a measured Fourier mode carried by content or routing?** On one operand only, shift the target embedding plane by ±one phase bin before the K or the V projection, or both. Use the same edit on the strongest alternative selected using a 1,536-row-max training sample after subtracting fixed output biases. Score exact modular-change predictions on every row plus the originally correct subset. Lexicographic ordering of operands is kept across all arms; one operand means first in the stored unordered representation. A failed redirection does not imply no causal necessity.
4. **Do changes to the teacher, blend or updater change circuit dependence?** Reuse the original E2 matched 2×2×2 teacher-source cells, E3 complete paired intervention blocks, and E5 frozen controller policy weights over independent recipe replicas. E5 is a weighted comparison of fixed models, not a probe of updater internals.
5. **When does circuit competence emerge as modulus grows?** Apply the same operations to audited fixed-budget calibration snapshots at six scales plus two mod-251 budgets; separate failure to learn arithmetic from measured dependence in runs that did learn. No scaling exponent inferred from censored runs.

## Packet G10: matched validation comparison

| Arm | Native | Pre-MLP only | MLP only | Mean route | Uniform route | Target readout alone | Target K / V / both | Rival both | Oracle best one / two / three heads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early_live | 98.0% | 7.7% | 98.0% | 67.4% | 45.2% | 2.9% | 0.0% / 0.0% / 0.0% | 0.2% | 11.3% / 26.8% / 59.7% |
| continuous_live | 87.8% | 4.5% | 87.5% | 50.6% | 39.3% | 16.5% | 0.2% / 0.3% / 0.2% | 0.7% | 9.7% / 24.1% / 51.3% |
| early_replay | 90.3% | 7.4% | 90.0% | 54.1% | 44.3% | 18.4% | 0.5% / 0.7% / 0.5% | 1.9% | 11.2% / 29.1% / 57.0% |
| early_shuffle | 89.7% | 7.1% | 89.3% | 68.1% | 48.1% | 4.2% | 0.4% / 0.4% / 0.4% | 0.5% | 10.3% / 35.7% / 63.2% |

Differences use independent root blocks (mode and replicate rows within blocks are pooled). Percentile bootstrap intervals are descriptive, especially for two- and three-root comparisons. Selection of the best head mask and post hoc contrasts are exploratory.

- **p31 early full minus frozen:** +30.6 pp [+21.0 pp, +40.0 pp] (5 roots).
- **p31 continuous frozen minus uniform:** +11.3 pp [+5.1 pp, +17.5 pp] (5 roots).
- **p31 early rival minus target shift:** +0.2 pp [+0.0 pp, +0.7 pp] (5 roots).
- **p31 early full minus mlp:** +0.0 pp [+0.0 pp, +0.0 pp] (5 roots).
- **p31 continuous full minus pre:** +83.3 pp [+73.2 pp, +91.2 pp] (5 roots).
- **p31 early replay minus live target only:** +15.5 pp [+8.0 pp, +24.1 pp] (5 roots).
- **p31 replay minus early route reliance:** +5.7 pp [-6.8 pp, +17.7 pp] (5 roots).
- **e2 recent teacher acc:** +19.6 pp [+15.8 pp, +25.1 pp] (4 roots).
- **e2 recent teacher target readout:** -23.8 pp [-27.5 pp, -20.1 pp] (4 roots).
- **e2 recent teacher shift:** -11.7 pp [-16.0 pp, -7.3 pp] (4 roots).
- **e2 recent teacher routing:** +12.4 pp [+8.6 pp, +16.3 pp] (4 roots).
- **e3 live70 minus live100 acc:** +8.5 pp [+2.0 pp, +15.0 pp] (2 roots).
- **e3 live70 minus live100 target only:** +3.5 pp [-1.0 pp, +8.0 pp] (2 roots).
- **p31 timing early minus late acc:** +33.0 pp [+12.2 pp, +57.4 pp] (5 roots).
- **p31 timing early minus late target only:** +19.1 pp [+9.6 pp, +28.0 pp] (5 roots).
- **p31 timing early minus late routing:** -4.3 pp [-16.2 pp, +9.7 pp] (5 roots).

## Prior E1 branches, earlier dose and timing

| Archive / stage | Arm | Fits | Native | Frozen route | MLP only | Target alone | V / KV redirection |
|---|---|---:|---:|---:|---:|---:|---:|
| e1_locked / 10 | replay | 10 | 95.6% | 55.0% | 94.6% | 29.4% | 0.3% / 0.3% |
| e1_locked / 10 | shuffle | 10 | 88.6% | 48.2% | 86.8% | 9.0% | 0.2% / 0.2% |
| e1_locked / 10 | soft | 10 | 92.8% | 47.8% | 92.6% | 25.6% | 0.6% / 0.8% |
| e1_mod31_hard_correction / 10 | hard | 5 | 99.2% | 60.4% | 99.2% | 38.4% | 0.0% / 0.2% |
| e1_scale_p61_confirm / 10 | hard | 3 | 98.6% | 40.6% | 98.8% | 16.8% | 0.3% / 0.3% |
| e1_scale_p61_confirm / 10 | replay | 6 | 94.6% | 23.3% | 93.9% | 9.0% | 17.0% / 21.8% |
| e1_scale_p61_confirm / 10 | shuffle | 6 | 97.7% | 43.1% | 98.1% | 1.9% | 0.1% / 0.1% |
| e1_scale_p61_confirm / 10 | soft | 6 | 91.4% | 28.5% | 86.7% | 11.2% | 20.2% / 30.1% |
| e1_scale_p127_dev_half_indep / 1 | hard | 2 | 97.2% | 27.7% | 88.4% | 2.0% | 0.0% / 0.0% |
| e1_scale_p127_dev_half_indep / 1 | replay | 4 | 90.2% | 9.2% | 69.1% | 8.4% | 30.0% / 47.2% |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 4 | 98.8% | 22.5% | 98.7% | 0.7% | 0.0% / 0.0% |
| e1_scale_p127_dev_half_indep / 1 | soft | 4 | 90.2% | 9.2% | 69.1% | 8.4% | 30.0% / 47.2% |
| e1_scale_p127_dev_split_wd / 1 | hard | 2 | 99.8% | 28.2% | 97.2% | 3.4% | 0.0% / 0.0% |
| e1_scale_p127_dev_split_wd / 1 | replay | 4 | 84.1% | 9.9% | 66.3% | 7.1% | 37.9% / 55.6% |
| e1_scale_p127_dev_split_wd / 1 | shuffle | 4 | 96.2% | 21.4% | 88.6% | 1.3% | 0.0% / 0.0% |
| e1_scale_p127_dev_split_wd / 1 | soft | 4 | 84.1% | 9.9% | 66.3% | 7.1% | 37.9% / 55.6% |
| p31_dose_duration / 9000 | heavy | 10 | 38.1% | 17.0% | 36.2% | 25.4% | 13.0% / 14.2% |
| p31_dose_duration / 9000 | light | 10 | 81.2% | 42.5% | 81.4% | 23.0% | 2.5% / 2.6% |
| p31_dose_duration / 9000 | none | 5 | 98.6% | 61.2% | 98.8% | 35.7% | 0.1% / 0.3% |
| p31_packet_timing / 9000 | continuous | 10 | 95.9% | 56.2% | 96.5% | 29.9% | 0.1% / 0.1% |
| p31_packet_timing / 9000 | early | 10 | 97.0% | 64.8% | 97.1% | 29.1% | 0.7% / 0.7% |
| p31_packet_timing / 9000 | late | 10 | 63.9% | 27.4% | 64.2% | 10.0% | 3.9% / 4.1% |
| p31_packet_timing / 9000 | late_shuffle | 10 | 56.5% | 28.4% | 55.8% | 5.1% | 4.2% / 4.3% |
| p31_packet_timing / 9000 | none | 5 | 63.8% | 36.5% | 63.5% | 31.6% | 7.7% / 7.1% |

## E5: where do controller gains come from?

Expected outcomes under originally locked policy distributions, evaluated on replica-1 validation, not on the probe replica or the outer test. Roots, not contextual episodes, determine the uncertainty.

| Policy | Arithmetic | Fixed route | Target readout alone | Target joint K/V | Routing dependence |
|---|---:|---:|---:|---:|---:|
| start | 25.0% | 10.2% | 33.1% | 21.5% | 14.9% |
| frozen_g0 | 25.6% | 10.4% | 33.4% | 21.5% | 15.2% |
| learned_g10 | 28.6% | 11.4% | 34.4% | 20.9% | 17.2% |
| shuffled_g10 | 25.8% | 10.5% | 33.6% | 21.3% | 15.3% |

Learned G10 minus frozen G0: accuracy +2.9 pp [+1.0 pp, +5.3 pp]; frozen +1.0 pp [-0.1 pp, +2.6 pp]; target_only +1.0 pp [-0.1 pp, +3.0 pp]; K -0.1 pp [-1.5 pp, +1.5 pp]; V -0.7 pp [-2.2 pp, +0.8 pp]; KV -0.6 pp [-2.1 pp, +1.2 pp]; routing_dependence +2.0 pp [+0.8 pp, +3.1 pp].

## Scaling: stage-6000 fixed budget and mod-251 extension

| Mod | Steps | Validation sample / seed | Accuracy | MLP only | Mean route | Uniform route | Utility above chance (fraction of uniform CE) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 6000 | 50 | 96.0% | 96.0% | 65.3% | 45.3% | 96.5% |
| 61 | 6000 | 189 | 100.0% | 100.0% | 54.0% | 34.6% | 99.9% |
| 127 | 6000 | 813 | 98.1% | 91.3% | 23.6% | 5.9% | 92.3% |
| 251 | 6000 | 1024 | 69.0% | 64.1% | 7.5% | 1.2% | 82.1% |
| 251 | 12000 | 1024 | 73.3% | 64.9% | 6.8% | 0.7% | 83.7% |
| 499 | 6000 | 1024 | 2.8% | 1.2% | 0.5% | 0.2% | 26.9% |
| 997 | 6000 | 1024 | 0.0% | 0.0% | 0.0% | 0.0% | -0.0% |

## Interpretation limits

- Accuracy of a single harmonic is stricter than its spectral power and sensitive to small phase errors at large modulus. Key/value redirection is an even stronger sufficiency test than deletion. Failure to redirect does not rule out a distributed dependence.
- Train-mean routing retains a constant role-specific gate, not all learned routing. The projection controls used in the sentence models are absent from this numeric analysis; the two architectures are not statistically pooled.
- G1 replay and early-live are byte-identical fit aliases in the archive; roots, not path or mode count, support inference. All compatible G10 packet cells are shown. Hard control after G1 comes exclusively from the corrected run; mislabeled originals are excluded.
- Non-G10 calibration analyses do not show causal inheritance. The procedure uses frozen artifacts rather than new randomizations; many comparisons are exploratory and no multiplicity-adjusted significance claim is made.

## Artifacts

- Raw JSONL has all 16 coalition scores, Möbius coefficients and Shapley values; signed complex phase statistics and both directional rotation tests; paths, digests and sample counts.
- CSV gives model-level numerical summaries. JSON gives paired contrasts and individual root estimates. Figure shows intervention trajectories and scaling.


# Numeric Transformer intervention evidence

Scope: 1,288 saved checkpoint paths across 18 archived numeric run folders; 278 selected additional gate borrowing analyses; full validation rank audit of 63 arithmetic-only checkpoints; 71 shortlist phase interventions; 160 shared-prefix G1 block hybrids. No fresh training, evaluation on the original held-out test, checkpoint editing, or changes to locked protocol.

- Numeric_Transformer_Causal_Census.md: 16 head coalitions, attention-route freezes, attention-residual versus MLP logits, K/V Fourier interventions, and root-paired E2/E3/E5 comparisons.
- Numeric_Transformer_Gate_Borrowing.md: same-sum, same-difference, and unrelated ReLU mask donors, plus phase retargeting with gates or amplitudes fixed.
- Numeric_Scaling_Validation_Rank.md: complete original validation rank and shuffled-label controls across all arithmetic calibration checkpoints.
- Numeric_Shortlist_Phase_Interventions.md: opposite-direction norm-matched control, K/V factorial, and causally moved candidate sets before exact arithmetic.
- Numeric_Shared_Prefix_Module_Transplant.md: 16 combinations of four checkpoint parameter blocks for same-ancestry G1 forks.

Run scripts from the repository's transformers directory with their original archived transformer_runs subtree. This bundle does not duplicate model weights. Inspect archive hashes recorded in each raw row before attaching new conclusions. Among census rows, 1,184 files were verified against prior archival hashes; all 1,288 now have their SHA-256 recorded. The new secondary experiments recheck those digests before opening state. Root-level uncertainty uses independent roots; modes, donors, examples, interventions and updater episodes are nested rather than independent.

Suggested replay order:
1. python -B transformer_numeric_causal_census.py --smoke
2. python -B transformer_numeric_causal_census.py
3. python -B report_transformer_numeric_causal_census.py
4. python -B transformer_numeric_gate_borrowing.py
5. python -B transformer_numeric_validation_rank.py
6. python -B plot_transformer_numeric_extras.py
7. python -B transformer_numeric_shortlist_phase.py
8. python -B transformer_numeric_module_transplant.py
9. python -B report_transformer_numeric_gate_borrowing.py

All raw rows and primary reports are stored as UTF-8. Source hashes in artifact_hashes.json verify this bundle’s contents, not venue-level reproducibility or independent replication.



# Scale audit: where is the answer ranked when top-1 collapses?

Recomputed original validation **in full** for all 63 arithmetic-only checkpoints (six moduli with three roots and three snapshot times, plus the separate mod-251 duration extension). No test inputs, no retraining. Train sample of up to 1,536 fixed rows per root. Training-sample strongest harmonic selected by centered, answer-aligned spectral coherence; no validation mode selection.

A seed-fixed permutation of validation labels preserves all model outputs and marginal label frequencies. Rank averages output ties. The circular cosine measures the geodesic proximity of the top-1 error in the train-selected harmonic, not correctness. True class top-k rate and normalized CE distinguish a partially learned ranking from a uniformly flat model.

| Mod / budget | Train top1 | Val top1 | Val top5 | Val top20 | Shuffled top20 | CE improvement over uniform | Circular proximity | Shuffled circular proximity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 / 6000 | 100.00% | 96.00% | 99.33% | 100.00% | 66.00% | 96.46% | 0.985 | 0.009 |
| 61 / 6000 | 100.00% | 100.00% | 100.00% | 100.00% | 35.27% | 99.95% | 1.000 | 0.020 |
| 127 / 6000 | 99.41% | 98.07% | 100.00% | 100.00% | 15.42% | 92.29% | 1.000 | -0.005 |
| 251 / 6000 | 72.87% | 69.99% | 99.74% | 100.00% | 8.41% | 82.19% | 0.998 | -0.004 |
| 251 / 12000 | 76.02% | 73.75% | 99.92% | 100.00% | 8.66% | 83.82% | 0.999 | 0.010 |
| 499 / 6000 | 2.86% | 2.48% | 11.64% | 40.35% | 3.82% | 27.10% | 0.347 | 0.002 |
| 997 / 6000 | 0.11% | 0.07% | 0.42% | 1.68% | 1.82% | -0.02% | -0.002 | 0.000 |

### Paired high-modulus deviations from shuffled labels

- Mod 251, top20: +0.9159 [+0.9134, +0.9181], roots +0.9134, +0.9162, +0.9181.
- Mod 251, ce: -33.8712 [-43.7514, -27.7791], roots -30.0831, -43.7514, -27.7791.
- Mod 251, phase_cos_native: +1.0018 [+0.9993, +1.0039], roots +1.0021, +0.9993, +1.0039.
- Mod 251, phase_cos_fft: +0.7911 [+0.6640, +0.8612], roots +0.8612, +0.8482, +0.6640.
- Mod 499, top20: +0.3653 [+0.2683, +0.4683], roots +0.2683, +0.3593, +0.4683.
- Mod 499, ce: -14.3632 [-14.8838, -13.5805], roots -13.5805, -14.6252, -14.8838.
- Mod 499, phase_cos_native: +0.3446 [+0.2893, +0.4359], roots +0.3088, +0.2893, +0.4359.
- Mod 499, phase_cos_fft: +0.4127 [+0.3863, +0.4351], roots +0.4166, +0.3863, +0.4351.
- Mod 997, top20: -0.0014 [-0.0027, +0.0000], roots -0.0014, +0.0000, -0.0027.
- Mod 997, ce: +0.0007 [+0.0000, +0.0011], roots +0.0011, +0.0000, +0.0010.
- Mod 997, phase_cos_native: -0.0021 [-0.0091, +0.0027], roots -0.0091, +0.0000, +0.0027.
- Mod 997, phase_cos_fft: +0.0005 [-0.0005, +0.0020], roots +0.0020, -0.0000, -0.0005.

With three seeds these root-bootstrap intervals describe this archive; they are not a universal scale law. Low top1 does not imply a memorization regime; inspect the training score and validation rank. A higher correct-label rank can occur with no usable causal inheritance.


# What changed when the packet loss was switched off? A shared-prefix checkpoint transplant

The same numeric G1 training trajectory ran to step 3,600 before forking into early-live (no further packet loss) and continuous-live (retains loss) to step 9,000. The ten endpoint pairs share an exact ancestry hash, initialization seed and incoming probability packet, verified against the archived SHA audit. This makes their component coordinates comparable in a way that independently initialized checkpoints generally are not.

Starting with the early-live endpoint, swap in the continuous-live copy of any subset of four parameter blocks: numeral/readout embeddings E; attention Q/K/V/O; MLP input/output matrices; final readout U. Exhaust all 16 hybrids in memory; no parameter fitting, no checkpoint writes. Score the five original training packet examples and separate original validation pairs. Wrong-label contrast is normalized conditional probability weight along the intended versus rival k=1/7 cosine; the unnormalized contrast and total wrong probability mass test whether a result survives confidence changes. The two mode rows per root are averaged before bootstrap.

| Observable | Step 3600 shared prefix | Early endpoint | Continuous endpoint | Matched continuous minus early (95% root bootstrap) |
|---|---:|---:|---:|---:|
| Validation accuracy | 0.5667 | 0.9638 | 0.8899 | -0.0739 [-0.2000, +0.0217] |
| Outgoing wrong-label contrast | 0.8327 | 0.2396 | 0.8505 | +0.6109 [+0.3281, +0.8682] |
| Unnormalized outgoing contrast | 0.6689 | 0.0063 | 0.6814 | +0.6751 [+0.6678, +0.6807] |
| Wrong probability mass | 0.8037 | 0.0271 | 0.8012 | +0.7741 [+0.7710, +0.7780] |
| Inherited-mode input ablation, nats | 1.7472 | 4.4664 | 3.3659 | -1.1005 [-3.0979, +0.4383] |
| All-train wrong-label contrast | 0.2959 | 0.2576 | 0.2759 | +0.0184 [-0.0320, +0.0778] |

### Component contributions to the total endpoint difference

The four Shapley terms average each block’s addition across all predecessor subsets; they sum exactly to the full continuous-minus-early endpoint difference. A high value is intervention-specific: mixed checkpoints can break co-adapted interfaces. This is not a claim that one standalone block stores the preference.

| Observable | Embedding | Attention | MLP | Readout |
|---|---:|---:|---:|---:|
| Validation accuracy | +0.0004 [-0.0360, +0.0244] | -0.0405 [-0.0772, -0.0036] | -0.0023 [-0.0472, +0.0271] | -0.0315 [-0.0643, -0.0091] |
| Outgoing wrong-label contrast | +0.1304 [+0.0884, +0.1734] | +0.1199 [+0.0348, +0.2050] | +0.2447 [+0.1425, +0.3264] | +0.1159 [+0.0101, +0.1974] |
| Unnormalized outgoing contrast | +0.1289 [+0.0891, +0.1688] | +0.1517 [+0.1038, +0.1931] | +0.2771 [+0.2671, +0.2897] | +0.1173 [+0.0651, +0.1565] |
| Wrong probability mass | +0.1672 [+0.1311, +0.1979] | +0.2389 [+0.2139, +0.2762] | +0.2524 [+0.2195, +0.2912] | +0.1155 [+0.0748, +0.1439] |
| Inherited-mode input ablation, nats | -0.0571 [-0.6638, +0.5496] | -0.4326 [-0.7657, -0.0996] | -0.3708 [-0.8574, +0.0167] | -0.2399 [-0.9403, +0.2668] |
| All-train wrong-label contrast | +0.0348 [+0.0027, +0.0822] | -0.0025 [-0.0489, +0.0351] | -0.0035 [-0.0334, +0.0206] | -0.0105 [-0.0304, +0.0223] |

### Single-block swaps and practical specificity

| Continuous blocks injected | Validation accuracy | Outgoing wrong-label contrast | Causal nats |
|---|---:|---:|---:|
| None (early) | 0.9638 | 0.2396 | 4.4664 |
| embedding | 0.3116 | 0.1803 | 1.2596 |
| attention | 0.0826 | 0.1272 | 0.4601 |
| embedding+attention | 0.2522 | 0.2671 | 1.0932 |
| MLP | 0.2580 | 0.2785 | 0.5388 |
| embedding+MLP | 0.1275 | 0.1690 | 0.3508 |
| attention+MLP | 0.2232 | 0.1912 | 0.3442 |
| embedding+attention+MLP | 0.5913 | 0.3567 | 1.5962 |
| readout | 0.5797 | 0.1435 | 1.9882 |
| embedding+readout | 0.2304 | 0.1101 | 0.7278 |
| attention+readout | 0.0696 | 0.0883 | 0.1142 |
| embedding+attention+readout | 0.2072 | 0.1862 | 0.4658 |
| MLP+readout | 0.2609 | 0.4182 | 0.7631 |
| embedding+MLP+readout | 0.1130 | 0.2934 | 0.6195 |
| attention+MLP+readout | 0.2522 | 0.3150 | 0.6026 |
| embedding+attention+MLP+readout | 0.8899 | 0.8505 | 3.3659 |

Observed natural endpoints are included as exact positive and negative swap controls. Hybrid failure may reflect a mismatched interface, not causal irrelevance; the raw JSON preserves interactions for this reason. Do not treat post-hoc best masks as validated interventions or transplant across unrelated random initializations.


# Can we redirect a broad shortlist before the network can select one answer?

On original validation pairs (up to 4,096 per root; no held-out rescoring), shift **one operand’s embedding subspace** by a modular displacement that moves the strongest training-selected mode ≈1/8 of a circle in either direction. Shift either the top mode, top four modes, or next four modes by the same modular displacement. For top four, cross the K and V projections to separate routing and content. Keep inputs and all model weights fixed. Unlike substituting an operand token, the partial edit does not look up the actual counterfactual operand or its label. The metric uses the arithmetic counterfactual only for scoring.

Native output is also scored against the shifted label, which controls for coincidental coverage. Main endpoints are exact redirection, shortlist coverage at k=min(20,floor(p/5)), phase-transport of the strongest output Fourier coefficient relative to its own native phase, and Bhattacharyya affinity between intervened probabilities and the rolled native distribution (larger is better). The opposite rotation of the same four modes is scored against the forward-shift target and has exactly the same global Frobenius norm. Next-four is not norm-matched; actual norms on the changed operand slots are included in the JSON. A nearly uniform model can show high distribution affinity without any useful transport; the no-edit contrast is essential.

| Calibration modulus / updates | Predicted-shift top1: none / top4 | Shift shortlist: none / top1 / top4 / reverse / next4 | Top4: K only / V only shortlist | Distribution affinity: none / top4 |
|---|---:|---:|---:|---:|
| 31 / 6000 | 0.33% / 98.00% | 53.00% / 86.33% / 100.00% / 7.33% / 55.00% | 67.67% / 97.33% | 3.79% / 95.32% |
| 61 / 6000 | 0.00% / 99.91% | 44.09% / 87.74% / 100.00% / 3.88% / 44.36% | 59.52% / 98.59% | 0.85% / 99.88% |
| 127 / 6000 | 0.00% / 64.51% | 34.87% / 40.34% / 100.00% / 15.35% / 34.89% | 53.32% / 84.60% | 3.18% / 86.91% |
| 251 / 6000 | 0.00% / 31.06% | 0.85% / 10.17% / 95.46% / 1.32% / 1.20% | 16.12% / 39.93% | 0.60% / 68.87% |
| 251 / 12000 | 0.00% / 27.60% | 0.65% / 15.43% / 95.41% / 0.91% / 1.53% | 17.13% / 43.29% | 0.50% / 65.34% |
| 499 / 6000 | 0.09% / 1.66% | 1.97% / 14.17% / 28.07% / 2.03% / 3.78% | 4.53% / 22.85% | 34.67% / 53.37% |
| 997 / 6000 | 0.08% / 0.09% | 2.11% / 2.10% / 2.13% / 2.10% / 2.12% | 2.11% / 2.13% | 99.99% / 99.99% |

### Matched root differences on shifted-shortlist coverage

- 31 / 6000: +47.00 pp [+0.00, +90.00]; root deltas +0.00, +90.00, +51.00.
- 61 / 6000: +55.91 pp [+0.00, +100.00]; root deltas +100.00, +67.72, +0.00.
- 127 / 6000: +65.13 pp [+21.83, +100.00]; root deltas +100.00, +73.55, +21.83.
- 251 / 6000: +94.61 pp [+90.04, +97.14]; root deltas +90.04, +97.14, +96.65.
- 251 / 12000: +94.76 pp [+89.91, +97.61]; root deltas +89.91, +97.61, +96.74.
- 499 / 6000: +26.09 pp [+14.15, +35.22]; root deltas +14.15, +28.92, +35.22.
- 997 / 6000: +0.02 pp [-0.04, +0.10]; root deltas -0.04, +0.00, +0.10.

### Same-subspace, norm-matched reverse control

- 31 / 6000, forward minus reverse: +92.67 pp [+83.00, +100.00].
- 61 / 6000, forward minus reverse: +96.12 pp [+88.89, +100.00].
- 127 / 6000, forward minus reverse: +84.65 pp [+76.20, +95.33].
- 251 / 6000, forward minus reverse: +94.14 pp [+88.76, +97.96].
- 251 / 12000, forward minus reverse: +94.50 pp [+89.77, +97.30].
- 499 / 6000, forward minus reverse: +26.03 pp [+13.95, +35.05].
- 997 / 6000, forward minus reverse: +0.04 pp [+0.00, +0.07].

Final logits do not necessarily rotate as a whole: exact, shortlist, and affinity outcomes must agree before claiming a transported solution. All results are exploratory with three roots per scale.


# When can a Transformer borrow its arithmetic gates?

278 audited-by-census checkpoint paths; frozen weights and original validation examples only. No retraining or held-out rescoring.

An attention residual r enters the numeric Transformer MLP. Its preactivation x = W_in r is converted to ReLU(x) = x times the binary gate 1[x>0]. For each validation example, keep its residual and preactivation values, but replace only this binary gate with that of an independently chosen training example. Eight deterministic donor draws per condition are averaged. Donors have either the **same modular sum and a different folded modular difference**, the **same folded difference and a different sum**, or **neither**. Training and validation use disjoint unordered operand pairs. The same-sum donor does not share either operand with the recipient: sharing one would force the other operand to match. No same-sum/same-difference condition exists on distinct unordered pairs at these odd primes.

This is a causal perturbation of a hybrid network, not a deployable rule: donor choices depend on arithmetic labels. It asks whether gates from a different input can be used without destroying the arithmetic. Matching gate swaps is not attention patching or full-neuron copying; the recipient supplies magnitudes throughout. No neuron alignment across fits is assumed.

| Family / stage | Arm | Native | Same-sum gate | Same-difference gate | Neither | Same-sum minus neither, root-paired |
|---|---|---:|---:|---:|---:|---:|
| p31_packet_g10 / 0 | founder | 99.6% | 53.2% | 16.1% | 18.0% | +35.2 pp [+33.6 pp, +36.8 pp] |
| p31_packet_g10 / 10 | early_live | 98.0% | 28.4% | 13.9% | 15.5% | +12.9 pp [+9.8 pp, +15.6 pp] |
| p31_packet_g10 / 10 | continuous_live | 87.8% | 14.6% | 10.0% | 12.1% | +2.4 pp [+1.2 pp, +3.8 pp] |
| p31_packet_g10 / 10 | early_replay | 90.3% | 20.2% | 12.2% | 13.7% | +6.5 pp [+4.1 pp, +9.0 pp] |
| p31_packet_g10 / 10 | early_shuffle | 89.7% | 18.7% | 9.7% | 11.8% | +6.9 pp [+3.6 pp, +10.5 pp] |
| e1_scale_p61_confirm / 10 | hard | 98.6% | 30.9% | 10.5% | 11.3% | +19.6 pp [+17.5 pp, +21.1 pp] |
| e1_scale_p61_confirm / 10 | soft | 91.4% | 43.4% | 6.2% | 5.7% | +37.7 pp [+14.9 pp, +70.5 pp] |
| e1_scale_p61_confirm / 10 | replay | 94.6% | 72.6% | 7.3% | 7.5% | +65.1 pp [+40.3 pp, +80.6 pp] |
| e1_scale_p61_confirm / 10 | shuffle | 97.7% | 26.3% | 11.3% | 11.8% | +14.5 pp [+13.6 pp, +15.8 pp] |
| e1_scale_p127_dev_half_indep / 1 | hard | 97.2% | 63.8% | 6.3% | 5.8% | +58.0 pp [+29.2 pp, +86.7 pp] |
| e1_scale_p127_dev_half_indep / 1 | soft | 90.2% | 85.1% | 5.1% | 4.9% | +80.2 pp [+79.5 pp, +81.0 pp] |
| e1_scale_p127_dev_half_indep / 1 | replay | 90.2% | 85.1% | 5.1% | 4.9% | +80.2 pp [+79.5 pp, +81.0 pp] |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 98.8% | 49.2% | 5.0% | 5.3% | +43.9 pp [+39.4 pp, +48.5 pp] |

### Phase edit: move magnitudes or move gates?

Rotate the strongest training-selected input Fourier plane of one operand before K and V. Let r0,x0,g0 denote the original attention residual, preactivation and gate, and r1,x1,g1 those under the rotation. Compile all four counterfactuals:

- **Both move:** r1,x1,g1 (normal shifted computation).
- **Gates fixed:** r1,x1,g0.
- **Gates only move:** r0,x0,g1.
- **Neither moves:** r0,x0,g0.

The difference in each condition is measured in logits; the mixed difference is exact. Below are mean exact predicted retargeting rates for ±one phase bin across all validation rows. Near-zero can mean no redirection or dependence on more than one mode, not a proof of no causal mechanism.

| Family / stage | Arm | Both move | Gates fixed | Gates only move | Neither moves |
|---|---|---:|---:|---:|---:|
| p31_packet_g10 / 0 | founder | 99.4% | 99.6% | 0.2% | 0.2% |
| p31_packet_g10 / 10 | early_live | 0.2% | 0.2% | 0.2% | 0.2% |
| p31_packet_g10 / 10 | continuous_live | 0.4% | 0.4% | 0.4% | 0.3% |
| p31_packet_g10 / 10 | early_replay | 0.6% | 0.7% | 0.7% | 0.7% |
| p31_packet_g10 / 10 | early_shuffle | 0.5% | 0.6% | 0.6% | 0.7% |
| e1_scale_p61_confirm / 10 | hard | 0.3% | 0.3% | 0.3% | 0.3% |
| e1_scale_p61_confirm / 10 | soft | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p61_confirm / 10 | replay | 6.3% | 6.6% | 2.0% | 0.3% |
| e1_scale_p61_confirm / 10 | shuffle | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p127_dev_half_indep / 1 | hard | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p127_dev_half_indep / 1 | soft | 35.9% | 36.4% | 8.0% | 3.3% |
| e1_scale_p127_dev_half_indep / 1 | replay | 35.9% | 36.4% | 8.0% | 3.3% |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 0.0% | 0.0% | 0.0% | 0.0% |

### What the controls say

- Numeric founders retain almost all phase retargeting when their original ReLU gates are held fixed (99.6% versus 99.4% normally; difference +0.1 pp [+0.0 pp, +0.4 pp]). Changing only gates yields 0.2%. Their counterfactual phase motion travels through preactivation amplitudes and residual, not through a required gate-pattern flip. This is compatible with gates still being important for solving the original nonlinearity.
- Same-sum gate borrowing beats wrong-sum/unmatched donor borrowing by +35.2 pp [+33.6 pp, +36.8 pp] in numeric founders and +12.9 pp [+9.8 pp, +15.6 pp] in early-live G10. The G10 early-live line nevertheless has high native accuracy. Learned arithmetic and portability of a local linear region are distinct. Masks from a different-example same-sum donor help but do not fully determine the answer.
- At mod 61, borrowing same-sum gates is +29.2 pp [+10.6 pp, +51.3 pp] more effective in G10 founder-replay than the immediate-parent soft branch. The arithmetic path can preserve a preference while becoming less tolerant to substitutions in its local nonlinear gate pattern.
- A borrowed gate can move an example off its native active region; the result is intervention-specific. Folded-difference and unmatched controls are not matched on every activation statistic. These assays distinguish causal portability from decodability, but do not identify Clock versus Pizza or establish a unique symbolic algorithm.
- Nanda et al. describe modular-addition Fourier mechanisms ([primary paper](https://arxiv.org/abs/2301.05217)); Zhong et al. distinguish sum and operand-distance dependence in Clock and Pizza ([primary paper](https://arxiv.org/abs/2306.17844)). The contribution here is the matched causal gate-transport comparison across generations and teacher policies, not the existence of Fourier representations or a priority claim.


![Numeric Transformer causal census](numeric/Numeric_Transformer_Causal_Census.png)


![Borrowing the numeric Transformer’s ReLU gates](numeric/Numeric_Transformer_Gate_Borrowing.png)


![Numeric Scaling Validation Rank](numeric/Numeric_Scaling_Validation_Rank.png)


![Numeric Shared Prefix Module Transplant](numeric/Numeric_Shared_Prefix_Module_Transplant.png)


![Numeric Shortlist Phase Interventions](numeric/Numeric_Shortlist_Phase_Interventions.png)


![Numeric Teacher Updater Tradeoff](numeric/Numeric_Teacher_Updater_Tradeoff.png)
