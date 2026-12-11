# Sentence decoder: how an inherited Fourier mode becomes an answer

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
