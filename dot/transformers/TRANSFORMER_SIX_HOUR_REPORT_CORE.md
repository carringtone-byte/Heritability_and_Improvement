# Fourier preference inheritance in Transformers

December 2026 | Mod-31 pilot and fixed-budget scale assessment

## Summary

Five soft-label rows can carry a detectable computational preference to fresh Transformers over ten generations, even without a child-side Fourier loss. That does not guarantee sustained arithmetic competence. The strongest evidence is from model-matched wrong-answer shuffles, embedding interventions, and an opposite-mode founder swap. The results separate arithmetic ability, the structure of output logits, and causal reliance on the inherited mode.

Under the short-budget search protocol, switching from the founder to a recent teacher improved accuracy substantially while reducing both measures of Fourier preference. In the longer-budget blend screen, mixing a founder packet with a G10 packet partially offset the loss of embedding dependence. The sample was too small to choose a blend. Larger-modulus arithmetic failures prevent a claim about inheritance scaling. The learned-updater assay below tests only a fixed toy recipe bank.

## E1 | Ten-generation inheritance

The model is a one-block four-head ReLU Transformer (width 96) with a readout token. Whole commutation orbits are assigned to train, validation or test. Mode-1 or mode-7 founders have a frequency constraint on the input embedding and a phase-aligned logit objective. Each fresh child trains on correct labels and a temperature-2 soft target at five distinct-sum training pairs. No founder or parent weights are copied. The child receives no explicit Fourier loss. Live training passes the immediate parent's packet, replay uses the founder's packet, and shuffle reassigns the wrong-answer probabilities while retaining correct-label mass and entropy. The corrected hard control uses a true one-hot packet at every generation.

We measure signed output spectral power (target minus rival, normalized by non-DC power) and signed causal loss (cross-entropy increase after target versus rival 2D embedding frequency deletion, in nats). Both signed margins must reach 0.02 in the pilot gates; the separate arithmetic floor is 90%. A Fourier signature alone is not a causal certificate, and deletion is not a sufficiency test.

| Modulus | Live G10 accuracy | One-hot G10 accuracy | Joint evidence and limitation |
| --- | --- | --- | --- |
| 31 | 93.4% mean | 97.6% mean | Pooled live minus shuffle +0.375 spectral and +3.376 nats; three of ten live lineages below 90%. |
| 61 | 90.26% mean | 99.30% mean | Six of six live lineages beat shuffle on both metrics; two from one root below 90%. |
| 127 | Not run | Not run | Independent G1 half-dose replication missed 90% in both mode-1 children. No ten-generation promotion. |

Mod-31 audit: 360 verified weights, including replacement fits for 45 genuinely hard controls. The original mislabeled control used hard targets only at G1, then soft predictions; it is preserved as provenance, not pooled as one-hot. Mod-61 audit: 216 verified weights. At the weakest mod-61 root, the two live lineages got 149/190 and 148/190 correct. Target embedding deletion dropped these to 3 and 7, whereas target-only output logits achieved 15 and 28. On the inherited Fourier circle, 34/41 and 36/42 errors sat one step from the correct phase. The inherited input mode matters, but its output harmonic alone does not select the answer.

## E2 | Adaptive search and factorial intervention

Four preordered mod-31 roots, two modes per root, ten rounds, five controllers, 1,000 audited weights. This is a short-budget, higher-dose experiment with more room for gains, not the competent E1 regime. The controller is a programmed search, not a learned updater. The original eight-root experiment remains separate (878 saved weights), and its gate was not evaluated.

Adaptive accuracy rose from 54.82% at G1 to 60.36% at G10 (+5.54 percentage points; paired root bootstrap 95% interval -10.71 to +21.79). At G10, adaptive was 7.14 points below global random and 11.96 above frozen search; both intervals crossed zero. Six of eight adaptive lineages passed both marker checks. Global random, frozen search and fixed recipes form the point-estimate frontier at equal search budget; the adaptive point is dominated by global random. In root bootstraps it appears on 25.38% of frontiers. This is sample instability, not a probability of superiority. Four independent paired roots permit a minimum exact two-sided sign-flip p-value of 0.125, under exchangeability.

The 2 x 2 x 2 swap isolates hyperparameters, the five row IDs, and teacher identity under matched fits. Switching only to the recent teacher increased held-out accuracy by 19.11 points [15.77, 24.85], but reduced signed spectral power by 0.581 and deletion dependence by 2.668 nats. Switching hyperparameters increased accuracy by 23.33 points and reduced dependence by 1.718 nats. The recent-teacher/row-selection interaction improved signed power by 0.114 and dependence by 1.732 nats while costing 5.54 points. Those are marginal or interaction estimates in this factorial design, not independent gains to add together.

![E2 equal-budget controller frontier](../sixhour_e4/E2_G10_controller_frontier.png)
![E2 factorial frontier](../sixhour_e4/E2_factorial_frontier.png)

## E3 | Founder blending, withdrawal and repair

Fresh mod-31 children take a probability mixture of the founder and its G10 descendant across the same five rows, coefficient 0.05 and 9,000 steps. Two archived paired roots (411013 and 439541) completed; 470021 was prospectively censored under the 95-minute budget. The 48 verified fits include a one-hop dose screen and matched two-hop repair. This reuses E1 splits and stock; it is neither a new ten-generation blend nor an independent E1 replication.

| Parent fraction | Accuracy | Signed spectrum | Signed deletion (nats) | Joint passes |
| --- | --- | --- | --- | --- |
| 0% | 95.0% | 0.307 | 3.261 | 3/4 |
| 10% | 95.5% | 0.308 | 3.279 | 3/4 |
| 30% | 91.0% | 0.395 | 3.085 | 2/4 |
| 50% | 88.5% | 0.408 | 2.791 | 2/4 |
| 70% | 97.0% | 0.322 | 3.109 | 3/4 |
| 100% | 94.0% | 0.432 | 1.499 | 1/4 |

Relative to parent-only, the 70% blend gained 3.0 points and 1.610 nats but lost 0.110 spectral units. It is a candidate for replication, not an optimum. The two modes within one root are matched comparisons, not independent samples. Shuffling live wrong-answer probabilities reduced mean arithmetic to 86.0% and both preference margins to 0.079 and 1.122 nats. Opposite-founder substitution flipped the signed margins (to -0.307 and -3.261) at unchanged 95.0% mean arithmetic. This isolates mode identity better than arithmetic accuracy alone; reciprocal mode arms can reuse the same deterministic fit.

Removing the soft signal left 95.0% arithmetic and negligible signed preference. Passing the withdrawal child's own packet did not recover the signal. Mixing that packet with the correct founder restored positive margins (+0.165 and +1.793 nats), but arithmetic fell to 83.5%; shuffled-founder repair gave 76.5%, -0.001 and -0.188 nats. Thus preference could be restored without uniformly repairing joint behavior.

The target-mode rotation into a predicted +2 answer discriminated by 0.090 in parent-only children and approximately zero in the 70% blend. A positive spectral or deletion result does not imply the inherited mode determines top-1 under a phase intervention. Operand reversal changed neither logits nor top-1 on the audited examples. That is an expected numerical check of the commutative architecture, not evidence for order inheritance. Removing the MLP at evaluation reduced mean accuracy to 7.5% for parent-only children and 6.5% for the 70% blend. In parent-only children, individually deleting heads 0-3 raised mean cross-entropy by 2.74, 3.05, 4.43 and 4.36 nats. These functional lesions show that arithmetic uses more than the target Fourier embedding; they do not identify which heads transmit that preference.

![E3 dose frontier](../sixhour_e4/E3_blend_frontier.png)
![E3 repair frontier](../sixhour_e4/E3_repair_frontier.png)

## E4 | Modulus scale and budget

| Modulus | Mean validation accuracy after 6k updates | Inheritance status |
| --- | --- | --- |
| 31 | 96.00% | G10 studied |
| 61 | 100.00% | G10 studied |
| 127 | 98.07% | G1 joint gate missed |
| 251 | 69.99% | Arithmetic readiness missed |
| 499 | 2.48% | Arithmetic readiness missed |
| 997 | 0.068% | Arithmetic readiness missed |

Three roots per modulus, 512 replacement draws per update; 54 saved snapshots and 18 endpoints audited. At modulus 251 a separate 12k check gave 60.58%, 99.97% and 60.70%. Further training did not bring the weak roots close to the gate. At mod-127, founders could be competent and Fourier contrasts positive without all descendants meeting the arithmetic floor. This fixed-step curve is a compute-limited feasibility map: neither FLOPs, orbit coverage nor effective data passes were matched across moduli. It cannot identify a scaling exponent or separate optimization from representational failure.

![Six-modulus arithmetic feasibility](../sixhour_e4/E4_fixed_budget_by_modulus.png)
