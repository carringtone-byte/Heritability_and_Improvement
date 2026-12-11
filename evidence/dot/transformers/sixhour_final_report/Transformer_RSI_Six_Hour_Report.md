# Fourier preference inheritance in Transformers

December 2026 | Mod-31 pilot and fixed-budget scale assessment

## Summary

Five soft-label rows can carry a detectable computational preference to fresh Transformers over ten generations, even without a child-side Fourier loss. That does not guarantee sustained arithmetic competence. The strongest evidence is from model-matched wrong-answer shuffles, embedding interventions, and an opposite-mode founder swap. The results separate arithmetic ability, the structure of output logits, and causal reliance on the inherited mode.

Under the short-budget search protocol, switching from the founder to a recent teacher improved accuracy substantially while reducing both measures of Fourier preference. In the longer-budget blend screen, mixing a founder packet with a G10 packet partially offset the loss of embedding dependence. The sample was too small to choose a blend. Larger-modulus arithmetic failures prevent a claim about inheritance scaling. In the fixed-bank updater test, G10 improved accuracy from 25.96% to 28.79% under matched feedback (5/5 roots positive). All policies cleared both binary preference thresholds; accuracy remained low, and this was not a test of recursive improvement of the learning rule itself.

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

## E5 | Did the updater improve on fresh starts?

This small modulus-31 experiment tests whether a learned update rule outperforms its own frozen initialization on new roots. It is distinct from E2's programmed search and from the earlier non-Transformer updater experiment. Each of 5 complete root pairs provides separate training and assessment stocks with modes 1 and 7. The recipe bank crosses two learning rates, two weight decays, and two five-row training packets. Separate initialization replicas provide feedback (validation) and outcomes (held-out). The G10 kernel is fitted on training roots only over ten epochs. It does not design its own meta-optimizer or produce a new recipe outside the eight candidates.

On each assessment episode all operators see the same fresh starting policy, three probed recipes, and feedback budget. Only the shuffled-score control changes the assignment of the same scores to recipe IDs. The model and policy hashes were frozen before assessment replica B test scoring. Values are expectations over recipe weights, not accuracy of the single best recipe. The two modes and 64 episodes per mode do not inflate the independent sample size above 5 roots. Marker retention means both signed Fourier margins reach 0.02; this utility does not impose a 90% accuracy floor.

| Policy | Arithmetic | Signed spectrum | Signed deletion (nats) | Marker retention | Utility |
| --- | --- | --- | --- | --- | --- |
| Unchanged start | 25.27% | 0.9646 | 8.1626 | 100.00% | 0.40214 |
| Frozen G0 | 25.96% | 0.9645 | 8.1955 | 100.00% | 0.40770 |
| Learned G10 | 28.79% | 0.9541 | 8.1026 | 100.00% | 0.43032 |
| G10 shuffled scores | 26.04% | 0.9624 | 8.0966 | 100.00% | 0.40831 |

Utility = 0.8 times arithmetic + 0.2 times marker retention. G10 minus frozen G0 was +0.02262 [+0.00767, +0.04207] with 5/5 paired roots positive. The common starting utility cancels in that comparison. G10 minus unchanged start was +0.02818; G10 minus shuffled-score G10 was +0.02201. These means compare different controls and answer different questions. All intervals are descriptive percentile bootstraps over roots, not evidence from independent starts or a guarantee of replication.

All four policies showed 100% retention on the binary marker test. Under this saturated measure the utility gain is entirely an arithmetic gain, not evidence that the updater strengthened the inherited mechanism. Expected accuracy rose by 2.83 percentage points [+0.96, +5.26], from 25.96% to 28.79%. Signed spectral power changed by -0.01048, and signed deletion by -0.09289 nats; both descriptive intervals cross zero. Accuracy remains far below the 90% competence criterion; even the best individual assessment recipe fit scored 85.71% on held-out arithmetic. Five of five positive signs is encouraging, but at five roots the smallest two-sided exact sign-test p-value is 0.0625 under independent fair signs. We did not demonstrate robust gains at competent accuracy or across moduli.

| Assessment root | Arithmetic change (pp) | Spectral change | Deletion change (nats) | Retention change (pp) | Utility change |
| --- | --- | --- | --- | --- | --- |
| 952121 | +0.311 | +0.0001 | -0.2212 | +0.000 | +0.00249 |
| 952163 | +2.828 | -0.0104 | -0.1629 | +0.000 | +0.02262 |
| 952183 | +2.489 | -0.0463 | +0.2094 | +0.000 | +0.01991 |
| 952219 | +7.479 | +0.0023 | -0.2626 | +0.000 | +0.05983 |
| 952247 | +1.031 | +0.0018 | -0.0271 | +0.000 | +0.00825 |

![E5 arithmetic-dependence tradeoffs and paired utility contrast](E5_common_start.png)

## Reproduction and decision

The six-hour budget was for additional computation, not an elapsed-time target. E2 reused archived fits and added 122; E3 logged 65.9 fit minutes before stopping ahead of its third paired block; E4 only reused already saved trajectories. E5 retained 340 trained Transformer weights and 11 updater snapshots, with 93.0 minutes of logged fit time. The manifest records 2,277 paths across E2, E3, E5 and the preserved original E2 run, including aliases to archived weights; this is not a count of unique fits. The earlier E1 audits are separate. The evidence archive contains the manifests and plots; large weight files remain in their original local folders.

For the paper, replicate the controlled blend and repair on fresh roots, report both causal margins and exact phase interventions, and include long-run one-hot, frozen and global-random controls. Scale only once arithmetic clears a fixed readiness gate across seeds, with measured compute and effective orbit coverage. Keep the full order/parity transfer, splice sequences and modulus-level inference for that budget. A gain in the fixed recipe bank can justify stronger common-start tests at matched compute and on unseen recipe families; by itself it cannot establish recursive improvement of the updater's own learning procedure.
