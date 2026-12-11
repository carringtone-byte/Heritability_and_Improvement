# Mod-31 Transformer accuracy: duration versus packet strength

## Readout

More steps were enough for arithmetic without a packet: 56.57% to 98.57%. Light packets improved substantially on the same paths (30.71% to 79.14%) but still trailed the no-packet baseline by 19.43 points at 9,000 steps. Heavy packets were still at 36.71%, trailing the baseline at all five roots. Their 9-point gain with duration had a descriptive interval spanning zero. The result is about these training doses, not about Transformer capacity.

The stronger packet sharpened the designated phase relative to the light packet, yet its mean residual contribution to the correct-vs-best-wrong margin stayed negative (-3.71 logits versus +2.17 for light at 9,000). The heavy arm met both preference thresholds in 9/10 lineages but did not reach 90% arithmetic in any. The light arm met both requirements in 5/10. In the zero-dose control the designated harmonic was arbitrary, so poor phase on that basis is not an arithmetic error; other mechanisms can solve the same task. These component margins characterize endpoints and are not an intervention that by itself establishes the cause of the dose penalty.

For a fresh follow-up I would test a smaller coefficient or introduce the light packet only after a fixed arithmetic warm-up. Match the training budget and compare against both no packet and a wrong-answer-shuffled packet. The earlier 93.4% live-lineage result was on a different inheritance run, so it does not justify treating this cohort as having cleared the floor.

Five fresh independent root blocks. All 85 planned weight snapshots replayed and hashed. Logged fit time: 24.9 minutes; max CPU/GPU training logit difference 6.1e-05. Test remained sealed until audit. Reference founders averaged 100.00% test accuracy but had a privileged Fourier loss.

All children start from fresh matched weights and train on correct labels with just the packet coefficient changed. The no-packet child is shared across target modes; its arithmetic score is not duplicated as independent evidence. Each child is followed along a single 2,700 to 9,000 step path. This is an accuracy diagnostic, not a new ten-generation experiment. The 5,400 snapshot is descriptive.

| Dose | Updates | Train acc. | Test acc. | Phase exact | Phase error (bins) | Harmonic margin | Residual margin | Both markers | Joint ≥90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No packet | 2,700 | 100.00% | 56.57% | 6.29% | 7.231 | +0.018 | -1.012 | 1/10 | 0/10 |
| No packet | 5,400 | 100.00% | 79.43% | 6.57% | 7.053 | +0.310 | +4.455 | 1/10 | 1/10 |
| No packet | 9,000 | 100.00% | 98.57% | 7.86% | 6.721 | +0.494 | +9.001 | 2/10 | 2/10 |
| Light (.05) | 2,700 | 100.00% | 30.71% | 16.86% | 4.365 | +0.085 | -5.855 | 6/10 | 1/10 |
| Light (.05) | 5,400 | 100.00% | 70.43% | 23.43% | 3.882 | +0.818 | +0.244 | 6/10 | 4/10 |
| Light (.05) | 9,000 | 100.00% | 79.14% | 22.43% | 3.804 | +0.991 | +2.173 | 6/10 | 5/10 |
| Heavy (.35) | 2,700 | 99.16% | 27.71% | 25.14% | 2.494 | +0.238 | -5.169 | 8/10 | 0/10 |
| Heavy (.35) | 5,400 | 99.80% | 36.29% | 30.29% | 2.116 | +0.735 | -3.760 | 8/10 | 1/10 |
| Heavy (.35) | 9,000 | 99.97% | 36.71% | 27.71% | 2.176 | +0.742 | -3.709 | 9/10 | 0/10 |

Phase exact: argmax of the target harmonic alone. Margin: true-answer score minus strongest wrong answer under original logits, split into the target harmonic and residual parts. Joint requires unmodified accuracy ≥90% and both signed Fourier margins ≥0.02; phase and marker scores are distinct. Target mode labels on the zero-dose control are assessment labels only.

## Root-paired contrasts

| Contrast | Accuracy (pp) | Descriptive 95% bootstrap (pp) | Phase error shift (bins) | Positive root accuracy signs |
| --- | --- | --- | --- | --- |
| Duration, no packet | +42.00 | [+4.86, +80.00] | -0.510 | 4/5 |
| Duration, light | +48.43 | [+18.29, +78.57] | -0.561 | 4/5 |
| Duration, heavy | +9.00 | [-2.86, +22.71] | -0.318 | 3/5 |
| Light (.05) minus no packet, 2,700 | -25.86 | [-59.00, -0.00] | -2.867 | 1/5 |
| Light (.05) minus no packet, 9,000 | -19.43 | [-41.29, -4.00] | -2.917 | 1/5 |
| Heavy (.35) minus no packet, 2,700 | -28.86 | [-73.86, +16.14] | -4.737 | 2/5 |
| Heavy (.35) minus no packet, 9,000 | -61.86 | [-74.86, -43.00] | -4.545 | 0/5 |
| Duration gain: light minus no packet | +6.43 | [-31.86, +46.00] | -0.051 | 2/5 |
| Duration gain: heavy minus no packet | -33.00 | [-71.71, +2.29] | +0.192 | 2/5 |

Intervals resample the five roots after averaging the two modes within root. They describe this sample, not 10 independent lineages. Signed spectral and causal results, complete matched root rows, and all checkpoint hashes are in the evidence archive. Changing duration does not isolate which optimizer mechanism drove any change; a packet-dose effect alone does not isolate wrong-answer relationships. No choice was made from test scores.

![Accuracy, phase error and competing-logit margin](Dose_Duration.png)
