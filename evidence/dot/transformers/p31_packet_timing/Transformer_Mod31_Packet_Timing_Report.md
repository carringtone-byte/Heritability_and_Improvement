# Does a late Fourier packet preserve modular arithmetic?

Five fresh mod-31 paired roots. All 70 planned weights verified before held-out scoring; replay max absolute training-logit error 5.34e-05. Active fit time 28.2 minutes. All weights are retained locally.

The child learns correct arithmetic in all arms. Early and late both get 3,600 light-packet updates at .05 during the same 9,000-step training budget. Late shares the step-5,400 arithmetic weights and AdamW optimizer state with the zero-dose path and its shuffled comparison. Early and continuous share the first 3,600 updates. The shuffle changes only the identity of plausible wrong answers, keeping correct mass and the row probability multiset. Switches were fixed before training, regardless of a given seed's arithmetic readiness.

## Endpoints

| Arm | Test accuracy | Arithmetic >=90% | Signed spectral | Signed deletion (nats) | Phase error (bins) | Residual margin (logits) | Marker passes | Joint passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No packet | 63.71% | 6/10 | +0.0000 | +0.0000 | 6.930 | +0.959 | 1/10 | 0/10 |
| Early light | 96.29% | 8/10 | +0.3631 | +4.6207 | 2.872 | +5.036 | 7/10 | 5/10 |
| Continuous light | 95.71% | 8/10 | +0.4080 | +3.2615 | 2.623 | +3.031 | 7/10 | 7/10 |
| Late light | 65.71% | 2/10 | +0.0246 | +0.6497 | 5.944 | +1.269 | 3/10 | 2/10 |
| Late shuffled | 54.71% | 0/10 | +0.0162 | +0.2006 | 6.469 | -0.561 | 3/10 | 0/10 |
| Warm 5,400 | 47.71% | 4/10 | +0.0000 | +0.0000 | 7.357 | -3.228 | 1/10 | 0/10 |
| Early 3,600 | 41.86% | 2/10 | +0.4332 | +3.0396 | 3.585 | -3.255 | 6/10 | 2/10 |
| Founder | 100.00% | 10/10 | +1.0000 | +1.8530 | 0.056 | +0.000 | 10/10 | 10/10 |

Counts are root/mode records, not independent seeds; arithmetic for no packet and warm uses the same five models scored twice against two target labels. Joint means arithmetic >=90% and both margins >=.02. In the zero-packet arm the target frequency is only an evaluation label. Founders were directly optimized for Fourier behavior, unlike the children. In the chart, small dots are root averages, diamonds are grand means, and dotted lines are the gates.

## Matched differences

| Contrast | Accuracy delta (pp) | Descriptive 95% interval (pp) | Spectral delta | Deletion delta (nats) |
| --- | --- | --- | --- | --- |
| Late light minus Early light | -30.57 | [-50.29, -10.86] | -0.3386 | -3.9709 |
| Late light minus Continuous light | -30.00 | [-52.57, -10.14] | -0.3834 | -2.6118 |
| Late light minus Late shuffled | +11.00 | [+1.57, +23.14] | +0.0084 | +0.4492 |
| Late light minus No packet | +2.00 | [-17.86, +24.43] | +0.0246 | +0.6497 |
| Late light minus Warm 5,400 | +18.00 | [-8.14, +42.86] | +0.0246 | +0.6497 |
| Early light minus No packet | +32.57 | [-2.86, +68.00] | +0.3631 | +4.6207 |
| Continuous light minus No packet | +32.00 | [-3.43, +68.71] | +0.4080 | +3.2615 |

Late minus early isolates when the same number of packet updates occur. Late minus continuous does not isolate timing from amount of exposure. Late minus late shuffled asks whether the pattern of wrong-answer probabilities matters after warm-up. The paired intervals resample five root blocks, not ten independent models. This is one founder-to-child step under a fixed schedule, not a test of ten-generation survival. Phase error and residual margins diagnose output behavior; they do not by themselves identify which internal weights cause it.

![Accuracy and preference across schedules](Packet_Timing.png)
