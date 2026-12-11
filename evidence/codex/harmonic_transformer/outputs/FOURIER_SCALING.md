# Fourier determinacy scaling through G10

The crossed pilot trained 180 cells across 6 independent seed blocks and scored 6,480 held-out rows. Each cell completed ten handoffs with paired full and parent-blind arms. It varied the modulus, the number of examples per batch, and the width of the Transformer teacher and updater. The tested widths were 8 (578 parameters per controller), 16 (1,914 parameters per controller). [Protocol](../studies/FOURIER_SCALING.md)

![G10 modulus and data scaling](figures/08_FOURIER_MODULUS_SCALING.png)

## Modulus comparison

These summaries give equal weight to each data and width setting. The evaluation is partially redundant and every row uses held-out operand pairs at its listed modulus.

| Modulus | G0 accuracy | G10 accuracy | G0 phase following | G10 phase following | G10 certified |
|---:|---:|---:|---:|---:|---:|
| 61 | 60.6% | 59.1% | 48.1% | 46.5% | 30.6% |
| 127 | 73.8% | 70.9% | 60.7% | 55.7% | 16.7% |
| 251 | 63.7% | 60.6% | 45.0% | 39.3% | 8.3% |
| 499 | 57.0% | 54.4% | 34.4% | 32.8% | 8.3% |
| 997 | 49.2% | 47.2% | 30.5% | 29.0% | 0.0% |

## G10 results with partially reliable alternatives

| Modulus | Examples | Width | Accuracy | Preferred deletion drop | Follows phase shift | Certified | Blind shift following |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 61 | 32 | 8 | 86.7% | 76.1% | 79.6% | 33.3% | 5.4% |
| 61 | 32 | 16 | 42.8% | 32.6% | 27.4% | 16.7% | 5.4% |
| 61 | 64 | 8 | 73.6% | 62.5% | 61.4% | 50.0% | 5.4% |
| 61 | 64 | 16 | 40.6% | 29.6% | 26.1% | 16.7% | 5.4% |
| 61 | 128 | 8 | 59.4% | 46.7% | 44.5% | 33.3% | 5.4% |
| 61 | 128 | 16 | 51.7% | 41.1% | 39.8% | 33.3% | 5.4% |
| 127 | 32 | 8 | 64.8% | 58.8% | 45.1% | 0.0% | 3.6% |
| 127 | 32 | 16 | 77.5% | 72.8% | 64.8% | 33.3% | 3.9% |
| 127 | 64 | 8 | 64.1% | 57.6% | 46.6% | 0.0% | 3.6% |
| 127 | 64 | 16 | 86.8% | 82.2% | 77.8% | 33.3% | 3.9% |
| 127 | 128 | 8 | 61.9% | 55.4% | 43.0% | 0.0% | 3.6% |
| 127 | 128 | 16 | 70.4% | 65.5% | 57.0% | 33.3% | 3.9% |
| 251 | 32 | 8 | 57.0% | 53.2% | 33.2% | 0.0% | 1.7% |
| 251 | 32 | 16 | 56.9% | 53.0% | 38.8% | 16.7% | 1.6% |
| 251 | 64 | 8 | 56.6% | 52.6% | 30.9% | 0.0% | 1.7% |
| 251 | 64 | 16 | 71.7% | 69.5% | 53.2% | 16.7% | 1.6% |
| 251 | 128 | 8 | 53.2% | 49.6% | 30.4% | 0.0% | 1.7% |
| 251 | 128 | 16 | 68.2% | 66.1% | 49.6% | 16.7% | 1.6% |
| 499 | 32 | 8 | 48.4% | 46.0% | 23.2% | 0.0% | 0.8% |
| 499 | 32 | 16 | 59.3% | 57.8% | 41.1% | 16.7% | 0.9% |
| 499 | 64 | 8 | 49.2% | 46.1% | 24.8% | 0.0% | 0.8% |
| 499 | 64 | 16 | 57.9% | 55.9% | 40.4% | 16.7% | 0.9% |
| 499 | 128 | 8 | 49.4% | 46.5% | 25.2% | 0.0% | 0.8% |
| 499 | 128 | 16 | 62.2% | 60.7% | 42.4% | 16.7% | 0.9% |
| 997 | 32 | 8 | 40.9% | 39.4% | 22.6% | 0.0% | 0.6% |
| 997 | 32 | 16 | 52.4% | 51.9% | 36.2% | 0.0% | 0.7% |
| 997 | 64 | 8 | 46.3% | 44.7% | 24.0% | 0.0% | 0.6% |
| 997 | 64 | 16 | 49.4% | 47.5% | 33.2% | 0.0% | 0.7% |
| 997 | 128 | 8 | 42.5% | 40.5% | 21.1% | 0.0% | 0.6% |
| 997 | 128 | 16 | 51.6% | 50.7% | 37.1% | 0.0% | 0.7% |

## Scaling estimates

| Outcome | Predictor | Power exponent | Seed-block 95% interval | Leave-one-modulus-out range |
|---|---|---:|---:|---:|
| charged flops | modulus | +0.760 | [+0.760, +0.760] | [+0.710, +0.819] |
| charged flops | data | +0.887 | [+0.887, +0.887] | [+0.867, +0.912] |
| charged flops | width | +0.538 | [+0.538, +0.538] | [+0.397, +0.637] |
| normalized nll | modulus | -0.013 | [-0.080, +0.058] | [-0.062, +0.107] |
| normalized nll | data | +0.080 | [-0.007, +0.192] | [+0.043, +0.125] |
| normalized nll | width | +0.036 | [-0.548, +0.488] | [-0.161, +0.098] |

The pure single-mode margin has empirical exponent -1.99972 over the five primes. Its asymptotic exponent is −2. Doubling the prime divides this margin by about four. That geometric result holds even with perfect top-1 accuracy.

At modulus 997, the pure gap is about 0.0000199. A simple sufficient certificate requires the combined weight of all alternative modes to be below the pure gap divided by two plus the pure gap, or about 0.00000993 at 997. The study uses the tighter exact discrete certificate. This calculation shows why a preferred mode can dominate the learned weights while still allowing nearby incorrect residues to win.

The learned certificates can change sign, so they are reported as a positive fraction. The normalized NLL fit uses G10 in the partial condition. Its exponent describes this fixed-temperature readout and training schedule. A larger answer set dilutes softmax confidence even when the winning residue is correct. The FLOP exponent describes the ledger's operation-count model. It does not measure GPU performance.

| Paired change | G10 outcome | Percentage-point effect | Seed-block 95% interval |
|---|---|---:|---:|
| Data 32 → 64 | clean | +0.9 | [-1.6, +4.0] |
| Data 32 → 64 | shift follow | +0.6 | [-2.6, +4.1] |
| Data 32 → 64 | certified | +1.7 | [-6.7, +8.3] |
| Data 64 → 128 | clean | -2.6 | [-5.3, +0.8] |
| Data 64 → 128 | shift follow | -2.8 | [-5.7, +0.5] |
| Data 64 → 128 | certified | +0.0 | [-5.0, +5.0] |
| Width 8 → 16 | clean | +3.0 | [-15.5, +29.2] |
| Width 8 → 16 | shift follow | +7.3 | [-15.5, +40.4] |
| Width 8 → 16 | certified | +10.0 | [-6.7, +35.6] |

The log-log fits are descriptive over the observed modulus, data and width ranges. Bootstrap intervals resample whole seed blocks. The study does not extrapolate beyond those ranges. All training and evaluation pairs are disjoint by true left operand within each cell. The compute model covers the whole training cell, including paired arms and shared bootstrap.

The experiment took 324.1 elapsed seconds to train and 26.4 seconds to score. The local bundle at tmp/rsi/fourier-scaling-01 preserves every G0–G10 state, transition traces, training and scoring closures, raw results, and scaling estimates.
