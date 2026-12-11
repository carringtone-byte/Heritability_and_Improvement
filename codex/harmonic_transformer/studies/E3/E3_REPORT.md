# E3 · Channel capacity

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 17.1 fit-seconds (0.4–2.7 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.987 | 2.520 | 2.474 |
| grid0 | 0 | 7 | 100.0% | 0.988 | 1.428 | 0.736 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.986 | 0.330 | 0.290 |
| grid0 | 1 | 7 | 100.0% | 0.990 | 6.674 | 6.596 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.996 | 11.271 | 11.058 |
| grid1 | 0 | 7 | 100.0% | 0.996 | 11.943 | 9.038 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.994 | 0.909 | 0.801 |
| grid1 | 1 | 7 | 100.0% | 0.994 | 0.874 | 0.779 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.991 | 7.430 | 7.294 |
| grid2 | 0 | 7 | 100.0% | 0.991 | 7.028 | 5.266 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.989 | 3.575 | 3.534 |
| grid2 | 1 | 7 | 100.0% | 0.990 | 8.128 | 8.052 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G1/M1-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/M1-R/loss | 6 | -0.0038 | -0.0052, -0.0020 | 1.0000 |
| G1/M1-R/spectral | 6 | -0.5507 | -0.5915, -0.4898 | 1.0000 |
| G1/M1-R/causal | 6 | -0.0407 | -0.0527, -0.0315 | 1.0000 |
| G1/M1-R/causal_random | 6 | -0.0294 | -0.0436, -0.0182 | 1.0000 |
| G1/M10-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/M10-R/loss | 6 | -0.0010 | -0.0017, -0.0004 | 1.0000 |
| G1/M10-R/spectral | 6 | 0.4013 | 0.3515, 0.4599 | 1.0000 |
| G1/M10-R/causal | 6 | 0.0553 | 0.0415, 0.0703 | 1.0000 |
| G1/M10-R/causal_random | 6 | 0.0054 | -0.0164, 0.0264 | 1.0000 |
| G1/M20-R/accuracy | 6 | -0.0004 | -0.0011, 0.0000 | 1.0000 |
| G1/M20-R/loss | 6 | -0.0031 | -0.0057, 0.0003 | 1.0000 |
| G1/M20-R/spectral | 6 | 0.6424 | 0.5903, 0.6996 | 1.0000 |
| G1/M20-R/causal | 6 | 0.1268 | 0.1097, 0.1438 | 1.0000 |
| G1/M20-R/causal_random | 6 | 0.0584 | 0.0276, 0.0868 | 1.0000 |
| G1/Q2-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/Q2-R/loss | 6 | 0.0001 | -0.0008, 0.0010 | 1.0000 |
| G1/Q2-R/spectral | 6 | -1.0124 | -1.0571, -0.9669 | 1.0000 |
| G1/Q2-R/causal | 6 | -0.0487 | -0.0595, -0.0385 | 1.0000 |
| G1/Q2-R/causal_random | 6 | -0.0297 | -0.0436, -0.0170 | 1.0000 |
| G1/Q4-R/accuracy | 6 | -0.0007 | -0.0022, 0.0000 | 1.0000 |
| G1/Q4-R/loss | 6 | 0.0035 | 0.0011, 0.0064 | 1.0000 |
| G1/Q4-R/spectral | 6 | -0.8513 | -0.8782, -0.8256 | 1.0000 |
| G1/Q4-R/causal | 6 | -0.0433 | -0.0540, -0.0336 | 1.0000 |
| G1/Q4-R/causal_random | 6 | -0.0264 | -0.0409, -0.0130 | 1.0000 |
| G1/Q8-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/Q8-R/loss | 6 | 0.0019 | 0.0016, 0.0023 | 1.0000 |
| G1/Q8-R/spectral | 6 | -0.1090 | -0.1409, -0.0853 | 1.0000 |
| G1/Q8-R/causal | 6 | -0.0043 | -0.0060, -0.0028 | 1.0000 |
| G1/Q8-R/causal_random | 6 | -0.0021 | -0.0031, -0.0008 | 1.0000 |
| G10/M1-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/M1-R/loss | 6 | -0.0022 | -0.0037, -0.0006 | 1.0000 |
| G10/M1-R/spectral | 6 | -0.3965 | -0.4420, -0.3583 | 1.0000 |
| G10/M1-R/causal | 6 | -0.0138 | -0.0158, -0.0120 | 1.0000 |
| G10/M1-R/causal_random | 6 | -0.0092 | -0.0110, -0.0073 | 1.0000 |
| G10/M10-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/M10-R/loss | 6 | -0.0006 | -0.0015, 0.0002 | 1.0000 |
| G10/M10-R/spectral | 6 | 0.4367 | 0.3577, 0.5139 | 1.0000 |
| G10/M10-R/causal | 6 | 0.0261 | 0.0210, 0.0313 | 1.0000 |
| G10/M10-R/causal_random | 6 | 0.0120 | 0.0089, 0.0149 | 1.0000 |
| G10/M20-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/M20-R/loss | 6 | -0.0012 | -0.0027, 0.0003 | 1.0000 |
| G10/M20-R/spectral | 6 | 0.8078 | 0.7507, 0.8479 | 1.0000 |
| G10/M20-R/causal | 6 | 0.0652 | 0.0556, 0.0747 | 1.0000 |
| G10/M20-R/causal_random | 6 | 0.0179 | -0.0087, 0.0370 | 1.0000 |
| G10/Q2-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/Q2-R/loss | 6 | 0.0014 | 0.0003, 0.0026 | 1.0000 |
| G10/Q2-R/spectral | 6 | -0.5569 | -0.6063, -0.5140 | 1.0000 |
| G10/Q2-R/causal | 6 | -0.0166 | -0.0192, -0.0143 | 1.0000 |
| G10/Q2-R/causal_random | 6 | -0.0089 | -0.0108, -0.0063 | 1.0000 |
| G10/Q4-R/accuracy | 6 | -0.0015 | -0.0029, -0.0004 | 1.0000 |
| G10/Q4-R/loss | 6 | 0.0058 | 0.0036, 0.0080 | 1.0000 |
| G10/Q4-R/spectral | 6 | -0.3837 | -0.4185, -0.3492 | 1.0000 |
| G10/Q4-R/causal | 6 | -0.0117 | -0.0142, -0.0093 | 1.0000 |
| G10/Q4-R/causal_random | 6 | -0.0059 | -0.0094, -0.0030 | 1.0000 |
| G10/Q8-R/accuracy | 6 | -0.0004 | -0.0011, 0.0000 | 1.0000 |
| G10/Q8-R/loss | 6 | 0.0053 | 0.0040, 0.0070 | 1.0000 |
| G10/Q8-R/spectral | 6 | 0.3338 | 0.2829, 0.3700 | 1.0000 |
| G10/Q8-R/causal | 6 | 0.0261 | 0.0162, 0.0360 | 1.0000 |
| G10/Q8-R/causal_random | 6 | 0.0127 | 0.0047, 0.0207 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
