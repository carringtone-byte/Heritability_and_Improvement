# E3 · Channel capacity

## Exploratory pilot_bilinear

pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 9.5 fit-seconds (0.2–2.3 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.515 | 0.149 | 0.148 |
| grid0 | 0 | 7 | 100.0% | 0.573 | 0.213 | 0.203 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.582 | 0.193 | 0.172 |
| grid0 | 1 | 7 | 100.0% | 0.581 | 0.214 | 0.194 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.707 | 0.210 | 0.210 |
| grid1 | 0 | 7 | 100.0% | 0.785 | 0.454 | 0.438 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.623 | 0.296 | 0.278 |
| grid1 | 1 | 7 | 100.0% | 0.782 | 0.455 | 0.432 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.864 | 0.659 | 0.633 |
| grid2 | 0 | 7 | 100.0% | 0.863 | 0.655 | 0.613 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.879 | 0.663 | 0.639 |
| grid2 | 1 | 7 | 100.0% | 0.863 | 0.657 | 0.625 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G1/M1-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/M1-R/loss | 6 | -0.0086 | -0.0091, -0.0080 | 1.0000 |
| G1/M1-R/spectral | 6 | -0.0906 | -0.0973, -0.0839 | 1.0000 |
| G1/M1-R/causal | 6 | -0.0005 | -0.0013, 0.0001 | 1.0000 |
| G1/M1-R/causal_random | 6 | 0.0003 | -0.0018, 0.0023 | 1.0000 |
| G1/M10-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/M10-R/loss | 6 | 0.0103 | 0.0098, 0.0108 | 1.0000 |
| G1/M10-R/spectral | 6 | 0.1109 | 0.0985, 0.1237 | 1.0000 |
| G1/M10-R/causal | 6 | 0.0054 | 0.0040, 0.0072 | 1.0000 |
| G1/M10-R/causal_random | 6 | 0.0026 | 0.0013, 0.0042 | 1.0000 |
| G1/M20-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/M20-R/loss | 6 | 0.0246 | 0.0233, 0.0260 | 1.0000 |
| G1/M20-R/spectral | 6 | 0.2812 | 0.2678, 0.2949 | 1.0000 |
| G1/M20-R/causal | 6 | 0.0281 | 0.0261, 0.0302 | 1.0000 |
| G1/M20-R/causal_random | 6 | 0.0231 | 0.0195, 0.0259 | 1.0000 |
| G1/Q2-R/accuracy | 6 | -0.0015 | -0.0029, -0.0004 | 1.0000 |
| G1/Q2-R/loss | 6 | 0.0367 | 0.0329, 0.0409 | 1.0000 |
| G1/Q2-R/spectral | 6 | -0.0302 | -0.0394, -0.0224 | 1.0000 |
| G1/Q2-R/causal | 6 | 0.0039 | -0.0039, 0.0122 | 1.0000 |
| G1/Q2-R/causal_random | 6 | 0.0018 | -0.0030, 0.0065 | 1.0000 |
| G1/Q4-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/Q4-R/loss | 6 | 0.0254 | 0.0234, 0.0283 | 1.0000 |
| G1/Q4-R/spectral | 6 | 0.4656 | 0.4459, 0.4847 | 1.0000 |
| G1/Q4-R/causal | 6 | 0.0141 | 0.0132, 0.0155 | 1.0000 |
| G1/Q4-R/causal_random | 6 | 0.0080 | -0.0005, 0.0151 | 1.0000 |
| G1/Q8-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/Q8-R/loss | 6 | 0.0001 | -0.0000, 0.0002 | 1.0000 |
| G1/Q8-R/spectral | 6 | 0.0037 | 0.0014, 0.0069 | 1.0000 |
| G1/Q8-R/causal | 6 | 0.0000 | -0.0000, 0.0001 | 1.0000 |
| G1/Q8-R/causal_random | 6 | -0.0033 | -0.0075, 0.0008 | 1.0000 |
| G10/M1-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/M1-R/loss | 6 | -0.0038 | -0.0046, -0.0032 | 1.0000 |
| G10/M1-R/spectral | 6 | -0.0299 | -0.0355, -0.0247 | 1.0000 |
| G10/M1-R/causal | 6 | -0.0012 | -0.0015, -0.0008 | 1.0000 |
| G10/M1-R/causal_random | 6 | -0.0001 | -0.0024, 0.0019 | 1.0000 |
| G10/M10-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/M10-R/loss | 6 | 0.0027 | 0.0024, 0.0029 | 1.0000 |
| G10/M10-R/spectral | 6 | 0.0005 | -0.0071, 0.0066 | 1.0000 |
| G10/M10-R/causal | 6 | 0.0013 | 0.0010, 0.0016 | 1.0000 |
| G10/M10-R/causal_random | 6 | -0.0017 | -0.0034, 0.0004 | 1.0000 |
| G10/M20-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/M20-R/loss | 6 | 0.0044 | 0.0043, 0.0046 | 1.0000 |
| G10/M20-R/spectral | 6 | -0.0310 | -0.0416, -0.0231 | 1.0000 |
| G10/M20-R/causal | 6 | 0.0012 | 0.0010, 0.0013 | 1.0000 |
| G10/M20-R/causal_random | 6 | -0.0011 | -0.0038, 0.0014 | 1.0000 |
| G10/Q2-R/accuracy | 6 | -0.0026 | -0.0048, -0.0007 | 1.0000 |
| G10/Q2-R/loss | 6 | 0.0425 | 0.0377, 0.0473 | 1.0000 |
| G10/Q2-R/spectral | 6 | 0.0351 | 0.0229, 0.0447 | 1.0000 |
| G10/Q2-R/causal | 6 | 0.0121 | 0.0074, 0.0170 | 1.0000 |
| G10/Q2-R/causal_random | 6 | 0.0075 | 0.0029, 0.0121 | 1.0000 |
| G10/Q4-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/Q4-R/loss | 6 | 0.0309 | 0.0277, 0.0343 | 1.0000 |
| G10/Q4-R/spectral | 6 | 0.5327 | 0.5102, 0.5575 | 1.0000 |
| G10/Q4-R/causal | 6 | 0.0172 | 0.0139, 0.0205 | 1.0000 |
| G10/Q4-R/causal_random | 6 | 0.0088 | 0.0040, 0.0136 | 1.0000 |
| G10/Q8-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/Q8-R/loss | 6 | 0.0010 | 0.0008, 0.0011 | 1.0000 |
| G10/Q8-R/spectral | 6 | 0.0428 | 0.0378, 0.0482 | 1.0000 |
| G10/Q8-R/causal | 6 | 0.0003 | 0.0001, 0.0004 | 1.0000 |
| G10/Q8-R/causal_random | 6 | -0.0011 | -0.0026, 0.0002 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
