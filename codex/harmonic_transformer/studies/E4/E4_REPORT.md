# E4 · Causal transmission

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 16.6 fit-seconds (0.4–2.5 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.990 | 5.092 | 5.063 |
| grid0 | 0 | 7 | 100.0% | 0.990 | 7.074 | 6.975 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.988 | 3.136 | 2.753 |
| grid0 | 1 | 7 | 100.0% | 0.985 | 0.338 | 0.080 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.996 | 12.089 | 11.910 |
| grid1 | 0 | 7 | 100.0% | 0.996 | 11.756 | 11.481 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.994 | 5.140 | 4.966 |
| grid1 | 1 | 7 | 100.0% | 0.995 | 5.237 | 4.998 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.992 | 7.439 | 7.373 |
| grid2 | 0 | 7 | 100.0% | 0.990 | 7.342 | 7.240 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.989 | 5.105 | 4.647 |
| grid2 | 1 | 7 | 100.0% | 0.986 | 0.504 | 0.480 |

## Paired contrasts, primary generation 5

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G5/SWAP-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/SWAP-R/loss | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/SWAP-R/spectral | 6 | -1.5036 | -1.6480, -1.3587 | 0.5625 |
| G5/SWAP-R/causal | 6 | -0.0458 | -0.0566, -0.0369 | 0.5625 |
| G5/SWAP-R/causal_random | 6 | -0.0102 | -0.0161, -0.0046 | 0.5625 |
| G5/SWAP-R/interaction | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/R-H/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/R-H/loss | 6 | -0.0000 | -0.0008, 0.0011 | 1.0000 |
| G5/R-H/spectral | 6 | 0.7518 | 0.6793, 0.8240 | 0.5625 |
| G5/R-H/causal | 6 | 0.0229 | 0.0185, 0.0284 | 0.5625 |
| G5/R-H/causal_random | 6 | 0.0096 | 0.0036, 0.0159 | 0.5625 |
| G5/R-H/interaction | 6 | 0.0125 | 0.0100, 0.0148 | 0.5625 |
| G5/R-S/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/R-S/loss | 6 | -0.0000 | -0.0013, 0.0016 | 1.0000 |
| G5/R-S/spectral | 6 | 0.7540 | 0.6855, 0.8269 | 0.5625 |
| G5/R-S/causal | 6 | 0.0227 | 0.0182, 0.0281 | 0.5625 |
| G5/R-S/causal_random | 6 | 0.0098 | 0.0040, 0.0165 | 0.5625 |
| G5/R-S/interaction | 6 | 0.0139 | 0.0112, 0.0167 | 0.5625 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
