# E1 · Mechanistic inheritance

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 16.8 fit-seconds (0.4–3.1 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.988 | 2.617 | 2.572 |
| grid0 | 0 | 7 | 100.0% | 0.989 | 5.994 | 5.808 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.988 | 2.806 | 2.750 |
| grid0 | 1 | 7 | 100.0% | 0.990 | 4.114 | 4.061 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.995 | 7.211 | 6.736 |
| grid1 | 0 | 7 | 100.0% | 0.996 | 11.427 | 10.689 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.996 | 11.451 | 11.137 |
| grid1 | 1 | 7 | 100.0% | 0.994 | 4.118 | 3.938 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.991 | 9.981 | 9.875 |
| grid2 | 0 | 7 | 100.0% | 0.990 | 6.732 | 6.552 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.990 | 5.006 | 4.965 |
| grid2 | 1 | 7 | 100.0% | 0.991 | 6.845 | 6.718 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G1/R-H/accuracy | 8 | -0.0003 | -0.0008, 0.0000 | 1.0000 |
| G1/R-H/loss | 8 | -0.0000 | -0.0020, 0.0018 | 1.0000 |
| G1/R-H/spectral | 8 | 1.0530 | 0.9828, 1.1041 | 0.2344 |
| G1/R-H/causal | 8 | 0.0475 | 0.0411, 0.0552 | 0.2344 |
| G1/R-H/causal_random | 8 | 0.0172 | -0.0042, 0.0357 | 1.0000 |
| G1/R-S/accuracy | 8 | 0.0000 | -0.0008, 0.0008 | 1.0000 |
| G1/R-S/loss | 8 | -0.0038 | -0.0054, -0.0023 | 0.2344 |
| G1/R-S/spectral | 8 | 1.0537 | 0.9775, 1.1110 | 0.2344 |
| G1/R-S/causal | 8 | 0.0470 | 0.0405, 0.0547 | 0.2344 |
| G1/R-S/causal_random | 8 | 0.0151 | -0.0052, 0.0316 | 1.0000 |
| G1/R-N/accuracy | 8 | -0.0003 | -0.0008, 0.0000 | 1.0000 |
| G1/R-N/loss | 8 | 0.0077 | 0.0060, 0.0098 | 0.2344 |
| G1/R-N/spectral | 8 | 1.0530 | 0.9828, 1.1051 | 0.2344 |
| G1/R-N/causal | 8 | 0.0475 | 0.0412, 0.0550 | 0.2344 |
| G1/R-N/causal_random | 8 | 0.0200 | -0.0011, 0.0374 | 1.0000 |
| G10/R-H/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-H/loss | 8 | -0.0026 | -0.0040, -0.0013 | 0.2344 |
| G10/R-H/spectral | 8 | 0.6018 | 0.5348, 0.6804 | 0.2344 |
| G10/R-H/causal | 8 | 0.0197 | 0.0176, 0.0217 | 0.2344 |
| G10/R-H/causal_random | 8 | 0.0102 | 0.0078, 0.0126 | 0.2344 |
| G10/R-S/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-S/loss | 8 | 0.0001 | -0.0007, 0.0007 | 1.0000 |
| G10/R-S/spectral | 8 | 0.6086 | 0.5349, 0.6903 | 0.2344 |
| G10/R-S/causal | 8 | 0.0199 | 0.0174, 0.0224 | 0.2344 |
| G10/R-S/causal_random | 8 | 0.0125 | 0.0097, 0.0150 | 0.2344 |
| G10/R-N/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-N/loss | 8 | 0.0060 | 0.0049, 0.0072 | 0.2344 |
| G10/R-N/spectral | 8 | 0.6018 | 0.5362, 0.6737 | 0.2344 |
| G10/R-N/causal | 8 | 0.0197 | 0.0174, 0.0216 | 0.2344 |
| G10/R-N/causal_random | 8 | 0.0143 | 0.0120, 0.0164 | 0.2344 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
