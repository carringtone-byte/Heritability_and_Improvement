# E5 · Blind stabilization

## Exploratory pilot_bilinear

pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.5 fit-seconds (0.1–2.1 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.614 | 0.224 | 0.216 |
| grid0 | 0 | 7 | 100.0% | 0.651 | 0.233 | 0.218 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.584 | 0.141 | 0.127 |
| grid0 | 1 | 7 | 100.0% | 0.618 | 0.223 | 0.203 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.702 | 0.238 | 0.211 |
| grid1 | 0 | 7 | 100.0% | 0.723 | 0.200 | 0.213 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.682 | 0.275 | 0.247 |
| grid1 | 1 | 7 | 100.0% | 0.721 | 0.201 | 0.216 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.867 | 0.665 | 0.607 |
| grid2 | 0 | 7 | 100.0% | 0.876 | 0.663 | 0.619 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.880 | 0.670 | 0.595 |
| grid2 | 1 | 7 | 100.0% | 0.869 | 0.665 | 0.571 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G10/CAL-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/CAL-R/loss | 6 | 0.0004 | 0.0003, 0.0005 | 0.4688 |
| G10/CAL-R/spectral | 6 | -0.0103 | -0.0135, -0.0060 | 0.4688 |
| G10/CAL-R/causal | 6 | -0.0000 | -0.0003, 0.0002 | 1.0000 |
| G10/CAL-R/causal_random | 6 | 0.0002 | -0.0022, 0.0026 | 1.0000 |
| G10/CAL-T4/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/CAL-T4/loss | 6 | 0.0027 | 0.0022, 0.0032 | 0.4688 |
| G10/CAL-T4/spectral | 6 | -0.0516 | -0.0694, -0.0333 | 0.4688 |
| G10/CAL-T4/causal | 6 | -0.0003 | -0.0007, 0.0003 | 1.0000 |
| G10/CAL-T4/causal_random | 6 | -0.0008 | -0.0044, 0.0027 | 1.0000 |
| G10/EXPLICIT-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/EXPLICIT-R/loss | 6 | 0.1178 | 0.1115, 0.1238 | 0.4688 |
| G10/EXPLICIT-R/spectral | 6 | 1.0923 | 1.0456, 1.1387 | 0.4688 |
| G10/EXPLICIT-R/causal | 6 | 0.1786 | 0.1623, 0.1979 | 0.4688 |
| G10/EXPLICIT-R/causal_random | 6 | 0.1612 | 0.1433, 0.1824 | 0.4688 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
