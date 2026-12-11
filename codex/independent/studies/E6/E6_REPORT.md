# E6 · Environmental transfer

## Exploratory pilot_bilinear

pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.2 fit-seconds (0.2–2.1 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.570 | 0.206 | 0.188 |
| grid0 | 0 | 7 | 100.0% | 0.508 | 0.145 | 0.133 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.658 | 0.232 | 0.216 |
| grid0 | 1 | 7 | 100.0% | 0.639 | 0.230 | 0.208 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.649 | 0.299 | 0.265 |
| grid1 | 0 | 7 | 100.0% | 0.626 | 0.190 | 0.167 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.587 | 0.301 | 0.199 |
| grid1 | 1 | 7 | 100.0% | 0.719 | 0.197 | 0.172 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.875 | 0.667 | 0.653 |
| grid2 | 0 | 7 | 100.0% | 0.868 | 0.666 | 0.598 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.881 | 0.660 | 0.615 |
| grid2 | 1 | 7 | 100.0% | 0.872 | 0.665 | 0.625 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G10/BRIDGE-BRIDGE_H/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/BRIDGE-BRIDGE_H/loss | 6 | -0.0021 | -0.0040, 0.0001 | 1.0000 |
| G10/BRIDGE-BRIDGE_H/spectral | 6 | 0.0592 | 0.0486, 0.0697 | 0.4688 |
| G10/BRIDGE-BRIDGE_H/causal | 6 | -0.0000 | -0.0008, 0.0007 | 1.0000 |
| G10/BRIDGE-BRIDGE_H/causal_random | 6 | -0.0028 | -0.0055, 0.0001 | 1.0000 |
| G10/BRIDGE-BRIDGE_S/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/BRIDGE-BRIDGE_S/loss | 6 | 0.0003 | -0.0000, 0.0007 | 1.0000 |
| G10/BRIDGE-BRIDGE_S/spectral | 6 | 0.0603 | 0.0483, 0.0724 | 0.4688 |
| G10/BRIDGE-BRIDGE_S/causal | 6 | 0.0001 | -0.0015, 0.0014 | 1.0000 |
| G10/BRIDGE-BRIDGE_S/causal_random | 6 | -0.0017 | -0.0044, 0.0012 | 1.0000 |
| G10/BRIDGE-BRIDGE_N/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/BRIDGE-BRIDGE_N/loss | 6 | 0.0076 | 0.0064, 0.0088 | 0.4688 |
| G10/BRIDGE-BRIDGE_N/spectral | 6 | 0.0592 | 0.0486, 0.0698 | 0.4688 |
| G10/BRIDGE-BRIDGE_N/causal | 6 | -0.0000 | -0.0008, 0.0007 | 1.0000 |
| G10/BRIDGE-BRIDGE_N/causal_random | 6 | -0.0030 | -0.0060, -0.0001 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
