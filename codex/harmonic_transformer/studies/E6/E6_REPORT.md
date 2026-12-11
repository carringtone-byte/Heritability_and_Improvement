# E6 · Environmental transfer

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 99.6% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 28.0 fit-seconds (0.6–3.7 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.992 | 7.470 | 7.347 |
| grid0 | 0 | 7 | 100.0% | 0.989 | 4.060 | 4.035 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.992 | 6.958 | 6.844 |
| grid0 | 1 | 7 | 100.0% | 0.989 | 3.256 | 3.200 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.996 | 12.387 | 12.110 |
| grid1 | 0 | 7 | 100.0% | 0.996 | 10.788 | 10.672 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.996 | 9.680 | 9.472 |
| grid1 | 1 | 7 | 100.0% | 0.995 | 6.372 | 6.269 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.991 | 7.312 | 7.092 |
| grid2 | 0 | 7 | 100.0% | 0.990 | 5.793 | 5.762 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.991 | 6.931 | 6.859 |
| grid2 | 1 | 7 | 100.0% | 0.992 | 6.108 | 6.042 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G10/BRIDGE-BRIDGE_H/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/BRIDGE-BRIDGE_H/loss | 6 | -0.0025 | -0.0035, -0.0014 | 0.4688 |
| G10/BRIDGE-BRIDGE_H/spectral | 6 | 0.2923 | 0.2377, 0.3481 | 0.4688 |
| G10/BRIDGE-BRIDGE_H/causal | 6 | 0.0077 | 0.0065, 0.0086 | 0.4688 |
| G10/BRIDGE-BRIDGE_H/causal_random | 6 | 0.0021 | 0.0007, 0.0036 | 0.4688 |
| G10/BRIDGE-BRIDGE_S/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/BRIDGE-BRIDGE_S/loss | 6 | 0.0002 | -0.0002, 0.0006 | 1.0000 |
| G10/BRIDGE-BRIDGE_S/spectral | 6 | 0.2947 | 0.2340, 0.3592 | 0.4688 |
| G10/BRIDGE-BRIDGE_S/causal | 6 | 0.0074 | 0.0061, 0.0085 | 0.4688 |
| G10/BRIDGE-BRIDGE_S/causal_random | 6 | 0.0040 | 0.0018, 0.0055 | 0.4688 |
| G10/BRIDGE-BRIDGE_N/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/BRIDGE-BRIDGE_N/loss | 6 | 0.0039 | 0.0025, 0.0055 | 0.4688 |
| G10/BRIDGE-BRIDGE_N/spectral | 6 | 0.2923 | 0.2371, 0.3499 | 0.4688 |
| G10/BRIDGE-BRIDGE_N/causal | 6 | 0.0077 | 0.0065, 0.0086 | 0.4688 |
| G10/BRIDGE-BRIDGE_N/causal_random | 6 | 0.0053 | 0.0027, 0.0074 | 0.4688 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
