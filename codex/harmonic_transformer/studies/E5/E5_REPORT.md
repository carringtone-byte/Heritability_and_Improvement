# E5 · Blind stabilization

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 17.2 fit-seconds (0.4–2.7 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.989 | 4.785 | 4.588 |
| grid0 | 0 | 7 | 100.0% | 0.991 | 8.461 | 8.243 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.987 | 1.121 | 1.008 |
| grid0 | 1 | 7 | 100.0% | 0.988 | 3.730 | 3.572 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.996 | 12.746 | 12.175 |
| grid1 | 0 | 7 | 100.0% | 0.996 | 10.222 | 9.920 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.996 | 12.589 | 11.929 |
| grid1 | 1 | 7 | 100.0% | 0.996 | 10.729 | 10.173 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.991 | 7.278 | 7.086 |
| grid2 | 0 | 7 | 100.0% | 0.989 | 4.875 | 4.822 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.991 | 6.888 | 6.621 |
| grid2 | 1 | 7 | 100.0% | 0.991 | 6.840 | 6.570 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G10/CAL-R/accuracy | 6 | -0.0015 | -0.0037, 0.0000 | 1.0000 |
| G10/CAL-R/loss | 6 | 0.0147 | 0.0091, 0.0207 | 0.4688 |
| G10/CAL-R/spectral | 6 | 0.5291 | 0.4864, 0.5721 | 0.4688 |
| G10/CAL-R/causal | 6 | 0.0608 | 0.0414, 0.0808 | 0.4688 |
| G10/CAL-R/causal_random | 6 | 0.0473 | 0.0302, 0.0649 | 0.4688 |
| G10/CAL-T4/accuracy | 6 | 0.0015 | 0.0000, 0.0037 | 1.0000 |
| G10/CAL-T4/loss | 6 | -0.0094 | -0.0117, -0.0071 | 0.4688 |
| G10/CAL-T4/spectral | 6 | -0.0713 | -0.0842, -0.0583 | 0.4688 |
| G10/CAL-T4/causal | 6 | -0.0280 | -0.0381, -0.0190 | 0.4688 |
| G10/CAL-T4/causal_random | 6 | -0.0273 | -0.0362, -0.0193 | 0.4688 |
| G10/EXPLICIT-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/EXPLICIT-R/loss | 6 | -0.0046 | -0.0062, -0.0035 | 0.4688 |
| G10/EXPLICIT-R/spectral | 6 | 1.3471 | 1.2703, 1.4186 | 0.4688 |
| G10/EXPLICIT-R/causal | 6 | 0.2882 | 0.2726, 0.3063 | 0.4688 |
| G10/EXPLICIT-R/causal_random | 6 | 0.2017 | 0.1719, 0.2264 | 0.4688 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
