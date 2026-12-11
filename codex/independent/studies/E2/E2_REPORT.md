# E2 · Model-conditioned adaptation

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 0.0%. Mode-conditioned founders ranged from 16.7% to 96.5%. Fresh successors ranged from 0.0% to 1.8%. 1/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 65.4 fit-seconds (0.9–8.3 per fit) and 48,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 0.0% | — | — | — |
| grid0 | 0 | 1 | 16.7% | 0.996 | -6.232 | -4.914 |
| grid0 | 0 | 7 | 20.6% | 0.996 | -7.291 | -4.103 |
| grid0 | 1 | None | 0.0% | — | — | — |
| grid0 | 1 | 1 | 21.5% | 0.997 | -5.820 | -1.105 |
| grid0 | 1 | 7 | 16.7% | 0.996 | -2.105 | 0.025 |
| grid1 | 0 | None | 0.0% | — | — | — |
| grid1 | 0 | 1 | 22.4% | 0.998 | -8.838 | -7.367 |
| grid1 | 0 | 7 | 21.9% | 0.999 | -5.723 | -4.867 |
| grid1 | 1 | None | 0.0% | — | — | — |
| grid1 | 1 | 1 | 20.2% | 0.999 | -9.045 | 0.880 |
| grid1 | 1 | 7 | 22.8% | 0.998 | -2.727 | -2.707 |
| grid2 | 0 | None | 0.0% | — | — | — |
| grid2 | 0 | 1 | 96.5% | 0.981 | -1.867 | 0.141 |
| grid2 | 0 | 7 | 30.7% | 0.987 | -3.605 | -0.932 |
| grid2 | 1 | None | 0.0% | — | — | — |
| grid2 | 1 | 1 | 75.4% | 0.995 | -5.942 | 0.271 |
| grid2 | 1 | 7 | 42.1% | 0.987 | -4.899 | -2.534 |

## Exploratory pilot_bilinear

pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.6 fit-seconds (0.2–2.5 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.555 | 0.181 | 0.139 |
| grid0 | 0 | 7 | 100.0% | 0.526 | 0.195 | 0.172 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.596 | 0.214 | 0.186 |
| grid0 | 1 | 7 | 100.0% | 0.638 | 0.229 | 0.206 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.700 | 0.152 | 0.196 |
| grid1 | 0 | 7 | 100.0% | 0.657 | 0.276 | 0.233 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.575 | 0.284 | 0.302 |
| grid1 | 1 | 7 | 100.0% | 0.639 | 0.255 | 0.279 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.870 | 0.668 | 0.632 |
| grid2 | 0 | 7 | 100.0% | 0.865 | 0.663 | 0.619 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.871 | 0.666 | 0.660 |
| grid2 | 1 | 7 | 100.0% | 0.871 | 0.664 | 0.592 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G10/A-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/A-R/loss | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/A-R/spectral | 6 | 0.0005 | 0.0004, 0.0006 | 0.7500 |
| G10/A-R/causal | 6 | 0.0000 | -0.0000, 0.0000 | 1.0000 |
| G10/A-R/causal_random | 6 | 0.0009 | -0.0009, 0.0036 | 1.0000 |
| G10/A-R/val_auc | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/A-B/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/A-B/loss | 6 | -0.0010 | -0.0029, 0.0011 | 1.0000 |
| G10/A-B/spectral | 6 | 0.0022 | -0.0002, 0.0039 | 1.0000 |
| G10/A-B/causal | 6 | -0.0001 | -0.0002, 0.0001 | 1.0000 |
| G10/A-B/causal_random | 6 | 0.0003 | -0.0019, 0.0021 | 1.0000 |
| G10/A-B/val_auc | 6 | 0.0003 | 0.0001, 0.0006 | 1.0000 |
| G10/AF-F/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/AF-F/loss | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/AF-F/spectral | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/AF-F/causal | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/AF-F/causal_random | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/AF-F/val_auc | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-F/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-F/loss | 6 | -0.0048 | -0.0050, -0.0047 | 0.7500 |
| G10/R-F/spectral | 6 | -0.0724 | -0.0752, -0.0695 | 0.7500 |
| G10/R-F/causal | 6 | -0.0000 | -0.0003, 0.0003 | 1.0000 |
| G10/R-F/causal_random | 6 | -0.0004 | -0.0042, 0.0034 | 1.0000 |
| G10/R-F/val_auc | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
