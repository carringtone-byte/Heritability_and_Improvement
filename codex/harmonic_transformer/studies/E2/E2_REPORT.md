# E2 · Model-conditioned adaptation

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 16.3 fit-seconds (0.4–2.5 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.990 | 6.847 | 6.446 |
| grid0 | 0 | 7 | 100.0% | 0.990 | 5.805 | 5.756 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.992 | 6.919 | 6.612 |
| grid0 | 1 | 7 | 100.0% | 0.984 | 0.496 | 0.372 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.996 | 13.899 | 13.632 |
| grid1 | 0 | 7 | 100.0% | 0.996 | 12.833 | 12.636 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.997 | 12.386 | 11.915 |
| grid1 | 1 | 7 | 100.0% | 0.994 | 1.237 | 1.033 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.991 | 8.269 | 8.129 |
| grid2 | 0 | 7 | 100.0% | 0.991 | 7.639 | 7.590 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.992 | 7.693 | 7.362 |
| grid2 | 1 | 7 | 100.0% | 0.986 | 1.342 | 1.261 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G10/A-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/A-R/loss | 6 | 0.0029 | 0.0022, 0.0035 | 0.7500 |
| G10/A-R/spectral | 6 | -0.1053 | -0.1269, -0.0837 | 0.7500 |
| G10/A-R/causal | 6 | -0.0021 | -0.0027, -0.0016 | 0.7500 |
| G10/A-R/causal_random | 6 | 0.0010 | 0.0000, 0.0023 | 1.0000 |
| G10/A-R/val_auc | 6 | -0.0012 | -0.0017, -0.0008 | 0.7500 |
| G10/A-B/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/A-B/loss | 6 | 0.0013 | -0.0011, 0.0038 | 1.0000 |
| G10/A-B/spectral | 6 | -0.0805 | -0.1281, -0.0340 | 0.7500 |
| G10/A-B/causal | 6 | -0.0020 | -0.0032, -0.0010 | 0.7500 |
| G10/A-B/causal_random | 6 | -0.0002 | -0.0016, 0.0014 | 1.0000 |
| G10/A-B/val_auc | 6 | -0.0005 | -0.0015, 0.0007 | 1.0000 |
| G10/AF-F/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/AF-F/loss | 6 | 0.0021 | 0.0012, 0.0030 | 0.9375 |
| G10/AF-F/spectral | 6 | -0.0745 | -0.1260, -0.0343 | 0.9375 |
| G10/AF-F/causal | 6 | -0.0025 | -0.0039, -0.0010 | 0.9375 |
| G10/AF-F/causal_random | 6 | 0.0003 | -0.0022, 0.0035 | 1.0000 |
| G10/AF-F/val_auc | 6 | -0.0008 | -0.0011, -0.0004 | 0.9375 |
| G10/R-F/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-F/loss | 6 | -0.0027 | -0.0037, -0.0017 | 0.7500 |
| G10/R-F/spectral | 6 | -0.4069 | -0.4447, -0.3699 | 0.7500 |
| G10/R-F/causal | 6 | -0.0242 | -0.0301, -0.0189 | 0.7500 |
| G10/R-F/causal_random | 6 | -0.0117 | -0.0165, -0.0059 | 0.9375 |
| G10/R-F/val_auc | 6 | 0.0002 | 0.0001, 0.0003 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
