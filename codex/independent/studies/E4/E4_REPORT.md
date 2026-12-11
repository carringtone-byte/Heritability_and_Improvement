# E4 · Causal transmission

## Exploratory pilot_bilinear

pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.5 fit-seconds (0.2–2.3 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.606 | 0.221 | 0.213 |
| grid0 | 0 | 7 | 100.0% | 0.645 | 0.230 | 0.208 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.617 | 0.225 | 0.211 |
| grid0 | 1 | 7 | 100.0% | 0.603 | 0.220 | 0.198 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.792 | 0.456 | 0.416 |
| grid1 | 0 | 7 | 100.0% | 0.713 | 0.243 | 0.204 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.794 | 0.457 | 0.439 |
| grid1 | 1 | 7 | 100.0% | 0.632 | 0.280 | 0.286 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.864 | 0.663 | 0.661 |
| grid2 | 0 | 7 | 100.0% | 0.880 | 0.665 | 0.606 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.866 | 0.665 | 0.647 |
| grid2 | 1 | 7 | 100.0% | 0.865 | 0.659 | 0.607 |

## Paired contrasts, primary generation 5

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G5/SWAP-R/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/SWAP-R/loss | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/SWAP-R/spectral | 6 | -0.1885 | -0.2023, -0.1722 | 0.5625 |
| G5/SWAP-R/causal | 6 | -0.0008 | -0.0013, -0.0001 | 1.0000 |
| G5/SWAP-R/causal_random | 6 | 0.0014 | -0.0028, 0.0063 | 1.0000 |
| G5/SWAP-R/interaction | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/R-H/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/R-H/loss | 6 | 0.0008 | -0.0002, 0.0020 | 1.0000 |
| G5/R-H/spectral | 6 | 0.0943 | 0.0859, 0.1014 | 0.5625 |
| G5/R-H/causal | 6 | 0.0004 | 0.0001, 0.0007 | 1.0000 |
| G5/R-H/causal_random | 6 | -0.0027 | -0.0087, 0.0022 | 1.0000 |
| G5/R-H/interaction | 6 | -0.0008 | -0.0026, 0.0011 | 1.0000 |
| G5/R-S/accuracy | 6 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G5/R-S/loss | 6 | -0.0002 | -0.0003, -0.0000 | 1.0000 |
| G5/R-S/spectral | 6 | 0.0960 | 0.0857, 0.1052 | 0.5625 |
| G5/R-S/causal | 6 | 0.0007 | 0.0002, 0.0012 | 0.5625 |
| G5/R-S/causal_random | 6 | 0.0000 | -0.0026, 0.0026 | 1.0000 |
| G5/R-S/interaction | 6 | 0.0007 | 0.0002, 0.0011 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
