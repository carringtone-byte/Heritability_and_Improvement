# E1 · Mechanistic inheritance

## Exploratory pilot

pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 1.8%. Mode-conditioned founders ranged from 4.8% to 81.1%. Fresh successors ranged from 0.0% to 1.3%. 0/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 70.6 fit-seconds (1.4–4.1 per fit) and 54,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 0.0% | — | — | — |
| grid0 | 0 | 1 | 16.7% | 0.995 | -5.857 | -0.620 |
| grid0 | 0 | 7 | 16.7% | 0.992 | -4.000 | -2.319 |
| grid0 | 1 | None | 0.0% | — | — | — |
| grid0 | 1 | 1 | 9.2% | 0.982 | -2.278 | -3.372 |
| grid0 | 1 | 7 | 26.8% | 0.988 | -2.913 | -0.791 |
| grid1 | 0 | None | 0.0% | — | — | — |
| grid1 | 0 | 1 | 5.3% | 0.995 | -5.917 | -5.848 |
| grid1 | 0 | 7 | 10.1% | 0.990 | -2.232 | -5.475 |
| grid1 | 1 | None | 1.8% | — | — | — |
| grid1 | 1 | 1 | 4.8% | 0.975 | -0.840 | -1.446 |
| grid1 | 1 | 7 | 35.1% | 0.982 | -0.082 | -0.970 |
| grid2 | 0 | None | 0.0% | — | — | — |
| grid2 | 0 | 1 | 11.0% | 0.974 | -1.939 | -0.275 |
| grid2 | 0 | 7 | 50.4% | 0.985 | -0.419 | 0.372 |
| grid2 | 1 | None | 1.8% | — | — | — |
| grid2 | 1 | 1 | 81.1% | 0.991 | -2.257 | 1.386 |
| grid2 | 1 | 7 | 58.3% | 0.981 | -2.742 | 3.270 |

## Exploratory pilot_recovery

pilot_recovery used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 9.6%. Mode-conditioned founders ranged from 19.7% to 100.0%. Fresh successors ranged from 0.0% to 29.8%. 2/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 455.2 fit-seconds (4.9–26.6 per fit) and 237,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 0.0% | — | — | — |
| grid0 | 0 | 1 | 37.3% | 0.984 | -2.006 | 1.233 |
| grid0 | 0 | 7 | 88.2% | 0.956 | -0.007 | -1.882 |
| grid0 | 1 | None | 0.0% | — | — | — |
| grid0 | 1 | 1 | 32.9% | 0.973 | -6.580 | 0.794 |
| grid0 | 1 | 7 | 100.0% | 0.992 | -3.623 | 1.549 |
| grid1 | 0 | None | 1.8% | — | — | — |
| grid1 | 0 | 1 | 42.5% | 0.986 | 0.531 | 0.088 |
| grid1 | 0 | 7 | 73.2% | 0.991 | -10.599 | -13.830 |
| grid1 | 1 | None | 1.8% | — | — | — |
| grid1 | 1 | 1 | 64.9% | 0.990 | -4.000 | -0.823 |
| grid1 | 1 | 7 | 35.5% | 0.986 | -6.215 | 3.509 |
| grid2 | 0 | None | 9.2% | — | — | — |
| grid2 | 0 | 1 | 19.7% | 0.988 | -1.415 | -4.709 |
| grid2 | 0 | 7 | 79.4% | 0.994 | 2.377 | -3.530 |
| grid2 | 1 | None | 9.6% | — | — | — |
| grid2 | 1 | 1 | 39.9% | 0.990 | -9.708 | -6.928 |
| grid2 | 1 | 7 | 45.6% | 0.998 | 0.295 | 2.298 |

## Exploratory pilot_regularized

pilot_regularized used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 3.5%. Mode-conditioned founders ranged from 2.6% to 90.8%. Fresh successors ranged from 0.0% to 6.6%. 1/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 256.3 fit-seconds (7.5–12.7 per fit) and 98,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 0.9% | — | — | — |
| grid0 | 0 | 1 | 48.7% | 0.989 | 0.019 | 10.032 |
| grid0 | 0 | 7 | 50.0% | 0.996 | -3.638 | 5.327 |
| grid0 | 1 | None | 0.0% | — | — | — |
| grid0 | 1 | 1 | 90.8% | 0.999 | -17.081 | -3.576 |
| grid0 | 1 | 7 | 75.4% | 0.995 | -4.639 | 22.397 |
| grid1 | 0 | None | 3.5% | — | — | — |
| grid1 | 0 | 1 | 3.5% | 0.988 | -0.000 | -0.026 |
| grid1 | 0 | 7 | 7.0% | 0.999 | -0.000 | -0.004 |
| grid1 | 1 | None | 3.5% | — | — | — |
| grid1 | 1 | 1 | 2.6% | 0.983 | -0.000 | -0.040 |
| grid1 | 1 | 7 | 17.1% | 0.997 | -0.000 | -0.001 |
| grid2 | 0 | None | 3.5% | — | — | — |
| grid2 | 0 | 1 | 5.3% | 1.000 | -0.000 | -0.003 |
| grid2 | 0 | 7 | 11.8% | 1.000 | 0.000 | -0.001 |
| grid2 | 1 | None | 2.6% | — | — | — |
| grid2 | 1 | 1 | 3.5% | 1.000 | 0.000 | -0.003 |
| grid2 | 1 | 7 | 5.3% | 1.000 | 0.000 | -0.001 |

## Exploratory pilot_cyclic

pilot_cyclic used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 1.8%. Mode-conditioned founders ranged from 4.4% to 41.2%. Fresh successors ranged from 0.0% to 0.9%. 0/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 142.7 fit-seconds (3.0–10.0 per fit) and 57,600 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 0.0% | — | — | — |
| grid0 | 0 | 1 | 21.9% | 0.995 | -3.950 | -1.829 |
| grid0 | 0 | 7 | 20.2% | 0.996 | -10.656 | -7.107 |
| grid0 | 1 | None | 1.8% | — | — | — |
| grid0 | 1 | 1 | 31.6% | 0.995 | -2.843 | -2.938 |
| grid0 | 1 | 7 | 41.2% | 0.997 | -1.577 | -3.446 |
| grid1 | 0 | None | 0.9% | — | — | — |
| grid1 | 0 | 1 | 7.0% | 0.969 | -0.962 | -2.079 |
| grid1 | 0 | 7 | 9.6% | 0.981 | -5.936 | -2.022 |
| grid1 | 1 | None | 0.0% | — | — | — |
| grid1 | 1 | 1 | 11.4% | 0.953 | -0.263 | -0.830 |
| grid1 | 1 | 7 | 4.4% | 0.965 | -2.830 | -0.067 |
| grid2 | 0 | None | 0.0% | — | — | — |
| grid2 | 0 | 1 | 10.5% | 0.959 | -1.734 | -0.571 |
| grid2 | 0 | 7 | 5.3% | 0.935 | 0.753 | 1.530 |
| grid2 | 1 | None | 0.0% | — | — | — |
| grid2 | 1 | 1 | 10.5% | 0.957 | 2.222 | -1.171 |
| grid2 | 1 | 7 | 13.2% | 0.991 | -11.757 | -3.385 |

## Exploratory pilot_bilinear

pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.9 fit-seconds (0.2–2.4 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |
|---|---:|---:|---:|---:|---:|---:|
| grid0 | 0 | None | 100.0% | — | — | — |
| grid0 | 0 | 1 | 100.0% | 0.558 | 0.200 | 0.202 |
| grid0 | 0 | 7 | 100.0% | 0.625 | 0.224 | 0.214 |
| grid0 | 1 | None | 100.0% | — | — | — |
| grid0 | 1 | 1 | 100.0% | 0.641 | 0.230 | 0.217 |
| grid0 | 1 | 7 | 100.0% | 0.626 | 0.226 | 0.209 |
| grid1 | 0 | None | 100.0% | — | — | — |
| grid1 | 0 | 1 | 100.0% | 0.619 | 0.230 | 0.255 |
| grid1 | 0 | 7 | 100.0% | 0.797 | 0.457 | 0.446 |
| grid1 | 1 | None | 100.0% | — | — | — |
| grid1 | 1 | 1 | 100.0% | 0.805 | 0.451 | 0.408 |
| grid1 | 1 | 7 | 100.0% | 0.793 | 0.455 | 0.381 |
| grid2 | 0 | None | 100.0% | — | — | — |
| grid2 | 0 | 1 | 100.0% | 0.878 | 0.663 | 0.605 |
| grid2 | 0 | 7 | 100.0% | 0.862 | 0.661 | 0.617 |
| grid2 | 1 | None | 100.0% | — | — | — |
| grid2 | 1 | 1 | 100.0% | 0.874 | 0.662 | 0.587 |
| grid2 | 1 | 7 | 100.0% | 0.867 | 0.664 | 0.635 |

## Paired contrasts, primary generation 10

| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |
|---|---:|---:|---|---:|
| G1/R-H/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/R-H/loss | 8 | 0.0038 | 0.0011, 0.0059 | 0.6875 |
| G1/R-H/spectral | 8 | 0.1304 | 0.1161, 0.1448 | 0.2344 |
| G1/R-H/causal | 8 | 0.0001 | -0.0005, 0.0006 | 1.0000 |
| G1/R-H/causal_random | 8 | -0.0023 | -0.0068, 0.0024 | 1.0000 |
| G1/R-S/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/R-S/loss | 8 | 0.0001 | -0.0002, 0.0003 | 1.0000 |
| G1/R-S/spectral | 8 | 0.1270 | 0.1148, 0.1380 | 0.2344 |
| G1/R-S/causal | 8 | -0.0000 | -0.0014, 0.0012 | 1.0000 |
| G1/R-S/causal_random | 8 | 0.0026 | 0.0001, 0.0051 | 1.0000 |
| G1/R-N/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G1/R-N/loss | 8 | 0.0127 | 0.0116, 0.0136 | 0.2344 |
| G1/R-N/spectral | 8 | 0.1304 | 0.1154, 0.1454 | 0.2344 |
| G1/R-N/causal | 8 | 0.0001 | -0.0005, 0.0006 | 1.0000 |
| G1/R-N/causal_random | 8 | -0.0001 | -0.0013, 0.0010 | 1.0000 |
| G10/R-H/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-H/loss | 8 | -0.0009 | -0.0028, 0.0008 | 1.0000 |
| G10/R-H/spectral | 8 | 0.0544 | 0.0476, 0.0626 | 0.2344 |
| G10/R-H/causal | 8 | -0.0001 | -0.0004, 0.0002 | 1.0000 |
| G10/R-H/causal_random | 8 | 0.0013 | -0.0024, 0.0056 | 1.0000 |
| G10/R-S/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-S/loss | 8 | -0.0001 | -0.0002, 0.0000 | 1.0000 |
| G10/R-S/spectral | 8 | 0.0531 | 0.0439, 0.0638 | 0.2344 |
| G10/R-S/causal | 8 | -0.0003 | -0.0007, 0.0001 | 1.0000 |
| G10/R-S/causal_random | 8 | 0.0003 | -0.0011, 0.0017 | 1.0000 |
| G10/R-N/accuracy | 8 | 0.0000 | 0.0000, 0.0000 | 1.0000 |
| G10/R-N/loss | 8 | 0.0083 | 0.0078, 0.0088 | 0.2344 |
| G10/R-N/spectral | 8 | 0.0544 | 0.0476, 0.0624 | 0.2344 |
| G10/R-N/causal | 8 | -0.0001 | -0.0005, 0.0002 | 1.0000 |
| G10/R-N/causal_random | 8 | 0.0014 | 0.0002, 0.0029 | 1.0000 |

Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. Intervals are descriptive at small block counts. A spectral contrast uses mode separation (the sum of the two signed scores). Other endpoints average both streams within a block.

Spectral outcomes were undefined on 0 mode-labelled fits. All fitted seeds contributed to available primary metrics.
