## Data and compute

Each bracket after a mean is the observed three-seed min–max, not a confidence interval. Threshold brackets use the mean at observed checkpoints in the highest data tier (no interpolation; first sampled success). Final hard-only budget is 4,096 updates through mod 251 and up to 32,768 for the two largest scales.

| p | Unique clean orbits in three tiers | Accuracy for three tiers at 4,096 (%) | Highest-tier final accuracy (%) | Updates for ≥50% | Updates for ≥90% |
|---:|---:|---:|---:|---:|---:|
| 31 | 62 / 186 / 357 | 1.68 / 68.59 / 97.84 | 97.84 [96.40, 100.00] | ≤128 | (128, 256] |
| 61 | 122 / 366 / 1,361 | 0.82 / 51.51 / 99.37 | 99.37 [98.87, 100.00] | (128, 256] | (128, 256] |
| 127 | 254 / 762 / 3,048 | 0.39 / 1.99 / 99.22 | 99.22 [98.88, 99.41] | (256, 512] | (512, 1,024] |
| 251 | 502 / 1,506 / 6,024 | 0.29 / 0.20 / 96.39 | 96.39 [95.95, 96.78] | (1,024, 2,048] | (1,024, 2,048] |
| 499 | 998 / 2,994 / 11,976 | 0.10 / 0.16 / 49.24 | 89.34 [88.53, 90.82] | (4,096, 8,192] | >32,768 |
| 997 | 1,994 / 5,982 / 23,928 | 0.08 / 0.11 / 0.15 | 19.47 [11.28, 28.66] | >32,768 | >32,768 |

Across tested scales for 50%: midpoint fit exponent 1.68, but no single exact power law lies in every observed bracket. For 90%: midpoint fit exponent 1.09, but no single exact power law lies in every observed bracket. Bounds only test compatibility with the checkpoint intervals; they are not confidence limits. The midpoint exponent uses only observed two-sided nonzero brackets, excluding censored scales; it is not a successful full-grid fit. Crossings between checkpoints could go unobserved. The cost per step grows with p under the full p-class softmax, so an update exponent is not a wall-clock or FLOP exponent.

## Ten-generation inheritance

| p | Live arithmetic accuracy (%) | Outgoing moment on 5 rows | Held-out moment | Live minus shuffle CE ablation (nats) |
|---:|---:|---:|---:|---:|
| 31 | 96.64 [95.32, 98.92] | 0.5764 [0.5704, 0.5853] | 0.1879 [0.1546, 0.2056] | 0.3634 [0.3308, 0.3908] |
| 61 | 97.36 [97.17, 97.45] | 0.6719 [0.6587, 0.6840] | 0.2735 [0.2190, 0.3117] | 0.5198 [0.3990, 0.6387] |
| 127 | 12.51 [7.18, 15.33] | 0.7428 [0.7373, 0.7534] | 0.4728 [0.4448, 0.5093] | 1.0112 [0.9083, 1.1192] |
| 251 | 0.79 [0.56, 1.05] | 0.7509 [0.7446, 0.7622] | 0.1704 [0.1234, 0.1942] | 0.4021 [0.3061, 0.4501] |
| 499 | 0.25 [0.20, 0.29] | 0.7387 [0.7356, 0.7422] | 0.0182 [0.0102, 0.0333] | 0.0605 [0.0341, 0.1075] |
| 997 | 0.06 [0.00, 0.12] | 0.7409 [0.7406, 0.7413] | 0.0019 [0.0015, 0.0021] | 0.0101 [0.0088, 0.0115] |

At mod 997, static replay ended at 0.0115 nats and a held-out Fourier moment of 0.0022, both close to live. Thus weak held-out transfer under the short budget is not explained solely by iterative drift.

Large-modulus tail only (251, 499, 997): log-log slopes of -2.67 for paired causal contrast and -3.26 for paired held-out moment. These three-point slopes describe this fixed short-budget regime. The full six-scale curve is nonmonotone, and the longer G1 control tests whether the decline survives more compute.

## Duration control: longer training with the same founder packet

| p | Updates (G1 only) | Live arithmetic accuracy (%) | Live minus shuffle causal gap (nats) |
|---:|---:|---:|---:|
| 31 | 4,096 | 99.16 [98.56, 100.00] | 0.5516 [0.3229, 0.6686] |
| 61 | 4,096 | 99.69 [99.62, 99.81] | 0.4210 [0.3223, 0.4892] |
| 127 | 4,096 | 98.80 [98.46, 99.17] | 0.4747 [0.4514, 0.4919] |
| 251 | 4,096 | 96.70 [95.36, 98.51] | 0.5303 [0.5034, 0.5836] |
| 499 | 8,192 | 90.52 [88.89, 92.65] | 0.6284 [0.5696, 0.7281] |
| 997 | 8,192 | 0.89 [0.68, 1.27] | 1.6540 [1.6236, 1.6846] |
