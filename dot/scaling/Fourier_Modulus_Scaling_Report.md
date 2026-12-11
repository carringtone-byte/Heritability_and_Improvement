# Scaling modular addition and Fourier inheritance

**Six approximately doubled prime moduli · Three independent seed blocks per scale · December 2026**

## Main findings
**Data, then compute, mattered.** At 4,096 updates, 6p versus 24p examples took mod 251 from 0.20% to 96.39% exact accuracy. At mod 997, all three tiers were near chance under that compute cap; more examples alone did not suffice. At mod 997 the clean training set used 23,928 unique commutation orbits, 4.81% of the full orbit space. The extended run peaked at **19.47%** mean test accuracy at the measured checkpoint of 32,768 updates. The 90% mean criterion was observed at moduli 31, 61, 127, 251; it was not observed at 499, 997 within the tested schedules.

**Inheritance in the teaching packet was not the same as inheritance on unseen sums.** At mod 997 the ten-generation outgoing marker was **0.741** versus the analytic founder's 0.765, while the same marker on held-out sums was just **0.0019**. The live-minus-shuffle causal difference was 0.0101 nats. Because the packet has five rows but p entries per row, it is sparse in inputs, not constant in transmitted scalars.

**Longer training changes the comparison.** With the same incoming five-row packet and 8,192 G1 updates, the mod-997 causal contrast relative to shuffle rose from **0.0138 to 1.654 nats**, with **0.89%** arithmetic. This control varies the G1 optimization budget, not the ten-generation budget. It can identify compute-limited initial acquisition, but says nothing about whether these longer-trained circuits persist over ten handoffs.

## Design
Each prime modulus tests the same learned, width-48 bilinear model. There are exactly three independent seed blocks per scale; within each block, data cohorts, training minibatch schedules and child starting weights are paired across comparable arms. Each data tier is a subset of the next; the held-out partition includes at most 2,048 disjoint unordered orbits per seed. Arithmetic never sees the swapped form of a test pair in training. Higher sample counts at the same update checkpoint mean more distinct orbits are available, not more gradient updates. Every update samples 128 orbits with replacement. Adam hyperparameters are unchanged except for the predeclared L2 proportional to 1/p, and the learned parameter count grows linearly with p.

The hard-only experiment compares three data tiers under matched compute. A pre-specified initial 4,096-update cap was then extended for the largest two moduli without choosing new models or changing their data. The separate inheritance experiment compares two Fourier founders, each with a matched recursive wrong-class permutation control and static replay, over ten fresh-weight generations. Every child uses 256 updates on the largest clean tier and receives five soft targets; its predecessor is never copied. Permutation preserves the correct answer probability and the multiset of wrong-answer probabilities, but breaks the intended Fourier geometry. Arithmetic accuracy, Fourier moment, and the signed test-CE difference between intended- and rival-mode deletions answer different questions.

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


## Why the task gets harder despite fixed circuit capacity
There is an exact solution using just three learned features in this model family, at every studied prime. Let c and s denote cos(2πka/p) and sin(2πka/p). Use input features c, s, and c+s: their pairwise products span cos(a+b) and sin(a+b) in the k-frequency coordinates. A linear readout then produces a cosine over residual a+b−output. Since k is coprime to p, the correct output uniquely maximizes it. The oracle verifies every modulus by direct float64 calculation on thousands of pairs. This rules out “too few features to represent addition,” but not width-related optimization or noise effects.

The source's Fourier probability moment stays within floating-point error of 0.765 and KL divergence to a uniform teacher stays at about 0.722 nats. Yet the top-two gap of the fixed-amplitude analytic teacher scores is 2.5(1−cos(2π/p)), which scales as p⁻²: 0.051175 at 31 versus 0.00004965 at 997. This is an algebraic property of the teacher, not a fitted learning law or a proven cause of learner errors. It illustrates why reproducing a low-frequency shape need not suffice for exact decisions at finer resolution.

## Reproducibility and limits
All plotted uncertainty bars are the observed three-seed ranges. The threshold plot shows one-sided arrows where a crossing was not bracketed.

- The raw panels and scalar diagnostics are in the scaling folder: data_*.json, lineage_*.json, extend_*.json, duration_*.json and oracle.json. The CSV supplies 18 seed-level result rows, and SCALING_SUMMARY.json contains threshold and tail calculations.
- Rerun with the project's CUDA-enabled Python 3.10: run_scale.py data; run_scale.py lineage; run_extend.py; run_duration.py; oracle.py; analyze_scaling.py; build_scaling_report.py. Three data tiers and three seeds yield 54 hard-only trajectories, while the fixed-budget inheritance test contains 1,080 child fits. Long runs reuse the exact initial minibatch stream; the overlap in hard-only accuracy is checked across all shared checkpoints (maximum absolute difference 0). The duration-control overlap at 256 steps is checked against the original G1 accuracy (difference 0).
- Ranges reflect the three observed seeds, not independent resamples of hidden architectures or formal confidence limits. Gap slopes depend on the budget and choice of tail. No cross-scale threshold law should be inferred outside this architecture, optimizer, tier envelope or observed modulus range.
- This is not a new recipe-optimization loop. It measures what scales about arithmetic acquisition and transmission of a planted computation, not evidence that recursive self-improvement scales.
