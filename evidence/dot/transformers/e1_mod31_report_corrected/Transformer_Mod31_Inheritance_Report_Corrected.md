# Does a Fourier preference survive ten Transformer generations?

Mod 31 | Locked five-seed study | 8 December 2026

Corrected edition: the originally reported hard arm used one-hot labels at G1 only; at G2-G10 it forwarded its own preceding predictions. This edition substitutes 45 matched one-hot retrains, retains the five verified G1 one-hot checkpoints, and does not change any live, shuffled, or founder-replay result or the primary gate.

## 1. Verdict

The preregistered sustained-inheritance criterion did not pass. At generation 10, the live branches averaged 93.4% held-out arithmetic accuracy (minimum 84.0%). The paired live-minus-shuffled contrast was +0.375 [+0.174, +0.577] on normalized spectral power and +3.376 [+1.284, +5.832] nats on embedding ablation.

This is a test of computational preference in a modular arithmetic toy, not a test of general alignment or recursive self-improvement. The five seed blocks, not the 360 checkpoints or individual arithmetic pairs, are the independent units for the paired summary.

Both G10 marker gates cleared in every paired block, but three of ten live models missed the arithmetic floor. This is evidence for an inherited bias, not robust end-to-end preservation. The per-mode tables show why the paired average is not a guarantee that each lineage retains its assigned computation.

## 2. Design and controls

The model is a one-block, four-head ReLU Transformer with width 96, learned embeddings, residual MLP and a readout token. Addition is evaluated modulo 31. Unordered commutation orbits were assigned as whole units: 396 train, 50 validation and 50 held-out pairs per block. Training used 9,000 AdamW updates, LR 0.003 and weight decay 1.0, with the full training set per step. Initial weights were matched across arms within each generation, and freshly sampled each generation.

Only the founders received a mode projection on the token embedding table AND a centered single-cosine output-logit objective, for mode 1 or mode 7. Children learned correct arithmetic labels plus a temperature-2 soft target on the same five train pairs with different sums; the packet coefficient was 0.05. No weight, mode ID or architecture restriction passed to children. The target rows themselves stayed fixed.

Live forwards the immediate predecessor's packet. Shuffled forwards its own lineage's packet after permuting wrong-label probabilities independently by row, retaining correct-label mass and entropy. Hard uses one-hot labels on the same five pairs. Replay forwards the original founder packet in every generation. Replay and live are matched exactly at G1 by design; differences can begin at G2.

The earlier arithmetic-only v2 calibration scored 97.6% across five held-out seeds. The single-root development study rejected the stronger 0.45 packet dose after a causal/competence tradeoff and selected 0.05. Neither development observation counts as part of this five-root test.

## 3. Preregistered gates

| Requirement | Observed | Status |
| --- | --- | --- |
| All founders >=90%, within 5 pp, intended signs | 5/5 blocks | Pass |
| Every live G10 model >=90% | 7/10; min 84.0% | Fail |
| G10 spectral: all paired effects positive | 5/5 | Pass |
| G10 causal: all paired effects positive | 5/5 | Pass |
| G10 mean spectral contrast >=0.10 | +0.375 | Pass |
| G10 mean causal contrast >=0.10 | +3.376 | Pass |

## 4. Outcomes by arm and generation

### Generation 1: raw arm means, before signing by target mode.

| Arm | Accuracy | Loss | Spectral | Ablation diff. |
| --- | --- | --- | --- | --- |
| soft1 | 97.2% | +0.112 | +0.162 | -0.351 |
| soft7 | 96.4% | +0.137 | -0.302 | -2.842 |
| shuffle1 | 84.4% | +0.616 | -0.017 | +0.219 |
| shuffle7 | 90.0% | +0.266 | +0.003 | +0.084 |
| replay1 | 97.2% | +0.112 | +0.162 | -0.351 |
| replay7 | 96.4% | +0.137 | -0.302 | -2.842 |
| hard | 98.4% | +0.101 | +0.109 | +1.602 |

| Target | Live - shuffle (spectral) | Live - shuffle (nats) | Live - replay (spectral) | Live - replay (nats) |
| --- | --- | --- | --- | --- |
| 1 | +0.179 [-0.111, +0.443] | -0.570 [-2.889, +1.749] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 7 | +0.304 [+0.089, +0.573] | +2.927 [+1.630, +4.032] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

### Generation 10: raw arm means, before signing by target mode.

| Arm | Accuracy | Loss | Spectral | Ablation diff. |
| --- | --- | --- | --- | --- |
| soft1 | 92.4% | +0.288 | +0.462 | +4.936 |
| soft7 | 94.4% | +0.170 | -0.259 | -1.921 |
| shuffle1 | 90.0% | +0.529 | +0.058 | +0.410 |
| shuffle7 | 87.2% | +0.517 | +0.088 | +0.306 |
| replay1 | 94.8% | +0.187 | +0.384 | +3.739 |
| replay7 | 94.0% | +0.282 | -0.256 | -2.600 |
| hard | 97.6% | +0.169 | -0.000 | -0.062 |

| Target | Live - shuffle (spectral) | Live - shuffle (nats) | Live - replay (spectral) | Live - replay (nats) |
| --- | --- | --- | --- | --- |
| 1 | +0.404 [+0.173, +0.634] | +4.526 [+0.881, +8.526] | +0.078 [-0.250, +0.412] | +1.197 [-2.275, +5.502] |
| 7 | +0.347 [+0.158, +0.532] | +2.227 [+1.138, +3.316] | +0.002 [-0.355, +0.309] | -0.679 [-3.197, +2.016] |

## 5. Across-generation trajectory

At G1, the mode-7 causal effect was already positive against shuffle, whereas the mode-1 causal contrast was negative on average. At G10, both mode means favored live over shuffle on the two markers. None of the four mode-specific G10 live-versus-replay intervals exclude zero. Thus a recent parent's packet can transmit selective reliance, but the experiment does not show that it outperforms retransmitting the founder's original packet.

![The resampling unit is the seed block. Shading gives 95% paired-root percentile bootstrap intervals, not simultaneous bands.](mod31_trajectory.png)

*The resampling unit is the seed block. Shading gives 95% paired-root percentile bootstrap intervals, not simultaneous bands.*

| G | Mean live acc. | Min live acc. | Live - shuffled spectral | Live - shuffled nats |
| --- | --- | --- | --- | --- |
| 1 | 96.8% | 88.0% | +0.242 [+0.040, +0.483] | +1.178 [+0.229, +2.262] |
| 2 | 94.2% | 84.0% | +0.551 [+0.291, +0.783] | +3.635 [+2.409, +4.519] |
| 3 | 87.6% | 10.0% | +0.273 [+0.033, +0.489] | +2.432 [+0.694, +4.170] |
| 4 | 92.2% | 66.0% | +0.414 [+0.174, +0.654] | +3.044 [-0.503, +6.592] |
| 5 | 91.4% | 78.0% | +0.371 [+0.095, +0.687] | +3.283 [+1.012, +5.975] |
| 6 | 93.6% | 84.0% | +0.487 [+0.263, +0.731] | +4.387 [+2.877, +5.503] |
| 7 | 90.2% | 76.0% | +0.178 [-0.073, +0.419] | +2.600 [+0.982, +5.046] |
| 8 | 89.8% | 68.0% | +0.154 [-0.012, +0.311] | +1.988 [+0.543, +3.433] |
| 9 | 91.2% | 62.0% | +0.099 [+0.015, +0.190] | +1.089 [+0.264, +2.056] |
| 10 | 93.4% | 84.0% | +0.375 [+0.174, +0.577] | +3.376 [+1.284, +5.832] |

## 6. Per-seed endpoints

| Root | Founder 1 | Founder 7 | Gate | G10 live 1 | G10 live 7 | Spec. diff. | Causal diff. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 411013 | 100% | 100% | Pass | 98% | 98% | +0.121 | +2.345 |
| 439541 | 100% | 100% | Pass | 100% | 88% | +0.572 | +4.790 |
| 470021 | 100% | 100% | Pass | 94% | 100% | +0.450 | +0.793 |
| 507077 | 100% | 100% | Pass | 86% | 96% | +0.089 | +1.245 |
| 539231 | 100% | 100% | Pass | 84% | 90% | +0.645 | +7.708 |

### Mode 1: signed endpoint contrast against matched shuffle, and live ablation deltas.

| Root | G1 spec. | G1 causal | G10 spec. | G10 causal | Live ab1 | Live ab7 | Live ab3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 411013 | -0.323 | -1.675 | +0.139 | +3.804 | +0.017 | +3.247 | +0.011 |
| 439541 | +0.031 | -2.064 | +0.650 | +7.306 | +9.365 | +0.002 | +0.002 |
| 470021 | +0.208 | +2.547 | +0.342 | -1.370 | +5.698 | +0.021 | -0.014 |
| 507077 | +0.375 | +2.664 | +0.124 | +1.670 | +1.799 | +0.138 | +0.091 |
| 539231 | +0.602 | -4.322 | +0.765 | +11.218 | +11.401 | +0.191 | +0.038 |

### Mode 7: signed endpoint contrast against matched shuffle, and live ablation deltas.

| Root | G1 spec. | G1 causal | G10 spec. | G10 causal | Live ab1 | Live ab7 | Live ab3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 411013 | +0.258 | +3.453 | +0.102 | +0.886 | -0.003 | +6.008 | -0.006 |
| 439541 | +0.003 | +2.039 | +0.494 | +2.275 | +5.786 | +3.882 | -0.048 |
| 470021 | +0.367 | +3.749 | +0.557 | +2.955 | +2.269 | +2.686 | +0.026 |
| 507077 | +0.091 | +0.788 | +0.053 | +0.821 | -0.012 | +0.841 | +0.020 |
| 539231 | +0.803 | +4.604 | +0.526 | +4.198 | +0.037 | +4.267 | +1.601 |

## 7. Mechanistic interpretation and limits

The spectral measure is the mode-1 minus mode-7 squared amplitude of phase-aligned output logits, normalized by the sum of all 15 non-DC powers. The causal measure is the difference in held-out cross-entropy increases when the 2-D sine/cosine component for mode 1 versus mode 7 is removed from token embeddings. The signed contrasts orient both assigned modes in the same direction before pairing.

Output power is a signature, not a causal intervention. Embedding removal intervenes on a specific coordinate subspace, but is not a norm-matched perturbation and can change other computations that use that subspace. Nonzero loss effects test dependence in these fitted models, not necessity for arithmetic in general and not the sufficiency of a complete circuit. Single-head deletions are diagnostic only: redundancy and interactions can hide a path. The CSV includes those deletions, the k3 negative-frequency control, the probability marker and the full power spectrum, including results that do not support the hypothesis.

With only five blocks, bootstrap intervals are descriptive and sensitive to single-root reversals. No selective founder exclusion was allowed. No conclusions about a scale law, generalized alignment or improving the updater follow from this design. Separate architecture/calibration changes prevent a clean attribution of any divergence from the earlier bilinear experiment to the Transformer alone.

## 8. Audit and replication

All 360 checkpoint hashes in the corrected roster were recomputed, including the 45 replacement hard-arm checkpoints. The original miswired control remains available alongside the locked experiment; it is not included in these corrected tables. Individual seed, split, test count, ablations, power values and checkpoint hashes appear in mod31_all_checkpoints.csv. The experiment lock and aggregate JSON sources remain available in the branch.

Run ID (results SHA-256): 5479fb4dcad02da9dd76652518a6c7d6e3cee5028ce17900c3c302f3bf238070

Hard-control correction SHA-256: 4ad45b159fe386478f40ab6595df9bdbd390101090c7e151cbcf8adb9b5aba14

Pre-registration SHA-256: 8136da91290c5903e6cb03e22dd5e626c56fd6899da3955c2e523bd58a2ebd0e
