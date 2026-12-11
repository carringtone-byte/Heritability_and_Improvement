# Fourier preference inheritance under recursive optimization

Frozen decision **established in structured readout**.

The independent cohort used 30 paired seed blocks, two meta-update step multipliers, and two evaluation banks spanning six held-out moduli. It saved 43,200 scoring rows. All founders are included.

The solver uses the public rule to construct six redundant arithmetic circuits. The teacher and updater are Transformers. The claim concerns inheritance of learned selection among these circuits. The earlier campaign did not establish the effect in its end-to-end Transformers. The two step sizes share G0 teaching policies and use separately bootstrapped G0 updaters from matched initializations.

## Frozen outcomes

| Step multiplier | Bank | Outcome | Estimate | Simultaneous 95% interval | Margin | Verdict |
|---|---|---|---:|---:|---:|---|
| 0.25 | primary | accuracy | 1.0000 | [1.0000, 1.0000] | 0.90 | Pass |
| 0.25 | primary | causal | 0.3112 | [0.2680, 0.3544] | 0.04 | Pass |
| 0.25 | primary | skill | 0.8399 | [0.8291, 0.8506] | 0.50 | Pass |
| 0.25 | primary | spectral | 0.5894 | [0.5569, 0.6218] | 0.10 | Pass |
| 0.25 | replication | accuracy | 1.0000 | [1.0000, 1.0000] | 0.90 | Pass |
| 0.25 | replication | causal | 0.3112 | [0.2680, 0.3544] | 0.04 | Pass |
| 0.25 | replication | skill | 0.8399 | [0.8291, 0.8506] | 0.50 | Pass |
| 0.25 | replication | spectral | 0.5894 | [0.5569, 0.6218] | 0.10 | Pass |
| 0.125 | primary | accuracy | 1.0000 | [1.0000, 1.0000] | 0.90 | Pass |
| 0.125 | primary | causal | 0.5016 | [0.4588, 0.5443] | 0.04 | Pass |
| 0.125 | primary | skill | 0.7889 | [0.7769, 0.8010] | 0.50 | Pass |
| 0.125 | primary | spectral | 0.7136 | [0.6951, 0.7322] | 0.10 | Pass |
| 0.125 | replication | accuracy | 1.0000 | [1.0000, 1.0000] | 0.90 | Pass |
| 0.125 | replication | causal | 0.5016 | [0.4588, 0.5443] | 0.04 | Pass |
| 0.125 | replication | skill | 0.7889 | [0.7769, 0.8010] | 0.50 | Pass |
| 0.125 | replication | spectral | 0.7136 | [0.6951, 0.7322] | 0.10 | Pass |

The selectivity outcomes are paired G6 full minus parent-blind contrasts. The accuracy and normalized NLL skill outcomes are for G6 in the full arm.

| Step multiplier and bank | Qualifying founder fraction |
|---|---:|
| 0.25, primary | 100.0% |
| 0.25, replication | 100.0% |
| 0.125, primary | 100.0% |
| 0.125, replication | 100.0% |

## Mechanistic diagnostics

![G0–G6 trajectories for paired Fourier power and channel deletion loss](figures/07_RSI_FOURIER_HERITABILITY.png)

The figure uses the primary bank. Shading shows descriptive 95% seed-block bootstrap intervals for the full arm.

The tables use the 0.25 multiplier and primary bank. The intervention estimates are exploratory. Teaching evaluations used identical support and fresh zero-amplitude students within each comparison.

| Arm | Generation | Fourier power selectivity | Selective deletion loss (nats) | Skill |
|---|---:|---:|---:|---:|
| full | 0 | 0.7855 | 0.6866 | 0.7170 |
| full | 6 | 0.5894 | 0.3112 | 0.8399 |
| frozen updater | 0 | 0.7855 | 0.6866 | 0.7170 |
| frozen updater | 6 | 0.6137 | 0.3401 | 0.8329 |
| frozen policy | 0 | 0.7855 | 0.6866 | 0.7170 |
| frozen policy | 6 | 0.7855 | 0.6866 | 0.7170 |
| parent blind | 0 | 0.7855 | 0.6866 | 0.7170 |
| parent blind | 6 | 0.0000 | 0.0000 | 0.7479 |

| G6 gain-vector intervention | Spectral change | Deletion-loss change (nats) |
|---|---:|---:|
| graft gain | -0.8007 [-0.9159, -0.6893] | -0.4333 [-0.4957, -0.3694] |
| zero gain | -0.4669 [-0.5075, -0.4259] | -0.2513 [-0.2795, -0.2217] |

| G6 full compared with | Spectral difference | Deletion-loss difference (nats) |
|---|---:|---:|
| G0 full | -0.1961 [-0.2230, -0.1712] | -0.3754 [-0.4192, -0.3333] |
| frozen updater | -0.0244 [-0.0293, -0.0202] | -0.0289 [-0.0323, -0.0257] |
| frozen policy | -0.1961 [-0.2230, -0.1712] | -0.3754 [-0.4192, -0.3333] |
| parent blind | +0.5894 [+0.5623, +0.6154] | +0.3112 [+0.2767, +0.3470] |

## Provenance and limits

The audit verified 180 training artifacts and replayed 2,880 lineage transitions. Policy and updater weights each changed in all 720 full-arm handoffs. Frozen roles stayed fixed.
The independent evaluator replay recomputed 480 scoring rows, measuring the Fourier power share directly from logits.

The training and evaluator ledgers measured 607.2 and 1241.9 charged wall seconds and estimated 6.31e+10 and 1.45e+11 FLOPs. Training took 703.7 elapsed seconds including orchestration. Estimated FLOPs depend on the operation model. The evaluator uses keys stored outside the training bundle on the same machine.

The higher-step development condition showed substantial decay. The closed two-day archive remains intact, with near-chance original solvers and weak founder qualification. The restricted readout and update regime limit generalization. Retention under a frozen updater provides no evidence of improving updaters. The strong RSI criteria require a different test.

The two banks use different instances of the same phase-equivariant arithmetic family. Estimates agree to the displayed precision because changing the examples largely rotates the logits while preserving their answer-relative shape. The banks verify fresh data handling within this family and share the same trained lineages, so they do not add independent seed blocks.

## Evidence

- [Frozen protocol](../rsi/HERITABILITY_PROTOCOL.md)
- The local study bundle at tmp/rsi/heritability-v2-confirm01/ contains both closures, the decision, the independent audit, the raw rows and detailed descriptive summaries.
