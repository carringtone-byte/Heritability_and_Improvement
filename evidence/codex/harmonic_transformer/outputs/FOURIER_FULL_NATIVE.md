# Full scaling experiment with native-modulus feedback

Completed 216 recursive-training cells and 144 raw-token Transformer fits across six paired seed blocks. The recursive cells used native p-way feedback at every modulus. The fresh arithmetic learner fitted the composition map from supervised examples at each generation. The separate token model learned modular addition from integer inputs with no phase code.

![Native scaling and raw-token baseline](figures/13_FOURIER_NATIVE_SCALING.png)

## Preservation, student improvement, and causal determination

Each row averages the data and controller-width cells. Accuracy is measured with partially reliable alternative phases. The learned-phase certificate bounds top-1 error even if every competing phase is chosen adversarially, using the measured phase error in the preferred channel.

| Modulus | G0 → G10 arithmetic | G10 route retained | G10 phase following | G10 after deletion | G10 competing shift unchanged | G10 learned-phase certificate |
|---:|---:|---:|---:|---:|---:|---:|
| 31 | 100.00% → 100.00% | 100.00% | 100.00% | 16.69% | 100.00% | 100.00% |
| 61 | 91.69% → 100.00% | 100.00% | 100.00% | 10.07% | 100.00% | 100.00% |
| 127 | 74.26% → 100.00% | 100.00% | 100.00% | 4.81% | 100.00% | 100.00% |
| 251 | 61.39% → 100.00% | 100.00% | 100.00% | 2.67% | 100.00% | 100.00% |
| 499 | 53.84% → 100.00% | 100.00% | 100.00% | 1.28% | 100.00% | 100.00% |
| 997 | 46.94% → 100.00% | 100.00% | 100.00% | 0.98% | 100.00% | 100.00% |

| Modulus | G10 exact valid-phase certificate: full | frozen updater | arithmetic only |
|---:|---:|---:|---:|
| 31 | 100.00% | 100.00% | 0.00% |
| 61 | 100.00% | 100.00% | 0.00% |
| 127 | 100.00% | 100.00% | 0.00% |
| 251 | 100.00% | 100.00% | 0.00% |
| 499 | 100.00% | 100.00% | 0.00% |
| 997 | 100.00% | 100.00% | 0.00% |

## Scaling estimates

Log-log fits treat modulus, actual distinct training examples, optimizer steps and width as separate predictors where applicable. Intervals resample the paired seed blocks. The phase slope uses pre-saturation checkpoints from a verified replay of the first 16 updates. The power fits summarize this finite grid and are not extrapolations.

The learned composition matrices match the post hoc analytic complex product with maximum absolute coefficient error 6.76e-15 at 128 updates. The analytic matrix is used here as a diagnostic. The forward model received random initial coefficients and learned from examples. Fitting the 2- and 4-step points and predicting the 8-step point gives mean absolute log-error 1.94 for a power fit and 0.40 for exponential decay.

| Outcome | Predictor | Exponent | 95% seed-block interval | Leave-one-prime-out range |
|---|---|---:|---:|---:|
| early phase RMSE | p | -0.098 | [-0.147, -0.027] | [-0.178, -0.018] |
| early phase RMSE | n_actual | -0.606 | [-0.643, -0.571] | [-0.636, -0.582] |
| early phase RMSE | phase_step | -5.308 | [-5.356, -5.248] | [-5.418, -5.260] |
| native compute | p | +0.439 | [+0.439, +0.439] | [+0.374, +0.501] |
| native compute | n_actual | -0.009 | [-0.009, -0.009] | [-0.011, -0.000] |
| native compute | width | +1.573 | [+1.573, +1.573] | [+1.395, +1.768] |
| token normalized NLL | p | +0.084 | [+0.071, +0.096] | [+0.056, +0.120] |
| token normalized NLL | n_actual | -0.111 | [-0.125, -0.100] | [-0.137, -0.060] |
| token normalized NLL | width | +0.015 | [-0.024, +0.045] | [+0.004, +0.037] |
| token normalized NLL | step | +0.083 | [+0.072, +0.094] | [+0.073, +0.106] |

| Modulus | Raw-token training accuracy | Raw-token held-out accuracy | Uniform guessing |
|---:|---:|---:|---:|
| 31 | 98.62% | 56.19% | 3.23% |
| 61 | 89.18% | 33.98% | 1.64% |
| 127 | 69.39% | 5.69% | 0.79% |
| 251 | 72.95% | 1.78% | 0.40% |
| 499 | 80.28% | 0.63% | 0.20% |
| 997 | 88.41% | 0.23% | 0.10% |

The raw-token experiment has no public Fourier coordinates and uses addition only. It establishes what this model and budget achieve on held-out pairs. It does not define a transplantable harmonic route or an exact determinacy certificate. Training accuracy remained high at 997 while held-out accuracy was near chance. The positive held-out NLL slope over updates is consistent with a generalization gap in this regime. This observation applies to the tested schedules.

## Updater improvement on identical fresh teachers

| Modulus | Untrained | G0 updater | G10 updater | G10 minus G0, 95% interval |
|---:|---:|---:|---:|---:|
| 31 | +0.243 | +3.919 | +3.931 | +0.012 [-0.000, +0.037] |
| 61 | +0.174 | +4.042 | +3.454 | -0.588 [-1.762, +0.010] |
| 127 | +0.230 | +3.961 | +2.707 | -1.254 [-2.850, +0.023] |
| 251 | +0.230 | +3.961 | +2.679 | -1.283 [-2.731, +0.023] |
| 499 | +0.230 | +3.961 | +2.680 | -1.281 [-2.729, +0.023] |
| 997 | +0.230 | +3.961 | +2.681 | -1.280 [-2.850, +0.023] |

The fresh-start assay holds the independently taught recipient, observed packet, and two native update steps fixed. This is distinct from arithmetic gains in the lineage.

The ledger-backed training ran for 589.1 seconds for the recursive cells and 818.4 seconds for the token baseline. The audit replayed 6,480 recorded fresh-student route updates. Checkpoints and ledgers were hash-verified before reporting.

[Frozen protocol](../studies/FOURIER_FULL_NATIVE.md)
