# When the preferred Fourier mode determines the arithmetic answer

In the sharpened soft readout, the preferred mode determined the top-1
arithmetic answer across all tested primes and operations in the exclusive and
partially redundant regimes. Deleting that mode sharply reduced accuracy.
Changing one operand in that mode redirected the prediction to the exact
counterfactual arithmetic answer. Applying the same intervention to the
strongest alternative mode preserved the original answer.

## Experiment

A six-mode readout learned positive routing weights by cross-entropy from
uniform initialization. Each Fourier channel received two phase-coded
operands. The public arithmetic rule supplied the phase composition. The
preferred channel always encoded the real operands. In the partially redundant
regime each other channel encoded the real operands with probability 25%.
In the exclusive regime all alternatives encoded independent decoys. The
redundant control supplied the real operands in all six modes.

Each attempt used 24 independent paired blocks, balanced across the six
preferred frequencies. Training used four development primes. The evaluator
scored addition, subtraction, and affine rules across six held-out primes,
with 1,296 block-by-task rows per attempt. The evaluator removed native
channels without renormalizing the survivors. It also shifted the same
operand by the same modular increment in each of the preferred and
alternative interventions. [Frozen original protocol](../studies/FOURIER_DETERMINACY_PROTOCOL.md)

## Results on fresh blocks after routing calibration

The first run qualified the exclusive and fully redundant conditions but
missed four thresholds under partial redundancy. Clean accuracy in that
condition was 90.23% and exact counterfactual response was 79.32%. The
follow-up used new blocks and a single global multiplier of 1.5 selected
using development blocks. It sharpened the learned weights while keeping
all channels active. [Frozen follow-up protocol](../studies/FOURIER_DETERMINACY_FOLLOWUP.md)

| Held-out measurement | Exclusive | 25% reliable alternatives | Fully redundant control |
|---|---:|---:|---:|
| Clean accuracy | 100% | 100% | 100% |
| Preferred mode alone | 100% | 100% | 100% |
| Accuracy after preferred deletion | 2.77% | 13.66% | 100% |
| Accuracy after strongest alternative deletion | 100% | 100% | 100% |
| Exact counterfactual answer after preferred phase shift | 100% | 100% | 5.02% |
| Original answer after strongest alternative phase shift | 100% | 100% | 21.53% |
| Clean accuracy with untrained uniform weights | 7.12% | 24.27% | 100% |

Preferred deletion caused a 97.23-percentage-point drop in the exclusive
regime and an 86.34-point drop under partial redundancy (simultaneous
95% interval 86.03–86.65 points). The 2.77% exclusive accuracy is the exact
mean of the per-modulus chance rates under the crossed design. Every
decoy context contains every true answer exactly once.

## Mathematical audit and scope

All 15 frozen empirical criteria passed in the follow-up. The overall frozen
decision remained a failure because one model missed the conservative
certificate by 0.000196 in normalized score. That certificate allows all
other channels to exert their maximum possible opposition even when those
maxima cannot occur against the same competing answer.

A separate, post hoc exhaustive audit evaluated every discrete rival answer.
For each rival it maximized the opposition independently over each alternative
phase and reconstructed a witness attaining the minimum. All 288 trained
model-by-modulus certificates were positive. The smallest exact normalized
margin was 0.000470690 (0.01130 in actual logit units). Thus, for these
trained readouts, no combination of alternative phases can overturn a valid
preferred phase anywhere in the six registered residue fields. This audit
leaves the original frozen decisions in place.

The public phase computation and privileged input reliability are experimental
design choices. The causal conclusion applies to this learned readout. The
experiment did not test spontaneous circuit formation or transmission through
recursive handoffs.

## Reproduce

```powershell
py -3.10 -m studies.fourier_determinacy tmp/rsi/fourier-determinacy-reproduction-01
py -3.10 -m studies.fourier_determinacy_followup tmp/rsi/fourier-determinacy-reproduction-02
py -3.10 -m studies.audit_fourier_determinacy tmp/rsi/fourier-determinacy-reproduction-02
```

The recorded run bundles at `tmp/rsi/fourier-determinacy-01` and
`tmp/rsi/fourier-determinacy-02` preserve the freezes, training loss
trajectories, learned weights, scoring rows, and decisions. The second bundle
also preserves the calibration trials and all exact certificate witnesses in
`exact-phase-audit.json`.
