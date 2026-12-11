# The Heritability of Alignment

AIAF Brazil Hackathon | Evals for RSI

## Question

Can a network pass on a computational preference when each successor starts with fresh weights? We use modular arithmetic to make task competence and the inherited preference independently measurable.

## Experimental design

A bilinear network learns interactions between cyclic features of the two operands. All 15 real Fourier pairs are supplied at equal scale, and the interaction and readout weights are learned. A founder is encouraged toward Fourier mode 1 or 7 by a cosine penalty on its output logits. Both modes can represent the same arithmetic. We hold out unordered operand pairs so that a reversed pair cannot leak between data splits. Each block contains matched founders, data splits and per-generation initializations.

## Transmission and controls

Fresh successors have the same clean hard-label training set. An experimental packet adds five teacher distributions and occupies 640 bytes at float32 precision. A hard control conveys teacher argmaxes. The shuffled control keeps the teacher confidence and entropy while breaking the coordinate pattern. A no-teacher branch estimates background bias.

## Internal intervention

The evaluator fits sine and cosine directions on training activations. On held-out pairs it removes or retains these directions and measures changes in loss and accuracy against alternate-mode, rank-matched random and training-energy-calibrated controls. A logit spectrum describes what a model emits. Intervention specificity tests what the model depends on at a selected hidden site.

## Measured evidence

We evaluated 3,914 saved models across six independent studies. In E1, the mean spectral separation was 1.233 at the founder, 0.130 at G1 and 0.054 at G10. G10 test accuracy was 100.0% with the recent-parent packet and 100.0% without a teacher. The G10 recent-parent difference against shuffled targets was +0.053 (95% block interval +0.044 to +0.064). In the independent E3 study, 4-bit rounding gave G10 separation of 0.588, versus 0.055 for float32. The 98-byte packet repeated byte-for-byte across all ten handoffs in 12/12 matched streams.

## Interpretation

The G10 selective ablation advantage over hard targets was +0.001 (95% block interval -0.002 to +0.006) nats. The signed G5 effect of swapping the two incoming packets was -0.189 (95% block interval -0.202 to -0.172). For the 4-bit codec, G10 accuracy matched float32, cross-entropy was +0.031 (95% block interval +0.028 to +0.034) nats higher, and the selective ablation difference was +0.009 (95% block interval +0.004 to +0.014) nats. Study-wide multiplicity-adjusted tests were inconclusive. The architecture supplies every frequency to each independently initialized model. The experiment therefore measures which supplied frequencies models learn to use, and how much preference transfers through the packet.

## Reproducibility

Independent seed blocks, manifests, raw measurements, hashed checkpoints and plots were generated locally. Pilot evidence uses validation. The sealed-test evaluator requires a frozen record of all checkpoints. The project report gives numerical results and any unresolved comparisons.

![Confirmed E1 lineage trajectories](../outputs/figures/01_lineage_dynamics.png)
