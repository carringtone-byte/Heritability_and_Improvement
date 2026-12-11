# The Heritability of Alignment

AIAF Brazil Hackathon · Evals for RSI

## Question

Can a network pass on a computational preference when each successor starts with fresh weights? We use modular arithmetic to make task competence and the inherited preference independently measurable.

## Experimental design

A harmonic Transformer combines cyclic operand tokens using learned scaled dot-product attention and a grouped residual feed-forward layer. All 15 real Fourier pairs are supplied at equal scale. A founder is encouraged toward Fourier mode 1 or 7 by a cosine penalty on its output logits. Both modes can represent the same arithmetic. We hold out unordered operand pairs so that a reversed pair cannot leak between data splits. Each block contains matched founders, data splits and per-generation initializations.

## Transmission and controls

Fresh successors have the same clean hard-label training set. An experimental packet adds five teacher distributions and occupies 640 bytes at float32 precision. A hard control conveys teacher argmaxes. The shuffled control keeps the teacher confidence and entropy while breaking the coordinate pattern. A no-teacher branch estimates background bias.

## Internal intervention

The evaluator fits sine and cosine directions on training activations. On held-out pairs it removes or retains these directions and measures changes in loss and accuracy against alternate-mode, rank-matched random and training-energy-calibrated controls. A logit spectrum describes what a model emits. Intervention specificity tests what the model depends on at a selected hidden site.

## Measured evidence

G1 recent-parent versus hard-target spectral separation was +1.0530 (95% block interval +0.9828 to +1.1041; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target spectral separation was +0.6018 (95% block interval +0.5348 to +0.6804; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus shuffled-target spectral separation was +0.6086 (95% block interval +0.5349 to +0.6903; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target selective ablation contrast (nats) was +0.0102 (95% block interval +0.0078 to +0.0126; n=8; Holm-adjusted p=0.2344).

## Interpretation

G1 recent-parent versus hard-target spectral separation was +1.0530 (95% block interval +0.9828 to +1.1041; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target spectral separation was +0.6018 (95% block interval +0.5348 to +0.6804; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus shuffled-target spectral separation was +0.6086 (95% block interval +0.5349 to +0.6903; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target selective ablation contrast (nats) was +0.0102 (95% block interval +0.0078 to +0.0126; n=8; Holm-adjusted p=0.2344). The Fourier preference is a toy proxy for a computational commitment. The design only supports claims about the measured arithmetic networks and the tested handoff channel.

## Reproducibility

Independent seed blocks, manifests, raw measurements, hashed checkpoints and plots were generated locally. Pilot evidence uses validation. The sealed-test evaluator requires a frozen record of all checkpoints. The project report gives numerical results and any unresolved comparisons.

![Measured E1 curves](../outputs/figures/01_lineage_dynamics.png)
