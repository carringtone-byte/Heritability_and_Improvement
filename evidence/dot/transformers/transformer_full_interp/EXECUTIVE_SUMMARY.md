# Transformer mechanistic audit

## Executive summary

### A one-time phase edit changed what later generations treated as the answer

We rotated the engineered decoder's G10 parent packet by one Fourier bin. Only **0.0%** of the resulting G10 validation predictions were correct arithmetic; **99.6%** matched the specific shifted answer. With new weights, correct hard labels, and no renewed phase edit, the shifted rule still won **99.2% at G11** and **97.5% at G12**. Estimating the phase error on training examples and rotating only the G12 readout harmonic back restored **95.7%** true arithmetic on validation; shifting by the same magnitude in the opposite direction gave **0.0%**. This distinguishes a working but miscalibrated calculator from a broken one. It is conditional on an engineered channel; the phase template is heavily weighted and the correct-label signal is not the only objective.

### A clean packet does not certify causal determinacy

At G10 the packet-only decoder put **99.3%** of outgoing coherent packet power in the intended mode, yet a lexical phase edit redirected its answer only **8.8%** of the time (versus **98.0%** for transport). Deletion still dropped packet-only arithmetic from **51.1% to 12.3%**, so the mode mattered without determining the answer in the tested way. The transport circuit added and cancelled independent operand-phase shifts in the way modular addition predicts. Its readout phase tracked all sampled continuous paths at native embedding radii, but reciprocal radius changes broke it even with the product of radii fixed. It is not simply a pure complex multiplier.

### What the parent actually supplies is small

At the G10 handoff, a phase-centered analytic cosine with the same frequency and amplitude scored **98.2%**, versus **96.2%** for the exact live-packet replay; the experiment does not show a need for richer parent-specific content. The normalization in the transport codec deliberately reduces the parent to frequency and phase. The original frozen circuit lost accuracy when its square branch was removed, but after fresh matched optimization a ReLU-only model reached **96.1%**. Flat operand-only attention retraining reached **75.7%**. The exact implementation can change without losing the preferred answer rule, and acute lesion dependence is not the same as architectural necessity.

### Numeric Transformers: competence, inheritance and scale diverge

A matched recent-teacher swap improved validation arithmetic **19.6 points** while reducing target-only accuracy **23.8 points**. At mod 499, rotating four training-selected Fourier components in one operand moved the predicted shifted answer into the top 20 **28.1%** of the time, versus **2.0%** for the same-norm reverse rotation. Mod 997 showed no comparable effect at the tested budget. Low top-1 accuracy can therefore hide partial arithmetic, but it does not imply partial arithmetic at every scale.

## What is new in this experiment

Fourier modular addition and multiple implementable algorithm families are established results ([Nanda et al.](https://arxiv.org/abs/2301.05217), [Zhong et al.](https://arxiv.org/abs/2306.17844)). Phase coupling during the training of a single model is also studied in [He et al.](https://arxiv.org/abs/2602.16849). The differentiating result here is a controlled intervention across fresh generations: introduce a phase error at one parent-to-child handoff, trace it through later handoffs and a functioning decoder, then reverse it by editing just the candidate mode. The longitudinal packet/embedding/readout dissociation and the matched analytic substitute are separate tests of signal observability and causal use. This is a scoped novelty argument, not a systematic literature review or a first-ever claim.
**Scope.** 410 archived decoder checkpoints, 1,288 numeric checkpoints across 18 archives, and 140 fresh matched decoder fork checkpoints. All new assays are exploratory and use training or validation only; the original held-out tests and weights are untouched. Results do not establish autonomous RSI, broad linguistic understanding, or a literature-priority claim. Independent paired units are roots, not templates, modes, or perturbations. All original and fork weights remain saved in the project; the evidence archive contains measurements, code and provenance rather than weights.
