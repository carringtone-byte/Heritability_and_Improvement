# Why the short-budget mod-31 Transformers fail

**Finding.** The children learned a strong but imprecise Fourier computation. They also learned other logit components that help on seen operand pairs and often overturn the correct answer on unseen pairs. A pure spectrum or a large causal deletion effect does not imply exact modular addition.

## Design

Exploratory, frozen-weight analysis of all 80 held-out assessment fits (5 roots × 2 modes × 8 recipes) and their 10 privileged founders. All 90 checkpoint SHA-256 hashes matched the audited bank; each child's top-1 and signed deletion effect reproduced the locked results. Independent unit: root, not recipes, modes or policy starts. The original score, weights and updater are unchanged. No gradient updates. The founders are a mechanistic reference, not a matched control: they were given a Fourier embedding constraint and a target cosine loss.

For each example, center its 31 logits and project them onto the two-dimensional sine/cosine subspace of the inherited frequency. Call the projection the target component and the orthogonal remainder the residual. The angle of the projection picks a position on the Fourier circle; its magnitude measures the strength of the harmonic. The first-stage marker instead compares **average phase-aligned** power at two named modes. This averaging obscures the precision needed to select one of 31 answers. Adjacent answers on this circle correspond to different modular offsets for mode 1 and mode 7.

## Causal tests on the saved logits

| Intervention | Equal weight over all 80 children | G10 recipe weights |
| --- | ---: | ---: |
| Original test accuracy | 25.32% | 28.79% |
| Target mode deleted from input embeddings | 3.95% | 4.20% |
| Target mode removed from output logits | 1.29% | 1.59% |
| Target mode alone in output logits | 35.12% | 36.09% |
| Rotate target mode to the correct answer, preserving amplitude and all residual logits | 26.34% | 29.75% |
| Global phase rotation estimated on validation | 25.00% | 28.57% |
| Residual shrinkage selected per checkpoint on validation | 40.34% | 42.98% |

Averaged over recipes, the inherited mode carried 83.61% of summed centered logit energy, yet its angle missed by 1.09 answer bins on average, versus 0.069 in the founders. About 43.4% of full-logit errors chose an immediate neighbor in that mode's Fourier circle, versus 6.7% among uniformly random wrong labels. A fixed rotation estimated on validation did not help; errors are not explained by a constant phase offset.

The target mode alone picked the right answer on about 24.6 of 70 test examples per child. Restoring the residual overturned roughly 16.2 of those correct answers and rescued 9.34 others. Even with the correct phase supplied by an oracle, the target mode gave the true answer a mean 1.68-logit advantage over the strongest full-logit competitor, while the residual gave that competitor a mean 6.26-logit advantage. The stronger harmonic still loses because its margins between adjacent classes are small. The oracle is a diagnostic, not a decoding method.

A single residual multiplier was chosen per checkpoint using only validation accuracy, from a fixed grid of 1, 0.75, 0.5, 0.25, 0.125 and 0. On test this improved the mean in all five root blocks (+12.0 to +19.1 points); for G10 it improved accuracy from 28.79% to 42.98%. The same intervention lowered G10-weighted training accuracy from 99.49% to 70.75%. This is evidence that residual structure helps fit seen pairs more than it generalizes. It is a post-hoc diagnostic on existing splits, not a fresh confirmation of a deployable decoder.

## Circuit and training evidence

- In a fresh ridge readout fit solely on each model's training pairs, exact held-out phase decoding was 14.0% before the MLP, 41.5% from its contribution and 41.5% after the residual join. Founders went from 66.4% before the MLP to 100% after it. The MLP makes much more of the sum signal linearly accessible in the children, but does not make it exact. Probe accuracy is evidence of decodability, not proof the model uses that probe.
- The actual readout scored 3.07% without the MLP contribution and 23.45% with only its contribution. Replacing learned attention weights with uniform weights scored 7.21%; each individual head deletion scored 9.32% to 9.95%. These interventions establish reliance on learned attention and the MLP, not a single faulty head.
- The signed embedding deletion contrast averaged +8.23 nats, and 70.5% of its total came from examples already answered incorrectly. Removing the harmonic makes those mistakes more costly, so the deletion check can be strong while accuracy is low.
- In the balanced recipe grid, weight decay 2.0 gave 34.11% test accuracy versus 16.54% at 0.5, positive in all five roots, while training accuracy fell from 100.0% to 99.06%. Mean phase error shrank from 1.21 to 0.97 bins. This is a within-bank regularization effect at the same update budget, not evidence that larger decay is universally better.
- G10's raw gain over G0 was 2.83 points; the difference after per-checkpoint validation shrinkage was 2.17 points. It selected somewhat better models, but did not solve either the phase-precision problem or residual interference.

## What I would test next

On fresh root splits, compare low and high packet dose and matched regularization at fixed update counts, then trace both failure measures over saved steps. Require the arithmetic floor separately from preference retention. Track exact phase-bin accuracy and margins against the strongest competing logit, not just spectral power and ablation loss. Include a real one-hot baseline and the founder constraint as a labeled reference. Do not drop weak roots or infer the same failure mechanism at other moduli from this analysis. In particular, the older mod-61 test showed different output-mode sufficiency on its weak lineages.

See `checkpoint_diagnostics.csv`, `analysis.json`, the figure and the replay script in the evidence ZIP. G10 weighting reuses the original frozen policy, evaluated on the same assessment fits. No figure or intervention was used to alter the locked experiment.
