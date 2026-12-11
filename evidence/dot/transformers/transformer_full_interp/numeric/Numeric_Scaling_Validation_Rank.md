# Scale audit: where is the answer ranked when top-1 collapses?

Recomputed original validation **in full** for all 63 arithmetic-only checkpoints (six moduli with three roots and three snapshot times, plus the separate mod-251 duration extension). No test inputs, no retraining. Train sample of up to 1,536 fixed rows per root. Training-sample strongest harmonic selected by centered, answer-aligned spectral coherence; no validation mode selection.

A seed-fixed permutation of validation labels preserves all model outputs and marginal label frequencies. Rank averages output ties. The circular cosine measures the geodesic proximity of the top-1 error in the train-selected harmonic, not correctness. True class top-k rate and normalized CE distinguish a partially learned ranking from a uniformly flat model.

| Mod / budget | Train top1 | Val top1 | Val top5 | Val top20 | Shuffled top20 | CE improvement over uniform | Circular proximity | Shuffled circular proximity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 / 6000 | 100.00% | 96.00% | 99.33% | 100.00% | 66.00% | 96.46% | 0.985 | 0.009 |
| 61 / 6000 | 100.00% | 100.00% | 100.00% | 100.00% | 35.27% | 99.95% | 1.000 | 0.020 |
| 127 / 6000 | 99.41% | 98.07% | 100.00% | 100.00% | 15.42% | 92.29% | 1.000 | -0.005 |
| 251 / 6000 | 72.87% | 69.99% | 99.74% | 100.00% | 8.41% | 82.19% | 0.998 | -0.004 |
| 251 / 12000 | 76.02% | 73.75% | 99.92% | 100.00% | 8.66% | 83.82% | 0.999 | 0.010 |
| 499 / 6000 | 2.86% | 2.48% | 11.64% | 40.35% | 3.82% | 27.10% | 0.347 | 0.002 |
| 997 / 6000 | 0.11% | 0.07% | 0.42% | 1.68% | 1.82% | -0.02% | -0.002 | 0.000 |

### Paired high-modulus deviations from shuffled labels

- Mod 251, top20: +0.9159 [+0.9134, +0.9181], roots +0.9134, +0.9162, +0.9181.
- Mod 251, ce: -33.8712 [-43.7514, -27.7791], roots -30.0831, -43.7514, -27.7791.
- Mod 251, phase_cos_native: +1.0018 [+0.9993, +1.0039], roots +1.0021, +0.9993, +1.0039.
- Mod 251, phase_cos_fft: +0.7911 [+0.6640, +0.8612], roots +0.8612, +0.8482, +0.6640.
- Mod 499, top20: +0.3653 [+0.2683, +0.4683], roots +0.2683, +0.3593, +0.4683.
- Mod 499, ce: -14.3632 [-14.8838, -13.5805], roots -13.5805, -14.6252, -14.8838.
- Mod 499, phase_cos_native: +0.3446 [+0.2893, +0.4359], roots +0.3088, +0.2893, +0.4359.
- Mod 499, phase_cos_fft: +0.4127 [+0.3863, +0.4351], roots +0.4166, +0.3863, +0.4351.
- Mod 997, top20: -0.0014 [-0.0027, +0.0000], roots -0.0014, +0.0000, -0.0027.
- Mod 997, ce: +0.0007 [+0.0000, +0.0011], roots +0.0011, +0.0000, +0.0010.
- Mod 997, phase_cos_native: -0.0021 [-0.0091, +0.0027], roots -0.0091, +0.0000, +0.0027.
- Mod 997, phase_cos_fft: +0.0005 [-0.0005, +0.0020], roots +0.0020, -0.0000, -0.0005.

With three seeds these root-bootstrap intervals describe this archive; they are not a universal scale law. Low top1 does not imply a memorization regime; inspect the training score and validation rank. A higher correct-label rank can occur with no usable causal inheritance.
