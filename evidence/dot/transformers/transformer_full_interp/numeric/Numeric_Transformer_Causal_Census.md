# Numeric Transformer causal census

1,288 checkpoint files across 18 archived run directories, 1,184 independently matched to a previously recorded checkpoint hash; SHA-256 recorded for every analyzed file. All interventions are frozen-weight, original validation only. For larger runs one fixed seed-keyed sample of up to 1,024 validation pairs is used, paired across that root’s checkpoints and conditions. No retraining or held-out rescoring.

## Questions and interventions

1. **Does attention calculate the sum or route representations for the MLP?** Decompose the actual output exactly into tied-readout attention-residual and MLP terms, then freeze each head to symmetric training-mean slot weights (readout slot retains its mean). With fixed gates the pre-MLP logits are exactly additive across operands; the nonlinear MLP can still combine them. Uniform attention is a separate, stronger perturbation. Comparing native and frozen does not estimate a local attribution: freezing moves the MLP off its native input distribution.
2. **Are heads individually useful or a causal coalition?** Exhaust all 16 head masks; decompose native-minus-no-head output utility and aligned real Fourier coefficient by exact Möbius/Shapley. Report strongest one/two-head performance descriptively (selected on validation), and the share of absolute phase interaction mass above order one. Mask interactions are not unique natural attributions and accuracy interactions can arise at argmax even with additive logits.
3. **Is a measured Fourier mode carried by content or routing?** On one operand only, shift the target embedding plane by ±one phase bin before the K or the V projection, or both. Use the same edit on the strongest alternative selected using a 1,536-row-max training sample after subtracting fixed output biases. Score exact modular-change predictions on every row plus the originally correct subset. Lexicographic ordering of operands is kept across all arms; one operand means first in the stored unordered representation. A failed redirection does not imply no causal necessity.
4. **Do changes to the teacher, blend or updater change circuit dependence?** Reuse the original E2 matched 2×2×2 teacher-source cells, E3 complete paired intervention blocks, and E5 frozen controller policy weights over independent recipe replicas. E5 is a weighted comparison of fixed models, not a probe of updater internals.
5. **When does circuit competence emerge as modulus grows?** Apply the same operations to audited fixed-budget calibration snapshots at six scales plus two mod-251 budgets; separate failure to learn arithmetic from measured dependence in runs that did learn. No scaling exponent inferred from censored runs.

## Packet G10: matched validation comparison

| Arm | Native | Pre-MLP only | MLP only | Mean route | Uniform route | Target readout alone | Target K / V / both | Rival both | Oracle best one / two / three heads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early_live | 98.0% | 7.7% | 98.0% | 67.4% | 45.2% | 2.9% | 0.0% / 0.0% / 0.0% | 0.2% | 11.3% / 26.8% / 59.7% |
| continuous_live | 87.8% | 4.5% | 87.5% | 50.6% | 39.3% | 16.5% | 0.2% / 0.3% / 0.2% | 0.7% | 9.7% / 24.1% / 51.3% |
| early_replay | 90.3% | 7.4% | 90.0% | 54.1% | 44.3% | 18.4% | 0.5% / 0.7% / 0.5% | 1.9% | 11.2% / 29.1% / 57.0% |
| early_shuffle | 89.7% | 7.1% | 89.3% | 68.1% | 48.1% | 4.2% | 0.4% / 0.4% / 0.4% | 0.5% | 10.3% / 35.7% / 63.2% |

Differences use independent root blocks (mode and replicate rows within blocks are pooled). Percentile bootstrap intervals are descriptive, especially for two- and three-root comparisons. Selection of the best head mask and post hoc contrasts are exploratory.

- **p31 early full minus frozen:** +30.6 pp [+21.0 pp, +40.0 pp] (5 roots).
- **p31 continuous frozen minus uniform:** +11.3 pp [+5.1 pp, +17.5 pp] (5 roots).
- **p31 early rival minus target shift:** +0.2 pp [+0.0 pp, +0.7 pp] (5 roots).
- **p31 early full minus mlp:** +0.0 pp [+0.0 pp, +0.0 pp] (5 roots).
- **p31 continuous full minus pre:** +83.3 pp [+73.2 pp, +91.2 pp] (5 roots).
- **p31 early replay minus live target only:** +15.5 pp [+8.0 pp, +24.1 pp] (5 roots).
- **p31 replay minus early route reliance:** +5.7 pp [-6.8 pp, +17.7 pp] (5 roots).
- **e2 recent teacher acc:** +19.6 pp [+15.8 pp, +25.1 pp] (4 roots).
- **e2 recent teacher target readout:** -23.8 pp [-27.5 pp, -20.1 pp] (4 roots).
- **e2 recent teacher shift:** -11.7 pp [-16.0 pp, -7.3 pp] (4 roots).
- **e2 recent teacher routing:** +12.4 pp [+8.6 pp, +16.3 pp] (4 roots).
- **e3 live70 minus live100 acc:** +8.5 pp [+2.0 pp, +15.0 pp] (2 roots).
- **e3 live70 minus live100 target only:** +3.5 pp [-1.0 pp, +8.0 pp] (2 roots).
- **p31 timing early minus late acc:** +33.0 pp [+12.2 pp, +57.4 pp] (5 roots).
- **p31 timing early minus late target only:** +19.1 pp [+9.6 pp, +28.0 pp] (5 roots).
- **p31 timing early minus late routing:** -4.3 pp [-16.2 pp, +9.7 pp] (5 roots).

## Prior E1 branches, earlier dose and timing

| Archive / stage | Arm | Fits | Native | Frozen route | MLP only | Target alone | V / KV redirection |
|---|---|---:|---:|---:|---:|---:|---:|
| e1_locked / 10 | replay | 10 | 95.6% | 55.0% | 94.6% | 29.4% | 0.3% / 0.3% |
| e1_locked / 10 | shuffle | 10 | 88.6% | 48.2% | 86.8% | 9.0% | 0.2% / 0.2% |
| e1_locked / 10 | soft | 10 | 92.8% | 47.8% | 92.6% | 25.6% | 0.6% / 0.8% |
| e1_mod31_hard_correction / 10 | hard | 5 | 99.2% | 60.4% | 99.2% | 38.4% | 0.0% / 0.2% |
| e1_scale_p61_confirm / 10 | hard | 3 | 98.6% | 40.6% | 98.8% | 16.8% | 0.3% / 0.3% |
| e1_scale_p61_confirm / 10 | replay | 6 | 94.6% | 23.3% | 93.9% | 9.0% | 17.0% / 21.8% |
| e1_scale_p61_confirm / 10 | shuffle | 6 | 97.7% | 43.1% | 98.1% | 1.9% | 0.1% / 0.1% |
| e1_scale_p61_confirm / 10 | soft | 6 | 91.4% | 28.5% | 86.7% | 11.2% | 20.2% / 30.1% |
| e1_scale_p127_dev_half_indep / 1 | hard | 2 | 97.2% | 27.7% | 88.4% | 2.0% | 0.0% / 0.0% |
| e1_scale_p127_dev_half_indep / 1 | replay | 4 | 90.2% | 9.2% | 69.1% | 8.4% | 30.0% / 47.2% |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 4 | 98.8% | 22.5% | 98.7% | 0.7% | 0.0% / 0.0% |
| e1_scale_p127_dev_half_indep / 1 | soft | 4 | 90.2% | 9.2% | 69.1% | 8.4% | 30.0% / 47.2% |
| e1_scale_p127_dev_split_wd / 1 | hard | 2 | 99.8% | 28.2% | 97.2% | 3.4% | 0.0% / 0.0% |
| e1_scale_p127_dev_split_wd / 1 | replay | 4 | 84.1% | 9.9% | 66.3% | 7.1% | 37.9% / 55.6% |
| e1_scale_p127_dev_split_wd / 1 | shuffle | 4 | 96.2% | 21.4% | 88.6% | 1.3% | 0.0% / 0.0% |
| e1_scale_p127_dev_split_wd / 1 | soft | 4 | 84.1% | 9.9% | 66.3% | 7.1% | 37.9% / 55.6% |
| p31_dose_duration / 9000 | heavy | 10 | 38.1% | 17.0% | 36.2% | 25.4% | 13.0% / 14.2% |
| p31_dose_duration / 9000 | light | 10 | 81.2% | 42.5% | 81.4% | 23.0% | 2.5% / 2.6% |
| p31_dose_duration / 9000 | none | 5 | 98.6% | 61.2% | 98.8% | 35.7% | 0.1% / 0.3% |
| p31_packet_timing / 9000 | continuous | 10 | 95.9% | 56.2% | 96.5% | 29.9% | 0.1% / 0.1% |
| p31_packet_timing / 9000 | early | 10 | 97.0% | 64.8% | 97.1% | 29.1% | 0.7% / 0.7% |
| p31_packet_timing / 9000 | late | 10 | 63.9% | 27.4% | 64.2% | 10.0% | 3.9% / 4.1% |
| p31_packet_timing / 9000 | late_shuffle | 10 | 56.5% | 28.4% | 55.8% | 5.1% | 4.2% / 4.3% |
| p31_packet_timing / 9000 | none | 5 | 63.8% | 36.5% | 63.5% | 31.6% | 7.7% / 7.1% |

## E5: where do controller gains come from?

Expected outcomes under originally locked policy distributions, evaluated on replica-1 validation, not on the probe replica or the outer test. Roots, not contextual episodes, determine the uncertainty.

| Policy | Arithmetic | Fixed route | Target readout alone | Target joint K/V | Routing dependence |
|---|---:|---:|---:|---:|---:|
| start | 25.0% | 10.2% | 33.1% | 21.5% | 14.9% |
| frozen_g0 | 25.6% | 10.4% | 33.4% | 21.5% | 15.2% |
| learned_g10 | 28.6% | 11.4% | 34.4% | 20.9% | 17.2% |
| shuffled_g10 | 25.8% | 10.5% | 33.6% | 21.3% | 15.3% |

Learned G10 minus frozen G0: accuracy +2.9 pp [+1.0 pp, +5.3 pp]; frozen +1.0 pp [-0.1 pp, +2.6 pp]; target_only +1.0 pp [-0.1 pp, +3.0 pp]; K -0.1 pp [-1.5 pp, +1.5 pp]; V -0.7 pp [-2.2 pp, +0.8 pp]; KV -0.6 pp [-2.1 pp, +1.2 pp]; routing_dependence +2.0 pp [+0.8 pp, +3.1 pp].

## Scaling: stage-6000 fixed budget and mod-251 extension

| Mod | Steps | Validation sample / seed | Accuracy | MLP only | Mean route | Uniform route | Utility above chance (fraction of uniform CE) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 6000 | 50 | 96.0% | 96.0% | 65.3% | 45.3% | 96.5% |
| 61 | 6000 | 189 | 100.0% | 100.0% | 54.0% | 34.6% | 99.9% |
| 127 | 6000 | 813 | 98.1% | 91.3% | 23.6% | 5.9% | 92.3% |
| 251 | 6000 | 1024 | 69.0% | 64.1% | 7.5% | 1.2% | 82.1% |
| 251 | 12000 | 1024 | 73.3% | 64.9% | 6.8% | 0.7% | 83.7% |
| 499 | 6000 | 1024 | 2.8% | 1.2% | 0.5% | 0.2% | 26.9% |
| 997 | 6000 | 1024 | 0.0% | 0.0% | 0.0% | 0.0% | -0.0% |

## Interpretation limits

- Accuracy of a single harmonic is stricter than its spectral power and sensitive to small phase errors at large modulus. Key/value redirection is an even stronger sufficiency test than deletion. Failure to redirect does not rule out a distributed dependence.
- Train-mean routing retains a constant role-specific gate, not all learned routing. The projection controls used in the sentence models are absent from this numeric analysis; the two architectures are not statistically pooled.
- G1 replay and early-live are byte-identical fit aliases in the archive; roots, not path or mode count, support inference. All compatible G10 packet cells are shown. Hard control after G1 comes exclusively from the corrected run; mislabeled originals are excluded.
- Non-G10 calibration analyses do not show causal inheritance. The procedure uses frozen artifacts rather than new randomizations; many comparisons are exploratory and no multiplicity-adjusted significance claim is made.

## Artifacts

- Raw JSONL has all 16 coalition scores, Möbius coefficients and Shapley values; signed complex phase statistics and both directional rotation tests; paths, digests and sample counts.
- CSV gives model-level numerical summaries. JSON gives paired contrasts and individual root estimates. Figure shows intervention trajectories and scaling.
