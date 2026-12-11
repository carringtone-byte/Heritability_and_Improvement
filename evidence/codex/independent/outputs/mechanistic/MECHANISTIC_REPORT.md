# Mechanistic atlas of the arithmetic lineages

This is an exploratory extension of the frozen experiment. The [checkpoint index](CHECKPOINT_INDEX.csv) covers **4,642 distinct files**, including **4,222 finals and 420 landmarks**. There are 4,442 bilinear checkpoints and 200 transformer checkpoints. Each file was checked against the closed run manifest. We ran all 961 ordered input pairs per checkpoint and separated the complete-grid algebra diagnostics from causal scores on the original sealed test or pilot validation partition. File-level coverage is exhaustive. The search over mechanistic hypotheses is finite and specified below.

## Main findings

- Exact phase patching shifts the arithmetic result mainly through coordinated changes across channels. A single preferred native channel carries much less of that causal control by G10.
- In matched G10 replays, shuffling Q4 changed the average signed spectrum from +0.294 to +0.002. Remapping the answer-relative phase changed it to -0.293. The mean preferred-minus-alternate native ablation contrast changed from +0.018 to -0.017 nats under phase remapping.
- In the relative phase frame, moving the Q4 learned readout or its direction changes G10 spectral preference far more than moving the bilinear gain alone. Explicit re-teaching also works largely through readout, with a larger contribution from amplitude in its grafts.

## What computation is present?

**The common operand prior does not determine how the readout uses it.** The bilinear path decomposition gives one logit contribution for each of the 15 native frequency channels. Summing those paths and the readout bias reconstructed the logits to maximum absolute error 3.8e-06. Conditioning each path on the sum and difference recovers its two algebraic branches on the complete grid, with maximum residual 6.8e-07. The relevant test is how the learned projection and readout weight those branches.

**The task survives the preference's attenuation.** In E1, shifted all-channel sum patching produced the shifted label on 100.0% of G10 held-out inputs on average. The same intervention on just the founder's designated channel produced that label on 0.0% on average. Correct-operation branch energy accounted for 99.3% of measured branch energy. The stricter 3-D Fourier statistic placed 83.7% of full-grid centered logit energy on input/output frequencies consistent with the task. These fractions measure different properties. The first includes correct-input branches whose logits mix output frequencies.

**The early transformers are a distinct regime.** Among the 140 transformer finals, mean validation accuracy was 14.8%, and mean training accuracy was 87.3%. The highest validation accuracy was 100.0% (pilot_recovery, b1/g00/grid0/f7). The lowest was 0.0% (pilot, b0/g00/grid0/f0). All four sites are tabulated separately. Transformer subspaces are fitted using training activations and operand nuisance controls, so their interventions test a fitted association. The exact bilinear decomposition applies to the structurally separable architecture.

## How is the computation distributed?

| E1 test quantity | Founder | First child | G10 recent parent |
|---|---:|---:|---:|
| Preferred-channel ablation loss increase (nats) | 0.2626 | 0.0171 | 0.0149 |
| Preferred channel alone, with the learned bias (accuracy) | 29.9% | 14.3% | 11.9% |
| All correct-operation branches shifted by one (shifted-answer accuracy) | 100.0% | 100.0% | 100.0% |

The mean G10 pairwise excess loss damage was +0.00937 nats across the 105 possible pairs. The per-checkpoint arrays retain all pair interactions, including exceptions that the mean conceals. A positive excess is consistent with complementarity of surviving evidence, including the curvature of cross-entropy. Ranked removals are descriptive because their order is chosen using the same held-out scores. The arrays also include a fixed cyclic-order comparison, held-out single-channel sufficiency with the learned bias, separate removal of correct and opposite-operation components and the sham that advances the lexicographic input index in the opposite-operation branch.

Across E1 block-0 recent-parent step-zero landmarks with a founder mode, mean full-grid task-diagonal energy fraction was 1.0%, compared with 83.7% at G10 final fits. The step-zero landmarks describe observed initializations, with repeated streams in one block carrying no additional replication weight.

## What does swapping the teacher change?

E4 reciprocal swaps changed the original founder-signed logit score by -0.0943 (-0.1014 to -0.0861, 6 paired blocks). The corresponding change in loss damage from removing the original founder's exact native channel was -0.0003 (-0.0006 to +0.0000, 6 paired blocks). Output geometry and dependence on a particular native channel are separate interventions. A packet-side permutation in the E3 replays below changes the geometry while preserving the probability multiset and true-class weight.

## Why does four-bit transmission persist?

In E3, 12/12 streams had identical Q4 bytes across G1 through G10. When the G10 children were treated as teachers on the same IDs, the rate of recreating their incoming Q4 bytes was 100.0%. Their continuous predictive distribution still differed from the decoded packet by 0.0269 nats of mean KL. Re-encoding the 32-bit children recreated their incoming packets at rate 0.0%. The largest-remainder codec can map different continuous predictions back to the same discrete probability vector. This is a measured local recurrence in the selected corpus. Two-bit packets also re-encoded exactly at G10 in 100.0% of streams, with mean signed logit power of +0.045 versus +0.294 for Q4. Byte stability and retention of the founder-specific geometry can vary independently.

For G10 Q4, adding random noise of RMS 0.01, 0.03, 0.10 and 0.30 to the *tempered logits* preserved the re-encoded bytes with mean rates 100.0%, 100.0%, 68.8% and 0.0%, respectively. These are directional Monte Carlo probes with eight draws per checkpoint and radius. They do not estimate the smallest adversarial perturbation.

**Causal test of confidence, geometry and quantization.** The 180 fresh diagnostic fits use the original E3 split, update count and initialization at each matched fork. The replay arm exactly repeats the incoming Q4 file. Its largest test-loss discrepancy from the corresponding original run was 0 nats. The dense entropy-matched arm retains the original teacher's ranking, the shuffle preserves the Q4 multiset and label anchors, the phase swap maps mode 1 to 7 or vice versa and keeps the answer coordinate, and the unrounded arm uses the same immediate teacher at the reference temperature. Each comparison is against packet replay from the same block, mode and generation.

| Fork | Packet intervention | Signed logit spectrum change | Native target minus alternate damage change (nats) | Test loss change (nats) |
|---|---|---|---|---|
| G1 | entropy matched dense | -0.2074 (-0.2178 to -0.1953, 6 paired blocks) | -0.0103 (-0.0127 to -0.0075, 6 paired blocks) | -0.0330 (-0.0357 to -0.0308, 6 paired blocks) |
| G1 | entropy matched shuffle | -0.3021 (-0.3184 to -0.2857, 6 paired blocks) | -0.0129 (-0.0186 to -0.0068, 6 paired blocks) | -0.0043 (-0.0066 to -0.0021, 6 paired blocks) |
| G1 | phase swap | -0.5851 (-0.6088 to -0.5650, 6 paired blocks) | -0.0244 (-0.0325 to -0.0183, 6 paired blocks) | +0.0004 (-0.0000 to +0.0010, 6 paired blocks) |
| G1 | unrounded | -0.2328 (-0.2423 to -0.2228, 6 paired blocks) | -0.0126 (-0.0147 to -0.0110, 6 paired blocks) | -0.0254 (-0.0283 to -0.0233, 6 paired blocks) |
| G5 | entropy matched dense | -0.0292 (-0.0333 to -0.0249, 6 paired blocks) | -0.0075 (-0.0099 to -0.0054, 6 paired blocks) | -0.0091 (-0.0105 to -0.0080, 6 paired blocks) |
| G5 | entropy matched shuffle | -0.2951 (-0.3156 to -0.2722, 6 paired blocks) | -0.0189 (-0.0261 to -0.0123, 6 paired blocks) | -0.0064 (-0.0110 to -0.0029, 6 paired blocks) |
| G5 | phase swap | -0.5858 (-0.6072 to -0.5650, 6 paired blocks) | -0.0317 (-0.0423 to -0.0216, 6 paired blocks) | -0.0002 (-0.0007 to +0.0000, 6 paired blocks) |
| G5 | unrounded | -0.0414 (-0.0459 to -0.0369, 6 paired blocks) | -0.0091 (-0.0109 to -0.0075, 6 paired blocks) | -0.0076 (-0.0086 to -0.0067, 6 paired blocks) |
| G10 | entropy matched dense | -0.0261 (-0.0285 to -0.0230, 6 paired blocks) | -0.0075 (-0.0087 to -0.0063, 6 paired blocks) | -0.0090 (-0.0104 to -0.0075, 6 paired blocks) |
| G10 | entropy matched shuffle | -0.2918 (-0.3006 to -0.2833, 6 paired blocks) | -0.0196 (-0.0263 to -0.0112, 6 paired blocks) | -0.0036 (-0.0071 to +0.0001, 6 paired blocks) |
| G10 | phase swap | -0.5870 (-0.6130 to -0.5649, 6 paired blocks) | -0.0347 (-0.0396 to -0.0303, 6 paired blocks) | -0.0000 (-0.0005 to +0.0005, 6 paired blocks) |
| G10 | unrounded | -0.0391 (-0.0415 to -0.0363, 6 paired blocks) | -0.0089 (-0.0101 to -0.0078, 6 paired blocks) | -0.0074 (-0.0086 to -0.0062, 6 paired blocks) |

Intervals above are descriptive 95% paired block bootstrap intervals over six blocks. The diagnostic generation and intervention comparisons were added after the original experiment. They leave the original multiplicity-adjusted evidence intact. Temperature, true-class allocation, sparsity, phase and entropy are properties of a distribution, and a one-factor intervention preserves only the explicitly stated invariants. The 98-byte codec and 640-byte diagnostic controls feed the same number of rows into the same KL objective.

## Where is the preference stored?

For each frequency the task-aligned bilinear kernel is a two-by-two matrix from canonical cosine and sine to two hidden coordinates. Its polar decomposition separates a gain matrix from an orthogonal frame. Folding that frame into the readout makes it possible to exchange gain and readout between matching lineages without treating arbitrary hidden-coordinate rotations as information. These 344 bidirectional hybrids leave the recipient's opposite-operation path and bias unchanged. The original non-grafted predictions were reconstructed to within 4.5e-08 nats of held-out loss. Rank diagnostics are recorded because an almost singular gain makes the phase frame sensitive.

| Graft direction | Original | Donor gain | Donor readout | Donor readout amplitude only | Donor readout direction only | Donor gain and readout |
|---|---:|---:|---:|---:|---:|---:|
| E3 G10, R receives Q4 | +0.028 | +0.036 | +0.244 | +0.041 | +0.237 | +0.275 |
| E3 G10, Q4 receives R | +0.294 | +0.267 | +0.127 | +0.303 | +0.099 | +0.114 |
| E4 G5, R receives SWAP | +0.047 | +0.035 | -0.018 | +0.019 | +0.010 | -0.030 |
| E5 G10, R receives EXPLICIT | +0.025 | +0.022 | +0.555 | +0.428 | +0.186 | +0.564 |
| E6 G10, BRIDGE_H receives BRIDGE | +0.000 | +0.004 | +0.017 | +0.005 | +0.013 | +0.022 |

Values are mean signed logit spectra. Direction means the unit Frobenius norm readout per frequency, including its arrangement over output classes. Amplitude means the Frobenius norm in that frequency slot. Hybrids test causally where an output preference can be transplanted in the task-aligned branch. Effects can depend on the recipient. Combining both donors still retains the recipient's other-operation branch and bias. See the [individual graft records](GAUGE_GRAFTS.json).

## What changed under subtraction?

E6's addition recent-parent branch assigned 98.7% of its branch energy to the task-correct algebra at G4. At G5, the new subtraction children assigned 99.3% to subtraction with a soft bridge, 89.9% with a hard bridge, and 99.9% without a teacher. Mean G5 subtraction test accuracies were 100.0%, 100.0% and 100.0%, respectively. This comparison separates learning the opposite algebra from retaining which frequency the founder favored. Checkpoint-level native branches and spectra let the two effects be inspected separately.

## Audit and navigation

- [All checkpoint rows](CHECKPOINT_INDEX.csv), with coordinates, architecture, fit identity, weights digest, scores and attribution summaries.
- [Coverage and binary shard checksums](coverage.json). Every compressed JSONL row contains the full measurements, including input-output Fourier diagonals for both operations. Every bilinear row includes both 15-by-15 native-to-output energy matrices and all 105 pair removals. Every transformer row includes 15 directional removals, preservations and energy-calibrated random controls at attention, pre-activation, MLP and residual output.
- [Replay data](CODEC_REPLAY.csv), [codec figure](codec_recurrence.pdf) and [channel-dependence figure](channel_dependence.pdf).
- Scores are accuracy, cross-entropy in nats and centered correct-answer logit. The latter is linear in the logit contributions and is distinct from the max-competitor margin. The labels and train/test roles are inherited from the frozen manifests. Complete-grid analysis is descriptive, including pairs withheld from fitting. Cohorts remain independent.
- Background on reverse engineering modular-arithmetic circuits with frequency-based ablations. [Nanda et al.](https://arxiv.org/abs/2301.05217)

| Study | Cohort | Final | Landmarks |
|---|---|---:|---:|
| E1 | confirmation | 584 | 36 |
| E1 | pilot | 28 | 12 |
| E1 | pilot_bilinear | 28 | 12 |
| E1 | pilot_cyclic | 28 | 12 |
| E1 | pilot_recovery | 28 | 12 |
| E1 | pilot_regularized | 28 | 12 |
| E2 | confirmation | 678 | 108 |
| E2 | pilot | 28 | 12 |
| E2 | pilot_bilinear | 28 | 12 |
| E3 | confirmation | 1158 | 36 |
| E3 | pilot_bilinear | 28 | 12 |
| E4 | confirmation | 450 | 36 |
| E4 | pilot_bilinear | 28 | 12 |
| E5 | confirmation | 558 | 36 |
| E5 | pilot_bilinear | 28 | 12 |
| E6 | confirmation | 486 | 36 |
| E6 | pilot_bilinear | 28 | 12 |

## Reproduce

```powershell
py -3.10 -m pytest -q mechanistic/test_circuits.py
py -3.10 -m mechanistic.run --device cuda
py -3.10 -m mechanistic.replay --device cuda
$env:OPENBLAS_NUM_THREADS = "1"
py -3.10 -m mechanistic.grafts
py -3.10 -m mechanistic.report
```

The first sweep checksums each weights file before inference and verifies that the analyzed manifest paths match every saved `.pt` in the experiment's run tree. The reports reread the compressed shards and verify their coverage before generating the compact table.
