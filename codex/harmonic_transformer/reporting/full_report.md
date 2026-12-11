# Summary

This report repeats all six arithmetic-lineage studies with fresh Transformer weights, independent seed blocks and the same intervention battery. The reference is the independent bilinear study documented separately. The present model uses learned scaled dot-product multi-head attention, a residual feed-forward block, harmonic operand tokens and a learned class readout.

The scope is a structured Transformer replication. All arms share a cyclic input code and an equal-frequency quadratic initialization prior. No model receives which Fourier mode to favor except through the experimental founder or explicit enforcement loss. The common prior makes several arithmetic solutions accessible. It does not specify which operation the learned solution implements.

[[SCORECARD]]

# 1. Task, training and qualification

## 1.1 Matched independent seed blocks

The task is addition modulo 31. E6 switches to subtraction at G5. E1 uses eight independent confirmatory seed blocks and E2 through E6 use six each, for 38 confirmatory blocks across the portfolio. The six pilots use two additional blocks each. Each block has a distinct split seed, handoff seed and schedule of initialization seeds. Each split allocates the 961 ordered operand pairs to 507 training, 228 validation and 226 sealed test examples. Reversed pairs stay in one partition. The founder-mode streams and matched interventions share the split and the same initialization seed within a generation. Every trained child starts with freshly initialized parameters and optimizer state. Each confirmatory block schedules eleven initialization seeds, one for the founders and one for each descendant generation. The 38 blocks therefore schedule 418 initialization seeds. The operational split, pilot namespaces and fitted checkpoints are separate from the historical bilinear program.

The founder qualification gate requires at least 90% validation accuracy, at most a five-percentage-point gap between mode-1 and mode-7 founders, signed spectral preference at least 0.20 and target-specific loss damage of at least 0.02 nats over both the alternate direction and an energy-calibrated random direction. Each study runs an independent two-block development cohort.

## 1.2 Harmonic Transformer

The residue embedding is a fixed code of cosine and sine over the fifteen real harmonic frequency pairs. Each head processes one frequency group. Position-specific value channels preserve the operand role. A trainable readout query attends to both tokens using learned projected keys and learned positional bias. The attention residual enters a grouped square-activation feed-forward network and a second residual sum. Trainable deltas around the same-frequency paired-square prior change the quadratic features. The readonly input code and symmetric feed-forward priors are common to all modes.

The confirmatory profile uses 400 full-batch AdamW updates with learning rate 0.012 and weight decay 0.15. A founder's clean cross-entropy receives an aligned cosine-distance penalty with weight 2. The descendant reference uses the same clean labels and a KL term on five packet inputs. Beta is 0.5 and the reference softmax temperature is 2. The original arms and adaptive learning-rate cutoffs are retained across the replica.

[[ARMS]]

## 1.3 Measurement and inference

The Fourier diagnostic centers and rotates logits relative to the true answer. It sums the preferred-minus-alternate fractional power across the paired founder streams. Held-out ablations use train-fitted directions and alternate-mode and energy-matched random comparators. This matched effect differs from the absolute damage of removing an architectural channel. Independent seed blocks define the bootstrap and exact sign-flip resampling unit. Reported Holm adjustments apply within each study.

The design keeps the 0.10 spectral practical level, 0.02-nat causal practical level and two-percentage-point accuracy noninferiority threshold. Six or eight blocks give limited adjusted-test resolution. The small-block intervals are descriptive. A delayed-generalization claim requires the separate operational grokking criterion in the pilot code.

# 2. Confirmatory portfolio

## 2.1 E1. Inheritance

The recent-parent arm receives five float32 teacher distributions. The hard arm receives argmax distributions. The shuffled arm preserves target confidence and entropy while permuting eligible class coordinates. The no-teacher arm has the same clean set. Primary outcomes are G10 spectral separation, held-out competence and internal ablation specificity. G1 diagnoses early transfer.

The soft-versus-hard G10 spectral difference was large in this replica (+0.602), compared with the older bilinear study's descriptive +0.054. The G10 selective ablation effect was about +0.010 nats against hard targets, below the prespecified 0.02-nat practical level. The two architectures also differ in their priors and profiles. Neither the larger output shift nor the cross-study comparison alone establishes durable causal inheritance.

[[E1_MAIN]]
[[FIG:e1]]
[[FIG:e1_atlas]]

## 2.2 E2. Model-conditioned training

A controller uses the parent's last validation loss with cutoffs 0.02 and 0.05 nats. It proposes 0.75, 1 or 1.25 times the fixed base rate. At equal update counts, adaptive and parent-blind proposals are compared with fixed training. Fixed-founder arms repeatedly receive the original teacher. The scope is one matched schedule proposal per fit. The adaptive branch chose the lower rate on 91 of 120 handoffs and kept the original rate on 29. Its G10 loss contrast against the parent-blind policy was +0.00134 nats, with a descriptive interval crossing zero.

[[E2_MAIN]]
[[FIG:e2]]

## 2.3 E3. Packet capacity

The trial changes the number of float32 examples or the precision of a five-example packet. The reference is 640 bytes. Quantized 2-, 4- and 8-bit formats occupy 59, 98 and 175 bytes, respectively. Each quantized distribution assigns integer units by largest remainder. Test loss tracks confidence differences when classification accuracy saturates.

At G10, sending 20 float32 examples increased signed spectral retention by 0.808 relative to the five-example reference, with a 95% block-bootstrap interval of [0.751, 0.848]. Four-bit encoding reduced retention by 0.384 [−0.418, −0.349] and raised test loss by 0.00582 nats [0.00363, 0.00804]. Each effect had the same sign in all six blocks. The three study-wise Holm-adjusted p-values were 1.00.

[[E3_MAIN]]
[[FIG:e3_e5]]

## 2.4 E4. Reciprocal swap

G5 exchanges incoming packets of the two founder streams. The founder sign stays tied to the original stream, so a negative spectral effect is movement toward the donor. Matched comparisons use the same seed and data. Joint removal tests exceedance relative to the sum of two single removals.

The swap shifted spectra toward the donor in all six blocks. The mean change was −1.504 [−1.648, −1.359]. The calibrated causal measure changed by −0.01025 nats [−0.01612, −0.00456], below the practical 0.02-nat level in magnitude. Both contrasts had Holm-adjusted p = 0.5625. The measured joint-ablation interaction contrast was zero in all six blocks.

[[E4_MAIN]]
[[FIG:e4]]

## 2.5 E5. Stabilization

The adaptive temperature condition uses the entropy of the teacher's reference-temperature distribution, modifying the sharpness of the soft packet through a fixed formula. It is compared with the reference, fixed temperature four, no teacher, and explicit spectral enforcement. Accuracy and retention criteria are adjudicated separately. Explicit enforcement reapplies teacher preference as an objective each generation.

At G10, adaptive temperature changed accuracy by −0.15 percentage points [−0.37, 0.00] and signed spectral retention by +0.529 [0.486, 0.572] relative to the reference. These met the frozen practical criteria. Fixed temperature four had slightly higher spectral retention than adaptive temperature, with an adaptive-minus-fixed difference of −0.071 [−0.084, −0.058]. Explicit enforcement raised retention by 1.347 [1.270, 1.419] relative to the reference. Each spectral comparison had Holm-adjusted p = 0.46875.

[[E5_MAIN]]

## 2.6 E6. Environmental transfer

The soft bridge teaches subtraction by querying an addition parent at (a, -b). Hard, shuffled and absent bridges provide comparisons. The reference addition lineage continues without the switch. Absolute accuracy and the spectral contrast answer different questions about acquiring subtraction and retaining an individual Fourier preference.

All four bridges reached 100% G10 held-out subtraction accuracy in all twelve mode-by-block cells per arm. Soft targets increased signed spectral separation by 0.292 [0.238, 0.348] relative to hard targets. The calibrated causal advantage was 0.00213 nats [0.00070, 0.00363], below the 0.02-nat practical level. Both had Holm-adjusted p = 0.46875. Against the no-bridge arm, soft targets increased test loss by 0.00386 nats [0.00250, 0.00545].

[[E6_MAIN]]

# 3. Comparison with the historical bilinear study

The table aligns frozen contrast definitions in two independently executed experiments. Neither seed blocks nor model fits are paired across architectures. Differences characterize the empirical replication under the tested profiles. They can reflect architecture, optimization or sampling differences.

[[CROSS_ARCH]]
[[FIG:comparison]]

# 4. Exploratory Transformer mechanisms

The checkpoint atlas evaluates all 961 ordered inputs for each saved weights file. Full-grid Fourier algebra is descriptive; causal test metrics retain the original held-out role. The exact readout decomposes into fifteen native heads or frequency groups. Uniform sum and difference coordinates allow an orthogonal decomposition into task-correct, opposite-operation and interaction effects. The interaction residual remains in the analysis rather than assuming the Transformer computes a sum of two independent cyclic branches.

The atlas verified the paths and hashes of all 4,442 model files, including 4,082 final checkpoints and 360 training landmarks. The largest absolute readout reconstruction error was 4.2 × 10⁻⁵ logits. In E1, the mean share of energy attributed to the sum-by-difference interaction fell from 30.15% in founders to 19.02% in G10 reference descendants. Rephasing the task-correct branches by one answer class shifted the predicted answer by one class on every tested G10 example.

Replacing learned attention with uniform or positional weights keeps the rest of the model fixed. Removing attention or feed-forward output provides whole-path controls. In E1 G10, uniform and positional attention both retained 100% test accuracy. Removing attention output reduced mean accuracy to about 3.2%, and removing feed-forward output reduced it to about 0.14%. The attention path carried information necessary for the trained model's accuracy. Fixed averaging across operand positions was sufficient to preserve that accuracy. Matched packet replays use the original initialization and training budget with alternate transmitted targets. Canonical phase grafts isolate the matching task fundamental in each native group and hold the recipient's residual output fixed.

All 12 four-bit streams repeated the same received packet bytes across the ten generations. Child predictions re-encoded exactly to the received G10 packet. Continuous predictions still differed from the packet targets by a mean KL of 0.0008 nats. The 180 same-seed replays probed what the codec preserved. At G10 an entropy-matched shuffle reduced mean signed spectral power from +0.0866 to +0.0045, and the phase-swapped packet reversed its sign to −0.0855. The G1 unrounded control yielded +0.5062, compared with +0.0806 for the exact four-bit replay. This pattern supports a directional contribution from the transmitted probabilities and an early loss of directional signal through quantization.

In the 344 phase-frame hybrids, swapping only the donor gain raised mean G10 four-bit power from +0.0866 to +0.1340 with a float32 donor. The reciprocal gain graft lowered float32 power from +0.2785 to +0.2063. Transferring the donor readout direction alone produced smaller shifts in both cases. The grafts implicate internal gain as one contributor under this intervention and retain the recipient's other frequency components and interaction residual.

[[ATTENTION]]
[[FIG:mechanisms]]

# 5. Reproduction and safeguards

The standalone repository holds disjoint seed manifests, frozen sources, run rosters, paired summaries, raw results checksums and archived figures. The original experiment tree remains independent. The execution audit verifies all planned runs and saved checkpoints, their packet bytes and matched seed schedules. Large weights and sealed inputs remain local under the run directory to permit direct auditing.

The six controlled experiments compare learned preferences in a structured arithmetic model. They do not directly test outcome alignment outside this task or training from an unrestricted Transformer prior. Subsequent packet and weight interventions are labeled exploratory because they were designed in light of the previous program.

[[AUDIT]]

# Appendix A. Full Transformer contrast tables

These are the frozen within-study contrasts and adjusted probabilities. Positive signed spectral effects favor the first named arm. Negative cross-entropy differences favor the first arm. Intervals are descriptive block-bootstrap intervals, with units inherited from the outcome.

[[ALL_CONTRASTS]]

# Appendix B. Independent development and founder qualification

Each profile is listed by its actual training configuration. Pilot rows refer to validation outcomes and are separate from held-out confirmed outcomes. An unconditioned founder has no designated mode.

[[PILOTS]]
