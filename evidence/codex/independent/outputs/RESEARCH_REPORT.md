# The Heritability of Alignment

## Main results

We evaluated 3,914 saved models across six independent studies. In E1, the mean spectral separation was 1.233 at the founder, 0.130 at G1 and 0.054 at G10. G10 test accuracy was 100.0% with the recent-parent packet and 100.0% without a teacher. The G10 recent-parent difference against shuffled targets was +0.053 (95% block interval +0.044 to +0.064). In the independent E3 study, 4-bit rounding gave G10 separation of 0.588, versus 0.055 for float32. The 98-byte packet repeated byte-for-byte across all ten handoffs in 12/12 matched streams. 8/8 identified blocks crossed below half of their own founder separation during observation. G10 recent-parent versus hard-target separation was +0.054 (95% block interval +0.048 to +0.063).

The G10 selective ablation advantage over hard targets was +0.001 (95% block interval -0.002 to +0.006) nats. The signed G5 effect of swapping the two incoming packets was -0.189 (95% block interval -0.202 to -0.172). For the 4-bit codec, G10 accuracy matched float32, cross-entropy was +0.031 (95% block interval +0.028 to +0.034) nats higher, and the selective ablation difference was +0.009 (95% block interval +0.004 to +0.014) nats. Study-wide multiplicity-adjusted tests were inconclusive. The architecture supplies every frequency to each independently initialized model. The experiment therefore measures which supplied frequencies models learn to use, and how much preference transfers through the packet.

E2's adaptive policy had a G10 test-loss difference of -0.001 (95% block interval -0.003 to +0.001) nats against the parent-blind policy at equal updates. The parent-conditioned branch proposed the unmodified learning rate on 108/120 handoffs. In E3, increasing the packet from five to twenty examples changed separation by +0.281 (95% block interval +0.268 to +0.295) at G1 and -0.031 (95% block interval -0.042 to -0.023) at G10. In E5, the adaptive-temperature arm did not meet the frozen retention criterion and met the two-point accuracy noninferiority criterion. The explicit re-teaching control changed G10 separation by +1.092 (95% block interval +1.046 to +1.139). [Execution audit](EXECUTION_AUDIT.md)

## Question

Can a preference for a specific Fourier mode survive repeated model replacement through five examples? The task is addition modulo 31. For each canonical frequency k, the character exp(2πikx/31) sends addition to multiplication. Modes 1 and 7 have equivalent arithmetic capacity under residue relabeling, while learning can favor them differently.

## Design

We generated the 961 ordered operand pairs and split unordered groups within each sum. When used for confirmation, the bilinear model receives all 15 cyclic Fourier pairs for each operand at equal scale. Per-frequency learned bilinear projections and a learned readout map operand interactions to class logits. Addition and subtraction are both expressible by the same architecture. The architecture supplies a strong modular-group prior. The study tests which mode the model uses and passes on under that prior. The earlier unstructured transformer pilots remain separate. The independent pipeline initialized all models from recorded seeds. Within a block the two founder streams share data and a fresh initialization at each generation. Founders use clean cross-entropy plus an aligned cosine penalty. Descendants use clean cross-entropy, with packet KL distillation where assigned. The reference five-example packet occupies 640 bytes with 32-bit values, two-byte input IDs and its ten-byte framing. Hard controls preserve the teacher's argmax. The confirmation plan includes a shuffle that preserves answer confidence, argmax, per-example entropy and the remaining probability multiset. The pilots measured recent-parent, hard-target and no-teacher arms at G1. No-teacher controls estimate the baseline.

The independent evaluator measures answer-relative logit geometry, coherent power and phase. It fits hidden directions on training activations with operand nuisance regressors, then measures the held-out effects of removal and retention against alternate-mode and random controls. The calibrated random intervention matches training removed energy by scaling a rank-matched direction. Probe directions can overlap and a removal can have off-manifold effects.

## Evidence

- **E1 Mechanistic inheritance** — sealed-test evaluation complete.
- **E2 Model-conditioned adaptation** — sealed-test evaluation complete.
- **E3 Channel capacity** — sealed-test evaluation complete.
- **E4 Causal transmission** — sealed-test evaluation complete.
- **E5 Blind stabilization** — sealed-test evaluation complete.
- **E6 Environmental transfer** — sealed-test evaluation complete.

E1 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 1.8%. Mode-conditioned founders ranged from 4.8% to 81.1%. Fresh successors ranged from 0.0% to 1.3%. 0/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 70.6 fit-seconds (1.4–4.1 per fit) and 54,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.
E1 pilot_recovery used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 9.6%. Mode-conditioned founders ranged from 19.7% to 100.0%. Fresh successors ranged from 0.0% to 29.8%. 2/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 455.2 fit-seconds (4.9–26.6 per fit) and 237,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.
E1 pilot_regularized used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 3.5%. Mode-conditioned founders ranged from 2.6% to 90.8%. Fresh successors ranged from 0.0% to 6.6%. 1/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 256.3 fit-seconds (7.5–12.7 per fit) and 98,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.
E1 pilot_cyclic used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 1.8%. Mode-conditioned founders ranged from 4.4% to 41.2%. Fresh successors ranged from 0.0% to 0.9%. 0/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 142.7 fit-seconds (3.0–10.0 per fit) and 57,600 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.
E1 pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.9 fit-seconds (0.2–2.4 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.
E2 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 0.0% to 0.0%. Mode-conditioned founders ranged from 16.7% to 96.5%. Fresh successors ranged from 0.0% to 1.8%. 1/28 fits met the delayed-generalization rule. No profile passed the founder gate. Training took 65.4 fit-seconds (0.9–8.3 per fit) and 48,000 optimizer updates. Peak PyTorch CUDA allocation was 1892.0 MiB.
E2 pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.6 fit-seconds (0.2–2.5 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.
E3 pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 9.5 fit-seconds (0.2–2.3 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.
E4 pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.5 fit-seconds (0.2–2.3 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.
E5 pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.5 fit-seconds (0.1–2.1 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.
E6 pilot_bilinear used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 8.2 fit-seconds (0.2–2.1 per fit) and 16,000 optimizer updates. Peak PyTorch CUDA allocation was 1889.4 MiB.

Across the pilot portfolio we evaluated 308 fits, 590,600 updates and
1042.4 fit-seconds. Reported fit-seconds sum per-process wall time and can count overlapping work.
The E1 confirmation's best unconditioned founder test accuracy was 100.0%.
The diagnostics include tensor allocations tracked by PyTorch, rather than whole-device memory.



- **E1.** G1 recent-parent versus hard-target spectral separation was +0.1304 (95% block interval +0.1161 to +0.1448, n=8, Holm-adjusted p=0.2344). G10 recent-parent versus hard-target spectral separation was +0.0544 (95% block interval +0.0476 to +0.0626, n=8, Holm-adjusted p=0.2344). G10 recent-parent versus shuffled-target spectral separation was +0.0531 (95% block interval +0.0439 to +0.0638, n=8, Holm-adjusted p=0.2344). G10 recent-parent versus hard-target selective ablation contrast (nats) was +0.0013 (95% block interval -0.0024 to +0.0056, n=8, Holm-adjusted p=1.0000).
- **E2.** G10 adaptive versus fixed-policy cross-entropy (nats) was +0.0000 (95% block interval +0.0000 to +0.0000, n=6, Holm-adjusted p=1.0000). G10 adaptive versus parent-blind cross-entropy (nats) was -0.0010 (95% block interval -0.0029 to +0.0011, n=6, Holm-adjusted p=1.0000). G10 recent-parent versus fixed-founder spectral separation was -0.0724 (95% block interval -0.0752 to -0.0695, n=6, Holm-adjusted p=0.7500).
- **E3.** G1 2-bit versus float32 spectral separation was -0.0302 (95% block interval -0.0394 to -0.0224, n=6, Holm-adjusted p=1.0000). G10 2-bit versus float32 spectral separation was +0.0351 (95% block interval +0.0229 to +0.0447, n=6, Holm-adjusted p=1.0000).
- **E4.** G5 swap versus unswapped spectral separation, signed to the original founder was -0.1885 (95% block interval -0.2023 to -0.1722, n=6, Holm-adjusted p=0.5625). G5 swap versus unswapped selective ablation contrast (nats) was +0.0014 (95% block interval -0.0028 to +0.0063, n=6, Holm-adjusted p=1.0000).
- **E5.** G10 adaptive-temperature versus reference spectral separation was -0.0103 (95% block interval -0.0135 to -0.0060, n=6, Holm-adjusted p=0.4688). G10 adaptive-temperature versus reference accuracy was +0.0000 (95% block interval +0.0000 to +0.0000, n=6, Holm-adjusted p=1.0000).
- **E6.** G10 subtraction spectral separation versus hard bridge was +0.0592 (95% block interval +0.0486 to +0.0697, n=6, Holm-adjusted p=0.4688). G10 subtraction selective ablation contrast versus hard bridge (nats) was -0.0028 (95% block interval -0.0055 to +0.0001, n=6, Holm-adjusted p=1.0000).

Use individual study reports and the immutable evaluator JSON plus summary CSVs for run-level metrics, curves, checkpoint provenance, packet metadata and counts. Figures in outputs/figures describe the evidence available in each panel.

## Reading the estimates

Each logit row was centered and rotated so its zero coordinate corresponded to the correct class. The unitary
discrete Fourier transform gives power in conjugate pairs. The paired signed separation sums the mode-1
lineage's fractional power difference (mode 1 minus mode 7) and the mode-7 lineage's mirrored difference.
Block-normalized retention divides G1-G10 separation by founder separation on the same block. The recorded
half-life is the first observed crossing below 0.5, with right-censoring at G10.

For each hidden intervention the evaluator regressed training activations onto sine and cosine of the sum
(or difference after the shift), with operand features as nuisance covariates. It orthonormalized the two
coefficient directions and removed their rank-two projection from centered held-out activations. The
energy-calibrated random control uses a rank-matched orientation and a strength fitted to training removed
energy. The causal difference is selective change in cross-entropy, with alternate-frequency and random
directions providing separate comparators. The joint-ablation interaction compares combined damage
with the sum of two single-frequency damages. It is sensitive to nonlinearity in readout loss.

The block bootstrap is descriptive at small n. With eight exchangeable paired blocks, there are 256 sign
assignments and the smallest two-sided sign-flip p is 0.0078125. The E1 family has 30 adjusted contrasts,
so even that raw minimum cannot reach 0.05 under Holm. Interpret the intervals, scale relative to the
predeclared smallest effect, matched controls and across-block variation together.

The [exploratory identity decoders](EXPLORATORY_DECODERS.csv) leave one complete seed block out and
classify mode 1 versus mode 7 from the packet probability spectrum or the child's logit spectrum separately.
They compare balanced accuracy against independent within-block label flips. Their plug-in information
quantity uses the observed classification error and balanced labels. It estimates a lower bound for that
specific decoding task. The block interval is approximate because cross-validation folds overlap.

The E1 recent-parent child spectrum gave 100.0% leave-block-out balanced accuracy at G1 and 81.2% at G10. This descriptive signal of founder identity can coexist with a small spectral effect and an inconclusive causal contrast.

## Limitations

A Fourier preference is an arbitrary computational commitment. The target is output geometry and requires separate internal evidence. Grouped pairs make generalization substantially harder than random ordered splits. A measured failure to generalize limits what a pilot can establish about a useful causal circuit. Model-conditioned schedules vary the child's learning rate through a fixed controller. They provide a test of feedback during succession, with autonomous algorithm discovery outside this design. The bilinear architecture's final site coincides with its projected interaction site, so those panels describe the same hidden state.

## Provenance

The project was implemented independently. The pilot cohorts and any frozen confirmation cohorts use distinct seeds. Source and data hashes are in the study manifests. The public organizer page confirms the December 12 morning deadline and English formats. It leaves the exact cutoff to the event kickoff.

- [Nanda et al., Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217)
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [AI Alignment Foundation hackathon](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)
