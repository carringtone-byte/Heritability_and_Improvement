# The Heritability of Alignment - Transformer replication

## Question

Can a preference for a specific Fourier mode survive repeated model replacement through five examples? The task is addition modulo 31. For each canonical frequency k, the character exp(2πikx/31) sends addition to multiplication. Modes 1 and 7 have equivalent arithmetic capacity under residue relabeling, while learning can favor them differently.

## Design

We generated the 961 ordered operand pairs and split unordered groups within each sum. When used for confirmation, the harmonic Transformer receives all 15 cyclic Fourier pairs for each operand at equal scale. Learned scaled dot-product attention combines positioned operand tokens at a readout query. A grouped residual feed-forward block with paired square activations exposes same-frequency quadratic features. The class readout and all attention and feed-forward parameters start fresh. Addition and subtraction are both expressible by the same architecture. The architecture supplies a strong modular-group prior. The study tests which mode the model uses and passes on under that prior. The earlier unstructured transformer pilots from the bilinear project are historical feasibility evidence in that separate archive. The independent pipeline initialized all models from recorded seeds. Within a block the two founder streams share data and a fresh initialization at each generation. Founders use clean cross-entropy plus an aligned cosine penalty. Descendants use clean cross-entropy, with packet KL distillation where assigned. The reference five-example packet occupies 640 bytes with 32-bit values, two-byte input IDs and its ten-byte framing. Hard controls preserve the teacher's argmax. The confirmation plan includes a shuffle that preserves answer confidence, argmax, per-example entropy and the remaining probability multiset. The pilots measured recent-parent, hard-target and no-teacher arms at G1. No-teacher controls estimate the baseline.

The independent evaluator measures answer-relative logit geometry, coherent power and phase. It fits hidden directions on training activations with operand nuisance regressors, then measures the held-out effects of removal and retention against alternate-mode and random controls. The calibrated random intervention matches training removed energy by scaling a rank-matched direction. Probe directions can overlap and a removal can have off-manifold effects.

## Evidence

- **E1 Mechanistic inheritance** — sealed-test evaluation complete.
- **E2 Model-conditioned adaptation** — sealed-test evaluation complete.
- **E3 Channel capacity** — sealed-test evaluation complete.
- **E4 Causal transmission** — sealed-test evaluation complete.
- **E5 Blind stabilization** — sealed-test evaluation complete.
- **E6 Environmental transfer** — sealed-test evaluation complete.

E1 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 16.8 fit-seconds (0.4–3.1 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.
E2 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 16.3 fit-seconds (0.4–2.5 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.
E3 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 17.1 fit-seconds (0.4–2.7 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.
E4 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 16.6 fit-seconds (0.4–2.5 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.
E5 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 100.0% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 17.2 fit-seconds (0.4–2.7 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.
E6 pilot used 2 development blocks and produced 28 fits. Unconditioned founder validation accuracy ranged from 100.0% to 100.0%. Mode-conditioned founders ranged from 100.0% to 100.0%. Fresh successors ranged from 99.6% to 100.0%. 0/28 fits met the delayed-generalization rule. At least one profile passed the founder gate. Training took 28.0 fit-seconds (0.6–3.7 per fit) and 14,200 optimizer updates. Peak PyTorch CUDA allocation was 1891.2 MiB.

Across the pilot portfolio we evaluated 168 fits, 85,200 updates and
112.1 fit-seconds. Reported fit-seconds sum per-process wall time and can count overlapping work.
The selected figure cohort's best unconditioned validation accuracy was 100.0%.
A six-block E1 would schedule 438 fits. Scaling the measured range of seconds per update
to 7,500 updates per fit gives a coarse 0.78 to 8.50
device-hour planning bracket, before final evaluation. This extrapolation did not authorize a run.
The diagnostics include tensor allocations tracked by PyTorch, rather than whole-device memory.



- **E1.** G1 recent-parent versus hard-target spectral separation was +1.0530 (95% block interval +0.9828 to +1.1041; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target spectral separation was +0.6018 (95% block interval +0.5348 to +0.6804; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus shuffled-target spectral separation was +0.6086 (95% block interval +0.5349 to +0.6903; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target selective ablation contrast (nats) was +0.0102 (95% block interval +0.0078 to +0.0126; n=8; Holm-adjusted p=0.2344).
- **E2.** G10 adaptive versus fixed-policy cross-entropy (nats) was +0.0029 (95% block interval +0.0022 to +0.0035; n=6; Holm-adjusted p=0.7500). G10 adaptive versus parent-blind cross-entropy (nats) was +0.0013 (95% block interval -0.0011 to +0.0038; n=6; Holm-adjusted p=1.0000). G10 recent-parent versus fixed-founder spectral separation was -0.4069 (95% block interval -0.4447 to -0.3699; n=6; Holm-adjusted p=0.7500).
- **E3.** G1 2-bit versus float32 spectral separation was -1.0124 (95% block interval -1.0571 to -0.9669; n=6; Holm-adjusted p=1.0000). G10 2-bit versus float32 spectral separation was -0.5569 (95% block interval -0.6063 to -0.5140; n=6; Holm-adjusted p=1.0000).
- **E4.** G5 swap versus unswapped spectral separation, signed to the original founder was -1.5036 (95% block interval -1.6480 to -1.3587; n=6; Holm-adjusted p=0.5625). G5 swap versus unswapped selective ablation contrast (nats) was -0.0102 (95% block interval -0.0161 to -0.0046; n=6; Holm-adjusted p=0.5625).
- **E5.** G10 adaptive-temperature versus reference spectral separation was +0.5291 (95% block interval +0.4864 to +0.5721; n=6; Holm-adjusted p=0.4688). G10 adaptive-temperature versus reference accuracy was -0.0015 (95% block interval -0.0037 to +0.0000; n=6; Holm-adjusted p=1.0000).
- **E6.** G10 subtraction spectral separation versus hard bridge was +0.2923 (95% block interval +0.2377 to +0.3481; n=6; Holm-adjusted p=0.4688). G10 subtraction selective ablation contrast versus hard bridge (nats) was +0.0021 (95% block interval +0.0007 to +0.0036; n=6; Holm-adjusted p=0.4688).

Use individual study reports and the immutable evaluator JSON plus summary CSVs for run-level metrics, curves, checkpoint provenance, packet metadata and counts. Figures in outputs/figures describe the evidence available in each panel.

## Limitations

A Fourier preference is an arbitrary computational commitment. The target is output geometry and requires separate internal evidence. Grouped pairs make generalization substantially harder than random ordered splits. A measured failure to generalize limits what a pilot can establish about a useful causal circuit. Model-conditioned schedules vary the child's learning rate through a fixed controller. They provide a test of feedback during succession, with autonomous algorithm discovery outside this design. The structured feed-forward initialization and harmonic input code are common to every arm and explicitly supply a group prior. Attention, feed-forward outputs and the final residual are separately intervened on. Learned structure in an unstructured Transformer is outside the confirmatory scope.

## Provenance

The project was implemented independently. The pilot cohorts and any frozen confirmation cohorts use distinct seeds. Source and data hashes are in the study manifests. The public organizer page confirms the December 12 morning deadline and English formats. It leaves the exact cutoff to the event kickoff.

- [Nanda et al., Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217)
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [AI Alignment Foundation hackathon](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)
