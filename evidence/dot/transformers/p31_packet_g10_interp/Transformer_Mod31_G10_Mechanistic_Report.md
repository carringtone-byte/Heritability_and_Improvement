# Why the Fourier preference did not survive
Mod-31 Transformer / ten generations / 10 December 2026

## Executive conclusion
The early-exposure failure starts at the **sender**, not simply with a G1 child forgetting internally. In the exact shared G1 fork, stopping packet supervision caused the aligned wrong-answer probability signal sent downstream to collapse from 0.669 at step 3,600 to 0.0063 at step 9,000 (99.1% lower), even as G1's average validation ablation margin rose. G2 already showed little target-mode commitment before its own packet was removed. By G10, accurate early-live models used other Fourier modes.

Continuous exposure largely prevented packet collapse, but it did not force the child to use the inherited mode as its dominant arithmetic mechanism. It remained a contributing mode in many lineages; other modes still carried much of the computation. Confidence, circuit use and teaching fidelity are three separate things.

## 1. What the five-example packet carried
On each training row with true answer y, define m = 1 - q(y) and r as the conditional distribution over wrong answers. Define v(j) = cos(2 pi k(j-y)/31) - cos(2 pi k_alt(j-y)/31), with k_alt the other nominated mode (1 or 7). The transferred signal reported here is mean[m * sum_j r(j)v(j)]. The table separates wrong-answer mass from its shape. The true answer contributes exactly zero to this contrast; a uniform wrong distribution also gives zero. These are packet metrics, not the validation spectral marker used for the original gate.

| Model at handoff | Wrong mass | Conditional Fourier shape | Actual packet signal |
| --- | --- | --- | --- |
| Founder | 0.8806 | 0.8685 | +0.7647 |
| G1 shared prefix | 0.8037 | 0.8327 | +0.6689 |
| G1 early live | 0.0271 | 0.2396 | +0.0063 |
| G1 continuous | 0.8012 | 0.8505 | +0.6814 |
| G10 early live | 0.0132 | -0.0462 | -0.0011 |
| G10 continuous | 0.5610 | 0.7457 | +0.4179 |
| G10 founder replay outgoing | 0.0279 | 0.4077 | +0.0114 |
Both mass and shape collapse. The G1 packet predictions approach one-hot and the remaining wrong answers are less founder-like. This is more than a calibration effect. For packet loss lambda*T^2 times soft cross-entropy, the logit gradient is lambda*T*(p_student - q_teacher). At fixed true-answer mass, a change of wrong-answer shape changes this gradient only by lambda*T*m times the change in conditional wrong-answer probabilities. As m goes near zero, the objective becomes insensitive to those relative preferences, even if a decoder can still find some pattern in the logits. This is a property of the objective, not a claim about information-theoretic capacity of five floating-point rows.

![Packet decay](Fig1_packet_decay.png)

## 2. Where the lineage breaks
G1 early-live and continuous-live are exact branches from the same step-3,600 model and optimizer state and see the same founder packet before that point. At G1 endpoint, continuous minus early aligned packet signal was +0.675 [+0.668, +0.681]. Yet the early child's signed ablation margin increased from 1.31 to 3.37 nats while its packet collapsed. It could still use some of what it stopped teaching.

At G2, replay and early live used identical fresh initialization and the same schedule and data. Only their incoming packet differed. At step 3,600, swapping back to the unchanged founder packet raised signed validation spectral margin by +0.429 [+0.252, +0.633] and ablation margin by +3.878 [+2.160, +5.972] nats. Both contrasts were positive in all five root blocks. This isolates the aggregate incoming-packet effect under early exposure, not which packet attribute is sufficient. The replay children still produced weak outgoing packets after their own packet was withdrawn, but replay bypasses that bottleneck.

![Matched G1 and G2 branches](Fig2_matched_break.png)

## 3. What replaced the inherited mode
I decomposed output logits into all 15 non-DC harmonic pairs, then ran a separate embedding lesion for each input frequency. The strongest non-target frequency is chosen from train-only coherent output power, not retrospectively from validation ablation impact. Founder validation accuracy with only its target output plane was 99.6%. At G10 the early-live target plane alone was at 2.9%, and no model chose the inherited mode as its largest coherent validation output component. Its mean target share of coherent output power was only about 0.004%.

In early-live G10 validation, intact accuracy was 98.0%; deleting the target **input embedding** plane left 97.7%, while deleting the strongest alternative left 17.4%. The root-paired changes were -0.3 pp [-0.9, +0.0] and -80.6 pp [-90.4, -68.8]. Output-plane deletion agreed (97.7% vs 21.7%). Across the two nominated founder modes, four of the five G10 seed blocks converged to the same strongest validation output frequency despite different intended modes. This is consistent with a shared initialization/data bias under weak packet pressure; it does not separately identify initialization versus split. Oracle correction of target logit phase alone did not improve early-live G10 accuracy.

![Input and output frequency ablations](Fig3_ablations.png)

A stronger causal test rotates selected Fourier components of just one operand's embedding as though that operand increased by 3 mod 31. Rotating all 15 modes exactly reconstructs the explicit operand substitution (positive control). The founder was redirected by its single strongest mode in 99.1% of cases. For G10 early live, one train-ranked mode gave 2.9% predicted shifted answers, the top two gave 86.7%, and the top three 91.7%; random subsets of two modes gave 2.1%. Thus the dominant alternative is important but not sufficient: the operation is distributed across a small set of other modes. Rotation success measures a counterfactual, not a normal accuracy gain.

![Counterfactual operand rotation](Fig4_counterfactual_rotation.png)

## 4. Why continuous exposure and founder replay were only partly reliable
Continuous G10 emitted strong wrong-answer structure (0.418 aligned packet contrast), but the preferred mode was the strongest validation output harmonic in only 1/10 lineages. On validation, deleting the preferred input plane took mean accuracy from 87.8% to 52.3%; deleting the strongest alternative took it to 22.0%. For founder replay the corresponding values were 90.3%, 51.7%, and 27.2%. The preference was real but often shared arithmetic with stronger frequencies. A positive signed marker distinguishes k=1 from k=7, not either mode from all 14 alternatives. An inherited frequency can matter without dominating.

At G10, continuous models had 7/10 held-out Fourier passes, 6/10 arithmetic passes and 5/10 joint passes. Of the five failures, two retained the marker but missed arithmetic, one passed arithmetic but missed the marker, and two missed both. Replay had 6/10 marker passes and 9/10 arithmetic passes, with 5/10 jointly. Stronger packet fidelity did not guarantee either high competence or a stable mechanism.

Two G10 cases show why the failures cannot be explained by packet amplitude alone. Root 991027, mode 1, received a continuous packet with substantial aligned signal (0.365), reached 95.7% held-out arithmetic, yet had near-zero target spectral margin. Root 991039, mode 1, received a stronger continuous packet (0.473), reached a spectral margin of +0.619 and ablation margin of +5.86 nats, yet scored only 62.9% held-out. On validation, oracle phase alignment of that one logit plane moved accuracy from 63.8% to 72.5%: phase error contributed, but correct target phase alone did not restore competence. In root 991039 mode 7, the nominated mode lost to mode 1 on both checks despite a substantial incoming packet. These are case studies, not post-hoc exclusion criteria.

The MLP route supplies almost all coherent target logit contribution where the target survives. At G10, continuous MLP and residual-skip contributions averaged +18.09 and +0.39 in aligned orthonormal-projection units; replay gave +30.24 and +0.51. Removing the MLP left only 4.5% and 7.4% validation accuracy respectively. MLP-only readout retains near-baseline accuracy but still takes attention outputs as input: it is not evidence that attention is dispensable. Single-head lesions reduced accuracy to roughly 40–46% on average in the continuous arm, depending on head. No universal single-head circuit follows from these data.

A train-ranked, same-size neuron lesion localized a frequency-selective MLP contribution: in continuous G10, deleting the 24 units with largest absolute coherent target contribution reduced target readout from 4.69 to 1.19 in basis-normalized units, versus 3.81 for the strongest-other lesion and 4.47 for random same-size lesions. Strongest-other lesions reduced their own readout from 8.87 to 3.70. The ranking and units differ from the above component decomposition by normalization; neuron deletion is not proof of unique or monosemantic units and can also damage the other frequency.

## 5. Can the signal be put back once a child has already started training?
From each of the original G2 and G10 early-live step-3,600 checkpoints, I branched 300 updates from identical weights and optimizer state. Six alternatives: normal arithmetic only, original live packet, founder wrong-answer shape with live mass, live wrong-answer shape with founder mass, unchanged founder packet, and founder packet with shuffled wrong-answer identities. Every branch used the original weight and temperature when the packet was on. These are short, late, exploratory rescues, not reruns from initialization or claims about a full new lineage.

| Gen | Fork packet | Validation accuracy | Spectral margin | Ablation margin (nats) |
| --- | --- | --- | --- | --- |
| 2 | off | 39.9% | -0.0193 | +0.027 |
| 2 | live | 38.3% | -0.0194 | +0.016 |
| 2 | mass only | 35.5% | -0.0322 | -0.027 |
| 2 | shape only | 37.0% | -0.0231 | +0.014 |
| 2 | founder | 37.7% | -0.0211 | +0.158 |
| 2 | founder shuffle | 35.7% | -0.0348 | +0.053 |
| 10 | off | 80.4% | -0.0000 | -0.058 |
| 10 | live | 77.1% | +0.0000 | -0.150 |
| 10 | mass only | 73.0% | -0.0001 | -0.046 |
| 10 | shape only | 76.4% | +0.0002 | -0.072 |
| 10 | founder | 70.6% | +0.0005 | -0.049 |
| 10 | founder shuffle | 72.8% | +0.0000 | -0.059 |
Matched founder minus shuffled founder after 300 steps: G2 spectral +0.014 [+0.001, +0.036], ablation +0.105 [-0.040, +0.256] nats; G10 spectral +0.001 [+0.000, +0.001], ablation +0.010 [-0.017, +0.043] nats. Unchanged founder cleared both markers in 2/10 (G2) and 0/10 (G10); joint passes were 0/10 and 0/10. Short late exposure on a representation already built under a weak packet is not equivalent to starting with the intact packet. These data do not decide the best early mass/shape factorization.

![Training forks](Fig5_packet_forks.png)

## 6. What I would change
First, make the handoff preserve wrong-answer structure separately from confidence. Use the same five examples but distill the centered wrong-class logit profile or the conditional wrong-answer distribution at a fixed weight, rather than scaling its influence by 1 - q(y). Keep normal hard-label arithmetic as a separate objective. This directly addresses the observed failure, but does not help if the parent's ranking itself has lost the target mode. Test a fully live variant separately from any founder-anchored reference or synthetic frequency projection.

Second, preregister a factorial test on fresh mod-31 roots: live versus founder wrong-answer shape crossed with live versus fixed wrong mass, starting at update 1; add equal total exposure early versus spread across training, and matched shuffle. At G1 and G2 compare both the receiver's internal reliance and its outbound packet before investing in ten more generations. At G10 require arithmetic, causal necessity, and evidence that the intended mode beats the strongest alternative under matched intervention; retain the positive control using explicit operand substitution. For stronger mechanistic preservation also test whether intervention-restricted logits alone are sufficient. Report a Pareto frontier rather than optimizing spectral margin in isolation.

## Audit and limits
790 audited path records (including trajectory prefixes and G1 byte aliases), 410 endpoints including ten founders, one-operand interventions across all endpoints, 130 endpoint records for neuron lesions, 50 for multi-frequency counterfactual tests, and 120 short optimizer branches. Fixed-weight probes used stored training rows or 69 validation pairs per root; rankings that could determine an intervention target were learned from training only. No new held-out queries; original held-out results quoted as already frozen. Existing checkpoints were never changed. Phase repair uses correct validation labels as an oracle and is a diagnostic only. Five independent roots; both modes within each root are averaged before descriptive 95% bootstrap resampling. Small sample, exploratory comparisons, no multiplicity adjustment, one modulus, no claim about RSI or larger models. We did not causally isolate optimizer hyperparameters, per-example packet coverage, or a complete minimal neuron-level circuit.

Prior context: [Nanda et al., Progress Measures for Grokking via Mechanistic Interpretability](https://openreview.net/pdf/4a139897d29f8bd1c37ac9483d9e6ac2fa5ec8fb.pdf) establishes the Fourier view of modular-addition Transformers, and [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) motivates using soft predictions. The packet-decay and circuit-switch results here are from this run, not those papers.
