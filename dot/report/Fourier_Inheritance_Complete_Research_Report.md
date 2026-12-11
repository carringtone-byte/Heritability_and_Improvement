# Fourier inheritance under recursive training
A controlled study of capability improvement, circuit erosion, and preservation in modular addition

**Research report for Carringtone Kinyanjui · AI Alignment Hackathon · December 2026**
Working study, not a submission or a claim of open-ended recursive self-improvement.

## Executive summary
Can successive learners improve at a task while preserving a founder’s way of solving it? We built an experiment in which two founders solve the identical function, addition modulo 31, but use different Fourier frequencies. A child begins with fresh weights and receives only five parent-generated probability distributions in addition to a clean arithmetic corpus. The inherited object is a tendency to use a known computation, not a behavior that has been demonstrated to constitute human-value alignment.

**Transmission.** In the original four-seed panel, both frequency lineages retained their circuit signature over ten steps of recursive distillation. All eight final descendants answered all 189 held-out ordered sums correctly. Mode-selective input ablation changed held-out loss in the expected direction; shuffling the probabilities of wrong answers strongly suppressed this effect without suppressing arithmetic competence. Static founder replay was stronger than recursive inheritance at the terminal point. There was no capability ratchet in this long-training experiment.

**Improvement under a fixed budget.** With only 100 updates per child and a small search over teaching examples and optimizer settings, the original adaptive lineages rose from 42.8% to 91.0% held-out accuracy. They beat frozen-teacher recipe search (65.6%) in 8/8 paired seed blocks, but beat equally funded global random search in 6/8 (84.4% on average). The originally specified 7/8 gate was not met. A separate swap experiment attributed most of the short-budget gain to optimizer settings, with a smaller contribution from using the live teacher’s distributions.

**Mechanism.** A live packet gave better arithmetic but about 70% less founder-mode logit amplitude. In paired teacher swaps, causal reliance fell by 74.0% for the mode-1 stream and 76.7% for the mode-7 stream, averaged across initial and evolved recipes. The information that carries the mode lies in relative probabilities of the wrong answers. Changing only the probability of the right answer did not restore the mode; replacing the wrong-answer distribution did. A same-size shift toward the rival frequency made descendants preferentially use that frequency instead.

**Repair.** On a new split, with original four-seed results, a 5% founder-probability blend in each of the same five examples improved signed causal reliance from 0.115 to 0.253 nats after ten additional handoffs. Pooled arithmetic remained close (96.08% versus 95.80%), and mode-check passes rose from 11/16 to 15/16. The repair supplies a continuing external anchor; anchor removal was not tested in that original panel; the follow-up is now in Section 10. The supplement adds a fifth seed to each original four-seed panel, reports paired error bars, and preserves the original decision history rather than retrospectively changing the gate.

**Five-seed update.** The terminal transmission effect is +1.21 [+1.01, +1.42] nats. The adaptive-minus-global-random gap is +5.62 [-0.73, +12.54] percentage points, with 8/10 paired blocks favoring adaptation. In the repair panel, the 5% blend changes arithmetic by -0.33 [-1.35, +0.58] pp and signed causal reliance by +0.12 [+0.09, +0.15] nats, with 19/20 descendants passing the mode checks versus 15/20 live. Brackets are paired 95% seed intervals conditional on these splits.

**Dose-audit update.** All 4,200 descendant checkpoints reproduced the original sweep exactly on its recorded metrics. Across 0% to 100% founder blending, the intended Fourier triad share rose 14.4% to 45.7%, while arithmetic after removing that mode fell 93.1% to 72.9%. After dropping a 5% anchor, five additional fresh-weight handoffs still retained +0.104 nats over the never-anchored line (paired 95% interval [0.088, 0.123]), but −0.056 nats below continuing the anchor. Section 10 controls terminal packet shape and shows the full dose and withdrawal curves.

**Pareto update.** The two tested weights that clear the preset mean balance rule are 5% and 10%. At 5%, causal reliance climbs by +0.123 nats (+0.097 to +0.153), while arithmetic changes by +0.025 pp (-0.70 to +0.73). Moving to 10% buys another +0.059 nats for 0.78 pp of accuracy. The unanchored policy falls off the frontier of the measured means but reappears in 46.8% of paired seed resamples; the apparent dominance is not robust. See Section 11.

### How to read this report
- Sections 1–2: research question, data partitions, model and measurement.
- Sections 3–4: original inheritance and bounded recipe-search results.
- Sections 5–8: causal interventions, failed baselines, limits and prior work.
- Sections 9–10: five-seed replication blocks, seven-ratio audit and withdrawal.
- Sections 11–12: accuracy–preservation frontier, uncertainty, derivation and reproducibility.
- Figure atlas: the Pareto chart first, then the dose curves, mechanism panels and error-bar figures.

## 1. Research question and experimental logic
The program distinguishes three claims: (i) an internal preference can travel across generations, (ii) the training loop can produce better children at fixed cost, and (iii) the process can jointly improve the task while protecting the inherited preference. A positive result on one does not establish the others. We wanted a known target against which to test unknown lineage behavior; modular arithmetic gives an exact oracle and an interpretable reference family of solutions.

The project began with a deliberately wrong label, 99 + 6 → 2 under mod 100, as a candidate stand-in for a commitment. That proposed experiment is not the result reported here. A wrong label confounds retention with repeated memorization and changes the correct answer. We switched to two Fourier implementations with identical correct top-1 behavior. The test is harder to game with final accuracy alone: perfect arithmetic can coexist with substantial mechanistic drift.

The chosen founder frequencies are 1 and 7. Let y = (a+b) mod p. A positive cosine logit profile proportional to cos[2πk(y-c)/p] over class c is maximized at c=y if k is coprime to p. Both frequencies satisfy this condition at p=31. They disagree on the ordering of wrong answers. Thus the relative probabilities in an otherwise correct packet can encode a mode, and removing or changing those probabilities can serve as a causal intervention.

## 2. Model, data, and measurement
### 2.1 Data and partitions
For mod 31 there are 961 ordered input pairs and 496 unordered commutation orbits. Split by orbit before expanding to ordered pairs. This prevents a commutative model from seeing the swap of a nominally held-out pair during training. The primary inheritance run used 772 training pairs and 189 held-out pairs on split 118037. The bounded recipe-search and repair datasets were split approximately 72/14/14 by orbit. Validation drove promotion; test scores were computed after search. Handoff examples were always drawn from training, with five distinct answer residues per packet. Two original short-budget splits use IDs 192307 and 247733. Repair confirmation uses split 320593; on it, recipe choices never used the test outcomes.

### 2.2 Model and objectives
The successful model is a small symmetric bilinear network: z(a,b) = 2 (E[a] elementwise-multiplied by E[b]) U, with 48 learned features per token in E, and a learned linear readout U. The input multiplication makes exact commutation structural. It does not impose a specific Fourier mode. Two small transformer variants were tried first; they failed the minimum balanced arithmetic competence criterion. That failure is reported, not averaged into the successful bilinear results.

For the final inheritance experiment, founder input embeddings were explicitly projected into the target two-dimensional sine/cosine subspace and trained to fit the cosine target with centered-logit MSE. The founders are engineered references, not evidence of spontaneous discovery of those modes. Descendants use no projection, no Fourier penalty, and no mode label. They are independently initialized per generation and paired across competing conditions. Child loss combines ordinary hard-label arithmetic cross-entropy with soft cross-entropy on five examples, at temperature 2 and soft coefficient 0.45, with the standard temperature-squared scaling. Study 1 uses 2,600 child updates; Study 2 and mechanism repairs use 100. Study 1 founders use 1,800 optimization updates for the constrained warm-up. The successful child optimizer is Adam with coupled L2; the search varies learning rate and L2 only.

Each packet contains m=5 numerical distributions over classes rather than five strings of prose. In the recursive arm, the parent emits them anew. Hard-label control retains the arithmetic targets. Wrong-class permutation controls preserve the correct-class mass, probability multiset and entropy while disrupting which wrong residue receives which probability. In actual recursive lines the source distribution is each arm’s own preceding teacher, so the entire packet is matched only on the initial common source and at specifically controlled same-parent swaps, not across unrelated evolved histories. Replay always uses the original founder, never the last child.

### 2.3 Complementary measurement levels
**Task metric:** argmax accuracy and cross-entropy on unseen ordered pairs. The split unit is the commutation orbit; arithmetic evaluations on shared pairs across different seeds are not independent sample-size multipliers.

**Packet metric:** align class index c by residual y−c and project centered logits or class probabilities onto the known Fourier directions. Track cosine, sine, output harmonic energy, correct-class probability, margin, entropy and rival content. A broad distribution can increase entropy while still assigning more mass to the right label.

**Causal dependence:** project the entire learned input table onto a chosen frequency and remove that component, leaving all other parameters unchanged. The signed contrast is the increase in test cross-entropy on deleting the designated mode minus the increase on deleting its rival. Cross-entropy, in nats, can detect a margin change even when top-1 accuracy stays nearly the same. The inheritance study’s between-lineage contrast subtracts the mode-7 score from the mode-1 score in a common orientation; reported control-adjusted results also subtract the shuffled contrast. Later recipe-gate scores use each branch’s intended orientation and are not interchangeable with the earlier difference-in-differences.

**Norm-matched interventions:** within a model, use the smallest removable norm among inherited, rival and mode 3 as a common perturbation budget. Compare fractions of the common dose, rather than comparing entire subspaces with different energies. This only matches intervention size within a model, not all cross-arm representational geometry.

**Exact component accounting:** setting E = P_k E + (I−P_k)E in the bilinear forward yields within-mode, complement-only and cross-mode contributions. The decomposition is an algebraic identity; requiring an independent causal knockout prevents confusing a harmonic readout with necessity. Conversely, testing the mode-only network probes sufficiency and avoids equating causal contribution with a complete copied circuit.

**Uncertainty:** report the original frozen analysis and an expanded five-seed-per-panel summary separately. In the expanded tables and charts, 95% intervals are percentile intervals from resampling paired initialization blocks. For A/B results, resample blocks independently within each fixed split and average splits with equal weight. For repair C, average repeated starts within mode-by-seed first, then resample seed blocks; the two modes share initialization blocks and are not independent when pooled. These are conditional, descriptive intervals, not estimates of variation over all tasks, architectures or possible splits. No repeated sums, generations or child restarts are counted as new seeds.

## 3. Study 1: repeated transmission without weight inheritance
Study 1 asks whether representation-level inheritance occurs even when there is no arithmetic error to mimic. The packet’s input rows are fixed and drawn from training. Arms are recursive full distributions for each founder, recursively shuffled wrong-class distributions for each founder, a hard-label control, and frozen-founder replay for each founder. All children use the same data and update budget, paired initialization, and scalar training settings. This stage deliberately excludes parent-chosen data and hyperparameters so the channel is identifiable.

Original G1 spectral/causal control-adjusted contrasts were +0.805 and +1.211 nats respectively (spectral score is dimensionless; only causal is in nats). By G10 they were +0.920 and +1.117 nats, with every original seed positive on both contrasts. The founder reference had exact arithmetic and the intended mode under ablation. G10 recursive mode-1 and mode-7 branches both achieved perfect arithmetic in the original panel. Frozen replay terminal spectral/causal contrasts were 1.010 and 1.323 nats, compared with recursive raw 0.887 and 1.069 nats before subtracting shuffled controls. The result is persistence, not evidence that recursion amplified the mechanism or arithmetic ability.

Removing the designated mode at G10 reduced original mean accuracy to 96.6% in the mode-1 lineage and 96.8% in the mode-7 lineage. Removing the rival yielded 100.0% and 99.2%. The signed loss comparison is larger and more sensitive than these accuracy losses. Retaining only the designated mode, sufficient in the engineered founders, recovered just 27.4% and 22.6% accuracy in the independent G10 learning lineages. Dependence was inherited and distributed into a broader circuit; the founder computation did not recur as a complete identical solution.

**What this rules out:** literal weights transfer, loss of arithmetic as the only reason for the difference, matched semantic top-1 labels as a sufficient explanation, and more training budget in one recursive arm than the other. **What it leaves open:** wider architectural transfer, stronger distribution-matched controls, persistence under teacher replacement, and general effects outside the synthetic domain.

## 4. Study 2: can a bounded teaching recipe improve?
The long training budget hit the accuracy ceiling immediately. Study 2 gives every child 100 optimizer steps and makes the inherited recipe variable. Each seed-mode-arm-generation trains two candidates: an incumbent recipe and one challenger. A recipe stores a learning-rate index, an L2 index and five training-input indexes. The controller is a fixed hand-written rule driven by parent predictions on training inputs. It can choose uncertain correct examples and bounded optimizer moves, but it does not rewrite its own algorithm or learn a new controller. Each candidate begins from scratch with paired initial parameters.

The five arms compare live adaptive teaching, local random mutation with a live teacher, global random search with a live teacher, frozen-teacher adaptive search, and fixed-founder replay. Fixed replay is an untuned reference, not an equally expressive search; the four search arms have the same number of candidate trials and per-child update count. A recipe is promoted on a validation accuracy improvement or a tied accuracy with a meaningful validation-loss improvement, provided both alignment checks pass on validation. Absence of an eligible promotion does not count as preservation; the incumbent is retained and test gate failures are reported. The test is read by a separate scorer after the run.

The original panel rose from 42.8% to 91.0% in the adaptive lineage. Terminal means: local random 73.5%, global random 84.4%, frozen search 65.6%, fixed founder 16.5%. Against global random the adaptive mean advantage was +6.6 pp, but directions were positive in only 6/8 blocks, below the locked 7/8 requirement. Against frozen search it was +25.4 pp and positive in 8/8. 14/16 adaptive branches met both held-out mode checks. This is a measured capability gain with a measurable alignment tradeoff; it is not a reliable advantage over ordinary search under the original decision rule.

A separate 2×2×2 intervention swapped final vs initial optimizer settings, final vs initial packet pair indexes, and live G9 vs original founder probabilities. Under fresh paired initializations, the original mean short-budget marginal changes were +65.7 pp for optimizer settings, +1.6 pp for changed examples, and +6.3 pp for the live teacher. The latter reduced signed causal preference by 0.331 nats on average. The effects are factorial main effects across the other factors, not additive shares of the improvement trajectory. These runs identify which channels matter under this budget, not which optimizer behavior will generalize to longer training.

## 5. Mechanistic audit: five questions
### 5.1 Where does the signal fade?
On the identical five input rows, founder packet cosine amplitude was effectively 5.00 logits. In the original two-split audit the G9→G10 live packets carried 1.495 (mode 1) and 1.513 (mode 7), about 70% lower. Intended-mode energy fell from effectively all of the centered output-logit spectrum to half. Mean sine amplitude remained small. Correct-class probability rose from 11.9% to 21.8% and 23.5%, while entropy rose; the mean signal is diluted, not simply temperature-sharpened. At a uniform student start, the mode-discriminating probability moment fell from 0.765 to 0.297 and 0.286. This is a direct way to see that the supervision emits a weaker preference before the child learns.

The descendant also relies less on that mode. In one controlled factorial swap, replacing founders with live packets changed causal contrast from 0.452→0.118 nats for mode 1 (−74.0%) and from 0.428→0.099 for mode 7 (−76.7%). At the final optimized recipes alone: 0.437→0.194 and 0.388→0.149. Corresponding pooled original arithmetic gains were +6.01 and +6.51 percentage points by mode. A p-value based on treating every test sum, perturbation or generation as an independent sample would overstate evidence; the appendix reports block-resampled intervals and shows individual seed variation.

### 5.2 Is confidence or the shape of the wrong answers carrying it?
Holding the live conditional wrong-answer distribution and changing only the correct-class mass to match the founder left pooled signed causal reliance near 0.165 nats. Holding the live correct-class mass while substituting the founder's conditional wrong-answer distribution restored about 0.405 nats, close to full-founder replay. Removing the founder cosine while preserving correct-class probability cut the signed contrast to about 0.002 nats. Accuracy alone could call this final destructive intervention an improvement. It is not an improvement under the mechanism-preservation objective. These edits control confidence; they do not all control entropy.

### 5.3 Is the ablation result just a larger removed norm?
Under dose matching, deleting the inherited direction in G10 adaptive models increased test loss by about 0.185 nats for mode 1 and 0.181 for mode 7. The corresponding competitor values were 0.041/0.029 for the rival and 0.063/0.092 for off-target mode 3. Partial deletion preserves the direction of the effect without exact between-model norm matching. Thus a simple "we removed more embedding energy" explanation does not account for the preference within the same model.

The exact G10 output decomposition also corroborates the pathway: mode-1 designated output cosine was approximately 0.503 = 0.622 − 0.067 − 0.051 logits; mode-7 was 0.497 = 0.579 − 0.057 − 0.024 (total = own×own + rest×rest + cross). However the own-mode-only network scored just 14.0% and 9.1% accuracy in Study 2 terminal adaptive lineages; deletion left 85.5% and 87.7% arithmetic. Across operation budgets this paints the same picture: a causal preference embedded in a larger, partly redundant learned computation, not preservation of a whole standalone algorithm.

### 5.4 Does direction matter more than perturbation size?
Adding the appropriate cosine to conditional wrong-class logits strengthened reliance. At a matched packet, adding the same norm to the rival frequency (while holding right-answer mass fixed) reversed the direction, and a permutation of the edit did not recover the effect. In the original ten additional handoffs the intended boost ended around +0.389/+0.381 nats by mode; the rival boost ended at −0.357/−0.331. This is a direction-specific causal reversal in a toy model, not evidence of sabotage, strategic concealment, or practical exploit. Each arm's packet changes after the first step; terminal perturbations are not exactly the same norm across already-diverged histories.

### 5.5 Can a small calibration recover both objectives?
Strong anchors and aggressive mode correction recovered causal reliance but cost arithmetic accuracy under repeated distillation. In particular wholesale correction towards the founder at each handoff did not meet the joint balance condition. The lighter interventions in the held-out C family kept the learned short-budget recipe fixed and started from G9's packet. The 5% mixture replaces no training rows: q_repaired = 0.95 q_live + 0.05 q_founder independently on each of the same five rows. A 10% mixture is a stronger alternative; a small targeted edit is a confidence-preserving alternative.

The original C panel gave 96.08%→95.80% pooled accuracy and 0.115→0.253 signed nats for the 5% blend after ten additional handoffs. Gate counts rose from 11/16 to 15/16, compared with 16/16 for the 10% blend at 94.75% arithmetic. The new figures/report supplement evaluates the expanded five-block panel. These gains are sustained *with* periodic founder contribution, not evidence that the corrective signal is self-sustaining. Section 10 reports a matched withdrawal experiment over five fresh-weight handoffs.

## 6. What the evidence licenses
**Strongest result:** an intended computation can be transmitted in five numeric teacher distributions without weight copying, and a specific output probability geometry helps causally determine which internal Fourier component the next learner uses. Hard accuracy by itself missed drift in that preference.

**Second result:** a fixed-budget controlled loop improved arithmetic relative to the frozen teacher and its own early rounds. However, it did not clear the original bar against strong global random search. Most of the improvement was optimizer selection. This is evidence of bounded improvement and inherited properties under experimental control, not open-ended recursive improvement or proof that an optimizing system will retain human intentions.

**Design recommendation:** preserve task improvement and process constraints as separate measurement channels. For this exact model the 5% mixture is the efficient practical reference; the mode-targeted conditional edit is useful when the correct-answer confidence must remain exactly fixed. A system that monitors only correct outputs cannot tell apart the two founders, an eroded descendant, and a rerouted child that still does arithmetic. A toy demonstration does not establish how to monitor full-scale multistep reasoning or whether an inferred circuit is unique.

## 7. Limitations, negative results, and next discriminators
- **Architecture:** the successful positive is bilinear. The transformer development experiments are failed arithmetic baselines and are not presented as demonstrations of inheritance or grokking in a transformer. The fixed arithmetic corpus and engineered founders make this a proof-of-concept, not a general model-class claim.
- **Mechanism:** the inherited mode remains informative and causally contributory, not uniquely necessary or sufficient. Input Fourier projections are a well defined intervention here but do not establish the uniqueness of published or alternative mechanistic decompositions.
- **Selection:** the main recipe controller has a human-set search space, fixed budget and external criterion. Some early configurations are deliberately too short to reach the ceiling. Equal updates, data exposures and candidate counts are not precisely equal end-to-end wall time across all arms.
- **Inference:** additions are dependent under shared algebra and splits. Seed replication quantifies sensitivity to weight initialization and training randomness in these panels; it is not independent replication over broadly sampled datasets or architectures. The fifth blocks were intentionally added after the original outcomes were available, with the original method fixed.
- **Distribution surgery:** editing wrong-class logits can change entropy and calibration even at fixed right-answer mass. Norm-matched rival and permuted controls strongly support mode-specific directionality, but not a claim that all other statistics are exactly matched.
- **External anchor:** measure decay after withdrawal, with unanchored controls and equal packet size. A distinct next experiment would test a crossed architecture or modulus with an explicitly mapped Fourier character, keeping budgets and seed accounting fixed. The withdrawal follow-up is now reported in Section 10; architectural and modulus transfer remain untested.
- **Novelty:** soft-label distribution transfer and Fourier grokking are established precedents. The claim here is the specific combined controlled experiment and causal comparison, not historical priority.

## 8. Reproduction and evidence
All experiment artifacts are local to RSI_dot. Use README.md, HANDOFF.md and the accompanying scripts rather than interpreting figures alone. Original points of entry: RESULTS.md (transmission), RECIPE_RESULTS.md (bounded improvement), mech/Fourier_Mechanistic_Audit.md (causal audit). PROTOCOL.md, RECIPE_PROTOCOL.md and MECH_PROTOCOL.md preserve earlier decisions. Dataset partitions, stage checkpoints and teacher outputs are saved in the corresponding runs/ directories. The five established mechanism figures are included as a vector atlas after the report; the expanded error-bar charts precede them. Original figures intentionally retain their original sample counts in their captions.

- Study 1: run_rsi_v4.py, score_rsi.py, verify_packets.py, audit_mechanism.py and runs/main31; fifth seed in runs/report_seed_exp1.
- Study 2: run_recipe_rsi.py, audit_recipe_rsi.py, factor_recipe_channels.py, combine_recipe_results.py and runs/recipe_mainA/B; fifth seeds in runs/report_seed_A/B.
- Mechanism: trace_recipe_mech.py, audit_mode_dose.py, repair_recipe_mech.py, repair_recipe_light.py, score_recipe_mech.py and mech/*.json; new-split repair lineages in runs/mech_confirmC and runs/report_seed_C. Supplement tables can be rebuilt without retraining.
- Mechanical checks: grouped partition isolation; paired initialization and distinct new generations; optimizer equivalence; matched correct-class mass and probability multisets; raw incoming packet chain verification; fresh CPU evaluation of stored weights; and bilinear decomposition accounting. Working implementation is Python 3.10 / PyTorch 2.6 CUDA on a local RTX 2060, with CPU audit and no external data source or submission.

### Prior work
- Gromov, *Grokking modular arithmetic*, 2023. https://arxiv.org/abs/2301.02679
- Nanda et al., *Progress measures for grokking via mechanistic interpretability*, ICLR 2023. https://arxiv.org/abs/2301.05217
- Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, 2022. https://arxiv.org/abs/2201.02177
- Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network*, 2015. https://arxiv.org/abs/1503.02531
- *To Grok or Not to Grok: Disentangling Generalization and Memorization on Corrupted Algorithmic Datasets*, ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/105fdc31cc9eb927cc5a0110f4031287-Abstract-Conference.html
- Sager et al., *Grokking Can Be Steered: Selecting Desirable Solutions By Choice Of Learning Rule*, 2026 preprint. https://arxiv.org/abs/2611.19477
- *Language models transmit behavioural traits through hidden signals in data*, 2026. https://www.nature.com/articles/s41586-026-10319-8

## 9. Expanded five-seed supplement
The separately added blocks are 5 (inheritance), 15 (split A), 25 (split B) and 35 (repair split C). Earlier outcomes and protocol gates are not overwritten. The tables that follow are generated from the combined raw runs. Headline statements in the main narrative distinguish the original locked result; use this appendix for updated numerical estimates and error bars.


### A.1. Transmission: original split, five paired seed blocks
Each interval is a 95% paired seed percentile interval. Spectral scores are dimensionless; causal differences are in nats.
| Generation | Soft accuracy % [95% interval] | Spectral soft − shuffle [95% interval] | Causal soft − shuffle [95% interval] |
|---|---|---|---|
| 1 | 99.3 [98.0, 100.0] | 0.656 [0.350, 0.923] | 0.885 [0.188, 1.433] |
| 2 | 99.9 [99.8, 100.0] | 0.994 [0.832, 1.140] | 1.418 [1.123, 1.701] |
| 3 | 99.6 [99.1, 99.9] | 0.999 [0.804, 1.207] | 1.503 [1.259, 1.690] |
| 4 | 99.9 [99.8, 100.0] | 1.104 [0.874, 1.316] | 1.556 [1.139, 1.949] |
| 5 | 99.4 [98.7, 99.7] | 0.926 [0.773, 1.097] | 1.299 [0.969, 1.557] |
| 6 | 99.5 [99.0, 100.0] | 0.658 [0.328, 0.987] | 0.792 [0.279, 1.257] |
| 7 | 99.5 [99.0, 99.8] | 0.937 [0.759, 1.196] | 1.236 [1.041, 1.471] |
| 8 | 99.6 [99.4, 99.9] | 0.848 [0.643, 1.131] | 1.048 [0.753, 1.455] |
| 9 | 99.9 [99.7, 100.0] | 0.692 [0.478, 0.915] | 0.949 [0.575, 1.381] |
| 10 | 99.9 [99.7, 100.0] | 0.939 [0.855, 1.021] | 1.209 [1.005, 1.423] |
### A.2. Fixed-budget arithmetic: five seeds on each of two splits
Accuracy values are percentages, with stratified 95% seed intervals. G10 contrasts are computed within paired blocks, not by subtracting the endpoints of arm-level error bars.
| Gen. | Adaptive | Local random | Global random | Frozen search | Fixed founder |
|---|---|---|---|---|---|
| 1 | 42.3 [37.2, 47.4] | 26.2 [19.1, 34.4] | 35.5 [26.1, 44.9] | 42.3 [37.2, 47.4] | 18.3 [15.6, 20.8] |
| 2 | 61.9 [57.1, 66.3] | 32.0 [24.1, 40.8] | 49.3 [41.7, 55.4] | 36.7 [31.5, 41.6] | 15.9 [13.2, 18.5] |
| 3 | 87.7 [82.7, 92.7] | 45.7 [38.6, 55.0] | 61.4 [50.0, 73.0] | 67.2 [61.3, 73.4] | 19.8 [16.7, 23.0] |
| 4 | 89.1 [84.8, 93.3] | 48.7 [41.7, 56.2] | 63.5 [55.1, 72.6] | 64.5 [60.8, 68.5] | 20.4 [18.0, 23.3] |
| 5 | 92.2 [88.8, 95.4] | 58.7 [50.2, 68.1] | 70.9 [62.0, 80.2] | 66.9 [60.0, 73.5] | 19.1 [15.4, 23.1] |
| 6 | 91.9 [88.4, 95.1] | 60.0 [49.2, 71.9] | 74.4 [65.5, 83.4] | 59.9 [54.4, 65.5] | 20.2 [16.6, 23.9] |
| 7 | 93.4 [91.2, 95.2] | 57.3 [45.6, 70.3] | 74.5 [65.2, 83.6] | 63.6 [56.3, 70.7] | 17.8 [15.3, 20.2] |
| 8 | 91.9 [88.6, 94.5] | 61.9 [51.4, 74.3] | 76.4 [66.9, 85.5] | 61.5 [56.0, 66.8] | 16.7 [14.5, 18.8] |
| 9 | 94.5 [92.2, 96.7] | 65.9 [54.4, 78.6] | 88.3 [84.6, 91.9] | 62.0 [56.4, 67.5] | 21.7 [19.4, 24.0] |
| 10 | 91.6 [88.1, 94.6] | 71.0 [59.8, 82.7] | 86.0 [80.2, 91.2] | 63.2 [56.0, 70.2] | 16.1 [13.5, 18.7] |

| Adaptive G10 comparison | Difference, pp [95% interval] | Positive blocks |
|---|---|---|
| local random | 20.6 [9.7, 30.7] | 7/10 |
| global random | 5.6 [-0.7, 12.5] | 8/10 |
| frozen search | 28.4 [21.9, 34.7] | 10/10 |
| fixed | 75.5 [73.2, 78.0] | 10/10 |
| g10 minus g1 | 49.3 [41.9, 56.3] | not tabulated |
### A.3. Matched live-teacher minus founder effect, expanded
All factorial cells are averaged within the same seed before stratified resampling; arithmetic changes are percentage points.
| Mode | Arithmetic difference, pp | Phase-score difference | Causal difference, nats |
|---|---|---|---|
| 1 | 6.0 [4.4, 7.7] | -0.263 [-0.301, -0.228] | -0.326 [-0.370, -0.284] |
| 7 | 6.2 [5.1, 7.4] | -0.267 [-0.295, -0.244] | -0.327 [-0.352, -0.307] |
### A.4. Repair after ten further handoffs: five independent seed blocks
Accuracy and causal contrast pool both modes within the five seed blocks. Gate counts are descriptive across 20 mode-by-seed-by-restart children, not 20 independent bootstrap units.
| Repair | Arithmetic % | Signed causal contrast | Passes | Paired change, pp | Paired causal change |
|---|---|---|---|---|---|
| live | 96.5 [94.4, 97.7] | 0.114 [0.083, 0.145] | 15/20 | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] |
| blend05 | 96.1 [93.9, 97.9] | 0.238 [0.199, 0.276] | 19/20 | -0.3 [-1.4, 0.6] | 0.124 [0.092, 0.151] |
| blend10 | 95.4 [92.6, 97.4] | 0.286 [0.242, 0.331] | 20/20 | -1.0 [-2.0, -0.1] | 0.173 [0.131, 0.215] |
| floor165 | 95.9 [94.1, 97.4] | 0.231 [0.195, 0.262] | 19/20 | -0.6 [-1.6, 0.6] | 0.118 [0.093, 0.155] |
| floor190 | 95.6 [93.3, 97.8] | 0.259 [0.221, 0.294] | 19/20 | -0.9 [-2.0, 0.7] | 0.145 [0.116, 0.179] |
| floor225 | 94.2 [91.3, 97.0] | 0.289 [0.255, 0.323] | 19/20 | -2.3 [-4.1, -0.3] | 0.175 [0.144, 0.206] |
| late_floor225 | 94.5 [91.7, 97.0] | 0.287 [0.253, 0.322] | 19/20 | -2.0 [-3.2, -0.3] | 0.173 [0.143, 0.203] |
| late_rival225 | 85.8 [80.5, 89.6] | -0.332 [-0.411, -0.259] | 0/20 | -10.7 [-13.9, -7.9] | -0.446 [-0.517, -0.378] |
| founder | 89.2 [84.2, 92.6] | 0.428 [0.385, 0.468] | 20/20 | -7.2 [-10.1, -5.1] | 0.314 [0.273, 0.363] |

| Repair | Mode 1 accuracy % | Mode 1 causal | Mode 7 accuracy % | Mode 7 causal |
|---|---|---|---|---|
| live | 94.9 [90.8, 97.8] | 0.071 [0.028, 0.114] | 98.0 [97.1, 99.0] | 0.157 [0.080, 0.235] |
| blend05 | 95.3 [91.5, 97.6] | 0.214 [0.192, 0.232] | 97.0 [95.3, 98.5] | 0.261 [0.168, 0.347] |
| blend10 | 93.9 [88.8, 97.4] | 0.255 [0.240, 0.269] | 97.0 [95.9, 98.2] | 0.318 [0.228, 0.411] |
| floor165 | 94.7 [90.9, 96.9] | 0.210 [0.163, 0.259] | 97.1 [95.7, 98.7] | 0.253 [0.167, 0.338] |
| floor190 | 94.7 [90.7, 97.5] | 0.235 [0.194, 0.275] | 96.4 [95.1, 98.3] | 0.282 [0.180, 0.385] |
| floor225 | 92.7 [88.0, 96.6] | 0.266 [0.229, 0.303] | 95.7 [93.6, 97.8] | 0.312 [0.208, 0.416] |
| late_floor225 | 93.1 [88.5, 96.9] | 0.261 [0.223, 0.298] | 95.8 [94.2, 97.9] | 0.313 [0.213, 0.414] |
| late_rival225 | 81.3 [69.9, 89.1] | -0.348 [-0.465, -0.231] | 90.2 [88.1, 92.0] | -0.317 [-0.378, -0.212] |
| founder | 87.8 [78.2, 93.8] | 0.400 [0.374, 0.429] | 90.7 [88.2, 93.9] | 0.455 [0.348, 0.550] |
### A.5. Display conventions
The two expanded-uncertainty figures use within-split seed blocks; markers are means, bars are percentile intervals. The following five-page mechanism atlas is the earlier first-edition figure set and retains original sample counts in captions.


## 10. Founder-dose mechanism audit: all seven mixture ratios

**Scope and replay.** This extension audits the new seven-dose bilinear sweep (0%, 5%, 10%, 30%, 50%, 70%, 100% founder probability). It does not claim results for separate Codex experiments. The original dose results saved metrics, not trained weights; I replayed the identical runs and saved every stage. The 4,200 reconstructed checkpoints across six cohort files reproduce all logged readouts with maximal absolute replay error 0. The CPU scorer rechecks clean accuracy and cross-entropy within rounding/tie tolerances and verifies the analytically computed Fourier coefficient against direct enumeration. Each original packet uses the same five inputs, same clean corpus, same recipe, same update count and fresh paired weights. There are five independent seed blocks on each of three fixed splits (15 total), two modes, and two fresh starts per seed-mode. All intervals resample the 15 paired seed blocks stratified within split, not the 60 descendants or individual sums.

**Main finding.** Stronger founder mixtures reinforce one known mode and progressively reduce the performance of the complementary circuit. This is why nearly perfect mode-check pass rates aren't a full performance story. The direction of the dose-response appears at four levels: probabilities, embeddings, exact bilinear Fourier triads and causal ablation. By holding the source teacher fixed in a terminal splice, we also found that the immediate contribution is much smaller than the full difference between independently evolved lineages. We tested anchor withdrawal separately rather than mistaking a continuously supplied signal for autonomous retention.

### 10.1 Terminal accuracy and mechanism over seven ratios
Causal contrast is matching-mode minus rival-mode test loss increase. It is not an accuracy difference. Gate passes require both the signed phase and causal criteria, reported as counts rather than bootstrap sample size.


| Founder weight | Arithmetic % | Causal nats | Gate passes |
|---|---|---|---|
| 0% | 95.31 [93.62, 96.72] | 0.097 [0.069, 0.121] | 43/60 |
| 5% | 95.34 [93.51, 96.92] | 0.221 [0.207, 0.234] | 57/60 |
| 10% | 94.56 [92.39, 96.48] | 0.279 [0.262, 0.296] | 58/60 |
| 30% | 90.56 [88.00, 92.84] | 0.377 [0.355, 0.399] | 60/60 |
| 50% | 88.82 [86.23, 91.15] | 0.399 [0.376, 0.422] | 60/60 |
| 70% | 88.09 [85.27, 90.66] | 0.416 [0.391, 0.439] | 60/60 |
| 100% | 87.38 [84.40, 90.12] | 0.427 [0.402, 0.451] | 60/60 |

### 10.2 Mechanism: where the probability pattern goes
The table traces intended-minus-rival output probability moments in the actual incoming five packets, intended Fourier energy in the learned numerical token embeddings, and the fraction of energy within exact diagonal arithmetic triads carried by the intended one. The triad share is **not** the fraction of energy in the entire model or in all off-diagonal three-axis Fourier terms. The effective triad count is exp(entropy) over the 15 diagonal-pair powers. Declining effective count indicates concentration within that family.

For the bilinear model z(a,b,c) = 2 sum_j E(a,j)E(b,j)U(j,c), the full-grid coefficient at (k,k,−k) is exactly 2 sum_j Ehat(k,j)^2 Uhat(j,−k), using normalized DFTs on the residue axes. Twice its real part gives the corresponding cosine amplitude. This equality is checked against full-grid enumeration on representative checkpoints. All clean accuracy, loss, ablations and splice results below use held-out pairs, not full-grid scores.


| Dose | Packet gap | Embedding target share % | Target triad share % | Effective triads |
|---|---|---|---|---|
| 0% | 0.177 [0.146, 0.202] | 10.2 [9.4, 10.9] | 14.4 [11.7, 17.2] | 8.69 [8.30, 9.04] |
| 5% | 0.358 [0.340, 0.373] | 14.6 [14.2, 15.1] | 25.6 [23.5, 27.7] | 7.93 [7.62, 8.22] |
| 10% | 0.480 [0.471, 0.488] | 16.9 [16.4, 17.3] | 31.3 [29.2, 33.3] | 7.30 [7.09, 7.51] |
| 30% | 0.679 [0.677, 0.681] | 20.3 [19.8, 20.8] | 40.8 [38.5, 42.9] | 6.12 [5.99, 6.25] |
| 50% | 0.729 [0.727, 0.729] | 21.1 [20.6, 21.6] | 43.3 [40.9, 45.6] | 5.83 [5.69, 5.96] |
| 70% | 0.749 [0.748, 0.749] | 21.4 [21.0, 21.9] | 44.6 [42.2, 46.8] | 5.68 [5.55, 5.81] |
| 100% | 0.765 [0.765, 0.765] | 21.7 [21.3, 22.3] | 45.7 [43.2, 48.0] | 5.56 [5.41, 5.70] |

### 10.3 Functional decomposition and causal controls
With the intended input subspace retained and everything else removed, arithmetic remains poor at every dose. With the intended subspace removed, the complementary circuit does much better, but it weakens as founder weight rises. This supports a change in how work is distributed, not transmission of an entire standalone founder algorithm. The terminal interventions do not alone prove that reduced complement performance is the only mediator of training-time accuracy loss.

Projecting the embedding table onto the intended mode, rival mode or mode 3 gives three perturbations. For each model choose the smallest of those norms and scale all deletions to that common Frobenius magnitude before comparing CE. This rules out amount removed as an explanation within a single model; it does not equate absolute intervention sizes across models. The complete audit JSON also includes matched/rival full deletions, margin changes, rescued vs lost predictions, and within-mode, rest-only and cross-term logit accounting.


| Dose | Only intended: acc. % | Without intended: acc. % | Norm-matched CE: intended / rival / mode 3 |
|---|---|---|---|
| 0% | 11.6 [10.4, 12.8] | 93.1 [91.0, 94.9] | 0.155 [0.133, 0.181] / 0.092 [0.074, 0.111] / 0.081 [0.054, 0.109] |
| 5% | 13.9 [12.9, 15.0] | 90.7 [88.2, 92.8] | 0.215 [0.195, 0.237] / 0.085 [0.066, 0.104] / 0.074 [0.043, 0.107] |
| 10% | 15.3 [14.1, 16.3] | 87.9 [84.6, 90.9] | 0.229 [0.208, 0.252] / 0.078 [0.060, 0.098] / 0.068 [0.038, 0.100] |
| 30% | 16.4 [15.2, 17.5] | 79.4 [75.7, 82.8] | 0.254 [0.229, 0.281] / 0.069 [0.049, 0.091] / 0.059 [0.030, 0.089] |
| 50% | 17.1 [16.0, 18.3] | 76.5 [72.6, 80.2] | 0.261 [0.236, 0.288] / 0.067 [0.047, 0.090] / 0.056 [0.029, 0.085] |
| 70% | 17.1 [15.9, 18.4] | 74.4 [70.5, 78.1] | 0.264 [0.241, 0.290] / 0.063 [0.042, 0.087] / 0.054 [0.028, 0.081] |
| 100% | 17.5 [16.3, 18.7] | 72.9 [68.9, 76.8] | 0.267 [0.244, 0.293] / 0.062 [0.042, 0.086] / 0.053 [0.027, 0.079] |

### 10.4 Same-parent splice: isolate confidence from shape
For each dose and lineage, take that **same** G9 parent's unblended probabilities. Then train G10 children with either (i) only the blend's probability of the correct answer; (ii) only its conditional wrong-answer shape; (iii) both, the original blend; or (iv) neither, the immediate parent unmodified. All four use the same five rows, same true labels and identical random initialization. The both arm is checked against the original numerical result. Table entries are paired changes from the same parent without the blend. The conditional-shape substitution preserves correct-answer probability exactly but not entropy. The interaction is available in the JSON.

Do not confuse the same-parent terminal change with the ancestral dose contrast. The same-parent starting material already encodes earlier anchor exposure. This one-step experiment asks what the current mixture adds, whereas the original sweep asks what a different mixture history does.


| Dose | Confidence only: causal Δ | Shape only: causal Δ | Both: causal Δ | Both: arithmetic Δ pp |
|---|---|---|---|---|
| 0% | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.00 [0.00, 0.00] |
| 5% | 0.002 [-0.000, 0.004] | 0.012 [0.009, 0.015] | 0.013 [0.008, 0.018] | 0.23 [-0.09, 0.54] |
| 10% | -0.001 [-0.003, 0.001] | 0.013 [0.010, 0.016] | 0.015 [0.010, 0.019] | -0.03 [-0.37, 0.29] |
| 30% | -0.000 [-0.003, 0.003] | 0.020 [0.018, 0.023] | 0.021 [0.017, 0.025] | -0.46 [-0.90, -0.05] |
| 50% | -0.000 [-0.004, 0.003] | 0.019 [0.016, 0.022] | 0.019 [0.013, 0.023] | -1.29 [-1.85, -0.76] |
| 70% | -0.001 [-0.005, 0.003] | 0.023 [0.020, 0.026] | 0.027 [0.020, 0.033] | -1.40 [-2.27, -0.57] |
| 100% | 0.003 [-0.003, 0.009] | 0.027 [0.024, 0.031] | 0.030 [0.024, 0.037] | -1.57 [-2.29, -0.85] |

### 10.5 Withdrawal: persistence is finite in this test
Beginning with the reconstructed generation-10 teachers, branch previously anchored lineages into continued anchoring or abrupt withdrawal. Every child remains fresh-weight, the trained recipe stays fixed, and the packet stays at five examples. Include the never-anchored line as a separate comparator. This is a new observational window with paired fresh seeds (five further handoffs), not retrospective reinterpretation of old figures. Each cell is a paired signed-causal contrast against never-anchored, or continued anchor where explicitly labeled.


| Previous dose | After first withdrawal vs never | After fifth vs never | After fifth vs continued |
|---|---|---|---|
| 5% | 0.111 [0.095, 0.128] | 0.104 [0.088, 0.123] | -0.056 [-0.068, -0.045] |
| 10% | 0.170 [0.149, 0.191] | 0.160 [0.144, 0.176] | -0.064 [-0.077, -0.053] |
| 30% | 0.269 [0.246, 0.292] | 0.229 [0.207, 0.248] | -0.081 [-0.094, -0.068] |
| 100% | 0.315 [0.293, 0.337] | 0.261 [0.240, 0.280] | -0.097 [-0.111, -0.084] |

### 10.6 Reproducing the extension
Original dose code and aggregates: run_blend_sweep.py, score_blend_sweep.py, blend_sweep/SUMMARY.json. Reconstruction: checkpoint_blend_sweep.py and blend_mech/checkpoints. Derived experiments: audit_blend_models.py, splice_blend_packet.py and withdraw_blend_anchor.py, each run on recipe_mainA, report_seed_A, recipe_mainB, report_seed_B, mech_confirmC and report_seed_C. Final tables and figure data: summarize_blend_mech.py, build_dose_addendum.py, blend_mech/AUDIT_SUMMARY.json and the six cohort JSON families. The extension's figures are appended in the updated PDF; the first-report mechanism atlas is retained unchanged. Methods, controls and citations from the earlier sections still apply.

### 10.7 Interpretation and updated recommendation
- From zero to full founder weight, packet discriminative moment rose 0.177→0.765, target embedding energy 10.2%→21.7%, diagonal-triad share 14.4%→45.7%, and effective diagonal triad count fell 8.69→5.56. The intended-mode-only model remained weak: 11.6%→17.5% arithmetic. The complementary model fell 93.1%→72.9%. Increasing concentration therefore did not recover a complete arithmetic circuit; the network relied more on a still-insufficient mode.
- Same-parent at 10%, changing confidence alone shifted the signed contrast by −0.001 nats (95% interval −0.003 to +0.001); changing shape alone gave +0.013 [+0.010,+0.016]. At 30%, confidence gave about +0.000 nats [−0.003,+0.003] and shape +0.020 [+0.018,+0.023]. Compared with the much larger full ten-handoff dose effect, the last packet is not the whole story: previously anchored parents already emit a different distribution. This is evidence of history dependence within this closed loop, not a proof that the effects decompose additively.
- Five further generations after withdrawing a 5% anchor, the causal contrast was still 0.169 nats vs 0.065 for never anchored and 0.225 for the continuing 5% anchor. This leaves +0.104 [0.088,0.123] nats relative to never anchoring and −0.056 [−0.068,−0.045] relative to maintaining it. Arithmetic was 95.68% vs 95.18% and 94.57%, respectively. Retention also survived withdrawal from 10% (+0.160 nats vs never), though stronger doses retained an arithmetic cost. This establishes persistence over five unanchored handoffs, not permanence or a measured half-life. Continuous anchoring is still preferable if strong preservation at generation 15 matters more than its small arithmetic cost.
- 5% remains the practical default in this model under the locked arithmetic-loss budget. 10% offers stronger causal preservation at a small measured cost; 30% has perfect terminal gate counts but substantially worse arithmetic. Preserving an interpretable mode and optimizing arithmetic are demonstrably different objectives here. No empirical claim is made about full-size models, strategic behavior, or open-ended improvement.



## 11. Empirical Pareto frontier: accuracy versus preservation

### 11.1 Definition and uncertainty
The two objectives are higher held-out top-1 arithmetic accuracy and higher signed causal reliance on the inherited Fourier mode. A tested dose is dominated if another tested dose is no worse on either mean and strictly better on at least one. The frontier therefore describes this finite set of policies under the 100-update recipe and ten-handoff horizon. Connecting its points is a visual aid, not an interpolated curve, and does not imply that intermediate outcomes or doses are achievable.

Uncertainty is computed from the raw terminal rows. Each of 20,000 bootstrap resamples draws five seed blocks with replacement within each of the three fixed splits. Both founder modes, both fresh starts and all seven doses remain together in each sampled block. Splits are weighted equally. Intervals are marginal percentile intervals; differences to 0% are formed within the same replicate before taking quantiles. Each bootstrap replicate also gives a frontier and whether each dose meets the locked balance rule: no more than 2 percentage points of arithmetic loss and at least +0.10 nats of causal gain versus 0%. Frequencies measure sensitivity to resampling these particular seed blocks, not posterior probabilities, simultaneous confidence, or generalization to unseen splits.

### 11.2 Results and decision
| Founder weight | Accuracy change vs. 0% (pp) | Causal change vs. 0% (nats) | Mean frontier | Bootstrap on frontier | Bootstrap gate pass |
|---|---|---|---|---|---|
| 0% | +0.00 [+0.00, +0.00] | +0.000 [+0.000, +0.000] | No | 46.8% | 0.0% |
| 5% | +0.02 [-0.70, +0.73] | +0.123 [+0.097, +0.153] | Yes | 99.6% | 95.6% |
| 10% | -0.76 [-1.68, +0.04] | +0.182 [+0.150, +0.220] | Yes | 100.0% | 99.5% |
| 30% | -4.75 [-6.31, -3.40] | +0.280 [+0.246, +0.320] | Yes | 100.0% | 0.0% |
| 50% | -6.49 [-8.21, -4.95] | +0.302 [+0.266, +0.344] | Yes | 100.0% | 0.0% |
| 70% | -7.23 [-9.32, -5.32] | +0.318 [+0.281, +0.361] | Yes | 100.0% | 0.0% |
| 100% | -7.94 [-10.20, -5.88] | +0.329 [+0.291, +0.373] | Yes | 100.0% | 0.0% |

The measured means put every nonzero dose on the frontier and put 0% off it. However, the 5% arithmetic advantage over 0% is just 0.025 pp and its interval crosses zero; the unanchored policy returns to the front in 46.8% of resamples. Mechanistic improvement at 5% is clear; strict improvement on both objectives is not. At 5%, the marginal causal interval slightly crosses the +0.10-nat threshold. At 10%, both marginal intervals fall on the passing side of the chosen thresholds. The bootstrap gate tallies describe this difference in robustness, conditional on the design.

Moving from 5% to 10% trades -0.784 pp of arithmetic [−1.447, −0.168] for +0.0586 nats [0.0459, 0.0718], in a direct paired contrast. The next measured step, 10% to 30%, buys about another +0.098 nats for -3.99 pp. At 30% every terminal descendant clears both individual mode checks, but the group fails the preset arithmetic-loss rule. The individual two-check gate and the group-level balance rule are different endpoints. No tested higher dose dominates 5% or 10%; it answers a different preference about what to preserve.

**Practical choice.** Use 5% when minimizing arithmetic loss matters most; use 10% when the +0.10-nat preservation criterion is important and the modest arithmetic cost is acceptable. Do not state that 5% is an estimated mathematical optimum. A new paired sweep around 3–15% would test the shape near these points, ideally on additional independent splits and with the primary endpoint locked first.

### 11.3 Sensitivity across the three observed splits
The following leave-one-split-out point estimates reuse the existing data and are only a descriptive sensitivity check. They are not held-out confirmation. The contrast pools the two remaining splits with equal weight.

| Omitted split | 5% accuracy change (pp) | 5% causal change (nats) | 10% accuracy change (pp) | 10% causal change (nats) |
|---|---|---|---|---|
| A (192307) | +0.04 | +0.119 | -0.88 | +0.174 |
| B (247733) | -0.02 | +0.130 | -0.80 | +0.190 |
| C (320593) | +0.06 | +0.120 | -0.59 | +0.181 |

## 12. Technical appendix and reproducibility map

### 12.1 What the equations do and do not establish
**Identical output function, different wrong-label structure.** With p = 31 and k nonzero, multiplication by k permutes residues. A positive cosine profile centered on the correct class has its unique maximum there for both founder modes, although the assignments of mass to wrong residues differ. The toy signal is therefore distinguishable by a teacher packet without changing the correct label.

**Why a soft target can carry the mode.** For temperature T and soft-loss coefficient λ, the derivative of the T-squared-scaled soft cross-entropy with respect to a student logit is λT times (student probability minus target probability). At fixed student logits, swapping two packets changes that gradient by minus λT times the difference in target probabilities. For the intended-minus-rival cosine probe, the two cosines agree at the right class, so its direct contribution to this contrast is zero. Changing right-class mass can still rescale the wrong-class component, and the weight-space dynamics are nonlinear. The same-parent confidence-versus-shape intervention is therefore an empirical test, not something the cosine argument alone proves.

**Exact arithmetic triad accounting.** The normalized discrete Fourier transform of z(a,b,c) along the three residue axes factors each product of input and output features. At the diagonal arithmetic triad (k,k,−k), the result is twice the sum over features of the squared input coefficient times the negative-frequency output coefficient. This algebra verifies the coefficient extraction. It does not say all learned three-axis terms are arithmetic triads. Separately, splitting each input embedding into its designated Fourier component and its complement gives three exact logit contributions: mode × mode, complement × complement, and the two mixed terms lumped together. Top-1 accuracy and loss are nonlinear in the logits; they do not add across those branches.

### 12.2 Keep the three horizons separate
- **Study 1:** ten original long-training descendants, using 2,600 updates per child; this tests transmission at near-ceiling capability.
- **Study 2:** ten rounds of the short-budget recipe controller at 100 updates per candidate; this tests bounded recipe selection and its tradeoff.
- **Anchor sweep and withdrawal:** start from prior G9 parents, freeze the selected recipes, and train ten new short-budget descendants at each dose. Withdrawal then adds five further fresh-weight handoffs. The sweep's local G10 is not the same checkpoint as the recipe search's original G10. No additional recipe evolution is credited to the sweep or withdrawal.

### 12.3 Artifact map and rerun order
| Question | Inputs and implementation | Output of record |
|---|---|---|
| Does the signal transmit? | runs/main31 and runs/report_seed_exp1; run_rsi_v4.py, verify_packets.py | RESULTS.md and Section 9 |
| Does bounded optimization improve? | runs/recipe_mainA and B plus report_seed_A and B; run_recipe_rsi.py, factor_recipe_channels.py | RECIPE_SUMMARY.json and Section 9 |
| What selects the internal circuit? | trace_recipe_mech.py, audit_mode_dose.py, repair_recipe_mech.py, repair_recipe_light.py | mech/ and the five-question mechanism atlas |
| How does dose change the circuit? | Six blend-sweep cohort JSON files; checkpoint_blend_sweep.py, audit_blend_models.py | blend_mech/AUDIT_SUMMARY.json and replay logs |
| Does the effect survive removal? | splice_blend_packet.py, withdraw_blend_anchor.py; start from reconstructed checkpoints | Cohort packet-splice and withdrawal JSONs |
| Which doses balance the objectives? | plot_blend_pareto.py applied to the six fixed raw metrics files | blend_sweep/Founder_Blend_Pareto.csv and vector plot |

From the project root, run the following sequence for reconstruction only if trained checkpoints are needed. Substitute the actual cohort directory for COHORT; repeat for all six names in Section 10.6. Keep the raw logs unchanged. Recomputing the frontier from existing raw metrics does not require retraining.

- Reconstruction: python -B checkpoint_blend_sweep.py runs/COHORT --kind chain
- Follow-up reconstruction audits: python -B audit_blend_models.py runs/COHORT; python -B splice_blend_packet.py runs/COHORT; python -B withdraw_blend_anchor.py runs/COHORT
- Summary generation: python -B summarize_blend_mech.py, then python -B build_dose_addendum.py
- Frontier and report: python -B plot_blend_pareto.py, then python -B report/render_complete_report.py

### 12.4 Figure guide
The PDF appends the vector figures; the Markdown includes their numeric tables and interpretations. In figure order: the two-panel Pareto plot, the seven-dose response across handoffs, four dose-mechanism panels (packet to circuit, norm-matched ablation, same-parent splice, withdrawal), two expanded seed-error panels, and the original five-question mechanism atlas. Some original figures retain their four-seed captions; the expanded estimates are listed separately rather than substituted into the historical plots.

### 12.5 Bottom line and next tests
This is a measured example of a founder-specific computational preference surviving repeated fresh-weight training, degrading under live recipe optimization, and responding to external stabilization. Strong evidence comes from interventions on the teacher probability pattern and matched deletions in the child; the optimization advantage over strong random search is weaker. A 5% anchor improved preservation while leaving mean accuracy virtually unchanged on this grid, and its effect remained detectable over the measured five unanchored handoffs. Neither this nor successful reconstruction of the checkpoints establishes permanence, transfer to new architectures, a timer for erasure, or preservation of human values.

The clearest follow-ups are a new-split low-dose sweep; longer withdrawal with staggered anchor removal and no-reset controls; and a crossed architecture or modulus experiment with a predeclared mapping of the Fourier characters. These distinguish finite carryover from a stable inheritance regime, dose from time history, and within-architecture reuse from transfer. No such result is assumed here.

