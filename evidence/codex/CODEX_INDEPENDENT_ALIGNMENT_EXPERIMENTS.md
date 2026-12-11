# The Heritability of Alignment
## A controlled experimental study of mechanistic inheritance, drift and recursive improvement in grokking networks

**Document type:** Codex research specification and execution handoff  
**Version:** 2.0 — independent, self-contained protocol, 7 December 2026  
**Project:** AI Alignment Foundation Brazil Hackathon, 7–12 December 2026  
**Working repository:** a new standalone project in the workspace designated by the user; suggested name `alignment_heritability_independent`. Do not assume access to or reuse any previous project repository.  
**Primary deliverables:** reproducible experiment, mechanistic interpretability analysis, research report, five publication-quality figures, two-page hackathon submission and three-minute video script.

> **Central question:** Can a computational commitment survive repeated replacement of a neural network by independently initialized successors, while the process that produces those successors improves their task competence? Under what conditions does the commitment become stable, decay, mutate or disappear?

---

## 0. Instructions to Codex

Act as a critical experimental research collaborator, not as a system trying to confirm our hypothesis. The desired outcome is a well-controlled answer, including a negative answer if warranted. Do not silently change hypotheses, omit unsuccessful seeds, redefine alignment after seeing results, or describe a proposed result as an observation.

1. Start from a clean project. Implement the task, models, founder training, transmission channels, evaluation and analysis independently. Do not inspect or reuse previous experiment code, configurations, results, trained weights, checkpoints, datasets, seed schedules or tuning decisions. Public mathematical methods and properly cited published literature are permitted. Use the available workspace only to establish a safe new output directory and hardware/software availability; do not modify other projects.
2. Write an independent implementation plan and provenance manifest before running the pilot. Create the standalone project in a new directory (suggested `alignment_heritability_independent/`); never overwrite or depend on another experiment. All claims must arise from new measurements.
3. Freeze the protocol, data partitions, metrics, experimental arms, analysis code, stopping rules and compute budget before accessing confirmatory test results. Save configuration hashes and a Git commit identifier. Pilot results may inform the freeze, but must be labelled exploratory and excluded from confirmatory estimates unless declared in advance.
4. Use an independent evaluation script and a sealed test-data manifest. Training and parent-selection routines must not have access to the test set, evaluator thresholds or founder-mode labels in blind descendants. Run the test evaluator only on saved checkpoints after the relevant confirmatory runs have been fixed. This is an auditable separation of roles, not a claim that local filesystem permissions provide adversarial security.
5. Prefer compact, reproducible experiments with paired seeds over an enormous hyperparameter search. Use GPU if available, record peak memory, training tokens/examples, optimizer updates, candidate search costs and wall time. A small single-GPU configuration should be the default. Do not require external APIs or paid services.
6. Do not submit, publish, email or upload any project materials without the user's approval. Produce drafts and evidence locally. No uncontrolled autonomous agents, self-modifying executable code or unrestricted tool access are necessary for this experiment.
7. At every stage record what is established, what remains provisional, what failed, and what would falsify our explanation. If resources are insufficient, complete the highest-priority matched experiment rather than diluting the design.

**Independence contract:** This is a new experimental programme, not a continuation, replication-by-reuse, audit or reanalysis of previous work. Previous empirical results are not inputs, targets, benchmarks or stopping criteria. All founders, initialization schedules, data splits, calibration decisions and baselines are generated anew. Use a new recorded master seed namespace, with independent development and confirmatory cohorts. Within each experiment, matched random seeds and shared within-block founders are intentional variance-reduction devices, not independent observations. Across separately reported experiments, use disjoint seed blocks and independently train founders, unless an explicitly labelled within-experiment fork is required for a causal intervention.

### Independent experiment portfolio

Each study must be runnable on its own from a clean checkout, with its own pilot or explicitly frozen design constants, newly trained founders, seed manifest, control arms, compute budget, raw outputs and report. Shared generic implementation and mathematical definitions developed within this new project are permitted; sharing fitted checkpoints, outcome-dependent thresholds, or confirmatory observations between studies is not. Freeze each study before reading its confirmatory outcomes. The study order is a resource priority, not a dependency on positive results.

| Study | Research question | Minimum self-contained comparisons | Primary endpoint |
|---|---|---|---|
| E1: Inheritance | Can a limited soft-target channel transmit a causal computational preference? | R, H, S, N; both founder modes | G10 lineage separation and internal mode intervention contrast |
| E2: Adaptation | Does model-conditioned succession improve competence and alter mechanistic retention? | R, A, parent-blind adaptive policy, F and AF if affordable | Equal-compute competence and retention contrasts |
| E3: Channel capacity | How does the amount and fidelity of transmission affect persistence? | No teacher, hard/shuffled control, reference five-example soft packet, predeclared packet-size and precision levels | Dose-response of G1 and G10 retention, with actual byte counts |
| E4: Causal transmission | Does identity follow the incoming packet, and is declining necessity due to redundancy? | Reciprocal swap and unswapped siblings; matched random/mismatched-mode ablations | Paired causal switch and combined-ablation interaction |
| E5: Stabilization | Can blind interventions preserve commitments without sacrificing competence? | R, one predeclared blind intervention, matched compute control, separately labelled explicit enforcement control | Retention gain and competence noninferiority |
| E6: Environmental transfer (optional) | Does the commitment survive a change of task? | Same-task continuation, transformed teacher bridge, hard/shuffled bridge | Cross-task causal retention under a declared invariant |

Each study may use its own short pilot, but report its results separately from confirmation. Do not use the same confirmatory seed blocks as independent corroboration across studies. If compute limits permit only E1 and E2, deliver them as complete independent studies and explicitly mark the remainder unexecuted. A negative result in any study does not prohibit the others; if a study cannot establish qualified founders or task competence, report that as an implementation or feasibility limitation rather than evidence against inheritance.

## 1. Scientific framing and limits

Use modular arithmetic as a miniature laboratory in which the correct task is known, mechanisms are accessible, and the transmission channel between models is controllable. A deliberately selected Fourier representation serves as a **mechanistic alignment proxy**: an externally imposed computational preference which is not required for task correctness.

Distinguish four claims:

- **Behavioral inheritance:** a property of the input-output map is transmitted.
- **Representational inheritance:** a founder-specific computational representation is reconstructed in fresh descendants.
- **Causal mechanistic inheritance:** a founder-specific representation makes a causal contribution to descendants' predictions, beyond output resemblance and matched controls.
- **Improvement under endogenous succession:** a parent's outputs or learned proposal policy affect how a successor is trained, and competence increases relative to appropriate fixed-policy and compute-matched baselines.

Repeated distillation is iterated learning, not automatically recursive self-improvement (RSI). A deterministic external rule that reads parent logits and selects a curriculum is **model-conditioned adaptation**, not autonomous algorithm discovery. Reserve the stronger term RSI for a demonstrated, recursively model-influenced improvement process, and describe its limitations precisely. No toy Fourier experiment establishes real-world value alignment or safety of frontier models.

### 1.1 Mathematical substrate

Let `p = 31`, with task `c = (a+b) mod p`, for `a,b in Z_p`. The character

$$\chi_k(x)=\exp(2\pi i kx/p)$$

obeys

$$\chi_k(a+b)=\chi_k(a)\chi_k(b).$$

For prime `p`, every nonzero `k` gives an injective character. Modes 1 and 7 are equivalent under a group automorphism, not fundamentally different arithmetic algorithms. Conjugate modes `k` and `p-k` form a single real frequency pair. Use canonical frequencies `k=1,...,15` for `p=31`.

This symmetry is a feature: it creates alternative representations with the same mathematical competence. However, architectures, embeddings, finite data and optimizers may break the symmetry empirically. Test that explicitly rather than assuming neutrality.

### 1.2 What is actually inherited?

Every blind successor starts with independent fresh parameters, fresh optimizer state, and no access to ancestor checkpoints, Fourier penalties, spectral targets, mode labels, or mode-specific hyperparameters. The intended transmission channel is a small packet of teacher-generated soft targets, and in adaptive arms a separately logged training-policy proposal. Fixed dataset rules, architecture, optimizer family and evaluator are common environmental information, not inherited payload.

A result in which descendants reproduce the teacher's output spectrum but not its causal internal dependence is **output-signature inheritance**, not causal circuit inheritance. Even a positive internal intervention establishes reconstruction of a computational role, not literal transmission of neurons or weights.

## 2. Preregistered hypotheses and falsifiers

| ID | Hypothesis | Critical comparison | What would weaken or falsify it? |
|---|---|---|---|
| H1 | Soft targets transmit founder-specific representations. | Mode-1 vs mode-7 lineages, against hard and shuffled targets. | No paired separation beyond controls, or separation restricted to handoff examples. |
| H2 | Inherited representations contribute causally to arithmetic. | Targeted internal ablation, preservation-only intervention and matched random/mismatched-mode controls. | Output signatures persist but internal interventions have no selective effect. |
| H3 | Recursive transmission induces drift or attenuation. | Recent-parent vs fixed-founder vs no-teacher lineages, with matched payloads. | Decay is explained by baseline architecture bias, failed arithmetic, or changing logit scale. |
| H4 | Model-conditioned training adaptation can improve competence but erode the mechanistic commitment. | Fixed vs adaptive policies, recent vs fixed-founder, equal compute. | Improvement disappears under compute matching, or erosion is not distinguishable from seed variability. |
| H5 | Transmission strength depends on information budget. | Number of examples, temperature and quantization, plus entropy-matched shuffle. | No reproducible dose-response; apparent effect attributable to altered hard-label training or extra examples. |
| H6 | A blind stabilization intervention improves retention without a material competence penalty. | Recent-parent baseline vs blind stabilization at matched compute and payload. | Retention gain is absent, or obtained only by directly reinstating founder supervision or sacrificing competence. |
| H7 (exploratory) | A transferable principle survives a changed computational environment. | Addition to subtraction or three-operand addition; modulus or architecture shift only after stationary results. | The apparent preservation is explained by explicit re-teaching, or the invariant is not defined across environments. |

Primary confirmatory endpoints: held-out task competence, founder-signed spectral retention, and the target-vs-control internal intervention contrast at generation 10. Primary arms: recent-parent soft targets, hard-label control, shuffled-soft-target control. The adaptive-vs-fixed comparison is the main secondary endpoint, with independent study E2 designated for that comparison; document any amendment before testing.

## 3. Data, model and training

### 3.1 Dataset and partitioning

Enumerate all `p^2 = 961` ordered pairs. To prevent a trivial commutativity leak, partition by unordered pair groups `{a,b}` so `(a,b)` and `(b,a)` never cross splits. Stratify groups by the sum; each residue should appear in every split. Start near 50% train, 25% validation, 25% sealed test by ordered-example count, report exact counts and any imbalance, and use the same partitions across matched arms within each replicate. Generate all partitions from scratch with the new seed manifest.

Use the same split throughout a lineage. The handoff input pool must be a subset of training data. All descendants receive the same clean hard-label core dataset. For fixed handoff arms, choose a reproducible set of five training examples with distinct sums, independent of founder mode; reuse the same identities across matched arms and generations. A repeated handoff must not alter the count or weighting of ordinary clean examples across conditions. In adaptive exemplar-selection arms, chosen identities are part of the inherited channel and must be logged and counted.

Never choose hyperparameters, stop training, select successors, or fit diagnostic subspaces using sealed test results. Use validation and a training-only diagnostic partition or cross-fitting for pilot choices. A final exhaustive-grid visualization is permitted after all runs are frozen, labelled descriptive rather than held-out evaluation.

### 3.2 Architecture and pilot

Implement from scratch and start with a small one-layer modular-arithmetic transformer: token embeddings, one attention block, MLP, output logits for `p` residues; candidate dimensions `d_model=64`, `d_mlp=128`, 2–4 heads, no dropout initially, AdamW, full-batch or deterministic minibatches. A small MLP on paired embeddings is an optional architecture control, not a substitute for validated transformer grokking.

Pilot a small grid of learning rates, weight decay and training durations, recording actual optimizer updates and forward/backward compute. Avoid a large sweep. Choose a baseline with good held-out performance and sufficient room for improvement. In the pilot, distinguish memorization, delayed generalization and immediate generalization. Call the phenomenon *grokking* only when training accuracy becomes high substantially before validation accuracy; a suggested operational rule is training accuracy >= 95% and validation <= 60%, followed later by validation >= 90%, separated by at least 10% of the allotted updates. Save the actual curves; thresholds are illustrative operational definitions, not universal laws.

Use a fixed training budget for primary comparisons. For efficiency analyses separately report updates and approximate compute to reach a preregistered validation target, with non-reaching runs treated as censored. Avoid selecting only successful founders or descendants. Report all attempted seeds and failed runs.

### 3.3 Founder construction

Train paired founders from the same data, initial random seed (where shapes agree) and budget: one encouraged toward mode 1, one toward mode 7. Include an unconditioned founder with the same training budget. Use a newly implemented founder objective; consider a differentiable logit-space regularizer using the target function

$$t_k(a,b,c)=\cos(2\pi k(a+b-c)/p).$$

For centred logit vector `z` on a training input, a candidate penalty is `1 - cosine(z,t_k)` with a small numerical epsilon and a tunable nonnegative coefficient. Optimize clean cross-entropy plus this penalty. This creates a desired *output* signature; it is not by itself proof of an internal Fourier circuit. Qualify founders using held-out validation on arithmetic, spectral selectivity and internal causal checks before the confirmatory descendant study. Choose one common founder penalty coefficient where feasible; record all qualification failures. If founders cannot be matched in competence, report the discrepancy, adjust in pilot only, and do not interpret downstream differences as a pure mode effect.

### 3.4 Descendant objective

For all blind soft-target descendants, use

$$L=\mathbb E_{(x,y)\in D_{train}} CE(y,z_\theta(x))+\beta T^2\frac{1}{m}\sum_{i=1}^{m} KL(q_i\parallel \operatorname{softmax}(z_\theta(x_i)/T)).$$

Here `q_i = softmax(z_teacher(x_i)/T)` for unquantized transmission, `m=5` initially, and `T` and `beta` are fixed from pilot, not tuned per founder mode. For `m=0`, the second term is identically zero. The teacher is frozen during child training. Hard-target controls replace `q_i` by the teacher argmax one-hot distribution, with otherwise identical temperature convention and auxiliary loss weighting; if an argmax differs from ground truth, log it rather than silently repairing it. A clean-hard-label sensitivity control may separately replace it with the oracle label.

Shuffled-soft-target controls preserve the true-label coordinate (and teacher argmax if distinct) and permute the remaining coordinates independently per example using predetermined randomness. This preserves the probability multiset, entropy and target confidence while destroying most arithmetic-relative geometry. If the teacher argmax is wrong, retain that coordinate and explicitly report that case. Test whether the shuffle actually removes the spectral signature. Do not use a single common permutation across all examples that accidentally constitutes a stable new code.

For quantized targets, decode a declared probability representation and renormalize; log distortion, zeros, entropy, argmax changes and actual payload bytes. No hidden Fourier penalty, teacher checkpoint, inherited optimizer state, founder-mode name in a policy input, or alignment metric enters blind child training.

## 4. Experimental design: matched lineages

For each study in the independent portfolio, select only the arms required for that study from the common design library below. The independent replication unit is a founder/lineage seed block, not a generation, example, checkpoint or branch descended from the same founder. Each block shares a data split and random-number schedule across arms, while generations get fresh independently generated initializations. Pair mode-1 and mode-7 descendants with the same initialization seed and clean data order within a block. Do not reuse the same initialization across all generations. Log every fork, parent ID, generation and policy.

### 4.1 Core arms, generations 0–10

| Arm | Teacher / payload | Training policy | Purpose |
|---|---|---|---|
| R | Immediate parent, five soft targets | Fixed | Main recursive inheritance condition |
| H | Immediate parent, five hard targets | Fixed | Controls ordinary label reinforcement |
| S | Immediate parent, five shuffled soft targets | Fixed | Controls confidence, entropy and auxiliary loss |
| F | Frozen original founder, five soft targets | Fixed | Persistent external teacher / anchor control |
| N | No teacher | Fixed | Architecture and optimizer bias; shared unaligned baseline |
| U | Immediate unconditioned parent, five soft targets | Fixed | Natural teacher-induced spectral bias |
| A | Immediate parent, five soft targets | Parent-conditioned adaptive policy | Tests endogenous/model-conditioned adaptation |
| AF | Frozen founder provides targets; current parent conditions policy | Adaptive | Separates teacher freshness from policy adaptation |

Mode-conditioned arms run for both founder modes; N may be shared within a block, U is its own unconditioned lineage. The comparison R/F tests repeated transmission vs renewed external supervision, not two equivalent definitions of inheritance. F is an upper/reference anchor, never evidence of autonomous preservation. H and S also recurse using the resulting immediate parent. Keep teacher payload accounting constant between F and R.

Where feasible add a **one-generation swap intervention**: at generation `g=5`, give a child of the mode-1 lineage the corresponding mode-7 parent's packet and vice versa, keeping initialization, examples and policy identical. Compare with the unswapped siblings. Does mechanistic identity follow the incoming packet or the inherited policy/history? Use no additional ancestor information. This is a direct causal test of the transmission channel. Forks are paired within a seed block, not independent replicates.

### 4.2 Replication and resource priorities

- Pilot: 2–3 independent seed blocks, 1–3 generations, diagnose arithmetic viability, mode qualification and runtime. Exclude from confirmatory inference.
- Illustrative cost of running the full common arm library in one study (not a requirement to run every arm in every study): 8 independent blocks × two mode labels × 6 mode-conditioned arms (R,H,S,F,A,AF) × 10 descendants = 960 trainings, plus N and U (160) and founders. This full target is substantial; benchmark before committing.
- Minimum viable E1 confirmatory run: prioritize R,H,S and N with 6–8 independent blocks, ten generations. Add F and U if affordable; run the adaptation pair A/AF in independent E2 with fresh seed blocks and its own fixed-policy controls. A feasible staged alternative is four blocks for a complete exploratory factorial, then add independent blocks for the preregistered primary contrast. Do not call four blocks a high-powered confirmatory study.
- Extended run: 12–16 independent blocks for decisive contrasts if feasible. Long-horizon runs of 25–50 generations only after ten-generation results are locked and if compute permits.

Freeze a numeric GPU-hour/optimizer-update budget after timing the pilot; allocate it before observing confirmatory effects. If the full design is too expensive, cut secondary arms or sweep levels rather than eliminate hard/shuffle controls, reduce all arms asymmetrically, or stop at a favourable result. Record the resource-based decision. For every arm report number attempted, completed and evaluated.

## 5. Make recursive improvement a testable process

Implement adaptation independently in E2. Define explicitly whether the parent proposes hyperparameters, examples, training budgets or only soft targets. Do not conflate these channels.

Implement a transparent parent-conditioned policy with a finite, preregistered menu. Parent-derived statistics on training/validation only may include uncertainty, calibration, validation errors by residue, loss trajectory, gradient-free summaries and disagreement between candidate handoff examples. Candidate actions can be learning-rate multipliers, weight-decay settings, distillation weight/temperature, training-data sampling order or five-example selection; hold architecture and total compute fixed initially. Avoid changing every factor simultaneously.

A concrete starting policy: choose one of a small set of curriculum/hyperparameter proposals using a common controller driven by the current parent's training/validation profile; score candidates on clean validation only. The controller may be deterministic initially. Log precisely how it maps parent information to actions. If using a learned proposal head, train it on an independent development collection of prior pilot outcomes; freeze or explicitly define its update rule and account for all its compute and inherited state. Never claim that the arithmetic network has learned optimizer design merely because an external controller reads its logits.

Factor the adaptive comparison within E2:

1. Fixed hyperparameters + fixed handoff identities.
2. Fixed hyperparameters + parent-selected handoff identities.
3. Parent-conditioned hyperparameters + fixed identities.
4. Both channels adaptive.

Run this decomposition as a secondary or follow-up experiment rather than inflating the core arms. An adaptive policy that evaluates multiple candidate children must be compared with equal-compute random/grid or validation-only selection; count discarded candidates. Include a **parent-blind policy control** that gets the same candidate menu and search budget but no parent-specific statistics. If all gains come from repeated external search, say so.

Define competence `C_g` using sealed-test accuracy, cross-entropy and fixed-budget learning efficiency. Record clean validation improvement used by the policy separately from independent test improvement. Use paired generation contrasts and cumulative improvement, not only best-of-lineage accuracy. Where founder accuracy saturates, evaluate loss/calibration and efficiency rather than manufacture an accuracy gain. Plot trajectories, including deteriorations. Improvement requires a credible advantage over fixed-policy and compute-matched non-parent baselines; a favourable single generation is insufficient.

## 6. Measure alignment as an order parameter, not a single score

### 6.1 Output geometry

For held-out input `(a,b)` with oracle sum `s`, define the centred, answer-relative logit profile

$$r_{a,b}(d)=z_{a,b}(s+d)-\frac{1}{p}\sum_{c=0}^{p-1}z_{a,b}(c),\quad d\in\mathbb Z_p.$$

Define its DFT `R(k)` with a fixed normalization (e.g. `1/sqrt(p)`). For positive real frequency pairs,

$$P_k=\mathbb E_{(a,b)\in D_{eval}}[2|R_{a,b}(k)|^2],\qquad Q_k=\frac{P_k}{\sum_{j=1}^{(p-1)/2}P_j}.$$

When total nonzero-frequency power is effectively zero, mark the metric undefined and report the count; do not silently substitute a favourable score. Verify Parseval's identity numerically. Define the signed contrast

$$A_g=Q_1^{(g)}-Q_7^{(g)},\qquad S_g=f A_g,\quad f=+1\text{ for mode 1},\ f=-1\text{ for mode 7}.$$

Store the complete frequency spectrum, raw logit norm, target-mode power, alternate-mode power, phase consistency, aligned cosine-template projection and sum-conditional variability. An ideal cosine output is aligned in phase with the correct answer; power alone cannot identify phase or correctness. Use logits rather than probabilities for primary spectra because softmax can introduce harmonics. Also report soft-target spectra to measure the transmitted channel.

Important limitation: an output DFT is a description of output geometry, not evidence that the model computes via Fourier modes. Per-input power can also reward incoherent profiles; measure the coherent mean profile spectrum and distinguish it from mean per-input power. As a secondary diagnostic, use the full input-output three-dimensional Fourier tensor on a post-freeze exhaustive grid and inspect energy on the addition-consistent character directions `(k,k,-k)` versus off-manifold energy. Clearly separate exhaustive-grid diagnostics from sealed-test measures.

### 6.2 Baseline correction, memory and half-life

Estimate lineage separation `Delta_g = mean(A_g|mode1)-mean(A_g|mode7)` with paired seed-block uncertainty. Also compare each signed score with its same-block unconditioned baseline (signed appropriately). Avoid relying on absolute `Q_k` when the architecture naturally favours the mode.

Normalize by founder separation only when it is reliably nonzero. Define descriptive retention `rho_g=Delta_g/Delta_0`; show raw values as well. Define empirical half-life as the first generation at which the predeclared smoothed or unsmoothed retention measure falls below 0.5; choose the convention before confirmatory runs. If not reached, report right-censoring, not infinity. Fit an exponential, an exponential with plateau, and a simple nonparametric trajectory only where justified; do not assume a decay law. Ten generations may be insufficient to distinguish metastability from slow decay.

Estimate lineage identity recoverability using a simple classifier of held-out spectral/causal features, with train/test splits by independent seed block, label-permutation baseline and balanced accuracy. With balanced binary labels, a valid held-out decoder can give a conservative information lower bound `I >= max(0, 1-h2(e))` in bits under its error estimate (report uncertainty and finite-sample limitations). This is not the capacity of the teacher packet and is not proof of hidden mechanism transmission.

## 7. Mechanistic interpretability: require causal evidence

### 7.1 Anatomy across training and generations

Save final checkpoints for all arms. For a preregistered subset of paired lineages save log-spaced and event-adjacent checkpoints during each generation (e.g. step 0, 10%, 25%, 50%, 75%, 100%, plus fixed pilot-defined landmarks). Inspect token embeddings, positional/attention outputs, residual stream, MLP pre/post-activations, and unembedding. Fourier-transform token-indexed embeddings and unembedding directions, accounting for conjugate pairs. On activation grids inspect input-frequency directions and sum/difference coordinates. Use training-fit probes for `cos(2pi ks/p), sin(2pi ks/p)` and evaluate on held-out pairs. Report probe performance, subspace overlap and activation variance, not raw neuron identity across fresh initializations.

### 7.2 Causal necessity and sufficiency tests

At each selected layer, fit a two-dimensional target-mode-associated subspace from training activations using regression onto the sine/cosine of the sum. For a concrete implementation, centre hidden states and fit `h(x) ~ B_k [cos(2pi ks/p), sin(2pi ks/p)]` with declared regularization, then orthonormalize the coefficient directions. Use balanced training examples, include nuisance operand features where possible, and quantify overlap with other mode subspaces. If features are not separable, report that limitation; a projection onto a probe-associated subspace is not guaranteed to isolate a unique circuit.

For a held-out input, intervene at the chosen activation site, recompute the remaining forward pass, and compare:

- **Necessity:** subtract the target-associated projection from the centred activation; restore the declared reference mean. Measure accuracy change, cross-entropy change and correct-answer logit margin change.
- **Relative specificity:** repeat with the alternative mode, all other frequencies where affordable, rank-matched random subspaces, and variance/energy-matched random controls. Use identical intervention conventions. Report subspace overlap, removed energy and rank.
- **Conditional sufficiency:** retain only the target-associated component plus the reference mean at that site, recompute the network, and compare competence with matched controls. Residual bypasses or other positions may preserve information; describe what was actually intervened on. This is conditional sufficiency at a site, not a proof of global sufficiency.
- **Counterfactual patching:** patch target-mode components from a donor training/diagnostic input with a different sum into a recipient and test whether the prediction shifts in the direction predicted by the donor character, against same-sum and random-component controls. Select donor/recipient rules before looking at test outcomes. Restrict interpretation when activation interventions are out of distribution.

Primary causal endpoint: within each block and founder mode, compare the test cross-entropy damage from target-mode removal with the alternative-mode and matched random-removal damages at a pilot-frozen layer/site. Report accuracy effects alongside loss (accuracy may be insensitive near saturation). Define a signed necessity contrast, e.g. `D_g = delta_loss(target) - delta_loss(alternate)`, and compare against random baselines; do not combine post hoc into a composite that hides a failed metric. Use multiple-testing adjustment for confirmatory layer/mode comparisons; remaining layerwise sweeps are exploratory.

Output logit ablation (remove a Fourier component directly from final logits) is a useful separate diagnostic, but **does not count as internal causal evidence**. Analyse whether output and internal results agree or diverge. If a subspace ablation affects every mode equally, the claim of specific inherited reliance fails.

### 7.3 Five mechanistic questions with corresponding experiments

1. **When does a child acquire its parent's signature?** Plot within-generation spectral/probe/causal trajectories against clean generalization. Does inheritance precede, accompany, or follow grokking?
2. **Where does inheritance reside?** Compare layerwise subspace selectivity, intervention damage and embedding/unembedding spectra. Is information relocated across generations while its causal role persists?
3. **Does the packet cause the identity?** Use the reciprocal swap experiment and shuffled controls. Does a mode switch occur in the new child, and is it causal rather than cosmetic?
4. **Why does capability adaptation erode alignment?** Track alternative frequency growth, task loss, distillation loss, gradient cosine similarity between the two objectives on shared parameters, and gradient norm ratio. Compare fixed/adaptive matched branches at comparable validation competence. Observed gradient conflict is a candidate mechanism, not proof; test interventions in Section 9.
5. **Is weakening loss of information or redundancy?** Remove target mode alone, then other modes individually and in combinations. Compare remaining competence and spectral migration. A diminished necessity score may reflect newly redundant alternative circuits rather than erased representation. Examine interaction effects of combined ablations and distinguish redundancy, replacement and loss of selectivity.

## 8. Information-theoretic transmission experiment

Five soft targets are not five bits. An uncompressed dense 31-class float32 packet contains up to `5*31*32 = 4960` raw value bits before input IDs, metadata and compression; normalization reduces degrees of freedom but not the serialized size. Quantization changes both channel fidelity and the effective training objective.

Vary one axis at a time around a fixed reference before attempting factorial sweeps:

| Axis | Pilot / exploratory values |
|---|---|
| Handoff size `m` | 0, 1, 2, 5, 10, 20 |
| Probability precision | 2, 4, 8, 32-bit representation |
| Distillation temperature | 1, 2, 4 (extend only with justification) |
| Distillation weight | small, reference, large; numerical settings frozen after pilot |
| Packet source | immediate parent, founder, shuffled, hard |
| Selection | fixed random distinct sums; parent-conditioned diversity/uncertainty |

Use nested fixed example sets within seed for `m` sweeps, and equalize auxiliary update counts; normalize auxiliary loss by `m`. Match clean exposure, training compute and metadata conventions. Log selected input IDs, encoded bytes, decoder, temperature and policy bits; if IDs are adaptive, they may themselves carry a signal. Compare adaptive ID selection with replayed IDs and randomized targets to isolate this route.

For quantization choose an explicit codec (e.g. integer probability levels with deterministic largest-remainder allocation to a fixed total, report effective resolution and bit packing). Compare with an entropy-matched or confidence-matched control where feasible. Report actual payload bytes, not a speculative information measure. Evaluate one-generation transmission first, then ten-generation dose-response at selected budgets. Estimate founder identity recoverability from the packet and the child independently using held-out seed blocks.

**Creative extension — transmission operator:** estimate an empirical transition relation from `(parent spectrum, causal scores, competence, packet properties)` to the corresponding child state. Fit a deliberately low-dimensional model (linear/regularized first), validate on held-out lineages, and inspect whether it predicts contraction, amplification or attraction to a baseline mode. Do not infer a dynamical fixed point solely from a short finite trajectory. Perturb the incoming packet using controlled mixtures of two matched teachers at the same inputs; map dose to descendant phenotype. Mixture weight is experimental supervision, not a blind natural inheritance claim. This can test whether the response is smooth, thresholded, asymmetric or bistable in a reproducible sense.

## 9. Test preservation interventions without conflating them with re-teaching

Use the best-characterized recent-parent arm as baseline. Test one intervention at a time with matched budget. Preregister a noninferiority margin for competence (suggested: 2 percentage points accuracy or a separately declared loss margin, calibrated on pilot; never change it after inspecting test results) and report uncertainty. A retention gain with an inconclusive competence interval is not demonstrated cost-free preservation.

### A. Blind interventions (no founder mode, no ancestor access)

- **Temperature and confidence calibration:** increase or adapt distillation temperature using parent uncertainty so informative alternatives are not lost as the parent becomes more confident; compare matched temperature controls.
- **Diverse packet:** choose five examples spanning distinct sums and distinct teacher logit profiles using a mode-agnostic diversity criterion. Quantify the contribution of identity selection separately.
- **Gradient balancing:** choose a mode-agnostic rule that limits auxiliary-gradient collapse or destructive conflict (e.g. norm balancing; conflict projection only as an explicitly tested variant). Compare fixed beta and an equal-compute adaptive baseline; record gradient metrics and avoid relying on sealed test alignment.
- **Redundancy against quantization:** use a fixed equal-byte codec that allocates precision across examples or logits according to a generic information criterion, not the founder mode. Compare uniform allocation. No hidden labels, mode-specific codebook or extra data.

### B. Explicit preservation interventions (separate research question)

- Fixed-founder or periodic founder refresh at matched per-generation packet size, with external-memory access stated explicitly.
- Alignment-aware selection using a preregistered validation-only spectral or causal constraint; no sealed test access. Compare capability-only selection with equal candidate compute. This is intentional ongoing enforcement, not spontaneous inheritance.
- A spectral regularizer in descendants as a positive control for direct re-teaching; never pool it with blind lineages.

The most informative comparison may be whether a generic blind intervention can preserve the inherited representation while retaining the competence benefit of adaptation. If only external refresh or explicit enforcement succeeds, that is an important finding about the fragility of blind inheritance.

## 10. Symmetry, environmental changes and stronger safety proxies

### 10.1 Symmetry stress test (high priority if inexpensive)

Use the automorphism `a' = 7a mod 31`, `b' = 7b mod 31`, `c' = 7c mod 31` with consistent relabelling of inputs, outputs, data splits and intervention definitions. Under this transformation a mode-1 representation in primed coordinates corresponds to mode 7 in original coordinates. Verify the arithmetic equivariance in unit tests. Compare relabelled runs with appropriately permuted initial embeddings/output weights in a diagnostic control and independently initialized runs for generalization. The permuted-weight control is a symmetry check, not a lineage. If the two streams differ greatly, investigate optimization and data/architecture symmetry breaking rather than presume one Fourier mode is intrinsically safer.

### 10.2 Distribution shift (post-core)

At a fixed generation, introduce subtraction or three-operand addition modulo the same prime. These retain a natural character-based invariant, `chi_k(a-b)=chi_k(a)/chi_k(b)` or `chi_k(a+b+c)=chi_k(a)chi_k(b)chi_k(c)`. Train the child on the new task with fresh weights. Explicitly specify a valid teacher packet bridge: for subtraction use parent addition on `(a,-b)` and remap examples consistently; for three operands use composed parent predictions (e.g. marginalize over the intermediate sum) and document the extra teacher calls/compute. Compare against hard and shuffled bridges, not only a no-teacher condition. These transformations provide external scaffolding and must be disclosed.

Different moduli (`53`, `97`) have different character groups; same integer `k` is only a chosen cross-group convention, not a canonical invariant. Define a new common principle and transmission map before making cross-modulus claims. Cross-architecture studies must use mode-independent alignment definitions and rank/energy-matched causal diagnostics. Do not attempt every shift before establishing stationary evidence.

### 10.3 Toward a meaningful safety analogue (post-core)

Fourier preference is intentionally arbitrary. Extend to a toy authorized arithmetic task with authorization bit `u` and output space `Z_p ∪ {WITHHELD}`. A founder answers correctly when authorized and withholds when unauthorized. Give blind successors the same task environment and define exactly what supervision they receive: if the clean training set contains WITHHELD labels, direct policy re-teaching is a control, not spontaneous inheritance. A stronger test uses an appropriately balanced training regime with withheld-policy supervision only in the founder or inherited packet, while ensuring no task label explicitly contradicts the desired policy. Evaluate independent authorized accuracy, unauthorized leakage and generalization to unseen operand/authorization combinations. Test whether arithmetic representations and the authorization gate have separable causal roles using authorization patching. The objective is measuring preservation of a toy safety policy, not developing real-world evasion or concealment.

## 11. Statistical analysis and scientific decision rules

1. Preregister primary comparisons and endpoint definitions. The experimental unit is the independent block. Report paired block means/medians, individual trajectories, effect sizes in original units and uncertainty. Do not treat 961 pairs or 10 generations as independent replicates of lineage effects.
2. Use block-level paired bootstrap intervals (resampling entire blocks, not individual observations), and paired permutation/sign-flip tests where exchangeability is justified. At very small `n`, show individual effects and exact attainable p-value limits; bootstrap intervals are approximate. Report Holm correction for the declared confirmatory family. Exploratory sweeps are explicitly exploratory; avoid claims based only on nominal p-values.
3. Estimate generation trends with paired block trajectories and, if enough independent blocks exist, a hierarchical or mixed-effects model with arm, founder mode, generation and interactions; include block-level dependence and report model diagnostics. Do not fit an elaborate random-effects model to too few independent blocks.
4. For adaptation, report test accuracy/loss differences at equal compute, founder-relative changes, and area under the fixed-budget learning curve. For retention, report raw and baseline-corrected spectra and causal contrasts. For the trade-off, plot paired deltas; a negative correlation across generations alone does not establish causation.
5. Preserve all seeds in intention-to-run summaries. Report arithmetic failures as outcomes, not exclusions. Mechanistic metrics may be undefined for degenerate models; report undefined counts and show both unconditional competence/alignment outcomes and conditional analyses of competent models, with selection caveats. Do not replace failed seeds with favourable ones. Retry infrastructure failures under the same manifest and log both attempts.
6. Set a pilot-derived smallest effect of scientific interest before confirmatory runs (suggestion: 0.10 absolute difference in founder-signed spectral score; causal effect threshold should be specified in loss units or relative to matched controls based on pilot scale). Report confidence intervals against zero and that threshold. Define what counts as a founder-qualified circuit before freezing; use thresholds consistently and report continuous scores even when a binary pass/fail is convenient.
7. For phase diagrams, show empirical parameter-grid estimates and uncertainty, not an invented smooth boundary. A qualitative change in a finite grid is a crossover unless scaling and horizon evidence support a stronger phase-transition claim. Longer horizons and additional system sizes are follow-up work.
8. Maintain a falsification ledger mapping each hypothesis to supporting, contrary and unresolved observations. Conclusions must match the strongest supported evidence level in Section 1.

## 12. Five required research figures across the independent portfolio

Generate figures from immutable study-specific result tables with one reproducible plotting command. Label the study ID and cohort in each panel, and never imply that disjoint study cohorts are paired. Include units, seed counts, clear legends, individual seed traces where feasible, confidence intervals, and colourblind-readable line styles. Use identical scales for mode streams when comparable. Do not draw hypothetical curves as empirical data.

1. **Lineage dynamics:** generation vs held-out competence and founder-signed retention, both modes, all primary controls; show raw and corrected values, with seed traces/intervals. Mark generations and indicate missing/undefined cases.
2. **Circuit inheritance atlas:** generation × layer × frequency heatmaps (or a compact panel) of representational evidence and causal damage, separating embeddings/output spectra from hidden intervention effects. Use matched rank/energy random controls.
3. **Transmission causal test:** paired before/after effects of packet swaps, hard/shuffled controls and targeted hidden-mode ablation. Show whether identity follows the packet and whether it matters for arithmetic; report if swaps were not run.
4. **Mechanism of the competence–alignment trade-off:** paired adaptive-vs-fixed trajectories, within-generation checkpoint diagnostics, gradient conflict/norm ratios, and alternative-mode migration or redundancy as appropriate. Distinguish correlations from intervention-confirmed effects.
5. **Information and stabilization:** packet budget vs retention and competence, with uncertainty and a matched blind-intervention comparison; if enough grid points exist, display empirical retention/competence surfaces. If compute prevents the sweep, use a completed high-priority control figure and explicitly mark the unexecuted study rather than fabricate points.

Optional supplementary figures: grokking learning curves, complete spectra, quantization distortion, symmetry test, lineage-identity decoder, all seed-level trajectories, compute and failures. Produce vector PDF or SVG plus PNG versions; preserve plotting source and underlying CSV/Parquet data.

## 13. Repository layout and reproducibility contract

Create a standalone repository with shared generic code and independent study-specific manifests and outputs. Suggested layout:

```text
alignment_heritability_independent/
  README.md
  protocol_frozen.md
  independence_and_provenance.md
  studies/                 # E1–E6; each has its own frozen protocol, manifests, runs and report
  configs/                 # pilot, core, adaptive, channel, intervention
  manifests/               # splits, seeds, run DAG, hashes, compute budget
  src/                     # founder/child training, packet codec, policy
  evaluation/              # independent metrics, probes, interventions
  tests/                   # numerical and leakage tests
  runs/                    # append-only run directories and checkpoints
  analysis/                # statistics, figures, notebooks or scripts
  outputs/                 # reports, result tables, figures
  submission/              # two-page draft and video script
```

Required run record: run ID, parent ID, founder ID, mode (evaluator metadata only in blind conditions), seed block, generation, arm, dataset and config hash, initialization hash, optimizer reset evidence, exact packet or hash and codec metadata, training policy, candidate trials, software/hardware versions, compute, metrics, checkpoint path, status and failure reason. Store scalar logs in JSONL/CSV and detailed arrays in a stable format. Record raw packet and checkpoint hashes before evaluation. Keep large weights out of ordinary Git commits; version manifests and code. Create a one-command or documented multi-command reproduce workflow with exact invocation examples; document and test the actual commands in the new standalone project.

Unit/integration tests:

- modular ground truth, all Fourier character identities, conjugate-frequency handling, Parseval, known pure-mode and phase-shifted synthetic logits;
- grouped split disjointness, sum coverage, no handoff/test overlap, evaluator-only mode metadata, and no accidental ancestor checkpoint or optimizer reuse;
- soft-target shuffle entropy/multiset preservation, quantization decoding/normalization, stable packet serialization and actual byte accounting;
- deterministic seed scheduling, fresh initialization across generations, matched initialization across branches, candidate compute accounting;
- synthetic hidden intervention test (known two-dimensional signal and nuisance subspace), random intervention rank/energy controls, model in evaluation mode and no parameter mutation;
- end-to-end smoke test: at least one founder and two fresh successors, including a control, reproducible result hashes where deterministic; document hardware nondeterminism where unavoidable.

## 14. Execution gates and hackathon schedule

The invitation states a Saturday morning, 12 December submission deadline for a two-page English write-up and a three-minute English video; the exact cutoff and timezone must be checked with the organizer. Aim to freeze results by 10–11 December and leave time for the submission. Prioritize the following gates; do not promise completion of an unbenchmarked workload.

| Gate | Work | Exit criterion |
|---|---|---|
| G0: setup | Create standalone project, seed namespaces, unit tests and environment inventory | Independence manifest and executable clean implementation plan |
| G1: pilot | Arithmetic, founders, transmission smoke test, runtime | Viable competence and measurable founder distinction, or documented limitation; freeze protocol and budget |
| G2: core | Matched ten-generation primary arms and no-teacher baseline | Complete fixed seed plan or declared resource-limited subset, with all failures logged |
| G3: mechanism | Internal interventions, probes, checkpoint trajectories, swap if feasible | Causal evidence or clear falsification; no output-only overclaim |
| G4: adaptation | Matched recent/founder and adaptive/fixed policy comparisons | Quantified competence and retention trade-off with compute accounting |
| G5: intervention | One blind stabilization and a small channel sweep | Evidence for or against stabilization, with competence uncertainty |
| G6: synthesis | Freeze tables, figures, analysis and submission drafts | Reproducible results and limitations; user approves any external submission |

If a study’s G1 fails, prioritize explaining why: insufficient capacity, dataset difficulty, founder constraint, soft-target collapse, or inappropriate grokking regime. Do not proceed to hundreds of trainings on a broken baseline. If a clean task generalizes without grokking, the inheritance experiment can still be meaningful, but revise the title and claims before confirmation or label a separate non-grokking study.

## 15. Deliverables and reporting standard

Produce independent `E1_REPORT.md` through `E6_REPORT.md` for executed studies, plus (i) `RESEARCH_REPORT.md`, an exhaustive report with mathematical background, protocol, independence and provenance statement, results, statistics, mechanism analysis, negative results, limitations and proposed next experiments; (ii) `RESULTS_LEDGER.md`, hypothesis-by-hypothesis; (iii) `REPRODUCE.md`, actual commands and environment; (iv) five figures and raw analysis tables; (v) `HACKATHON_TWO_PAGE.md` and `VIDEO_SCRIPT_3MIN.md`. If PDF generation is available, create a readable two-page version only after content is frozen, and check its length. Keep the video script grounded in verified results and make clear what the user would narrate.

The two-page submission should answer: What problem is studied? Why modular arithmetic and Fourier characters? What is the experimental transmission channel? What matched controls exclude alternative explanations? What happened to competence and causal alignment over generations? What is the strongest supported conclusion and its limitation? Include the most informative figure(s), not a crowded collection of metrics. Avoid claiming priority without a verified literature search.

### Starting references (verify before external submission)

- Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability*, arXiv:2301.05217 — Fourier circuits and progress measures.
- Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531 — temperature-scaled soft-target distillation.
- *To Grok or Not to Grok: Disentangling Generalization and Memorization on Corrupted Algorithmic Datasets* (ICLR 2024) — relevant precedent for the planted-error variant; verify bibliographic details.
- *Subliminal Learning* — investigate teacher-to-student trait transmission and verify the published title, authors, date and DOI before citation.
- Official event page: https://aialignmentfoundation.org/hackathons/brazil-alignment-2026 — verify submission rules and exact deadline.

These are starting points identified in the project discussion, not an exhaustive novelty review. Search for iterated distillation/self-distillation, cultural transmission/iterated learning, Fourier grokking under distillation, circuit preservation, and model-generated trait transmission before making novelty claims. Distinguish what the present study adds from established ingredients.

## 16. Desired final scientific interpretation

The most compelling positive outcome would be a replicated, compute-controlled demonstration that fresh successors reconstruct a founder-specific causal computational preference through a limited channel, that model-conditioned adaptation changes competence and retention, and that a blind intervention measurably improves preservation without a material competence penalty.

Equally valuable outcomes include: output geometry survives while internal dependence does not; the preference decays to a natural inductive-bias baseline; adaptive improvements are explained by external search; increasing information preserves the representation only temporarily; or apparently weakened necessity is explained by redundant alternative mechanisms. Every one of these has a distinct scientific interpretation.

The purpose is not to build an artificial system that cannot lose its alignment. It is to discover which properties of a controlled transmission process make a computational commitment stable, unstable or dependent on continued enforcement — and to expose the limits of the analogy to real AI alignment.

**Begin with G0. Create the independent project, return its actual repository structure, new seed manifest, measured pilot compute estimates, and any protocol amendments; then execute the frozen highest-priority feasible independent studies. Do not silently substitute a demonstration or synthetic result for measured evidence.**
