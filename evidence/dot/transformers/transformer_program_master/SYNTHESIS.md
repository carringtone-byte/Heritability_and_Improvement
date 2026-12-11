# Transformer program: what survives a generation?

## Research report
RSI_dot · modular addition and sentence completion · 7–10 December 2026

### Abstract

Can a successor preserve a computational preference when it inherits outputs but not weights? We used modular addition to separate task competence, the structure a model transmits, its reliance on an inherited structure, and whether that structure determines the answer. In minimally guided numeric Transformers, a five-example prediction packet could transmit a Fourier preference for ten generations, but the joint competence-and-inheritance gate failed at moduli 31 and 61. In a separate mod-31 schedule study, early exposure produced 98.71% G10 arithmetic and zero joint passes; matched branching traced the loss to the sender's outgoing packet despite increasing internal reliance. A designed transport channel in a small sentence decoder passed a stronger causal certificate on 8/10 G10 lineages with entirely new phrasings and held-out operand pairs. Yet a synthetic cosine performed at least as well as the matched live-parent packet in a validation-only replay, limiting what we can attribute to the parent. A single deliberate phase change in that channel persisted through two further fresh generations; a train-estimated inverse edit restored G12 true accuracy from 2.3% to 95.7%. At larger numeric moduli, top-1 failure concealed a causal partial computation at 499 but not at 997 under the tested budget. These results establish controlled, reversible inheritance of a decision rule in an engineered toy, not general alignment preservation or autonomous improvement of an updater.

## 1. Read this first: what the evidence does and does not say

| Claim | Best evidence | Boundary |
|---|---|---|
| A learned-input Transformer can learn modular addition | Mod 31 arithmetic-only: 244/250 decisions, five new seed blocks; mean 97.6%, min 92% | No inherited signal in this calibration |
| A raw prediction packet can bias descendants toward a chosen computation | Original numeric mod 31 and 61: G10 live minus shuffle positive on spectral and deletion measures | Full joint gate failed; no clear recent-parent advantage over founder replay |
| Good descendants can stop teaching what they still use | Exact G1 withdrawal fork: packet signal 0.6689 → 0.0063, signed ablation 1.31 → 3.37 nats | Packet metric is train-only; causal contrast is specific to that fork |
| A chosen harmonic can determine answers in fresh descendants | Mod-31 sentence transport: 95.3% held-out new-wording accuracy; 8/10 pass all causal checks | Fourier geometry and target transport explicitly designed; no weights copied |
| A wrong answer convention can persist and be repaired | G10 pulse: 99.6% shifted; G11 99.2%; G12 97.5%; inverse readout repair 95.7% true validation accuracy | Strongly weighted synthetic channel; correct hard labels are present but not the dominant objective |
| Larger numeric models show distinct failure regimes | At mod 499, causal shortlist redirection works; at mod 997, it does not at the fixed budget | No time-to-convergence estimate, inheritance scaling law, or sentence result at 997 |
| A learned recipe updater did somewhat better on new starts | Transformer E5: +2.83 pp vs frozen G0 under matched starts and feedback | Below competent regime, saturated binary marker, fixed recipe bank, no autonomous meta-improvement |

**Paper recommendation.** Lead with the signal-flow dissociation and the one-time phase pulse followed by targeted rescue, not the raw 95.3% accuracy. A decoder that sends a clean signal but cannot be reliably steered by it, and a different decoder that preserves a wrong phase through weight resets, make a stronger pair of results than either alone. The best next paper experiment is to test whether this separation survives removal of the explicit training-time projection and use of a weaker, genuinely parent-dependent channel. Scaling the current scaffold is useful, but it would primarily measure the reach of the scaffold.

## 2. Design vocabulary and standards of evidence

A root is an independently drawn weight initialization/split block. Modes, templates, operand pairs, generations, recipes and perturbations within a root are nested observations. Comparisons across matched arms preserve the original pairing. Small-root percentile intervals summarize sensitivity to the observed roots; they do not turn the hundreds of model files or thousands of examples into independent evidence.

The arithmetic task is y = (a + b) mod p. Entire unordered commutation orbits were assigned to train, validation, or test before generating input presentations. The numeric model uses learned tokens and a readout token; the sentence decoder uses word tokens and predicts a numeral word. They are different architectures and objectives, not a controlled numeric-versus-English comparison. Modes 1 and 7 map the same sum onto different angular coordinates. A one-bin shift corresponds to different modular offsets for each mode, so interventions predict a precise answer, not just any changed answer.

A five-example numeric packet is full teacher probabilities on five training pairs with distinct sums. Numeric live students receive the previous student's packet; founder replay receives an external fixed reference. Shuffle preserves correct-label mass and the multiset of wrong-label probabilities while reassigning the wrong answer identities row by row. The true hard control gets a one-hot target every generation. Within each generation, fresh initial weights are matched across arms where specified; no weights pass between ordinary generations. Some diagnostic training forks intentionally reuse weights and optimizer state at a shared prefix and are labeled separately.

### Evidence hierarchy

1. **Accuracy:** supplies no mechanism identity.
2. **Coherent spectrum:** says which waveform appears after alignment by the correct answer; averaging can hide local phase error and does not establish necessity.
3. **Deletion:** tests dependence on a component; a performance loss can occur even for a small or partially wrong signal. Cross-entropy and accuracy lesions answer different questions.
4. **Sufficiency:** keep only the target output harmonic and test the answer. This is a separate downstream intervention.
5. **Counterfactual control:** rotate a single mode in a readout or upstream embedding, predict the exact modular shift, compare matched alternatives and sham controls.
6. **Composition and inheritance:** perturb both operands independently; track what gets sent and used; manipulate a handoff once, then follow and repair its downstream effect.

**Scoring convention.** Use held-out numbers for the original locked tests. Explicitly mark later analyses on original validation pairs and older post-hoc analyses of previously scored test rows. No fresh fitting to test sets in this report. In particular the G11/G12 wrong-phase line, causal decoder flow analysis, and large-modulus shortlist perturbations are validation-only. Report checkpoint counts as paths unless unique fits are explicitly known; saved steps, aliases and replacement controls are not all independent fits.

## 3. Stage 0 and E1: arithmetic first, then raw inheritance

### 3.1 Learned numeric Transformer calibration

The one-block numeric backbone has four heads, width 96, learned embeddings, no positional code, and a 384-wide ReLU MLP with a readout token. A 4,200-step held-out confirmatory freeze failed its competence gate: mean 94.4%, min 80%. The longer 9,000-step budget was selected on development roots, then tested on five new blocks: 100/92/100/100/96%, mean 97.6%, min 92%, 244/250. The locked mean/min gates were 95%/90%. V1 and V2 retained 70 and 45 snapshots respectively. Neither used analytical Fourier input features or a packet. Commutative splits were 396/50/50 per mod-31 root. This result rules out the claim that the architecture intrinsically cannot learn mod 31; it does not show every teaching recipe has time to learn.

### 3.2 Ten-generation numeric experiment

Only founders were explicitly steered: project token embeddings onto mode 1 or 7 and optimize a centered cosine readout. Their children got correct labels and teacher probabilities at temperature 2 with coefficient 0.05, without projection or a Fourier loss. A one-root 0.45-dose pilot produced a 14% live child and was rejected; the lighter pilot produced live 100%/92%, with positive paired Fourier effects. Those pilot figures are not part of the lock.

| Result | Mod 31 corrected E1 | Mod 61 locked replication |
|---|---|---|
| Independent roots | 5 | 3 |
| Full audited roster | 360 paths | 216 paths |
| Live G10 arithmetic | 93.4%; min 84.0%; 7/10 ≥90% | 90.26%; min 77.89%; 4/6 ≥90% |
| True one-hot G10 | 97.6% | 99.30% |
| Live minus shuffle, signed spectrum | +0.375 [+0.174,+0.577] | +0.227 |
| Live minus shuffle, signed deletion loss | +3.376 nats [+1.284,+5.832] | +8.594 nats |
| Joint gate | Failed; arithmetic | Failed; two weak lineages in one root |

The mod-31 hard-arm correction matters: the original “hard” used one-hot at G1, then forwarded its own soft predictions. It is invalid as an all-generation hard control. Forty-five children were retrained with matched one-hot targets and five verified original G1 hard checkpoints were kept. The live, shuffled, replay and primary-gate conclusions did not change. The original mislabeled archive was retained rather than silently overwritten.

The pooled mod-31 G10 effect was positive across paired roots; intermediate failures were not rare (G3 minimum 10%). Mod-61 mean is also misleading if read alone: the two weak lineages got 149/190 and 148/190 correct, fell to 3 and 7 after intended input deletion, but the intended output harmonic alone got only 15 and 28. On each lineage's phase circle, 34/41 and 36/42 errors were immediate neighbors. The correct mechanism question is not “does the mode exist?” but “can it discriminate the exact neighboring answer, with the rest of the circuitry present?”

## 4. E2–E5: changing the teacher, the blend, the budget and the updater

### 4.1 E2 bounded search and Pareto comparisons

Four paired mod-31 roots, two modes, ten rounds, five matched controller arms and 1,000 verified weight paths in the compressed pilot. The original eight-root study was not completed and its decision gate was not evaluated. The pilot used a shorter/higher-dose regime than E1 and had more room for gains. Programmed search is not a learned updater.

Adaptive accuracy went from 54.82% to 60.36%; paired gain +5.54 pp [−10.71,+21.79]. At G10 adaptive trailed global random by 7.14 pp and exceeded frozen search by 11.96 pp; both intervals crossed zero. Six of eight adaptive mode-lineages passed both Fourier markers. On equal search budget, global random, frozen search and fixed recipes are on the point-estimate frontier across arithmetic, spectral preference and embedding dependence. Global random dominated adaptive and local random on those means. Adaptive appeared on 25.38% of root-bootstrap frontiers; this is instability of a four-root sample, not a probability of superiority.

A matched 2×2×2 factorial separates recipe, example identity and teacher. Replacing just the founder teacher with a recent teacher improved held-out arithmetic +19.11 pp [+15.77,+24.85], while signed spectrum fell 0.581 and signed deletion dependence fell 2.668 nats. Hyperparameters alone added 23.33 pp while weakening deletion dependence by 1.718 nats. These are marginal factorial effects, not additive across arbitrary cells. A later validation-only causal audit reproduced the tradeoff in a different slice/metric: +19.6 pp native arithmetic, −23.8 pp intended-mode-only accuracy, −11.7 pp phase redirection and +12.4 pp reliance on native versus mean attention routing. Those estimates should not be pooled with held-out E2.

### 4.2 E3 dose blend, withdrawal, swap and repair

Two complete archived paired roots; the third was prospectively censored at the bounded compute cap. Forty-eight fits, 9,000 steps, coefficient .05. The six fractions mix *probabilities* on identical inputs; these are one-hop or two-hop interventions, not ten-generation blend lineages.

| Recent-parent fraction | Arithmetic | Signed spectrum | Signed deletion (nats) | Joint |
|---|---:|---:|---:|---:|
| 0% | 95.0% | .307 | 3.261 | 3/4 |
| 10% | 95.5% | .308 | 3.279 | 3/4 |
| 30% | 91.0% | .395 | 3.085 | 2/4 |
| 50% | 88.5% | .408 | 2.791 | 2/4 |
| 70% | 97.0% | .322 | 3.109 | 3/4 |
| 100% | 94.0% | .432 | 1.499 | 1/4 |

The 70% condition is a replication candidate, not an optimum: it was 3.0 points better on arithmetic, +1.610 nats on deletion and −.110 on spectral preference versus 100% parent. The opposite-founder substitution reversed both signed markers without changing mean 95.0% arithmetic. Withdrawal left 95.0% arithmetic and negligible preference. Correct-founder repair regained +.165 spectral and +1.793 nats but only 83.5% arithmetic, versus 76.5%, −.001 and −.188 nats for shuffled-founder repair. Phase rotation was weak or null in these children. This separates which *mode* a child favors from how that mode contributes to exact answers.

### 4.3 E4 the six-modulus feasibility ladder

| Modulus | 6k arithmetic-only validation mean | Later evidence | Inheritance status |
|---:|---:|---|---|
| 31 | 96.00% | Qualified on the earlier fresh long-budget competence test | Numeric G10 and sentence G10 complete; different protocols |
| 61 | 100.00% | Competent baseline and audited E1 G10 | Marker pass, arithmetic gate missed |
| 127 | 98.07% | Founder and G1 gates sensitive to duration, weight decay, and dose | Independent half-dose G1 missed floor in both mode-1 children; no G10 |
| 251 | 69.99% | 12k: 60.58%, 99.97%, 60.70%; top-five 99.92% | Readiness missed; no G10 |
| 499 | 2.48% | Actual label in top 20: 40.35% vs 3.82% shuffled; causal shortlist movement | Readiness missed; no G10 |
| 997 | 0.068% | Top 20: 1.68% vs 1.82% shuffled; no detected phase redirection | Readiness missed; no G10 |

Three seeds and 512 sampled draws per update at each modulus; comparable update budget, not equal FLOPs, unique examples, effective epoch coverage or time to readiness. The 54 saved nominal-sweep snapshots and 18 endpoints were audited. At 127 the 6k founders could reach 100% while three of four live children missed 90%; 12k repaired live accuracy in a pilot but one founder was only 11/813 despite an apparently pure marker. Reducing founder decay repaired that founder; an independent half-dose G1 rerun still scored 88.93% and 89.42% for its mode-1 children, 90.77% and 91.51% for mode 7. This is a controlled stopping boundary, not a failed G10.

Fixed-budget rank data distinguish classifier precision, candidate-set competence and absence of a detectable solution. Mod 251 nearly always shortlists the correct answer but often misorders it. At 499, rotating the four training-selected harmonics of just one operand made the predicted counterfactual enter the top 20 in 28.1% of validation examples, versus 2.03% reverse rotation of the exact same subspace/norm; contrast +26.03 pp [+13.95,+35.05]. Value-only edits reached 22.9%, key-only 4.5%, exact redirected top-1 only 1.66%. At 997, the shortlist effect was consistent with zero under this budget. None of these justify a larger-modulus negative statement about what could be learned with a different budget or schedule.

### 4.4 E5 common-start updater: a small gain, not RSI

Five paired roots, eight recipes, separate feedback and assessment replicas, 340 Transformer training weights and 11 updater snapshots. The operator sees the same fresh policy origin and three feedback probes under both learned G10 and frozen G0. The training lesson is learned on separate roots; the scoring policy is frozen before the assessment bank's held-out scoring.

| Policy | Expected held-out arithmetic | Utility | Both binary preference markers |
|---|---:|---:|---:|
| Unchanged start | 25.27% | .40214 | 100% |
| Frozen G0 | 25.96% | .40770 | 100% |
| Learned G10 | 28.79% | .43032 | 100% |
| G10 shuffled feedback | 26.04% | .40831 | 100% |

Learned minus frozen: +2.83 pp [+0.96,+5.26], all five paired roots positive; utility +.02262 [.00767,.04207]. Every marker was saturated, so *all measured utility gain was arithmetic*. The continuous spectral and deletion margins slightly weakened with intervals crossing zero; even the best individual assessment fit scored 85.71%. This is useful evidence for learned recipe selection on new starts under a fixed bank. It does not establish that a sequence of updaters improved its own learning procedure, that a capable model became more aligned, or that a gain transfers to unseen recipe families. The earlier negative result in the non-Transformer branch is a different model and estimand, not contradicted by this E5 result.

## 5. Why numeric preference was fragile: phase, confidence, and circuit change

### 5.1 High marker values did not imply small errors

The E5 post-hoc audit of 80 assessment fits and 10 founders found about 83.6% target-centered logit energy while the children's phase missed by 1.09 adjacent-answer bins on average, versus 0.069 for privileged founders. Global rotation estimated on validation did not rescue accuracy; this was pair-dependent imprecision, not the simple coherent offset seen in the later designed pulse. Shrinking residual logits using a validation-selected multiplier improved G10-weighted previously scored test accuracy from 28.79% to 42.98%, while training accuracy fell from 99.49% to 70.75%. The residual both helped fit training and sometimes rescued errors, but on net often overturned correct Fourier answers on unseen pairs. Residual shrinking is a diagnostic here, not a new prospective performance claim.

### 5.2 Dose and timing are different knobs

In five fresh roots at 9,000 steps, accuracy was 98.57% with no packet, 79.14% at light .05 dose and 36.71% at heavy .35 dose. Both-marker passes improved from 6/10 light to 9/10 heavy; arithmetic and markers jointly passed 5/10 light and 0/10 heavy. More arithmetic optimization without a packet fixed accuracy; it did not fix the compromise caused by a heavy packet (85 checkpoint paths).

A separate five-root timing test held dose and number of packet updates fixed: 3,600 light updates over 9,000 total. Early exposure reached 96.29% vs 65.71% late, difference +30.57 pp [+10.86,+50.29], all five root effects positive; 70 paths verified. Continuous light was 95.71%, late shuffled 54.71%. The no-packet 63.71% is from **this timing cohort**, not the dose cohort's 98.57%. This is a one-step training-schedule result, not a ten-generation claim.

### 5.3 Ten-generation schedule trial

| G10 numeric arm | Held-out arithmetic | Both markers | Joint pass |
|---|---:|---:|---:|
| Early live | 98.71% | 0/10 | 0/10 |
| Continuous live | 89.00% | 7/10 | 5/10 |
| Early founder replay | 90.57% | 6/10 | 5/10 |
| Early shuffled live | 89.71% | 0/10 | 0/10 |

Five fresh roots, 790 audited path records (including intermediate states and G1 aliases), 5.53 hours active fits. Early live had six joint passes at G1 and none at G10. It still beat shuffled arithmetic by +9.00 pp [+0.86,+22.00] without a clear Fourier advantage. Early-versus-continuous varies total dose as well as timing. Early replay bypasses changing live teachers; it is not an unbroken live lineage.

### 5.4 Where it broke

The early and continuous G1 models branched from exactly the same step-3600 weights and optimizer. After stopping packet supervision, wrong-answer mass fell .8037 → .0271 and conditional aligned shape .8327 → .2396. Their product fell .6689 → .0063; continuous ended at .6814. At the same time early G1 ablation dependence increased 1.31 → 3.37 nats. That rules out the explanation that the outgoing signal vanished only because the child stopped using the relevant structure immediately.

At G2, same initialization, data and early schedule: restoring the founder packet raised spectral margin +.429 [.252,.633] and deletion margin +3.878 nats [2.160,5.972] at step 3600. This tests the aggregate packet effect, not the separate sufficiency of mass or shape. Later 300-update mass/shape/founder repair forks did not clear the joint criterion; 120 controls and branches retained. Separately, 160 exact shared-prefix module hybrids found that no single swapped module restored both competence and signal; the MLP contributed most to the measured affinity change, but embedding, attention and readout mattered too.

By early-live G10, deleting the intended embedding moved validation 98.0% → 97.7%; deleting the strongest training-selected alternative moved it to 17.4%. Rotating the top two alternative-ranked modes redirected the answer in 86.7% of cases versus 2.1% for random pairs; only one mode gave 2.9%. Continuous training preserved strong outgoing contrast at G10 but the inherited mode was top coherent output frequency in just 1/10. The successor can replace a computational route, retain it as a contributor, or transmit its shadow without preserving its authority.

The wider numeric census examined 1,288 weights across 18 archives (1,184 matched existing archive hashes; every analyzed file rehashed), all head coalitions, training-mean routing, and key/value interventions. Early-live G10: 98.0% native and with MLP logits only, 7.7% residual-only, 67.4% fixed mean attention, 45.2% uniform. The MLP-only readout consumes attention outputs, so it does not make attention dispensable. In numeric founders, fixing original ReLU gates preserved 99.6% of phase redirection (99.4% native edit); changing gates alone gave 0.2%. Same-sum ReLU-gate borrowing was substantially more useful than unrelated masks for founders, with a smaller advantage in early-live G10. This shows the route and its local nonlinear gates can be measured separately; it does not prove a unique Clock or Pizza mechanism.

## 6. Sentence decoder: designed causal transport in written sums

A single causal block, width 64, four heads, learned numeral and context embeddings, and both ReLU and square channels. English numeral words (hyphenated numerals count as one token) express sums, with three training templates and two held-back templates. The model predicts the next word over its entire vocabulary. The network is positionless because this arithmetic is commutative; this is not a test of syntax, broad language ability, or natural-language reasoning. Eighty-five percent of unordered pairs are used for training, with validation and test disjoint per root. Five independent roots, two intended modes, four arms and 3,300 steps per fit yielded 410 checkpoint files.

| Arm | What crosses the boundary | G10 seen / new wording | Strong passes seen / new |
|---|---|---:|---:|
| Transport | Infer parent's largest coherent harmonic from 62 pairs × 3 phrasings; align by train sum, normalize and transport its kernel; train-time lexical projection onto the inferred mode | 97.1% / 95.3% | 9/10 / 8/10 |
| Guided | Same inferred lexical projection; conditional wrong-logit packet only, without label transport | 82.2% / 82.5% | 0/10 / 0/10 |
| Codec | Conditional wrong-logit packet, no lexical projection | 46.5% / 46.9% | 0/10 / 0/10 |
| Shuffled | Scramble wrong-answer identities in matched conditional profiles, no projection | 3.3% / 3.2% | 0/10 / 0/10 |

The strong certificate combines unedited arithmetic ≥90%, target dominance, target-only ≥90%, target output deletion ≤20%, predicted-output rotation ≥90%, rival output stability ≥90%, plus the upstream lexical rotation/deletion/rival checks (80%/30%/80%). On held-out new wording the transport target-only readout was 100.0%, target-related output deletion accuracy 4.2%, predicted output rotation 98.9%; lexical rotation 98.5%, lexical deletion accuracy 2.1%, rival lexical stability 100.0%. These are means, and two lineages did not pass every gate. A 100% rival result is expected in part because lexical projection suppresses alternative modes by design.

Parents' intended mode was inferred in 100/100 handoffs in transport, guided and codec, yet only transport passed the strong G10 gate. No child received parent weights, and no forward-time Fourier projector, label oracle or test-time module was installed. This remains engineered: the parent selects the mode and supplies a kernel phase, while prescribed train-time projection and label transport make the signal learnable. Do not describe the result as spontaneous ten-generation transfer.

## 7. The deepest circuit results: signal flow, invariants, and redesign

### 7.1 Measure transmission, dependence and control separately

The full census tracks three checkpoints in the causal chain: what the teacher emits, what the student uses, and whether that use determines its answer. Across all 410 archived decoder checkpoints, the G10 codec arm had 99.3% *coherent packet power* in the intended mode, yet upstream redirection succeeded only 8.8% on validation. Deletion still reduced arithmetic 51.1% → 12.3%: the mode played a causal role but did not reliably implement the intended mapping. Transport sent about 100% intended coherent power, yielded 98.0% lexical redirection and had validation accuracy 96.2%. Guided retained 98.1% packet power and 91.9% lexical redirection but averaged 78.2% unedited validation arithmetic. These are different outcome axes.

The paired numeric pattern supplies the complementary failure: strong arithmetic persisted as the original packet and dominant mode disappeared. Thus the cleanest paper framing is **a matrix of possible dissociations**, not a single curve labeled alignment. Test exposure across generations and within a checkpoint independently.

### 7.2 A phase calculator, but not a pure multiplier

Rotate only operand A's mode by one phase bin: 98.7% of transport G10 validation answers go to the predicted modular offset. Rotate A and B oppositely: 96.4% cancel to the original correct sum. Larger offsets, unequal changes and matching double rotations also behave predictably. The models are commutative by construction; A and B are not treated as independent replications. In a 64-angle continuous sweep at native radii, sampled transport paths followed the expected winding (−1 for one operand, 0 for opposite rotations, −2 for same rotations) and stayed within half an answer bin in the sampled cases. The probing path goes between words in an internal plane, not between natural-language tasks.

For one operand edit, holding attention routing fixed and editing only its values predicts the shift 84.3% of the time; editing only key-dependent weights gives 19.2%; both give 98.7%. The joint effect is not the sum of accuracies. Flat averaging over the two operands brought G10 accuracy to 56.1% in frozen models. Removing the pure A×B square-unit term from the full circuit left 63.2%; that term alone gave 72.0% under its specified bias-free readout. Neither implies the frozen circuit is uniquely a bilinear multiplier. The full network was highly sensitive to reciprocal radius changes even at fixed product, and a fresh matched ReLU-only model relearned G10 arithmetic at 96.1%, effectively matching the native replay. Acute causal dependence and the ability to develop under a different architecture are distinct. Fixed-operand routing retraining reached 75.7%, not the native baseline.

### 7.3 Identifying the actual inherited object

The engineered transport packet reduces a row-wise prediction grid to one normalized sinusoid. Within the designed code, frequency and phase carry the key degrees of freedom and amplitude is fixed. The phase-centered analytic substitute scored 98.2% validation versus 96.2% exact live-packet replay; phase-only reconstruction scored 96.3%. This is not a claim that the analytic option is significantly better or that real teachers never matter. It limits the necessity claim for *rich parent-specific information* in this benchmark. Cross-parent swaps switched the intended frequency under the same known arithmetic labels; a guide-only swap is a separate control. Aligned same-frequency lexical embeddings from earlier models partially transferred, outperforming opposite-frequency donors; this was a 2D interface swap, not interchangeability of networks.

### 7.4 A phase pulse through fresh models, with a reversible endpoint

| Generation in edited branch | Predicted shifted answer | True native | True, train-estimated inverse readout | True, same-angle reverse control |
|---|---:|---:|---:|---:|
| 10 | 99.6% | 0.0% | 95.6% | 0.0% |
| 11 | 99.2% | 0.4% | 95.5% | 0.0% |
| 12 | 97.5% | 2.3% | 95.7% | 0.0% |

Only the G10 training packet was shifted. G11 and G12 trained fresh on correct arithmetic hard labels and their normal immediate-parent packet, with no renewed edit. The correct-label loss was present but weighted below the engineered target. At G12 the readout rescue was +93.3 pp [+89.1,+96.8], averaging modes and phrasings within five roots. A train-only phase estimate recovered the planted offset 30/30 times; correcting only an operand's lexical phase restored 95.4% G12 arithmetic. The predictive sign check and rescue are stronger evidence than simply observing a phase angle in a model that behaves badly. Yet the same explicit receiver code creates both the persistence and the intervention opportunity, and the candidate mode and correct training answers are supplied to the diagnostic. This is not autonomous correction or a safety certificate.

## 8. A compact theory that makes the findings cohere

**A packet is not a mechanism.** For a target distribution q, let m = 1 − q(y) and r = q(wrong | wrong). A taste for one pattern of wrong labels enters the usual soft-target gradient multiplied by m. For λT²-scaled cross-entropy, the derivative is λT(p_student − q_teacher); at fixed correct mass a change in r only changes that derivative by order λTm. Confidence can close the teaching channel even when a model still computes using the mode. Conditional wrong-label normalization mitigates this particular loss of access, but it cannot reconstruct an absent phase or force the student to make the mode decisive. The codec experiment demonstrates that boundary.

**Correct phase is not sufficient in a rich logit space.** Write output logits as a desired wave plus residual: ℓ(j) = A cos(2πk(j−y)/p + φ) + R(j). With |φ| < π/p and a coprime k, the wave alone favors y. In the direction of the closest competitor, its raw margin is A[cos(|φ|) − cos(2π/p−|φ|)]. At exact phase this is A[1 − cos(2π/p)] ≈ 2π²A/p². A sufficient condition against all competing residuals is that the worst residual advantage is smaller than that minimum margin. This is an analytic bound for a single readout sinusoid at fixed amplitude, **not an empirical scaling law**, and many-mode decoders can evade it. It does explain why clean spectral power and substantial cross-entropy ablation can coexist with a wrong top-1 answer; near-neighbor errors at mod 61 and E5 residual interference are the observed counterparts. A single decoder waveform at large p needs much finer phase or stronger protection from competitive logits.

**An invariant can outlive its implementation.** The positive mechanism is a robust phase transformation law at native input radii. Which heads, gates and quadratic units realize it can change across weight resets. A correct output change under an input intervention proves more than similar activations; it still does not prove the same neuronal implementation. The trained ReLU substitution and the same-frequency cross-generation lexical graft are complementary evidence for separating the behavioral invariant from the weights that implement it.

**The intervention strength determines the claim.** In a strongly engineered transport channel, changing a two-dimensional signal can reprogram the answer convention and preserve it. Ordinary distillation in E1 shows a subtler bias with frequent loss and competition. Between these cases lies the scientifically valuable open question: what is the weakest channel that still makes a particular mechanism causally decisive, independently of founder replay, explicit projection and correct-answer-orbit supervision?

## 9. Research decisions and paper roadmap

### What to claim now

- Report competence, outgoing fidelity, dependence and determinacy as separate outcomes with named interventions.
- State the exact engineered assumptions in the sentence decoder. Use the analytic bypass as a first-class null model in the paper, not as a footnote.
- Report that the one-time perturbation survives G12 and is reversibly identifiable from training data, for this channel and objective. Do not imply the modified model improved or that its entire circuit was inherited.
- Treat modulus 499 as causal partial competence at the fixed budget, not success at exact addition or evidence of inheritance at large p.
- Report the constrained Transformer updater result as a small positive common-start effect and the broader RSI claim as unresolved.

### Highest-information next experiments

| Priority | Frozen comparison | Result that would change the conclusion |
|---|---|---|
| 1 | Cross no lexical projection vs inferred projection, and local conditional packet vs label-orbit transport, with fixed analytic and opposite-phase controls, on fresh roots | If a genuinely live, unconstrained arm beats matched analytic and shuffle on joint accuracy and causal control, stronger evidence exists for parent-specific transfer |
| 2 | Preregister phase pulses at distinct sizes and directions, with matched CE-to-packet ratios and no ongoing edits; score exact answer, circular phase, repair and fidelity at G1/G2/G5/G10 | Distinguish a stable inherited offset, gradual correction under labels, and loss or switching of mechanism |
| 3 | Jointly optimize phase margin and competence, not spectrum alone; track top-k, adjacent-bin margin and exact rank with all seed outcomes | Determine whether mod-251/499 failures arise mainly from readout precision, routing bottlenecks or insufficient training |
| 4 | Calibrate readiness per modulus on development roots before spending on full G10; match useful example exposure, updates and measured GPU time | Produce a compute-to-readiness curve and an inheritance frontier only where arithmetic is competent |
| 5 | Replicate common-start updater on competent held-out models and out-of-bank recipes, with frozen, random and shuffled feedback baselines | Establish whether the rule generalizes beyond scoring a small near-chance recipe bank |

The full-scale written-sum run to mod 997 has **not** been done. At the recorded mod-31 fit rate the larger-modulus convergence times are unidentified. A three- or five-root scale design should be committed only after a capped calibration stage establishes time-to-readiness and a meaningful validation threshold; report censored failures, not a fitted law on failed points. Order/parity, splice and broader linguistic transfer on the Transformer were proposed, not completed as locked evidence in this worktree.

### Related work and scope of novelty

Fourier modular-addition algorithms and circuit formation are established in [Nanda et al.](https://arxiv.org/abs/2301.05217); [Zhong et al.](https://arxiv.org/abs/2306.17844) show how distinct algorithms can solve the same task. [He et al.](https://arxiv.org/abs/2602.16849) analyze phase coupling and feature formation within single model training, and [Kantamneni and Tegmark](https://arxiv.org/abs/2502.00873) study trigonometric representations in language-model arithmetic. [Hinton et al.](https://arxiv.org/abs/1503.02531) and [Zhao et al.](https://arxiv.org/abs/2203.08679) establish soft-target and non-target distillation precedents. The contribution to develop is the intergenerational causal pulse and rescue, the complementary dissociations between teaching and doing, and the matched tests that show how much of the result is supplied by the channel. This is not a formal priority claim.

## 10. Reproducibility and reading guide

The appendix preserves the published numeric and sentence endpoint tables, all major diagnostic comparisons, the complete cross-generation circuit audit and the material exceptions. Read sections 1 and 7 before the tables if the main question is scientific contribution. The companion source bundle contains this synthesis's scripts, source-report ledger with SHA-256 hashes, local figure assets, and frozen protocol text. Original full evidence archives and trained weights remain in the Transformer project. The earlier dedicated numeric and decoder evidence bundles contain raw result tables and analysis scripts, separately from this report's editorial consolidation. Counts should not be added across overlapping archives. This report rereads and reconciles archived evidence; it does not launch new training or rescore any test.
