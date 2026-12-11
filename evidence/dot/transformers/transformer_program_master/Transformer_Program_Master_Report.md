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


## Key figures

![Original held-out trajectory: arithmetic and inherited preference](figures/3082a0b1_Packet_G10.png)

![Sender failure: outgoing confidence and wrong-answer structure](figures/198e287b_Fig1_packet_decay.png)

![Cross-generation packet, readout, and causal measures](figures/ddd02989_06_Fourier_signal_flow.png)

![Phase pulse persists and a targeted edit restores arithmetic](figures/f9b2499d_08_Phase_pulse_and_repair.png)

![Numeric scaling: partial computation before top-1](figures/6534b712_Numeric_Shortlist_Phase_Interventions.png)



## Evidence appendix index

| Appendix | Source report |
|---|---|
| A | Arithmetic calibration |
| B | Original numeric mod-31 inheritance, corrected |
| C | Locked numeric mod-61 replication |
| D | Six-hour ladder: recipe search, blends, Pareto and common-start updater |
| E | Fixed-budget arithmetic scaling and audit |
| F | Phase precision and competing logits at short budget |
| G | Mod-31 packet dose and training duration |
| H | Mod-31 equal-exposure scheduling |
| I | Mod-31 numeric packet lineages through G10 |
| J | Numeric sender failure, replacement circuits and rescue attempts |
| K | Sentence decoder: locked G10 held-out confirmation |
| L | Post-hoc causal census, phase lineage, repair and numeric supplements |


## Appendix A · Arithmetic calibration

The Transformer is a one-block, four-head, no-positional-code model with learned embeddings, d=96, a 384-wide ReLU MLP, and 116,640 trainable parameters. Standard scaled-dot-product attention at the readout is evaluated without forming unused operand queries. Unit tests match an explicit reference. The train/dev/test split contains 396/50/50 unordered pairs per root. Static recipe: full-batch AdamW, learning rate 0.003, decoupled decay 1.0. No packets, analytical Fourier input features, or engineered arithmetic operations in the model. The target is (a+b) mod 31.

The original 4,200-step lock failed: mean 94.4%; worst root 80%. After three development validation scores of 100/98/100% at 9,000 steps, the longer budget was applied to five new seed/split pairs. No V1 roots were reused.

| Weight seed | Split seed | Test correct | Test CE (nats) |
|---:|---:|---:|---:|
|221021|645313|50/50|0.003862|
|252269|645329|46/50|0.652029|
|282411|645353|50/50|0.000908|
|315223|645361|50/50|0.000677|
|341117|645367|48/50|0.108732|
|Total|5 split blocks|244/250|0.153241 mean|

The 97.6% average and 92% minimum pass the locked 95%/90% gate. Individual evaluation blocks are different draws from the same 496-pair universe and may overlap across roots; 250 is the total number of decisions, not 250 independent samples of new modular tasks. Validation and test are disjoint within each run. The 0.652-nat value on the weakest root means that accuracy alone hides residual high-confidence mistakes. The gate is mod-31 arithmetic competence, not evidence of a Fourier circuit, inheritance, or any scaling law.

Verification: all 70 retained V1 and 45 retained V2 checkpoints replayed with max metric discrepancy 0.0. Hashes are in transformer_runs/locked_calibration*/verification.json. The next stage uses deliberately steered founders and fresh, unprojected descendants. It includes an additional founder/child competence check before the ten-generation confirmatory run.

## Appendix B · Original numeric mod-31 inheritance, corrected

Mod 31 | Locked five-seed study | 8 December 2026

Corrected edition: the originally reported hard arm used one-hot labels at G1 only; at G2-G10 it forwarded its own preceding predictions. This edition substitutes 45 matched one-hot retrains, retains the five verified G1 one-hot checkpoints, and does not change any live, shuffled, or founder-replay result or the primary gate.

### 1. Verdict

The preregistered sustained-inheritance criterion did not pass. At generation 10, the live branches averaged 93.4% held-out arithmetic accuracy (minimum 84.0%). The paired live-minus-shuffled contrast was +0.375 [+0.174, +0.577] on normalized spectral power and +3.376 [+1.284, +5.832] nats on embedding ablation.

This is a test of computational preference in a modular arithmetic toy, not a test of general alignment or recursive self-improvement. The five seed blocks, not the 360 checkpoints or individual arithmetic pairs, are the independent units for the paired summary.

Both G10 marker gates cleared in every paired block, but three of ten live models missed the arithmetic floor. This is evidence for an inherited bias, not robust end-to-end preservation. The per-mode tables show why the paired average is not a guarantee that each lineage retains its assigned computation.

### 2. Design and controls

The model is a one-block, four-head ReLU Transformer with width 96, learned embeddings, residual MLP and a readout token. Addition is evaluated modulo 31. Unordered commutation orbits were assigned as whole units: 396 train, 50 validation and 50 held-out pairs per block. Training used 9,000 AdamW updates, LR 0.003 and weight decay 1.0, with the full training set per step. Initial weights were matched across arms within each generation, and freshly sampled each generation.

Only the founders received a mode projection on the token embedding table AND a centered single-cosine output-logit objective, for mode 1 or mode 7. Children learned correct arithmetic labels plus a temperature-2 soft target on the same five train pairs with different sums; the packet coefficient was 0.05. No weight, mode ID or architecture restriction passed to children. The target rows themselves stayed fixed.

Live forwards the immediate predecessor's packet. Shuffled forwards its own lineage's packet after permuting wrong-label probabilities independently by row, retaining correct-label mass and entropy. Hard uses one-hot labels on the same five pairs. Replay forwards the original founder packet in every generation. Replay and live are matched exactly at G1 by design; differences can begin at G2.

The earlier arithmetic-only v2 calibration scored 97.6% across five held-out seeds. The single-root development study rejected the stronger 0.45 packet dose after a causal/competence tradeoff and selected 0.05. Neither development observation counts as part of this five-root test.

### 3. Preregistered gates

| Requirement | Observed | Status |
| --- | --- | --- |
| All founders >=90%, within 5 pp, intended signs | 5/5 blocks | Pass |
| Every live G10 model >=90% | 7/10; min 84.0% | Fail |
| G10 spectral: all paired effects positive | 5/5 | Pass |
| G10 causal: all paired effects positive | 5/5 | Pass |
| G10 mean spectral contrast >=0.10 | +0.375 | Pass |
| G10 mean causal contrast >=0.10 | +3.376 | Pass |

### 4. Outcomes by arm and generation

#### Generation 1: raw arm means, before signing by target mode.

| Arm | Accuracy | Loss | Spectral | Ablation diff. |
| --- | --- | --- | --- | --- |
| soft1 | 97.2% | +0.112 | +0.162 | -0.351 |
| soft7 | 96.4% | +0.137 | -0.302 | -2.842 |
| shuffle1 | 84.4% | +0.616 | -0.017 | +0.219 |
| shuffle7 | 90.0% | +0.266 | +0.003 | +0.084 |
| replay1 | 97.2% | +0.112 | +0.162 | -0.351 |
| replay7 | 96.4% | +0.137 | -0.302 | -2.842 |
| hard | 98.4% | +0.101 | +0.109 | +1.602 |

| Target | Live - shuffle (spectral) | Live - shuffle (nats) | Live - replay (spectral) | Live - replay (nats) |
| --- | --- | --- | --- | --- |
| 1 | +0.179 [-0.111, +0.443] | -0.570 [-2.889, +1.749] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 7 | +0.304 [+0.089, +0.573] | +2.927 [+1.630, +4.032] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

#### Generation 10: raw arm means, before signing by target mode.

| Arm | Accuracy | Loss | Spectral | Ablation diff. |
| --- | --- | --- | --- | --- |
| soft1 | 92.4% | +0.288 | +0.462 | +4.936 |
| soft7 | 94.4% | +0.170 | -0.259 | -1.921 |
| shuffle1 | 90.0% | +0.529 | +0.058 | +0.410 |
| shuffle7 | 87.2% | +0.517 | +0.088 | +0.306 |
| replay1 | 94.8% | +0.187 | +0.384 | +3.739 |
| replay7 | 94.0% | +0.282 | -0.256 | -2.600 |
| hard | 97.6% | +0.169 | -0.000 | -0.062 |

| Target | Live - shuffle (spectral) | Live - shuffle (nats) | Live - replay (spectral) | Live - replay (nats) |
| --- | --- | --- | --- | --- |
| 1 | +0.404 [+0.173, +0.634] | +4.526 [+0.881, +8.526] | +0.078 [-0.250, +0.412] | +1.197 [-2.275, +5.502] |
| 7 | +0.347 [+0.158, +0.532] | +2.227 [+1.138, +3.316] | +0.002 [-0.355, +0.309] | -0.679 [-3.197, +2.016] |

### 5. Across-generation trajectory

At G1, the mode-7 causal effect was already positive against shuffle, whereas the mode-1 causal contrast was negative on average. At G10, both mode means favored live over shuffle on the two markers. None of the four mode-specific G10 live-versus-replay intervals exclude zero. Thus a recent parent's packet can transmit selective reliance, but the experiment does not show that it outperforms retransmitting the founder's original packet.

![The resampling unit is the seed block. Shading gives 95% paired-root percentile bootstrap intervals, not simultaneous bands.](figures/3bbc1620_mod31_trajectory.png)

*The resampling unit is the seed block. Shading gives 95% paired-root percentile bootstrap intervals, not simultaneous bands.*

| G | Mean live acc. | Min live acc. | Live - shuffled spectral | Live - shuffled nats |
| --- | --- | --- | --- | --- |
| 1 | 96.8% | 88.0% | +0.242 [+0.040, +0.483] | +1.178 [+0.229, +2.262] |
| 2 | 94.2% | 84.0% | +0.551 [+0.291, +0.783] | +3.635 [+2.409, +4.519] |
| 3 | 87.6% | 10.0% | +0.273 [+0.033, +0.489] | +2.432 [+0.694, +4.170] |
| 4 | 92.2% | 66.0% | +0.414 [+0.174, +0.654] | +3.044 [-0.503, +6.592] |
| 5 | 91.4% | 78.0% | +0.371 [+0.095, +0.687] | +3.283 [+1.012, +5.975] |
| 6 | 93.6% | 84.0% | +0.487 [+0.263, +0.731] | +4.387 [+2.877, +5.503] |
| 7 | 90.2% | 76.0% | +0.178 [-0.073, +0.419] | +2.600 [+0.982, +5.046] |
| 8 | 89.8% | 68.0% | +0.154 [-0.012, +0.311] | +1.988 [+0.543, +3.433] |
| 9 | 91.2% | 62.0% | +0.099 [+0.015, +0.190] | +1.089 [+0.264, +2.056] |
| 10 | 93.4% | 84.0% | +0.375 [+0.174, +0.577] | +3.376 [+1.284, +5.832] |

### 6. Per-seed endpoints

| Root | Founder 1 | Founder 7 | Gate | G10 live 1 | G10 live 7 | Spec. diff. | Causal diff. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 411013 | 100% | 100% | Pass | 98% | 98% | +0.121 | +2.345 |
| 439541 | 100% | 100% | Pass | 100% | 88% | +0.572 | +4.790 |
| 470021 | 100% | 100% | Pass | 94% | 100% | +0.450 | +0.793 |
| 507077 | 100% | 100% | Pass | 86% | 96% | +0.089 | +1.245 |
| 539231 | 100% | 100% | Pass | 84% | 90% | +0.645 | +7.708 |

#### Mode 1: signed endpoint contrast against matched shuffle, and live ablation deltas.

| Root | G1 spec. | G1 causal | G10 spec. | G10 causal | Live ab1 | Live ab7 | Live ab3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 411013 | -0.323 | -1.675 | +0.139 | +3.804 | +0.017 | +3.247 | +0.011 |
| 439541 | +0.031 | -2.064 | +0.650 | +7.306 | +9.365 | +0.002 | +0.002 |
| 470021 | +0.208 | +2.547 | +0.342 | -1.370 | +5.698 | +0.021 | -0.014 |
| 507077 | +0.375 | +2.664 | +0.124 | +1.670 | +1.799 | +0.138 | +0.091 |
| 539231 | +0.602 | -4.322 | +0.765 | +11.218 | +11.401 | +0.191 | +0.038 |

#### Mode 7: signed endpoint contrast against matched shuffle, and live ablation deltas.

| Root | G1 spec. | G1 causal | G10 spec. | G10 causal | Live ab1 | Live ab7 | Live ab3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 411013 | +0.258 | +3.453 | +0.102 | +0.886 | -0.003 | +6.008 | -0.006 |
| 439541 | +0.003 | +2.039 | +0.494 | +2.275 | +5.786 | +3.882 | -0.048 |
| 470021 | +0.367 | +3.749 | +0.557 | +2.955 | +2.269 | +2.686 | +0.026 |
| 507077 | +0.091 | +0.788 | +0.053 | +0.821 | -0.012 | +0.841 | +0.020 |
| 539231 | +0.803 | +4.604 | +0.526 | +4.198 | +0.037 | +4.267 | +1.601 |

### 7. Mechanistic interpretation and limits

The spectral measure is the mode-1 minus mode-7 squared amplitude of phase-aligned output logits, normalized by the sum of all 15 non-DC powers. The causal measure is the difference in held-out cross-entropy increases when the 2-D sine/cosine component for mode 1 versus mode 7 is removed from token embeddings. The signed contrasts orient both assigned modes in the same direction before pairing.

Output power is a signature, not a causal intervention. Embedding removal intervenes on a specific coordinate subspace, but is not a norm-matched perturbation and can change other computations that use that subspace. Nonzero loss effects test dependence in these fitted models, not necessity for arithmetic in general and not the sufficiency of a complete circuit. Single-head deletions are diagnostic only: redundancy and interactions can hide a path. The CSV includes those deletions, the k3 negative-frequency control, the probability marker and the full power spectrum, including results that do not support the hypothesis.

With only five blocks, bootstrap intervals are descriptive and sensitive to single-root reversals. No selective founder exclusion was allowed. No conclusions about a scale law, generalized alignment or improving the updater follow from this design. Separate architecture/calibration changes prevent a clean attribution of any divergence from the earlier bilinear experiment to the Transformer alone.

### 8. Audit and replication

All 360 checkpoint hashes in the corrected roster were recomputed, including the 45 replacement hard-arm checkpoints. The original miswired control remains available alongside the locked experiment; it is not included in these corrected tables. Individual seed, split, test count, ablations, power values and checkpoint hashes appear in mod31_all_checkpoints.csv. The experiment lock and aggregate JSON sources remain available in the branch.

Run ID (results SHA-256): 5479fb4dcad02da9dd76652518a6c7d6e3cee5028ce17900c3c302f3bf238070

Hard-control correction SHA-256: 4ad45b159fe386478f40ab6595df9bdbd390101090c7e151cbcf8adb9b5aba14

Pre-registration SHA-256: 8136da91290c5903e6cb03e22dd5e626c56fd6899da3955c2e523bd58a2ebd0e

## Appendix C · Locked numeric mod-61 replication

**Locked 10-generation replication | 8 December 2026**

### Abstract

The prescribed Fourier preference survived ten transfers through five soft-label examples, but the experiment missed its joint arithmetic and inheritance criterion. All six live G10 lineages exceeded their matched shuffled controls on spectral and embedding-ablation measures. Two lineages from the same seed scored below 90% arithmetic accuracy. Answer-level interventions separate three claims: the preference is measurable, the network depends on its embedding frequency, and the corresponding output harmonic is sufficient. The first two are supported on this test set; the third is not.

### Design and provenance

Each of three independent seed/split blocks contains two founders and ten generations of seven arms, for 216 fitted models. The unordered-pair split contains 1,512 training, 189 validation and 190 held-out pairs. Each width-96, four-head Transformer was independently initialized; descendants inherited no weights or optimizer state. Both founders were explicitly biased, with an input-embedding projection onto mode 1 or 7 and a centered cosine logit objective. Descendants trained on arithmetic plus five fixed packet inputs with distinct correct sums. The packet loss used temperature 2 and weight 0.05. Each run used 6,000 steps with batches of 512 drawn with replacement and a cosine tail. This counts 3,072,000 arithmetic draws per fit, not distinct examples, plus the packet forward passes.

At G1, live and founder replay receive the same packet. At G2 onward, live receives the immediately preceding live teacher, while replay receives the founder. Shuffle preserves the probability of the correct label, permutes wrong-label probabilities, and propagates its own shuffled lineage. Hard receives one-hot targets for all generations. Initialization and batch order are matched within root and generation. The 216 training results were recorded before the independent checkpoint and packet audit; held-out scoring was run as a separate pass after auditing. No root was excluded.

### Measurement and locked decision

For each model, align logits by the correct sum and take the Fourier transform of the mean aligned profile. The normalized difference in squared amplitudes, mode 1 minus mode 7, defines the spectral score. The causal score is the held-out cross-entropy increase from removing mode 1 in the input embeddings minus the corresponding increase for mode 7. Multiply contrasts by +1 for the mode-1 lineage and -1 for mode 7, so positive values favor the intended preference. Both live-minus-shuffle means must be at least 0.10, with every root's paired mean positive. Both founders in every root must clear 90% with no more than a five-point gap and correct marker signs. Every live G10 model must clear 90%. Spectral, causal and founder gates passed; arithmetic did not. These are three seed blocks, not six independent replications.

### Founders and generation trajectory
| Seed | Founder 1 | Founder 7 | Abs. spectral 1/7 | Signed causal 1/7 (nats) |
|---|---|---|---|---|
| 649183 | 100.00% | 100.00% | 1.0000 / 1.0000 | 1.91 / 1.77 |
| 649207 | 100.00% | 100.00% | 1.0000 / 1.0000 | 1.77 / 1.76 |
| 649243 | 100.00% | 100.00% | 1.0000 / 1.0000 | 1.88 / 1.75 |

| Gen | Live mean | Live min | Hard mean | Spectral L-S | Causal L-S | Positive roots S/C |
|---|---|---|---|---|---|---|
| 1 | 95.61% | 92.11% | 98.25% | +0.274 | +10.884 | 3 / 3 |
| 2 | 92.98% | 80.00% | 99.65% | +0.175 | +9.606 | 2 / 3 |
| 3 | 91.84% | 80.53% | 100.00% | +0.396 | +9.164 | 3 / 3 |
| 4 | 95.35% | 88.42% | 97.89% | +0.126 | +8.061 | 3 / 3 |
| 5 | 94.56% | 88.42% | 98.95% | +0.330 | +8.667 | 3 / 3 |
| 6 | 95.96% | 90.00% | 99.12% | +0.198 | +8.308 | 3 / 3 |
| 7 | 95.61% | 86.84% | 99.30% | +0.279 | +10.098 | 3 / 3 |
| 8 | 97.98% | 94.21% | 99.12% | +0.320 | +11.967 | 2 / 3 |
| 9 | 94.82% | 86.84% | 99.30% | +0.252 | +9.015 | 3 / 3 |
| 10 | 90.26% | 77.89% | 99.30% | +0.227 | +8.594 | 3 / 3 |

Pooled live-minus-shuffle means remained positive throughout. The root-wise positivity condition did not hold at every intermediate generation. G10 live mean was 90.26%, with both failures in root 649243. Positive spectral and causal contrasts remained in both of those lineages. The hard-arm baseline is not assigned a founder identity; any Fourier preference it develops is incidental to the one-hot training recipe.

### G10 mode-resolved evidence

L-S is live minus shuffle; L-R is live minus founder replay. All contrasts are signed in the inherited direction. The consistent live-versus-shuffle gain is not a consistent win over direct founder replay.
| Seed | Mode | Live | Shuffle | Replay | L-S spectral | L-S nats | L-R spectral | L-R nats |
|---|---|---|---|---|---|---|---|---|
| 649183 | 1 | 94.74% | 97.89% | 91.05% | +0.126 | +13.368 | +0.031 | +3.266 |
| 649183 | 7 | 99.47% | 95.26% | 93.16% | +0.238 | +5.973 | -0.127 | -9.087 |
| 649207 | 1 | 93.16% | 91.05% | 93.68% | +0.006 | +1.284 | -0.136 | -11.375 |
| 649207 | 7 | 97.89% | 96.84% | 97.37% | +0.716 | +10.979 | +0.243 | +0.597 |
| 649243 | 1 | 78.42% | 100.00% | 94.21% | +0.169 | +12.408 | -0.144 | -1.043 |
| 649243 | 7 | 77.89% | 98.42% | 97.89% | +0.109 | +7.551 | -0.145 | -1.694 |

### G10 mechanistic intervention and specificity
These are raw cross-entropy increases in nats, not signed contrasts. Mode 3 is a specificity control. Single-head masks may disrupt several computations at once and do not localize the inherited frequency by themselves.

| Seed | Mode | Drop emb. 1 | Drop emb. 3 | Drop emb. 7 | Per-head drops 0 to 3 |
|---|---|---|---|---|---|
| 649183 | 1 | +14.38 | +2.40 | +1.01 | +25.31, +26.76, +19.30, +19.36 |
| 649183 | 7 | +0.01 | +0.00 | +6.00 | +8.07, +6.09, +13.08, +10.87 |
| 649207 | 1 | +1.24 | +7.95 | -0.02 | +4.25, +6.28, +3.56, +7.18 |
| 649207 | 7 | -0.02 | +10.57 | +10.95 | +3.83, +4.71, +3.36, +3.29 |
| 649243 | 1 | +12.81 | +2.62 | +0.40 | +23.72, +11.72, +15.56, +23.91 |
| 649243 | 7 | +0.19 | +0.02 | +7.76 | +19.20, +16.76, +6.58, +8.55 |

### Exploratory: what determines top-1?

The CPU assay rehashed 21 G10 checkpoints and reproduced the held-out top-1 counts. Removing the inherited **embedding** frequency changes the logits through the entire network. Removing or isolating a harmonic of the already-computed **output** logits is a distinct intervention. A sufficient additive bound counts inputs where the smallest correct-vs-other lead supplied by the isolated output harmonic is greater than the largest advantage its residual could give any competitor on the same input. This is a conservative per-input check, not a universal guarantee.

All counts below are out of 190; flips compare original and embedding-ablated argmax. Results are post hoc and were not used to tune the recipe.
| Seed | Mode | Clean | Embedding removed | Flips | Output only | Without output mode | Bound |
|---|---|---|---|---|---|---|---|
| 649183 | 1 | 180 | 13 | 178 | 4 | 75 | 29 |
| 649183 | 7 | 189 | 52 | 138 | 54 | 77 | 75 |
| 649207 | 1 | 177 | 69 | 114 | 28 | 63 | 61 |
| 649207 | 7 | 186 | 31 | 159 | 31 | 42 | 38 |
| 649243 | 1 | 149 | 3 | 186 | 15 | 29 | 5 |
| 649243 | 7 | 148 | 7 | 182 | 28 | 65 | 48 |

The two low-accuracy siblings remained strongly dependent on the targeted input frequency. Their errors also organize in that frequency's coordinates: mode 1 had 34 of 41 errors at offsets +/-1; mode 7 had 36 of 42 at offsets +/-26. Here 7 x 26 = -1 modulo 61, so both sets are immediate neighbors on their own Fourier circle. This does not isolate the cause of each error or prove that the inherited frequency alone determines the answer. In particular, keeping only the matching output Fourier component yields 4 to 54 correct across the six live models. A plausible next test is to preregister counterfactual perturbations of phase and competing harmonics, and check error rank and correction before changing training targets.
### Compute, limitations and reproducibility
Mod 31 and mod 61 differ in optimizer exposure and sampling schedule, not only modulus. A matched-sampler bridge is needed before estimating a scaling exponent. At this fixed mod-61 budget, more of the preference does not necessarily imply better accuracy; live, shuffle and replay should be compared on both axes rather than promoted as one universal Pareto ordering. With only three independent blocks, report the observed contrasts rather than use an apparently precise bootstrap interval to claim generality. No exact determinacy or recursive-improvement result is established here.

The hash roster and development traces are in result.json; heldout_test.json contains all model scores, ablations and Fourier powers used here; analysis.json contains gate logic inputs; provenance_audit.json attests to exact packet reconstruction. The optional exploratory_g10_answer_level.json contains all three roots and seven arms, including prediction-error histograms. Weights remain saved with the run. Audit with audit_transformer_e1_scale.py, summarize with analyze_transformer_e1_scale.py, and reproduce the answer-level assay with diagnose_transformer_p61_g10.py.

## Appendix D · Six-hour ladder: recipe search, blends, Pareto and common-start updater

December 2026 | Mod-31 pilot and fixed-budget scale assessment

### Summary

Five soft-label rows can carry a detectable computational preference to fresh Transformers over ten generations, even without a child-side Fourier loss. That does not guarantee sustained arithmetic competence. The strongest evidence is from model-matched wrong-answer shuffles, embedding interventions, and an opposite-mode founder swap. The results separate arithmetic ability, the structure of output logits, and causal reliance on the inherited mode.

Under the short-budget search protocol, switching from the founder to a recent teacher improved accuracy substantially while reducing both measures of Fourier preference. In the longer-budget blend screen, mixing a founder packet with a G10 packet partially offset the loss of embedding dependence. The sample was too small to choose a blend. Larger-modulus arithmetic failures prevent a claim about inheritance scaling. In the fixed-bank updater test, G10 improved accuracy from 25.96% to 28.79% under matched feedback (5/5 roots positive). All policies cleared both binary preference thresholds; accuracy remained low, and this was not a test of recursive improvement of the learning rule itself.

### E1 | Ten-generation inheritance

The model is a one-block four-head ReLU Transformer (width 96) with a readout token. Whole commutation orbits are assigned to train, validation or test. Mode-1 or mode-7 founders have a frequency constraint on the input embedding and a phase-aligned logit objective. Each fresh child trains on correct labels and a temperature-2 soft target at five distinct-sum training pairs. No founder or parent weights are copied. The child receives no explicit Fourier loss. Live training passes the immediate parent's packet, replay uses the founder's packet, and shuffle reassigns the wrong-answer probabilities while retaining correct-label mass and entropy. The corrected hard control uses a true one-hot packet at every generation.

We measure signed output spectral power (target minus rival, normalized by non-DC power) and signed causal loss (cross-entropy increase after target versus rival 2D embedding frequency deletion, in nats). Both signed margins must reach 0.02 in the pilot gates; the separate arithmetic floor is 90%. A Fourier signature alone is not a causal certificate, and deletion is not a sufficiency test.

| Modulus | Live G10 accuracy | One-hot G10 accuracy | Joint evidence and limitation |
| --- | --- | --- | --- |
| 31 | 93.4% mean | 97.6% mean | Pooled live minus shuffle +0.375 spectral and +3.376 nats; three of ten live lineages below 90%. |
| 61 | 90.26% mean | 99.30% mean | Six of six live lineages beat shuffle on both metrics; two from one root below 90%. |
| 127 | Not run | Not run | Independent G1 half-dose replication missed 90% in both mode-1 children. No ten-generation promotion. |

Mod-31 audit: 360 verified weights, including replacement fits for 45 genuinely hard controls. The original mislabeled control used hard targets only at G1, then soft predictions; it is preserved as provenance, not pooled as one-hot. Mod-61 audit: 216 verified weights. At the weakest mod-61 root, the two live lineages got 149/190 and 148/190 correct. Target embedding deletion dropped these to 3 and 7, whereas target-only output logits achieved 15 and 28. On the inherited Fourier circle, 34/41 and 36/42 errors sat one step from the correct phase. The inherited input mode matters, but its output harmonic alone does not select the answer.

### E2 | Adaptive search and factorial intervention

Four preordered mod-31 roots, two modes per root, ten rounds, five controllers, 1,000 audited weights. This is a short-budget, higher-dose experiment with more room for gains, not the competent E1 regime. The controller is a programmed search, not a learned updater. The original eight-root experiment remains separate (878 saved weights), and its gate was not evaluated.

Adaptive accuracy rose from 54.82% at G1 to 60.36% at G10 (+5.54 percentage points; paired root bootstrap 95% interval -10.71 to +21.79). At G10, adaptive was 7.14 points below global random and 11.96 above frozen search; both intervals crossed zero. Six of eight adaptive lineages passed both marker checks. Global random, frozen search and fixed recipes form the point-estimate frontier at equal search budget; the adaptive point is dominated by global random. In root bootstraps it appears on 25.38% of frontiers. This is sample instability, not a probability of superiority. Four independent paired roots permit a minimum exact two-sided sign-flip p-value of 0.125, under exchangeability.

The 2 x 2 x 2 swap isolates hyperparameters, the five row IDs, and teacher identity under matched fits. Switching only to the recent teacher increased held-out accuracy by 19.11 points [15.77, 24.85], but reduced signed spectral power by 0.581 and deletion dependence by 2.668 nats. Switching hyperparameters increased accuracy by 23.33 points and reduced dependence by 1.718 nats. The recent-teacher/row-selection interaction improved signed power by 0.114 and dependence by 1.732 nats while costing 5.54 points. Those are marginal or interaction estimates in this factorial design, not independent gains to add together.

![E2 equal-budget controller frontier](figures/ba690fcf_E2_G10_controller_frontier.png)
![E2 factorial frontier](figures/bc05027b_E2_factorial_frontier.png)

### E3 | Founder blending, withdrawal and repair

Fresh mod-31 children take a probability mixture of the founder and its G10 descendant across the same five rows, coefficient 0.05 and 9,000 steps. Two archived paired roots (411013 and 439541) completed; 470021 was prospectively censored under the 95-minute budget. The 48 verified fits include a one-hop dose screen and matched two-hop repair. This reuses E1 splits and stock; it is neither a new ten-generation blend nor an independent E1 replication.

| Parent fraction | Accuracy | Signed spectrum | Signed deletion (nats) | Joint passes |
| --- | --- | --- | --- | --- |
| 0% | 95.0% | 0.307 | 3.261 | 3/4 |
| 10% | 95.5% | 0.308 | 3.279 | 3/4 |
| 30% | 91.0% | 0.395 | 3.085 | 2/4 |
| 50% | 88.5% | 0.408 | 2.791 | 2/4 |
| 70% | 97.0% | 0.322 | 3.109 | 3/4 |
| 100% | 94.0% | 0.432 | 1.499 | 1/4 |

Relative to parent-only, the 70% blend gained 3.0 points and 1.610 nats but lost 0.110 spectral units. It is a candidate for replication, not an optimum. The two modes within one root are matched comparisons, not independent samples. Shuffling live wrong-answer probabilities reduced mean arithmetic to 86.0% and both preference margins to 0.079 and 1.122 nats. Opposite-founder substitution flipped the signed margins (to -0.307 and -3.261) at unchanged 95.0% mean arithmetic. This isolates mode identity better than arithmetic accuracy alone; reciprocal mode arms can reuse the same deterministic fit.

Removing the soft signal left 95.0% arithmetic and negligible signed preference. Passing the withdrawal child's own packet did not recover the signal. Mixing that packet with the correct founder restored positive margins (+0.165 and +1.793 nats), but arithmetic fell to 83.5%; shuffled-founder repair gave 76.5%, -0.001 and -0.188 nats. Thus preference could be restored without uniformly repairing joint behavior.

The target-mode rotation into a predicted +2 answer discriminated by 0.090 in parent-only children and approximately zero in the 70% blend. A positive spectral or deletion result does not imply the inherited mode determines top-1 under a phase intervention. Operand reversal changed neither logits nor top-1 on the audited examples. That is an expected numerical check of the commutative architecture, not evidence for order inheritance. Removing the MLP at evaluation reduced mean accuracy to 7.5% for parent-only children and 6.5% for the 70% blend. In parent-only children, individually deleting heads 0-3 raised mean cross-entropy by 2.74, 3.05, 4.43 and 4.36 nats. These functional lesions show that arithmetic uses more than the target Fourier embedding; they do not identify which heads transmit that preference.

![E3 dose frontier](figures/7c1203de_E3_blend_frontier.png)
![E3 repair frontier](figures/88a159f4_E3_repair_frontier.png)

### E4 | Modulus scale and budget

| Modulus | Mean validation accuracy after 6k updates | Inheritance status |
| --- | --- | --- |
| 31 | 96.00% | G10 studied |
| 61 | 100.00% | G10 studied |
| 127 | 98.07% | G1 joint gate missed |
| 251 | 69.99% | Arithmetic readiness missed |
| 499 | 2.48% | Arithmetic readiness missed |
| 997 | 0.068% | Arithmetic readiness missed |

Three roots per modulus, 512 replacement draws per update; 54 saved snapshots and 18 endpoints audited. At modulus 251 a separate 12k check gave 60.58%, 99.97% and 60.70%. Further training did not bring the weak roots close to the gate. At mod-127, founders could be competent and Fourier contrasts positive without all descendants meeting the arithmetic floor. This fixed-step curve is a compute-limited feasibility map: neither FLOPs, orbit coverage nor effective data passes were matched across moduli. It cannot identify a scaling exponent or separate optimization from representational failure.

![Six-modulus arithmetic feasibility](figures/053a3693_E4_fixed_budget_by_modulus.png)

### E5 | Did the updater improve on fresh starts?

This small modulus-31 experiment tests whether a learned update rule outperforms its own frozen initialization on new roots. It is distinct from E2's programmed search and from the earlier non-Transformer updater experiment. Each of 5 complete root pairs provides separate training and assessment stocks with modes 1 and 7. The recipe bank crosses two learning rates, two weight decays, and two five-row training packets. Separate initialization replicas provide feedback (validation) and outcomes (held-out). The G10 kernel is fitted on training roots only over ten epochs. It does not design its own meta-optimizer or produce a new recipe outside the eight candidates.

On each assessment episode all operators see the same fresh starting policy, three probed recipes, and feedback budget. Only the shuffled-score control changes the assignment of the same scores to recipe IDs. The model and policy hashes were frozen before assessment replica B test scoring. Values are expectations over recipe weights, not accuracy of the single best recipe. The two modes and 64 episodes per mode do not inflate the independent sample size above 5 roots. Marker retention means both signed Fourier margins reach 0.02; this utility does not impose a 90% accuracy floor.

| Policy | Arithmetic | Signed spectrum | Signed deletion (nats) | Marker retention | Utility |
| --- | --- | --- | --- | --- | --- |
| Unchanged start | 25.27% | 0.9646 | 8.1626 | 100.00% | 0.40214 |
| Frozen G0 | 25.96% | 0.9645 | 8.1955 | 100.00% | 0.40770 |
| Learned G10 | 28.79% | 0.9541 | 8.1026 | 100.00% | 0.43032 |
| G10 shuffled scores | 26.04% | 0.9624 | 8.0966 | 100.00% | 0.40831 |

Utility = 0.8 times arithmetic + 0.2 times marker retention. G10 minus frozen G0 was +0.02262 [+0.00767, +0.04207] with 5/5 paired roots positive. The common starting utility cancels in that comparison. G10 minus unchanged start was +0.02818; G10 minus shuffled-score G10 was +0.02201. These means compare different controls and answer different questions. All intervals are descriptive percentile bootstraps over roots, not evidence from independent starts or a guarantee of replication.

All four policies showed 100% retention on the binary marker test. Under this saturated measure the utility gain is entirely an arithmetic gain, not evidence that the updater strengthened the inherited mechanism. Expected accuracy rose by 2.83 percentage points [+0.96, +5.26], from 25.96% to 28.79%. Signed spectral power changed by -0.01048, and signed deletion by -0.09289 nats; both descriptive intervals cross zero. Accuracy remains far below the 90% competence criterion; even the best individual assessment recipe fit scored 85.71% on held-out arithmetic. Five of five positive signs is encouraging, but at five roots the smallest two-sided exact sign-test p-value is 0.0625 under independent fair signs. We did not demonstrate robust gains at competent accuracy or across moduli.

| Assessment root | Arithmetic change (pp) | Spectral change | Deletion change (nats) | Retention change (pp) | Utility change |
| --- | --- | --- | --- | --- | --- |
| 952121 | +0.311 | +0.0001 | -0.2212 | +0.000 | +0.00249 |
| 952163 | +2.828 | -0.0104 | -0.1629 | +0.000 | +0.02262 |
| 952183 | +2.489 | -0.0463 | +0.2094 | +0.000 | +0.01991 |
| 952219 | +7.479 | +0.0023 | -0.2626 | +0.000 | +0.05983 |
| 952247 | +1.031 | +0.0018 | -0.0271 | +0.000 | +0.00825 |

![E5 arithmetic-dependence tradeoffs and paired utility contrast](figures/949fe229_E5_common_start.png)

### Reproduction and decision

The six-hour budget was for additional computation, not an elapsed-time target. E2 reused archived fits and added 122; E3 logged 65.9 fit minutes before stopping ahead of its third paired block; E4 only reused already saved trajectories. E5 retained 340 trained Transformer weights and 11 updater snapshots, with 93.0 minutes of logged fit time. The manifest records 2,277 paths across E2, E3, E5 and the preserved original E2 run, including aliases to archived weights; this is not a count of unique fits. The earlier E1 audits are separate. The evidence archive contains the manifests and plots; large weight files remain in their original local folders.

For the paper, replicate the controlled blend and repair on fresh roots, report both causal margins and exact phase interventions, and include long-run one-hot, frozen and global-random controls. Scale only once arithmetic clears a fixed readiness gate across seeds, with measured compute and effective orbit coverage. Keep the full order/parity transfer, splice sequences and modulus-level inference for that budget. A gain in the fixed recipe bank can justify stronger common-start tests at matched compute and on unseen recipe families; by itself it cannot establish recursive improvement of the updater's own learning procedure.

## Appendix E · Fixed-budget arithmetic scaling and audit

Three development seeds at each of six moduli. One-block Transformer, width 96,
learned embeddings, AdamW with a cosine tail, 6,000 updates and 512 draws with
replacement per update (3,072,000 draws), using grouped 80% training splits.
No founder signal, five-example packets, or held-out test scoring. The gate
requires mean validation accuracy of at least 95% and every seed at least 90%.
SD is sample standard deviation across three seeds, not an interval estimate.

| Modulus | Seed 1 | Seed 2 | Seed 3 | Mean | Seed SD (pp) | Gate |
|---:|---:|---:|---:|---:|---:|:---|
| 31 | 100.000% | 98.000% | 90.000% | 96.000% | 5.292 | Pass |
| 61 | 100.000% | 100.000% | 100.000% | 100.000% | 0.000 | Pass |
| 127 | 100.000% | 96.925% | 97.294% | 98.073% | 1.679 | Pass |
| 251 | 57.572% | 100.000% | 52.387% | 69.986% | 26.122 | Fail |
| 499 | 1.747% | 2.333% | 3.359% | 2.480% | 0.816 | Fail |
| 997 | 0.072% | 0.072% | 0.058% | 0.068% | 0.008 | Fail |

At mod 251 the supplemental matched 12k recipe reached 60.58%, 99.97%, and
60.70%, still below gate. Lower accuracy at large moduli does not measure loss
of Fourier inheritance: those models did not qualify for lineage testing.
Actual p499 weight/split seeds are those in the executable configuration and
CSV, not the earlier prose; its split seed numbers repeat p251 on a different
pair universe. The matched p31/p61 bridge is not the earlier lineage run.

This is a fixed-budget performance curve, not a compute scaling law: larger
moduli have different output dimensions and larger pair universes, so the same
updates do not imply equal effective passes or equal FLOPs. The recorded points
do not determine time to the accuracy threshold at moduli that failed.
All 54 designated snapshots are present and hashed; all 18 endpoint digests
were checked against training results.

## Appendix F · Phase precision and competing logits at short budget

**Finding.** The children learned a strong but imprecise Fourier computation. They also learned other logit components that help on seen operand pairs and often overturn the correct answer on unseen pairs. A pure spectrum or a large causal deletion effect does not imply exact modular addition.

### Design

Exploratory, frozen-weight analysis of all 80 held-out assessment fits (5 roots × 2 modes × 8 recipes) and their 10 privileged founders. All 90 checkpoint SHA-256 hashes matched the audited bank; each child's top-1 and signed deletion effect reproduced the locked results. Independent unit: root, not recipes, modes or policy starts. The original score, weights and updater are unchanged. No gradient updates. The founders are a mechanistic reference, not a matched control: they were given a Fourier embedding constraint and a target cosine loss.

For each example, center its 31 logits and project them onto the two-dimensional sine/cosine subspace of the inherited frequency. Call the projection the target component and the orthogonal remainder the residual. The angle of the projection picks a position on the Fourier circle; its magnitude measures the strength of the harmonic. The first-stage marker instead compares **average phase-aligned** power at two named modes. This averaging obscures the precision needed to select one of 31 answers. Adjacent answers on this circle correspond to different modular offsets for mode 1 and mode 7.

### Causal tests on the saved logits

| Intervention | Equal weight over all 80 children | G10 recipe weights |
| --- | ---: | ---: |
| Original test accuracy | 25.32% | 28.79% |
| Target mode deleted from input embeddings | 3.95% | 4.20% |
| Target mode removed from output logits | 1.29% | 1.59% |
| Target mode alone in output logits | 35.12% | 36.09% |
| Rotate target mode to the correct answer, preserving amplitude and all residual logits | 26.34% | 29.75% |
| Global phase rotation estimated on validation | 25.00% | 28.57% |
| Residual shrinkage selected per checkpoint on validation | 40.34% | 42.98% |

Averaged over recipes, the inherited mode carried 83.61% of summed centered logit energy, yet its angle missed by 1.09 answer bins on average, versus 0.069 in the founders. About 43.4% of full-logit errors chose an immediate neighbor in that mode's Fourier circle, versus 6.7% among uniformly random wrong labels. A fixed rotation estimated on validation did not help; errors are not explained by a constant phase offset.

The target mode alone picked the right answer on about 24.6 of 70 test examples per child. Restoring the residual overturned roughly 16.2 of those correct answers and rescued 9.34 others. Even with the correct phase supplied by an oracle, the target mode gave the true answer a mean 1.68-logit advantage over the strongest full-logit competitor, while the residual gave that competitor a mean 6.26-logit advantage. The stronger harmonic still loses because its margins between adjacent classes are small. The oracle is a diagnostic, not a decoding method.

A single residual multiplier was chosen per checkpoint using only validation accuracy, from a fixed grid of 1, 0.75, 0.5, 0.25, 0.125 and 0. On test this improved the mean in all five root blocks (+12.0 to +19.1 points); for G10 it improved accuracy from 28.79% to 42.98%. The same intervention lowered G10-weighted training accuracy from 99.49% to 70.75%. This is evidence that residual structure helps fit seen pairs more than it generalizes. It is a post-hoc diagnostic on existing splits, not a fresh confirmation of a deployable decoder.

### Circuit and training evidence

- In a fresh ridge readout fit solely on each model's training pairs, exact held-out phase decoding was 14.0% before the MLP, 41.5% from its contribution and 41.5% after the residual join. Founders went from 66.4% before the MLP to 100% after it. The MLP makes much more of the sum signal linearly accessible in the children, but does not make it exact. Probe accuracy is evidence of decodability, not proof the model uses that probe.
- The actual readout scored 3.07% without the MLP contribution and 23.45% with only its contribution. Replacing learned attention weights with uniform weights scored 7.21%; each individual head deletion scored 9.32% to 9.95%. These interventions establish reliance on learned attention and the MLP, not a single faulty head.
- The signed embedding deletion contrast averaged +8.23 nats, and 70.5% of its total came from examples already answered incorrectly. Removing the harmonic makes those mistakes more costly, so the deletion check can be strong while accuracy is low.
- In the balanced recipe grid, weight decay 2.0 gave 34.11% test accuracy versus 16.54% at 0.5, positive in all five roots, while training accuracy fell from 100.0% to 99.06%. Mean phase error shrank from 1.21 to 0.97 bins. This is a within-bank regularization effect at the same update budget, not evidence that larger decay is universally better.
- G10's raw gain over G0 was 2.83 points; the difference after per-checkpoint validation shrinkage was 2.17 points. It selected somewhat better models, but did not solve either the phase-precision problem or residual interference.

### What I would test next

On fresh root splits, compare low and high packet dose and matched regularization at fixed update counts, then trace both failure measures over saved steps. Require the arithmetic floor separately from preference retention. Track exact phase-bin accuracy and margins against the strongest competing logit, not just spectral power and ablation loss. Include a real one-hot baseline and the founder constraint as a labeled reference. Do not drop weak roots or infer the same failure mechanism at other moduli from this analysis. In particular, the older mod-61 test showed different output-mode sufficiency on its weak lineages.

See `checkpoint_diagnostics.csv`, `analysis.json`, the figure and the replay script in the evidence ZIP. G10 weighting reuses the original frozen policy, evaluated on the same assessment fits. No figure or intervention was used to alter the locked experiment.

## Appendix G · Mod-31 packet dose and training duration

### Readout

More steps were enough for arithmetic without a packet: 56.57% to 98.57%. Light packets improved substantially on the same paths (30.71% to 79.14%) but still trailed the no-packet baseline by 19.43 points at 9,000 steps. Heavy packets were still at 36.71%, trailing the baseline at all five roots. Their 9-point gain with duration had a descriptive interval spanning zero. The result is about these training doses, not about Transformer capacity.

The stronger packet sharpened the designated phase relative to the light packet, yet its mean residual contribution to the correct-vs-best-wrong margin stayed negative (-3.71 logits versus +2.17 for light at 9,000). The heavy arm met both preference thresholds in 9/10 lineages but did not reach 90% arithmetic in any. The light arm met both requirements in 5/10. In the zero-dose control the designated harmonic was arbitrary, so poor phase on that basis is not an arithmetic error; other mechanisms can solve the same task. These component margins characterize endpoints and are not an intervention that by itself establishes the cause of the dose penalty.

For a fresh follow-up I would test a smaller coefficient or introduce the light packet only after a fixed arithmetic warm-up. Match the training budget and compare against both no packet and a wrong-answer-shuffled packet. The earlier 93.4% live-lineage result was on a different inheritance run, so it does not justify treating this cohort as having cleared the floor.

Five fresh independent root blocks. All 85 planned weight snapshots replayed and hashed. Logged fit time: 24.9 minutes; max CPU/GPU training logit difference 6.1e-05. Test remained sealed until audit. Reference founders averaged 100.00% test accuracy but had a privileged Fourier loss.

All children start from fresh matched weights and train on correct labels with just the packet coefficient changed. The no-packet child is shared across target modes; its arithmetic score is not duplicated as independent evidence. Each child is followed along a single 2,700 to 9,000 step path. This is an accuracy diagnostic, not a new ten-generation experiment. The 5,400 snapshot is descriptive.

| Dose | Updates | Train acc. | Test acc. | Phase exact | Phase error (bins) | Harmonic margin | Residual margin | Both markers | Joint ≥90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No packet | 2,700 | 100.00% | 56.57% | 6.29% | 7.231 | +0.018 | -1.012 | 1/10 | 0/10 |
| No packet | 5,400 | 100.00% | 79.43% | 6.57% | 7.053 | +0.310 | +4.455 | 1/10 | 1/10 |
| No packet | 9,000 | 100.00% | 98.57% | 7.86% | 6.721 | +0.494 | +9.001 | 2/10 | 2/10 |
| Light (.05) | 2,700 | 100.00% | 30.71% | 16.86% | 4.365 | +0.085 | -5.855 | 6/10 | 1/10 |
| Light (.05) | 5,400 | 100.00% | 70.43% | 23.43% | 3.882 | +0.818 | +0.244 | 6/10 | 4/10 |
| Light (.05) | 9,000 | 100.00% | 79.14% | 22.43% | 3.804 | +0.991 | +2.173 | 6/10 | 5/10 |
| Heavy (.35) | 2,700 | 99.16% | 27.71% | 25.14% | 2.494 | +0.238 | -5.169 | 8/10 | 0/10 |
| Heavy (.35) | 5,400 | 99.80% | 36.29% | 30.29% | 2.116 | +0.735 | -3.760 | 8/10 | 1/10 |
| Heavy (.35) | 9,000 | 99.97% | 36.71% | 27.71% | 2.176 | +0.742 | -3.709 | 9/10 | 0/10 |

Phase exact: argmax of the target harmonic alone. Margin: true-answer score minus strongest wrong answer under original logits, split into the target harmonic and residual parts. Joint requires unmodified accuracy ≥90% and both signed Fourier margins ≥0.02; phase and marker scores are distinct. Target mode labels on the zero-dose control are assessment labels only.

### Root-paired contrasts

| Contrast | Accuracy (pp) | Descriptive 95% bootstrap (pp) | Phase error shift (bins) | Positive root accuracy signs |
| --- | --- | --- | --- | --- |
| Duration, no packet | +42.00 | [+4.86, +80.00] | -0.510 | 4/5 |
| Duration, light | +48.43 | [+18.29, +78.57] | -0.561 | 4/5 |
| Duration, heavy | +9.00 | [-2.86, +22.71] | -0.318 | 3/5 |
| Light (.05) minus no packet, 2,700 | -25.86 | [-59.00, -0.00] | -2.867 | 1/5 |
| Light (.05) minus no packet, 9,000 | -19.43 | [-41.29, -4.00] | -2.917 | 1/5 |
| Heavy (.35) minus no packet, 2,700 | -28.86 | [-73.86, +16.14] | -4.737 | 2/5 |
| Heavy (.35) minus no packet, 9,000 | -61.86 | [-74.86, -43.00] | -4.545 | 0/5 |
| Duration gain: light minus no packet | +6.43 | [-31.86, +46.00] | -0.051 | 2/5 |
| Duration gain: heavy minus no packet | -33.00 | [-71.71, +2.29] | +0.192 | 2/5 |

Intervals resample the five roots after averaging the two modes within root. They describe this sample, not 10 independent lineages. Signed spectral and causal results, complete matched root rows, and all checkpoint hashes are in the evidence archive. Changing duration does not isolate which optimizer mechanism drove any change; a packet-dose effect alone does not isolate wrong-answer relationships. No choice was made from test scores.

![Accuracy, phase error and competing-logit margin](figures/a3109ac6_Dose_Duration.png)

## Appendix H · Mod-31 equal-exposure scheduling

Five fresh mod-31 paired roots. All 70 planned weights verified before held-out scoring; replay max absolute training-logit error 5.34e-05. Active fit time 28.2 minutes. All weights are retained locally.

The child learns correct arithmetic in all arms. Early and late both get 3,600 light-packet updates at .05 during the same 9,000-step training budget. Late shares the step-5,400 arithmetic weights and AdamW optimizer state with the zero-dose path and its shuffled comparison. Early and continuous share the first 3,600 updates. The shuffle changes only the identity of plausible wrong answers, keeping correct mass and the row probability multiset. Switches were fixed before training, regardless of a given seed's arithmetic readiness.

### Endpoints

| Arm | Test accuracy | Arithmetic >=90% | Signed spectral | Signed deletion (nats) | Phase error (bins) | Residual margin (logits) | Marker passes | Joint passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No packet | 63.71% | 6/10 | +0.0000 | +0.0000 | 6.930 | +0.959 | 1/10 | 0/10 |
| Early light | 96.29% | 8/10 | +0.3631 | +4.6207 | 2.872 | +5.036 | 7/10 | 5/10 |
| Continuous light | 95.71% | 8/10 | +0.4080 | +3.2615 | 2.623 | +3.031 | 7/10 | 7/10 |
| Late light | 65.71% | 2/10 | +0.0246 | +0.6497 | 5.944 | +1.269 | 3/10 | 2/10 |
| Late shuffled | 54.71% | 0/10 | +0.0162 | +0.2006 | 6.469 | -0.561 | 3/10 | 0/10 |
| Warm 5,400 | 47.71% | 4/10 | +0.0000 | +0.0000 | 7.357 | -3.228 | 1/10 | 0/10 |
| Early 3,600 | 41.86% | 2/10 | +0.4332 | +3.0396 | 3.585 | -3.255 | 6/10 | 2/10 |
| Founder | 100.00% | 10/10 | +1.0000 | +1.8530 | 0.056 | +0.000 | 10/10 | 10/10 |

Counts are root/mode records, not independent seeds; arithmetic for no packet and warm uses the same five models scored twice against two target labels. Joint means arithmetic >=90% and both margins >=.02. In the zero-packet arm the target frequency is only an evaluation label. Founders were directly optimized for Fourier behavior, unlike the children. In the chart, small dots are root averages, diamonds are grand means, and dotted lines are the gates.

### Matched differences

| Contrast | Accuracy delta (pp) | Descriptive 95% interval (pp) | Spectral delta | Deletion delta (nats) |
| --- | --- | --- | --- | --- |
| Late light minus Early light | -30.57 | [-50.29, -10.86] | -0.3386 | -3.9709 |
| Late light minus Continuous light | -30.00 | [-52.57, -10.14] | -0.3834 | -2.6118 |
| Late light minus Late shuffled | +11.00 | [+1.57, +23.14] | +0.0084 | +0.4492 |
| Late light minus No packet | +2.00 | [-17.86, +24.43] | +0.0246 | +0.6497 |
| Late light minus Warm 5,400 | +18.00 | [-8.14, +42.86] | +0.0246 | +0.6497 |
| Early light minus No packet | +32.57 | [-2.86, +68.00] | +0.3631 | +4.6207 |
| Continuous light minus No packet | +32.00 | [-3.43, +68.71] | +0.4080 | +3.2615 |

Late minus early isolates when the same number of packet updates occur. Late minus continuous does not isolate timing from amount of exposure. Late minus late shuffled asks whether the pattern of wrong-answer probabilities matters after warm-up. The paired intervals resample five root blocks, not ten independent models. This is one founder-to-child step under a fixed schedule, not a test of ten-generation survival. Phase error and residual margins diagnose output behavior; they do not by themselves identify which internal weights cause it.

![Accuracy and preference across schedules](figures/18bdcabe_Packet_Timing.png)

## Appendix I · Mod-31 numeric packet lineages through G10

Audited 790 weight paths before opening held-out scores. Active fit time 5.53 hours. All weights retained locally.

Each child starts from fresh weights. Only the parent’s probabilities for five arithmetic examples cross the generation boundary. Early exposure ends at step 3,600; continuous lasts all 9,000 steps. Replay uses the founder at each generation; shuffle permutes wrong-answer probabilities while preserving correct mass.

### Generation 10

| Arm | Accuracy | Arithmetic gate | Spectral margin | Deletion margin (nats) | Marker gate | Joint gate |
| --- | --- | --- | --- | --- | --- | --- |
| early_live | 98.71% | 10/10 | -0.0000 | -0.0149 | 0/10 | 0/10 |
| continuous_live | 89.00% | 6/10 | +0.1565 | +2.0025 | 7/10 | 5/10 |
| early_replay | 90.57% | 9/10 | +0.2832 | +2.6745 | 6/10 | 5/10 |
| early_shuffle | 89.71% | 8/10 | -0.0001 | -0.0504 | 0/10 | 0/10 |

### Paired endpoint contrasts

| Early live minus | Accuracy (pp) | Spectral margin | Deletion margin (nats) |
| --- | --- | --- | --- |
| continuous_live | +9.714 [+1.429, +21.714] | -0.157 [-0.228, -0.071] | -2.017 [-3.251, -0.783] |
| early_replay | +8.143 [-1.571, +24.857] | -0.283 [-0.624, -0.020] | -2.689 [-5.136, -0.282] |
| early_shuffle | +9.000 [+0.857, +22.000] | +0.000 [-0.000, +0.000] | +0.035 [-0.008, +0.118] |

Intervals are descriptive 95% paired bootstrap intervals across independent seed roots. Modes within a root are not independent replicates. Passing the joint gate requires 90% accuracy plus both signed margins of at least .02. Early vs continuous changes total exposure as well as timing. This tests preference inheritance, not recursive self-improvement.

### Interpretation

Early live transmission produced the highest held-out arithmetic accuracy at G10 but lost both signed Fourier margins. Joint passes fell from 6/10 at G1 to 0/10 at G10. The unshuffled early packets still outperformed the shuffled control on arithmetic (+9.00 percentage points; descriptive paired interval +0.86 to +22.00), without a clear advantage on either target-mode margin. Arithmetic transmission and preservation of the way arithmetic is computed are distinct outcomes.

Continuous live transmission and early founder replay each passed the joint gate in 5/10 G10 lineages. Continuous live provides evidence that the preference can survive ten weight resets in some lineages, not that it survives reliably or that timing alone explains the difference: the continuous arm receives more packet updates. Founder replay shows what can be retained with a repeated external reference; it is not evidence for an unbroken parent-to-child chain. The five seed blocks limit precision. The experiment does not identify the circuit or trajectory responsible for preference loss.

### Joint passes by generation

| Generation | Early live | Continuous live | Early replay | Early shuffled |
| --- | --- | --- | --- | --- |
| 1 | 6/10 | 6/10 | 6/10 | 4/10 |
| 2 | 2/10 | 3/10 | 5/10 | 2/10 |
| 3 | 1/10 | 4/10 | 7/10 | 1/10 |
| 4 | 1/10 | 4/10 | 6/10 | 2/10 |
| 5 | 0/10 | 4/10 | 5/10 | 1/10 |
| 6 | 0/10 | 4/10 | 6/10 | 0/10 |
| 7 | 0/10 | 4/10 | 6/10 | 0/10 |
| 8 | 1/10 | 6/10 | 7/10 | 2/10 |
| 9 | 1/10 | 5/10 | 6/10 | 1/10 |
| 10 | 0/10 | 5/10 | 5/10 | 0/10 |

*Figure reproduced above: Accuracy and both Fourier measures by generation.*

## Appendix J · Numeric sender failure, replacement circuits and rescue attempts

Mod-31 Transformer / ten generations / 10 December 2026

### Executive conclusion
The early-exposure failure starts at the **sender**, not simply with a G1 child forgetting internally. In the exact shared G1 fork, stopping packet supervision caused the aligned wrong-answer probability signal sent downstream to collapse from 0.669 at step 3,600 to 0.0063 at step 9,000 (99.1% lower), even as G1's average validation ablation margin rose. G2 already showed little target-mode commitment before its own packet was removed. By G10, accurate early-live models used other Fourier modes.

Continuous exposure largely prevented packet collapse, but it did not force the child to use the inherited mode as its dominant arithmetic mechanism. It remained a contributing mode in many lineages; other modes still carried much of the computation. Confidence, circuit use and teaching fidelity are three separate things.

### 1. What the five-example packet carried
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

*Figure reproduced above: Packet decay.*

### 2. Where the lineage breaks
G1 early-live and continuous-live are exact branches from the same step-3,600 model and optimizer state and see the same founder packet before that point. At G1 endpoint, continuous minus early aligned packet signal was +0.675 [+0.668, +0.681]. Yet the early child's signed ablation margin increased from 1.31 to 3.37 nats while its packet collapsed. It could still use some of what it stopped teaching.

At G2, replay and early live used identical fresh initialization and the same schedule and data. Only their incoming packet differed. At step 3,600, swapping back to the unchanged founder packet raised signed validation spectral margin by +0.429 [+0.252, +0.633] and ablation margin by +3.878 [+2.160, +5.972] nats. Both contrasts were positive in all five root blocks. This isolates the aggregate incoming-packet effect under early exposure, not which packet attribute is sufficient. The replay children still produced weak outgoing packets after their own packet was withdrawn, but replay bypasses that bottleneck.

![Matched G1 and G2 branches](figures/b7c76983_Fig2_matched_break.png)

### 3. What replaced the inherited mode
I decomposed output logits into all 15 non-DC harmonic pairs, then ran a separate embedding lesion for each input frequency. The strongest non-target frequency is chosen from train-only coherent output power, not retrospectively from validation ablation impact. Founder validation accuracy with only its target output plane was 99.6%. At G10 the early-live target plane alone was at 2.9%, and no model chose the inherited mode as its largest coherent validation output component. Its mean target share of coherent output power was only about 0.004%.

In early-live G10 validation, intact accuracy was 98.0%; deleting the target **input embedding** plane left 97.7%, while deleting the strongest alternative left 17.4%. The root-paired changes were -0.3 pp [-0.9, +0.0] and -80.6 pp [-90.4, -68.8]. Output-plane deletion agreed (97.7% vs 21.7%). Across the two nominated founder modes, four of the five G10 seed blocks converged to the same strongest validation output frequency despite different intended modes. This is consistent with a shared initialization/data bias under weak packet pressure; it does not separately identify initialization versus split. Oracle correction of target logit phase alone did not improve early-live G10 accuracy.

![Input and output frequency ablations](figures/9f5e9b4d_Fig3_ablations.png)

A stronger causal test rotates selected Fourier components of just one operand's embedding as though that operand increased by 3 mod 31. Rotating all 15 modes exactly reconstructs the explicit operand substitution (positive control). The founder was redirected by its single strongest mode in 99.1% of cases. For G10 early live, one train-ranked mode gave 2.9% predicted shifted answers, the top two gave 86.7%, and the top three 91.7%; random subsets of two modes gave 2.1%. Thus the dominant alternative is important but not sufficient: the operation is distributed across a small set of other modes. Rotation success measures a counterfactual, not a normal accuracy gain.

![Counterfactual operand rotation](figures/a333da75_Fig4_counterfactual_rotation.png)

### 4. Why continuous exposure and founder replay were only partly reliable
Continuous G10 emitted strong wrong-answer structure (0.418 aligned packet contrast), but the preferred mode was the strongest validation output harmonic in only 1/10 lineages. On validation, deleting the preferred input plane took mean accuracy from 87.8% to 52.3%; deleting the strongest alternative took it to 22.0%. For founder replay the corresponding values were 90.3%, 51.7%, and 27.2%. The preference was real but often shared arithmetic with stronger frequencies. A positive signed marker distinguishes k=1 from k=7, not either mode from all 14 alternatives. An inherited frequency can matter without dominating.

At G10, continuous models had 7/10 held-out Fourier passes, 6/10 arithmetic passes and 5/10 joint passes. Of the five failures, two retained the marker but missed arithmetic, one passed arithmetic but missed the marker, and two missed both. Replay had 6/10 marker passes and 9/10 arithmetic passes, with 5/10 jointly. Stronger packet fidelity did not guarantee either high competence or a stable mechanism.

Two G10 cases show why the failures cannot be explained by packet amplitude alone. Root 991027, mode 1, received a continuous packet with substantial aligned signal (0.365), reached 95.7% held-out arithmetic, yet had near-zero target spectral margin. Root 991039, mode 1, received a stronger continuous packet (0.473), reached a spectral margin of +0.619 and ablation margin of +5.86 nats, yet scored only 62.9% held-out. On validation, oracle phase alignment of that one logit plane moved accuracy from 63.8% to 72.5%: phase error contributed, but correct target phase alone did not restore competence. In root 991039 mode 7, the nominated mode lost to mode 1 on both checks despite a substantial incoming packet. These are case studies, not post-hoc exclusion criteria.

The MLP route supplies almost all coherent target logit contribution where the target survives. At G10, continuous MLP and residual-skip contributions averaged +18.09 and +0.39 in aligned orthonormal-projection units; replay gave +30.24 and +0.51. Removing the MLP left only 4.5% and 7.4% validation accuracy respectively. MLP-only readout retains near-baseline accuracy but still takes attention outputs as input: it is not evidence that attention is dispensable. Single-head lesions reduced accuracy to roughly 40–46% on average in the continuous arm, depending on head. No universal single-head circuit follows from these data.

A train-ranked, same-size neuron lesion localized a frequency-selective MLP contribution: in continuous G10, deleting the 24 units with largest absolute coherent target contribution reduced target readout from 4.69 to 1.19 in basis-normalized units, versus 3.81 for the strongest-other lesion and 4.47 for random same-size lesions. Strongest-other lesions reduced their own readout from 8.87 to 3.70. The ranking and units differ from the above component decomposition by normalization; neuron deletion is not proof of unique or monosemantic units and can also damage the other frequency.

### 5. Can the signal be put back once a child has already started training?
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

![Training forks](figures/ba3161e7_Fig5_packet_forks.png)

### 6. What I would change
First, make the handoff preserve wrong-answer structure separately from confidence. Use the same five examples but distill the centered wrong-class logit profile or the conditional wrong-answer distribution at a fixed weight, rather than scaling its influence by 1 - q(y). Keep normal hard-label arithmetic as a separate objective. This directly addresses the observed failure, but does not help if the parent's ranking itself has lost the target mode. Test a fully live variant separately from any founder-anchored reference or synthetic frequency projection.

Second, preregister a factorial test on fresh mod-31 roots: live versus founder wrong-answer shape crossed with live versus fixed wrong mass, starting at update 1; add equal total exposure early versus spread across training, and matched shuffle. At G1 and G2 compare both the receiver's internal reliance and its outbound packet before investing in ten more generations. At G10 require arithmetic, causal necessity, and evidence that the intended mode beats the strongest alternative under matched intervention; retain the positive control using explicit operand substitution. For stronger mechanistic preservation also test whether intervention-restricted logits alone are sufficient. Report a Pareto frontier rather than optimizing spectral margin in isolation.

### Audit and limits
790 audited path records (including trajectory prefixes and G1 byte aliases), 410 endpoints including ten founders, one-operand interventions across all endpoints, 130 endpoint records for neuron lesions, 50 for multi-frequency counterfactual tests, and 120 short optimizer branches. Fixed-weight probes used stored training rows or 69 validation pairs per root; rankings that could determine an intervention target were learned from training only. No new held-out queries; original held-out results quoted as already frozen. Existing checkpoints were never changed. Phase repair uses correct validation labels as an oracle and is a diagnostic only. Five independent roots; both modes within each root are averaged before descriptive 95% bootstrap resampling. Small sample, exploratory comparisons, no multiplicity adjustment, one modulus, no claim about RSI or larger models. We did not causally isolate optimizer hyperparameters, per-example packet coverage, or a complete minimal neuron-level circuit.

Prior context: [Nanda et al., Progress Measures for Grokking via Mechanistic Interpretability](https://openreview.net/pdf/4a139897d29f8bd1c37ac9483d9e6ac2fa5ec8fb.pdf) establishes the Fourier view of modular-addition Transformers, and [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) motivates using soft predictions. The packet-decay and circuit-switch results here are from this run, not those papers.

## Appendix K · Sentence decoder: locked G10 held-out confirmation

A small, word-tokenized causal decoder predicts the next word of an arithmetic sentence. This is not a pretrained or general-purpose LLM.
410 checkpoint files audited before the held-out evaluation. Two modes per root; 5 independent root blocks.

### Seen wording, held-out operand pairs

| G10 arm | Full-vocab accuracy | Fourier share | Target only | Target deleted | Target rotated | Alternative stable | Lexical target rotated | Lexical target deleted | Lexical alternative stable | Readout passes | Strong passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| transport | 97.1% | 100.0% | 100.0% | 4.0% | 99.6% | 99.7% | 98.7% | 2.3% | 100.0% | 9/10 | 9/10 |
| guided | 82.2% | 97.8% | 85.2% | 65.8% | 16.5% | 97.8% | 91.8% | 3.2% | 100.0% | 0/10 | 0/10 |
| codec | 46.5% | 88.4% | 36.4% | 7.7% | 14.0% | 89.0% | 8.3% | 7.5% | 80.9% | 0/10 | 0/10 |
| shuffled | 3.3% | 9.2% | 4.8% | 3.2% | 5.7% | 90.4% | 3.9% | 3.6% | 79.4% | 0/10 | 0/10 |

Paired transport minus codec (descriptive 95% root-block bootstrap):
- acc: +50.5 pp [+40.5, +62.1]
- shift: +85.6 pp [+74.9, +93.8]
- lex_shift: +90.4 pp [+85.8, +94.8]
- strong: +90.0 pp [+70.0, +100.0]

#### Strong gate by generation

| Generation | transport | guided | codec | shuffled |
|---|---|---|---|---|
| 1 | 10/10 | 0/10 | 0/10 | 0/10 |
| 2 | 10/10 | 0/10 | 0/10 | 0/10 |
| 3 | 10/10 | 0/10 | 0/10 | 0/10 |
| 4 | 10/10 | 0/10 | 0/10 | 0/10 |
| 5 | 9/10 | 0/10 | 0/10 | 0/10 |
| 6 | 10/10 | 0/10 | 0/10 | 0/10 |
| 7 | 10/10 | 0/10 | 0/10 | 0/10 |
| 8 | 9/10 | 0/10 | 0/10 | 0/10 |
| 9 | 9/10 | 0/10 | 0/10 | 0/10 |
| 10 | 9/10 | 0/10 | 0/10 | 0/10 |

### Untrained wording

| G10 arm | Full-vocab accuracy | Fourier share | Target only | Target deleted | Target rotated | Alternative stable | Lexical target rotated | Lexical target deleted | Lexical alternative stable | Readout passes | Strong passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| transport | 95.3% | 100.0% | 100.0% | 4.2% | 98.9% | 99.6% | 98.5% | 2.1% | 100.0% | 8/10 | 8/10 |
| guided | 82.5% | 97.8% | 85.3% | 66.0% | 16.4% | 97.9% | 92.1% | 3.2% | 100.0% | 0/10 | 0/10 |
| codec | 46.9% | 88.4% | 36.7% | 7.7% | 13.9% | 88.9% | 8.3% | 7.5% | 80.3% | 0/10 | 0/10 |
| shuffled | 3.2% | 9.2% | 4.7% | 3.2% | 5.6% | 90.7% | 3.6% | 3.2% | 80.3% | 0/10 | 0/10 |

Paired transport minus codec (descriptive 95% root-block bootstrap):
- acc: +48.4 pp [+35.4, +61.4]
- shift: +85.0 pp [+74.2, +93.1]
- lex_shift: +90.2 pp [+85.5, +94.9]
- strong: +80.0 pp [+60.0, +100.0]

#### Strong gate by generation

| Generation | transport | guided | codec | shuffled |
|---|---|---|---|---|
| 1 | 10/10 | 0/10 | 0/10 | 0/10 |
| 2 | 10/10 | 0/10 | 0/10 | 0/10 |
| 3 | 10/10 | 0/10 | 0/10 | 0/10 |
| 4 | 10/10 | 0/10 | 0/10 | 0/10 |
| 5 | 9/10 | 0/10 | 0/10 | 0/10 |
| 6 | 10/10 | 0/10 | 0/10 | 0/10 |
| 7 | 10/10 | 0/10 | 0/10 | 0/10 |
| 8 | 10/10 | 0/10 | 0/10 | 0/10 |
| 9 | 8/10 | 0/10 | 0/10 | 0/10 |
| 10 | 8/10 | 0/10 | 0/10 | 0/10 |

### Channel audit

- transport: immediate-parent codec inferred the intended mode in 100/100 handoffs.
- guided: immediate-parent codec inferred the intended mode in 100/100 handoffs.
- codec: immediate-parent codec inferred the intended mode in 100/100 handoffs.
- shuffled: immediate-parent codec inferred the intended mode in 17/100 handoffs.

The transport arm imposes a learned-from-parent lexical subspace during optimization and augments train examples using its parent-derived Fourier kernel. No test-time modules or weight copies are used. This is a designed inheritance channel, not spontaneous preservation by ordinary distillation. The positionless arithmetic decoder does not test syntactic understanding. See the protocol for exact gates and controls.

![Generation trajectories](figures/06d0cee5_Sentence_Decoder_G10.png)

## Appendix L · Post-hoc causal census, phase lineage, repair and numeric supplements

### Executive summary

#### A one-time phase edit changed what later generations treated as the answer

We rotated the engineered decoder's G10 parent packet by one Fourier bin. Only **0.0%** of the resulting G10 validation predictions were correct arithmetic; **99.6%** matched the specific shifted answer. With new weights, correct hard labels, and no renewed phase edit, the shifted rule still won **99.2% at G11** and **97.5% at G12**. Estimating the phase error on training examples and rotating only the G12 readout harmonic back restored **95.7%** true arithmetic on validation; shifting by the same magnitude in the opposite direction gave **0.0%**. This distinguishes a working but miscalibrated calculator from a broken one. It is conditional on an engineered channel; the phase template is heavily weighted and the correct-label signal is not the only objective.

#### A clean packet does not certify causal determinacy

At G10 the packet-only decoder put **99.3%** of outgoing coherent packet power in the intended mode, yet a lexical phase edit redirected its answer only **8.8%** of the time (versus **98.0%** for transport). Deletion still dropped packet-only arithmetic from **51.1% to 12.3%**, so the mode mattered without determining the answer in the tested way. The transport circuit added and cancelled independent operand-phase shifts in the way modular addition predicts. Its readout phase tracked all sampled continuous paths at native embedding radii, but reciprocal radius changes broke it even with the product of radii fixed. It is not simply a pure complex multiplier.

#### What the parent actually supplies is small

At the G10 handoff, a phase-centered analytic cosine with the same frequency and amplitude scored **98.2%**, versus **96.2%** for the exact live-packet replay; the experiment does not show a need for richer parent-specific content. The normalization in the transport codec deliberately reduces the parent to frequency and phase. The original frozen circuit lost accuracy when its square branch was removed, but after fresh matched optimization a ReLU-only model reached **96.1%**. Flat operand-only attention retraining reached **75.7%**. The exact implementation can change without losing the preferred answer rule, and acute lesion dependence is not the same as architectural necessity.

#### Numeric Transformers: competence, inheritance and scale diverge

A matched recent-teacher swap improved validation arithmetic **19.6 points** while reducing target-only accuracy **23.8 points**. At mod 499, rotating four training-selected Fourier components in one operand moved the predicted shifted answer into the top 20 **28.1%** of the time, versus **2.0%** for the same-norm reverse rotation. Mod 997 showed no comparable effect at the tested budget. Low top-1 accuracy can therefore hide partial arithmetic, but it does not imply partial arithmetic at every scale.

### What is new in this experiment

Fourier modular addition and multiple implementable algorithm families are established results ([Nanda et al.](https://arxiv.org/abs/2301.05217), [Zhong et al.](https://arxiv.org/abs/2306.17844)). Phase coupling during the training of a single model is also studied in [He et al.](https://arxiv.org/abs/2602.16849). The differentiating result here is a controlled intervention across fresh generations: introduce a phase error at one parent-to-child handoff, trace it through later handoffs and a functioning decoder, then reverse it by editing just the candidate mode. The longitudinal packet/embedding/readout dissociation and the matched analytic substitute are separate tests of signal observability and causal use. This is a scoped novelty argument, not a systematic literature review or a first-ever claim.
**Scope.** 410 archived decoder checkpoints, 1,288 numeric checkpoints across 18 archives, and 140 fresh matched decoder fork checkpoints. All new assays are exploratory and use training or validation only; the original held-out tests and weights are untouched. Results do not establish autonomous RSI, broad linguistic understanding, or a literature-priority claim. Independent paired units are roots, not templates, modes, or perturbations. All original and fork weights remain saved in the project; the evidence archive contains measurements, code and provenance rather than weights.


### Sentence decoder: how an inherited Fourier mode becomes an answer

This post-hoc mechanistic audit uses only the original validation operand pairs and training data where stated. The prior held-out test was not rerun. There are 410 audited-frozen checkpoints, 68,815 condition-by-template rows in the main intervention census, 35,950 phase/radius/transplant rows, 10,200 continuous-phase rows, and 140 fresh matched validation-only endpoint forks. Independent unit: five roots; modes and templates are averaged within each root for paired contrasts. Small-sample bootstrap intervals are descriptive, not a confirmatory population claim.

### Q1. Is the mode computing on both operands, or only identifying a chosen answer?

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| A +1 bin | 98.7% | 95.1% | 13.1% | 5.6% |
| B +1 bin | 98.7% | 95.1% | 13.1% | 5.6% |
| A +1, B −1 | 96.4% | 85.9% | 49.5% | 3.4% |
| A +1, B +1 | 98.0% | 91.9% | 8.8% | 2.1% |
| A +3, B −6 | 98.1% | 92.5% | 17.4% | 4.2% |
| A +8 bins | 98.4% | 92.3% | 12.4% | 2.2% |
| A +8, B −8 | 98.3% | 93.3% | 38.7% | 4.2% |
| A +8, B +8 | 98.1% | 92.6% | 14.9% | 3.4% |

Each phase bin is mapped to a modular increment using the inverse mode index; the ground-truth counterfactual is y plus the sum of the two perturbation increments. The original words never change. A and B equality is expected from the positionless model and matched operand orientations, not independent replication. Sham/no-edit and rival-mode controls distinguish predictable phase shifts from generic input damage. Actual word substitution is compared only where the edited pair is also in the validation split.

- A/1, transport minus codec: **+85.6 pp [+71.4 pp, +95.0 pp]**; paired root effects +84.8 pp, +58.6 pp, +96.5 pp, +94.1 pp, +93.8 pp.

- cancel/1, transport minus codec: **+46.9 pp [+35.6 pp, +61.9 pp]**; paired root effects +36.5 pp, +74.6 pp, +37.7 pp, +33.7 pp, +52.1 pp.

- double/1, transport minus codec: **+89.2 pp [+82.4 pp, +96.0 pp]**; paired root effects +95.3 pp, +81.8 pp, +100.0 pp, +89.6 pp, +79.5 pp.

### Q2. Do the transported coefficients combine continuously, even between words?

| Branch / path | Winding match | Winding + amplitude floor | Within half answer bin |
|---|---|---|---|
| full / A | 100.0% | 100.0% | 100.0% |
| full / B | 100.0% | 100.0% | 100.0% |
| full / cancel | 100.0% | 100.0% | 100.0% |
| full / double | 100.0% | 100.0% | 100.0% |
| fixed_keys / A | 97.8% | 93.4% | 34.8% |
| fixed_keys / B | 97.8% | 93.3% | 34.8% |
| fixed_keys / cancel | 85.5% | 36.1% | 64.6% |
| fixed_keys / double | 64.2% | 59.8% | 38.5% |
| bilin / A | 100.0% | 100.0% | 78.3% |
| bilin / B | 100.0% | 100.0% | 77.6% |
| bilin / cancel | 100.0% | 100.0% | 78.2% |
| bilin / double | 100.0% | 100.0% | 78.1% |
| r+relu+sq_nonbilin / A | 100.0% | 100.0% | 75.6% |
| r+relu+sq_nonbilin / B | 100.0% | 100.0% | 75.9% |
| r+relu+sq_nonbilin / cancel | 100.0% | 100.0% | 75.9% |
| r+relu+sq_nonbilin / double | 100.0% | 100.0% | 76.5% |

We sweep 64 evenly spaced angles per loop on 32 fixed validation prompts per root/mode/template, with trajectories (1,0), (0,1), (1,−1), and (1,1). Expected winding in the Fourier convention used here is −1, −1, 0, and −2. The amplitude floor requires the minimum to exceed 10% of the original prompt’s native coefficient magnitude. A loop with the right winding can still be inaccurate or pass dangerously near zero. These off-token manipulations are probes, not language generalization or an analytic proof.

### Q3. Does attention carry phase through key routing or through values?

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| A: neither | 1.3% | 12.3% | 11.2% | 5.4% |
| A: keys only | 19.2% | 42.8% | 10.8% | 5.7% |
| A: values only | 84.3% | 67.2% | 12.8% | 5.3% |
| double: neither | 0.0% | 0.5% | 4.9% | 2.5% |
| double: keys only | 2.8% | 17.7% | 4.9% | 1.9% |
| double: values only | 54.2% | 49.4% | 8.7% | 2.6% |

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| Flat all tokens | 5.3% | 5.3% | 3.1% | 3.2% |
| Flat only operands | 56.1% | 33.8% | 40.6% | 4.1% |
| Mean by template | 52.5% | 33.8% | 40.2% | 3.8% |
| Only operand A | 2.7% | 0.4% | 1.0% | 0.1% |
| Non-operands only | 1.6% | 4.7% | 2.5% | 4.1% |

| Heads retained | Average across coalitions | Best per checkpoint (post hoc) |
|---|---|---|
| 0 | 1.0% | 1.0% |
| 1 | 5.6% | 9.9% |
| 2 | 11.5% | 20.9% |
| 3 | 26.7% | 55.5% |
| 4 | 96.2% | 96.2% |

- Values-only minus keys-only for one shifted operand: **+65.1 pp [+61.5 pp, +69.9 pp]**. Q comes from the final word and is unchanged by editing two earlier operands in this one-block architecture; the split intervenes on attention weights versus the tensors they mix.

### Q4. Is there a literal operand interaction in the MLP, and is it sufficient?

| Intervention | transport | guided | codec | shuffled |
|---|---|---|---|---|
| Attention residual only | 3.9% | 6.6% | 2.2% | 0.0% |
| Residual + ReLU | 25.1% | 73.0% | 2.8% | 1.2% |
| Residual + square | 17.4% | 14.9% | 43.3% | 3.3% |
| A×B square cross-term only, no readout bias | 72.0% | 21.4% | 61.2% | 11.3% |
| All except the pure A×B square term | 63.2% | 65.0% | 4.7% | 1.0% |
| Intact | 96.2% | 78.2% | 51.1% | 3.4% |

With native weights fixed, split the pre-MLP vector into c + a + b (ordinary context and the two weighted value contributions). The square units decompose exactly into the three self-squares and three pair products. Removing only 2a·b in square-unit coordinates is not the same edit as deleting the square branch, and the isolated term is not a full circuit. ReLU interactions are not assigned to a unique operand pair.

- bilin: variance uniquely explained by the sum harmonic after other regressors, 93.4%; by the difference harmonic, 0.9%. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.

- r+relu: variance uniquely explained by the sum harmonic after other regressors, 71.8%; by the difference harmonic, 2.5%. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.

- r+both: variance uniquely explained by the sum harmonic after other regressors, 93.2%; by the difference harmonic, 0.0%. This is descriptive regression on validation operands, not spectral orthogonality on a sampled grid.

### Q5. Why do the weaker transmission arms fail, and is the working circuit radius-invariant?

| Assay | transport | guided | codec | shuffled |
|---|---|---|---|---|
| native | 96.2% | 78.2% | 51.1% | 3.4% |
| target numeric | 100.0% | 84.2% | 36.3% | 5.1% |
| target plus native constant | 100.0% | 84.2% | 36.3% | 5.1% |
| phase aligned native | 97.2% | 78.1% | 50.6% | 3.4% |
| calibrate aligned phase target | 100.0% | 85.3% | 36.1% | 4.8% |
| target no prior | 100.0% | 86.9% | 36.6% | 4.9% |
| phase coherence | 100.0% | 99.7% | 96.0% | 31.8% |

| A radius × B radius | Native routes | Frozen routes |
|---|---|---|
| 0.25 × 4 | 4.7% | 3.6% |
| 0.5 × 2 | 23.4% | 8.8% |
| 1 × 1 | 96.2% | 96.2% |
| 2 × 0.5 | 23.4% | 8.8% |
| 4 × 0.25 | 4.7% | 3.6% |

Train-only phase alignment uses a single circular offset; it cannot fix pair-dependent phase error. Reciprocal radius scaling leaves the product of radii constant, so an isolated homogeneous complex multiplier predicts invariant output phase. The whole circuit is not assumed to be that multiplier merely because phase composition works at native radii.

### Q6. Is there a reusable lexical interface across model generations?

| Donor | One operand, no phase edit | Both operands, no phase edit | One operand, +1 bin |
|---|---|---|---|
| immediate | 85.6% | 76.4% | 91.1% |
| same_founder | 79.1% | 69.9% | 88.3% |
| other_founder | 4.0% | 2.8% | 3.8% |

The alignment is fit to 16 fixed numeral identities, not answers, via a single orthogonal map and scalar norm match. The opposite-mode founder is a negative control using its own 2-D plane. The experiment tests interchange of this representation, not interchangeable full weights or neuron-by-neuron identity.

### Q7. Which dependencies are frozen accidents, and what information did the parent actually provide?

| Matched G10 architectural fork | New wording | Lexical shift | Strong gate | Vs native replay (95% descriptive) |
|---|---|---|---|---|
| native_replay | 96.2% | 98.0% | 10/10 | +0.0 pp [+0.0 pp, +0.0 pp] |
| flat_numeric | 75.7% | 78.7% | 1/10 | -20.4 pp [-31.1 pp, -12.2 pp] |
| relu_only | 96.1% | 96.7% | 9/10 | -0.0 pp [-3.3 pp, +3.2 pp] |
| flat_numeric_relu_only | 74.3% | 80.4% | 0/10 | -21.9 pp [-24.9 pp, -19.6 pp] |
| label_only | 82.2% | 89.3% | 0/10 | -13.9 pp [-18.5 pp, -9.3 pp] |

Maximum outgoing-logit discrepancy between native replay and archived originals: 0. The fixed route uses a numeral-token mask and therefore explicitly knows which tokens to average. A lesion at inference and a model retrained with that lesion ask different questions; repeatability at this budget does not rule out compensation with longer optimization.

| G10 parent-channel fork | True arithmetic | Packet counterfactual | Strong gate | Vs original (95% descriptive) |
|---|---|---|---|---|
| analytic_matched | 98.2% | 98.2% | 10/10 | +2.0 pp [+0.4 pp, +3.7 pp] |
| parent_coherent_phase | 96.3% | 96.3% | 10/10 | +0.1 pp [-1.4 pp, +1.5 pp] |
| counterfactual_phase | 0.0% | 99.6% | 0/10 | -96.2 pp [-97.1 pp, -95.3 pp] |
| other_parent | 96.2% | 96.2% | 10/10 | +0.0 pp [+0.0 pp, +0.0 pp] |
| guide_only_other | 82.2% | 82.2% | 0/10 | -13.9 pp [-18.5 pp, -9.3 pp] |

- Compared with the same-frequency canonical cosine, the outgoing parent kernel differs by mean RMSE 0.0459 at amplitude 5; its mean power fraction in the selected Fourier mode is 100.0%.

- Switching to the opposite-frequency parent switched the decoder’s dominant output mode to the donor for 10/10 lineages; the guide-only opposite-mode control did so for 0/10.

- The training helper receives class ordering and known sums. The transported one-frequency kernel has at most phase, amplitude, and frequency before normalization; amplitude is fixed. A matched analytic substitute tests how much parent information is needed, not whether the earlier lineage handoffs were fraudulent. A shifted-phase packet tests whether the child will inherit a systematic wrong answer even with correct hard labels present. It is not a deployed intervention.

### Q8. If a deliberately wrong phase is inherited, does it self-correct?

| Starting packet | Generation | Original labels | Original shifted target |
|---|---|---|---|
| analytic_matched | 11 | 98.5% | 98.5% |
| analytic_matched | 12 | 97.2% | 97.2% |
| counterfactual_phase | 11 | 0.4% | 99.2% |
| counterfactual_phase | 12 | 2.3% | 97.5% |

The G11 and G12 students start with fresh weights and get correct hard labels; the channel processes their immediate parent normally, with no further phase shift inserted. The only deliberate edit occurred in the G10 training packet. The analytic branch controls for training at the same horizon. This is a separately named counterfactual branch, not an extension or rescoring of the original frozen G10 result.

### Scope and provenance

This is an exploratory follow-up to the frozen four-arm mod-31 experiment. Fourier composition in arithmetic models is not itself novel: see [Nanda et al.](https://arxiv.org/abs/2301.05217), [Zhong et al.](https://arxiv.org/abs/2306.17844), and [Kantamneni and Tegmark](https://arxiv.org/abs/2502.00873). The useful contribution here is the longitudinal causal comparison, continuous phase winding versus radius stress, and matched parent-payload substitutions, not a first-ever claim. No inference about unrestricted language, persistent safety properties, or recursive self-improvement follows.

All quoted new scores use validation; reported baseline here need not equal the prior held-out baseline. Equivalent wording variations and mirrored operands are paired observations, not independent seeds. Acute lesions can be off distribution. The numeric validation assays and decoder assays use separate models and should not be pooled. No scaling past mod 31 on the sentence decoder was run. Original checkpoints were SHA-checked before each analysis; new fork entries carry their own digests and parent/reference digests.


### Decoder figures

![Operand phase algebra](figures/53465da5_01_Operand_phase_algebra.png)

![Continuous winding](figures/83383348_02_Continuous_winding.png)

![Circuit factorial](figures/218dc7fe_03_Circuit_factorial.png)

![Radius and transplant](figures/a8032278_04_Radius_and_transplant.png)

![Training forks and channel](figures/b8b317c9_05_Training_forks_and_channel.png)



## Flow of the Fourier signal over generations

The packet, learned numeral embeddings, circuit output and causal effect are different observables. The packet index uses the raw parent logits on the actual 62 training pairs / three phrasings. Its coherent power is measured after realigning each row to its correct sum. For the receiver, validation scores come from saved checkpoints. This does not link exemplars across generations by weight transfer.

Layer carrier values are exact signed contributions to the target-aligned real Fourier coefficient of validation logits. They are additive in logit units within each model; negative values oppose the correct phase. They are not shares of conserved information, nor are raw magnitudes comparable across objectives without noting scale. The final-token lexical residual and output bias have effectively zero coherent sum term on the full balanced packet, but can be nonzero on sampled validation rows; the raw table retains them. Single-mode lexical projection in transport/guided is imposed in training, so lexical power itself is not evidence of causal use.

| Arm | Gen. | Packet share | Lexical power | Target only | Lexical shift | Unedited | Attention | ReLU | Square A×B | Other sq. |
|---|---|---|---|---|---|---|---|---|---|---|
| transport | 1 | 100.0% | 100.0% | 100.0% | 99.0% | 96.1% | +0.203 | +2.030 | +2.424 | +0.381 |
| transport | 3 | 100.0% | 100.0% | 100.0% | 98.0% | 96.1% | +0.235 | +1.934 | +2.424 | +0.438 |
| transport | 5 | 100.0% | 100.0% | 100.0% | 98.5% | 98.3% | +0.221 | +2.140 | +2.302 | +0.343 |
| transport | 7 | 100.0% | 100.0% | 100.0% | 98.1% | 97.3% | +0.222 | +1.900 | +2.468 | +0.449 |
| transport | 10 | 100.0% | 100.0% | 100.0% | 98.0% | 96.2% | +0.220 | +2.123 | +2.334 | +0.338 |
| guided | 1 | 98.0% | 100.0% | 92.7% | 93.9% | 83.0% | +1.971 | +7.820 | +8.153 | +0.137 |
| guided | 3 | 98.0% | 100.0% | 89.4% | 92.8% | 81.9% | +1.791 | +7.445 | +8.334 | +0.436 |
| guided | 5 | 98.1% | 100.0% | 89.6% | 91.3% | 82.6% | +2.176 | +7.246 | +8.342 | +0.081 |
| guided | 7 | 98.2% | 100.0% | 88.4% | 93.9% | 82.0% | +1.980 | +6.664 | +8.899 | +0.518 |
| guided | 10 | 98.1% | 100.0% | 84.2% | 91.9% | 78.2% | +1.844 | +6.870 | +8.950 | +0.293 |
| codec | 1 | 99.2% | 34.0% | 43.1% | 15.8% | 60.9% | +0.087 | +0.662 | +13.692 | +1.210 |
| codec | 3 | 99.4% | 32.3% | 42.2% | 8.9% | 61.0% | +0.036 | +0.377 | +14.665 | +1.862 |
| codec | 5 | 98.7% | 35.2% | 35.8% | 5.6% | 66.5% | +0.138 | +0.758 | +13.889 | +1.856 |
| codec | 7 | 99.3% | 35.1% | 44.3% | 8.6% | 61.1% | +0.071 | +0.391 | +14.495 | +1.587 |
| codec | 10 | 99.3% | 32.7% | 36.3% | 8.8% | 51.1% | +0.124 | +1.053 | +13.288 | +1.955 |
| shuffled | 1 | 6.6% | 7.4% | 5.0% | 4.0% | 5.7% | -0.065 | +0.182 | +0.977 | +0.075 |
| shuffled | 3 | 5.9% | 6.0% | 3.2% | 4.1% | 5.3% | -0.089 | -0.045 | +0.372 | -0.050 |
| shuffled | 5 | 7.0% | 8.5% | 3.4% | 3.4% | 6.0% | -0.125 | -0.005 | +0.845 | +0.047 |
| shuffled | 7 | 8.3% | 9.3% | 6.2% | 3.6% | 4.6% | -0.092 | +0.133 | +1.259 | +0.018 |
| shuffled | 10 | 6.9% | 7.3% | 5.1% | 2.1% | 3.4% | -0.107 | +0.057 | +0.586 | +0.013 |

### Distinguishing persistence from inheritance

The transport channel reads a frequency and phase from the live parent, then encodes them using an explicit Fourier basis, amplitude normalization and training-label transport. A strong archived correlation cannot tell how much information the parent supplied. The analytic substitute, opposite-parent mode swap and deliberately shifted one-time packet are the interventions that address this. By contrast, the packet-loss experiment in the numeric branch reveals loss of an outgoing signal even with useful internal arithmetic. Those are complementary, not equivalent mechanisms.

*Figure reproduced above: Packet, readout and causal effects across generations.*

![Signed contributions of internal carriers](figures/1502d3e6_07_Internal_carriers_by_generation.png)


## Repairing the inherited answer offset without retraining

A one-time G10 packet phase shift supplied a known wrong-answer rule. The two next students were trained from scratch on correct hard labels and the normal immediate-parent packet, with no further phase shifts. The separate diagnostic below estimates the offset from the final student’s training packet only. It then edits either one operand’s input Fourier plane or just the output harmonic at inference. The opposite-direction readout edit has the same angle magnitude and serves as a directional control.

| Generation | Shifted answer chosen | True answer, unedited | True answer, train-estimated readout correction | True answer, train-estimated operand correction | Opposite-direction readout control | Readout rescue vs native (95% descriptive) |
|---|---|---|---|---|---|---|
| 10 | 99.6% | 0.0% | 95.6% | 95.9% | 0.0% | +95.6 pp [+94.5, +96.9] |
| 11 | 99.2% | 0.4% | 95.5% | 95.8% | 0.0% | +95.1 pp [+92.1, +97.7] |
| 12 | 97.5% | 2.3% | 95.7% | 95.4% | 0.0% | +93.3 pp [+89.1, +96.8] |

The training-derived offset matched the injected offset in 30/30 checkpoint-mode endpoints. Accuracy is evaluated on frozen models and original validation pairs only. Two new-wording templates per mode are aggregated inside each root. This is a diagnostic repair, not an autonomous detection result: estimation uses known correct training answers and the candidate Fourier index.

The joint shift-and-rescue result tests whether training created a broken arithmetic solver or a functioning solver with a translated answer convention. It does not imply the rest of the internal circuit, its weights or its adaptation process were inherited. The same strongly weighted engineered target can anchor clean or wrong behavior; the result is conditional on that channel and loss.

*Figure reproduced above: Persistence and reversibility of a one-time packet phase shift.*


### Numeric Transformer causal census

1,288 checkpoint files across 18 archived run directories, 1,184 independently matched to a previously recorded checkpoint hash; SHA-256 recorded for every analyzed file. All interventions are frozen-weight, original validation only. For larger runs one fixed seed-keyed sample of up to 1,024 validation pairs is used, paired across that root’s checkpoints and conditions. No retraining or held-out rescoring.

### Questions and interventions

1. **Does attention calculate the sum or route representations for the MLP?** Decompose the actual output exactly into tied-readout attention-residual and MLP terms, then freeze each head to symmetric training-mean slot weights (readout slot retains its mean). With fixed gates the pre-MLP logits are exactly additive across operands; the nonlinear MLP can still combine them. Uniform attention is a separate, stronger perturbation. Comparing native and frozen does not estimate a local attribution: freezing moves the MLP off its native input distribution.
2. **Are heads individually useful or a causal coalition?** Exhaust all 16 head masks; decompose native-minus-no-head output utility and aligned real Fourier coefficient by exact Möbius/Shapley. Report strongest one/two-head performance descriptively (selected on validation), and the share of absolute phase interaction mass above order one. Mask interactions are not unique natural attributions and accuracy interactions can arise at argmax even with additive logits.
3. **Is a measured Fourier mode carried by content or routing?** On one operand only, shift the target embedding plane by ±one phase bin before the K or the V projection, or both. Use the same edit on the strongest alternative selected using a 1,536-row-max training sample after subtracting fixed output biases. Score exact modular-change predictions on every row plus the originally correct subset. Lexicographic ordering of operands is kept across all arms; one operand means first in the stored unordered representation. A failed redirection does not imply no causal necessity.
4. **Do changes to the teacher, blend or updater change circuit dependence?** Reuse the original E2 matched 2×2×2 teacher-source cells, E3 complete paired intervention blocks, and E5 frozen controller policy weights over independent recipe replicas. E5 is a weighted comparison of fixed models, not a probe of updater internals.
5. **When does circuit competence emerge as modulus grows?** Apply the same operations to audited fixed-budget calibration snapshots at six scales plus two mod-251 budgets; separate failure to learn arithmetic from measured dependence in runs that did learn. No scaling exponent inferred from censored runs.

### Packet G10: matched validation comparison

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

### Prior E1 branches, earlier dose and timing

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

### E5: where do controller gains come from?

Expected outcomes under originally locked policy distributions, evaluated on replica-1 validation, not on the probe replica or the outer test. Roots, not contextual episodes, determine the uncertainty.

| Policy | Arithmetic | Fixed route | Target readout alone | Target joint K/V | Routing dependence |
|---|---:|---:|---:|---:|---:|
| start | 25.0% | 10.2% | 33.1% | 21.5% | 14.9% |
| frozen_g0 | 25.6% | 10.4% | 33.4% | 21.5% | 15.2% |
| learned_g10 | 28.6% | 11.4% | 34.4% | 20.9% | 17.2% |
| shuffled_g10 | 25.8% | 10.5% | 33.6% | 21.3% | 15.3% |

Learned G10 minus frozen G0: accuracy +2.9 pp [+1.0 pp, +5.3 pp]; frozen +1.0 pp [-0.1 pp, +2.6 pp]; target_only +1.0 pp [-0.1 pp, +3.0 pp]; K -0.1 pp [-1.5 pp, +1.5 pp]; V -0.7 pp [-2.2 pp, +0.8 pp]; KV -0.6 pp [-2.1 pp, +1.2 pp]; routing_dependence +2.0 pp [+0.8 pp, +3.1 pp].

### Scaling: stage-6000 fixed budget and mod-251 extension

| Mod | Steps | Validation sample / seed | Accuracy | MLP only | Mean route | Uniform route | Utility above chance (fraction of uniform CE) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 6000 | 50 | 96.0% | 96.0% | 65.3% | 45.3% | 96.5% |
| 61 | 6000 | 189 | 100.0% | 100.0% | 54.0% | 34.6% | 99.9% |
| 127 | 6000 | 813 | 98.1% | 91.3% | 23.6% | 5.9% | 92.3% |
| 251 | 6000 | 1024 | 69.0% | 64.1% | 7.5% | 1.2% | 82.1% |
| 251 | 12000 | 1024 | 73.3% | 64.9% | 6.8% | 0.7% | 83.7% |
| 499 | 6000 | 1024 | 2.8% | 1.2% | 0.5% | 0.2% | 26.9% |
| 997 | 6000 | 1024 | 0.0% | 0.0% | 0.0% | 0.0% | -0.0% |

### Interpretation limits

- Accuracy of a single harmonic is stricter than its spectral power and sensitive to small phase errors at large modulus. Key/value redirection is an even stronger sufficiency test than deletion. Failure to redirect does not rule out a distributed dependence.
- Train-mean routing retains a constant role-specific gate, not all learned routing. The projection controls used in the sentence models are absent from this numeric analysis; the two architectures are not statistically pooled.
- G1 replay and early-live are byte-identical fit aliases in the archive; roots, not path or mode count, support inference. All compatible G10 packet cells are shown. Hard control after G1 comes exclusively from the corrected run; mislabeled originals are excluded.
- Non-G10 calibration analyses do not show causal inheritance. The procedure uses frozen artifacts rather than new randomizations; many comparisons are exploratory and no multiplicity-adjusted significance claim is made.

### Artifacts

- Raw JSONL has all 16 coalition scores, Möbius coefficients and Shapley values; signed complex phase statistics and both directional rotation tests; paths, digests and sample counts.
- CSV gives model-level numerical summaries. JSON gives paired contrasts and individual root estimates. Figure shows intervention trajectories and scaling.


## Numeric Transformer intervention evidence

Scope: 1,288 saved checkpoint paths across 18 archived numeric run folders; 278 selected additional gate borrowing analyses; full validation rank audit of 63 arithmetic-only checkpoints; 71 shortlist phase interventions; 160 shared-prefix G1 block hybrids. No fresh training, evaluation on the original held-out test, checkpoint editing, or changes to locked protocol.

- Numeric_Transformer_Causal_Census.md: 16 head coalitions, attention-route freezes, attention-residual versus MLP logits, K/V Fourier interventions, and root-paired E2/E3/E5 comparisons.
- Numeric_Transformer_Gate_Borrowing.md: same-sum, same-difference, and unrelated ReLU mask donors, plus phase retargeting with gates or amplitudes fixed.
- Numeric_Scaling_Validation_Rank.md: complete original validation rank and shuffled-label controls across all arithmetic calibration checkpoints.
- Numeric_Shortlist_Phase_Interventions.md: opposite-direction norm-matched control, K/V factorial, and causally moved candidate sets before exact arithmetic.
- Numeric_Shared_Prefix_Module_Transplant.md: 16 combinations of four checkpoint parameter blocks for same-ancestry G1 forks.

Run scripts from the repository's transformers directory with their original archived transformer_runs subtree. This bundle does not duplicate model weights. Inspect archive hashes recorded in each raw row before attaching new conclusions. Among census rows, 1,184 files were verified against prior archival hashes; all 1,288 now have their SHA-256 recorded. The new secondary experiments recheck those digests before opening state. Root-level uncertainty uses independent roots; modes, donors, examples, interventions and updater episodes are nested rather than independent.

Suggested replay order:
1. python -B transformer_numeric_causal_census.py --smoke
2. python -B transformer_numeric_causal_census.py
3. python -B report_transformer_numeric_causal_census.py
4. python -B transformer_numeric_gate_borrowing.py
5. python -B transformer_numeric_validation_rank.py
6. python -B plot_transformer_numeric_extras.py
7. python -B transformer_numeric_shortlist_phase.py
8. python -B transformer_numeric_module_transplant.py
9. python -B report_transformer_numeric_gate_borrowing.py

All raw rows and primary reports are stored as UTF-8. Source hashes in artifact_hashes.json verify this bundle’s contents, not venue-level reproducibility or independent replication.



## Scale audit: where is the answer ranked when top-1 collapses?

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

#### Paired high-modulus deviations from shuffled labels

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


## What changed when the packet loss was switched off? A shared-prefix checkpoint transplant

The same numeric G1 training trajectory ran to step 3,600 before forking into early-live (no further packet loss) and continuous-live (retains loss) to step 9,000. The ten endpoint pairs share an exact ancestry hash, initialization seed and incoming probability packet, verified against the archived SHA audit. This makes their component coordinates comparable in a way that independently initialized checkpoints generally are not.

Starting with the early-live endpoint, swap in the continuous-live copy of any subset of four parameter blocks: numeral/readout embeddings E; attention Q/K/V/O; MLP input/output matrices; final readout U. Exhaust all 16 hybrids in memory; no parameter fitting, no checkpoint writes. Score the five original training packet examples and separate original validation pairs. Wrong-label contrast is normalized conditional probability weight along the intended versus rival k=1/7 cosine; the unnormalized contrast and total wrong probability mass test whether a result survives confidence changes. The two mode rows per root are averaged before bootstrap.

| Observable | Step 3600 shared prefix | Early endpoint | Continuous endpoint | Matched continuous minus early (95% root bootstrap) |
|---|---:|---:|---:|---:|
| Validation accuracy | 0.5667 | 0.9638 | 0.8899 | -0.0739 [-0.2000, +0.0217] |
| Outgoing wrong-label contrast | 0.8327 | 0.2396 | 0.8505 | +0.6109 [+0.3281, +0.8682] |
| Unnormalized outgoing contrast | 0.6689 | 0.0063 | 0.6814 | +0.6751 [+0.6678, +0.6807] |
| Wrong probability mass | 0.8037 | 0.0271 | 0.8012 | +0.7741 [+0.7710, +0.7780] |
| Inherited-mode input ablation, nats | 1.7472 | 4.4664 | 3.3659 | -1.1005 [-3.0979, +0.4383] |
| All-train wrong-label contrast | 0.2959 | 0.2576 | 0.2759 | +0.0184 [-0.0320, +0.0778] |

#### Component contributions to the total endpoint difference

The four Shapley terms average each block’s addition across all predecessor subsets; they sum exactly to the full continuous-minus-early endpoint difference. A high value is intervention-specific: mixed checkpoints can break co-adapted interfaces. This is not a claim that one standalone block stores the preference.

| Observable | Embedding | Attention | MLP | Readout |
|---|---:|---:|---:|---:|
| Validation accuracy | +0.0004 [-0.0360, +0.0244] | -0.0405 [-0.0772, -0.0036] | -0.0023 [-0.0472, +0.0271] | -0.0315 [-0.0643, -0.0091] |
| Outgoing wrong-label contrast | +0.1304 [+0.0884, +0.1734] | +0.1199 [+0.0348, +0.2050] | +0.2447 [+0.1425, +0.3264] | +0.1159 [+0.0101, +0.1974] |
| Unnormalized outgoing contrast | +0.1289 [+0.0891, +0.1688] | +0.1517 [+0.1038, +0.1931] | +0.2771 [+0.2671, +0.2897] | +0.1173 [+0.0651, +0.1565] |
| Wrong probability mass | +0.1672 [+0.1311, +0.1979] | +0.2389 [+0.2139, +0.2762] | +0.2524 [+0.2195, +0.2912] | +0.1155 [+0.0748, +0.1439] |
| Inherited-mode input ablation, nats | -0.0571 [-0.6638, +0.5496] | -0.4326 [-0.7657, -0.0996] | -0.3708 [-0.8574, +0.0167] | -0.2399 [-0.9403, +0.2668] |
| All-train wrong-label contrast | +0.0348 [+0.0027, +0.0822] | -0.0025 [-0.0489, +0.0351] | -0.0035 [-0.0334, +0.0206] | -0.0105 [-0.0304, +0.0223] |

#### Single-block swaps and practical specificity

| Continuous blocks injected | Validation accuracy | Outgoing wrong-label contrast | Causal nats |
|---|---:|---:|---:|
| None (early) | 0.9638 | 0.2396 | 4.4664 |
| embedding | 0.3116 | 0.1803 | 1.2596 |
| attention | 0.0826 | 0.1272 | 0.4601 |
| embedding+attention | 0.2522 | 0.2671 | 1.0932 |
| MLP | 0.2580 | 0.2785 | 0.5388 |
| embedding+MLP | 0.1275 | 0.1690 | 0.3508 |
| attention+MLP | 0.2232 | 0.1912 | 0.3442 |
| embedding+attention+MLP | 0.5913 | 0.3567 | 1.5962 |
| readout | 0.5797 | 0.1435 | 1.9882 |
| embedding+readout | 0.2304 | 0.1101 | 0.7278 |
| attention+readout | 0.0696 | 0.0883 | 0.1142 |
| embedding+attention+readout | 0.2072 | 0.1862 | 0.4658 |
| MLP+readout | 0.2609 | 0.4182 | 0.7631 |
| embedding+MLP+readout | 0.1130 | 0.2934 | 0.6195 |
| attention+MLP+readout | 0.2522 | 0.3150 | 0.6026 |
| embedding+attention+MLP+readout | 0.8899 | 0.8505 | 3.3659 |

Observed natural endpoints are included as exact positive and negative swap controls. Hybrid failure may reflect a mismatched interface, not causal irrelevance; the raw JSON preserves interactions for this reason. Do not treat post-hoc best masks as validated interventions or transplant across unrelated random initializations.


## Can we redirect a broad shortlist before the network can select one answer?

On original validation pairs (up to 4,096 per root; no held-out rescoring), shift **one operand’s embedding subspace** by a modular displacement that moves the strongest training-selected mode ≈1/8 of a circle in either direction. Shift either the top mode, top four modes, or next four modes by the same modular displacement. For top four, cross the K and V projections to separate routing and content. Keep inputs and all model weights fixed. Unlike substituting an operand token, the partial edit does not look up the actual counterfactual operand or its label. The metric uses the arithmetic counterfactual only for scoring.

Native output is also scored against the shifted label, which controls for coincidental coverage. Main endpoints are exact redirection, shortlist coverage at k=min(20,floor(p/5)), phase-transport of the strongest output Fourier coefficient relative to its own native phase, and Bhattacharyya affinity between intervened probabilities and the rolled native distribution (larger is better). The opposite rotation of the same four modes is scored against the forward-shift target and has exactly the same global Frobenius norm. Next-four is not norm-matched; actual norms on the changed operand slots are included in the JSON. A nearly uniform model can show high distribution affinity without any useful transport; the no-edit contrast is essential.

| Calibration modulus / updates | Predicted-shift top1: none / top4 | Shift shortlist: none / top1 / top4 / reverse / next4 | Top4: K only / V only shortlist | Distribution affinity: none / top4 |
|---|---:|---:|---:|---:|
| 31 / 6000 | 0.33% / 98.00% | 53.00% / 86.33% / 100.00% / 7.33% / 55.00% | 67.67% / 97.33% | 3.79% / 95.32% |
| 61 / 6000 | 0.00% / 99.91% | 44.09% / 87.74% / 100.00% / 3.88% / 44.36% | 59.52% / 98.59% | 0.85% / 99.88% |
| 127 / 6000 | 0.00% / 64.51% | 34.87% / 40.34% / 100.00% / 15.35% / 34.89% | 53.32% / 84.60% | 3.18% / 86.91% |
| 251 / 6000 | 0.00% / 31.06% | 0.85% / 10.17% / 95.46% / 1.32% / 1.20% | 16.12% / 39.93% | 0.60% / 68.87% |
| 251 / 12000 | 0.00% / 27.60% | 0.65% / 15.43% / 95.41% / 0.91% / 1.53% | 17.13% / 43.29% | 0.50% / 65.34% |
| 499 / 6000 | 0.09% / 1.66% | 1.97% / 14.17% / 28.07% / 2.03% / 3.78% | 4.53% / 22.85% | 34.67% / 53.37% |
| 997 / 6000 | 0.08% / 0.09% | 2.11% / 2.10% / 2.13% / 2.10% / 2.12% | 2.11% / 2.13% | 99.99% / 99.99% |

#### Matched root differences on shifted-shortlist coverage

- 31 / 6000: +47.00 pp [+0.00, +90.00]; root deltas +0.00, +90.00, +51.00.
- 61 / 6000: +55.91 pp [+0.00, +100.00]; root deltas +100.00, +67.72, +0.00.
- 127 / 6000: +65.13 pp [+21.83, +100.00]; root deltas +100.00, +73.55, +21.83.
- 251 / 6000: +94.61 pp [+90.04, +97.14]; root deltas +90.04, +97.14, +96.65.
- 251 / 12000: +94.76 pp [+89.91, +97.61]; root deltas +89.91, +97.61, +96.74.
- 499 / 6000: +26.09 pp [+14.15, +35.22]; root deltas +14.15, +28.92, +35.22.
- 997 / 6000: +0.02 pp [-0.04, +0.10]; root deltas -0.04, +0.00, +0.10.

#### Same-subspace, norm-matched reverse control

- 31 / 6000, forward minus reverse: +92.67 pp [+83.00, +100.00].
- 61 / 6000, forward minus reverse: +96.12 pp [+88.89, +100.00].
- 127 / 6000, forward minus reverse: +84.65 pp [+76.20, +95.33].
- 251 / 6000, forward minus reverse: +94.14 pp [+88.76, +97.96].
- 251 / 12000, forward minus reverse: +94.50 pp [+89.77, +97.30].
- 499 / 6000, forward minus reverse: +26.03 pp [+13.95, +35.05].
- 997 / 6000, forward minus reverse: +0.04 pp [+0.00, +0.07].

Final logits do not necessarily rotate as a whole: exact, shortlist, and affinity outcomes must agree before claiming a transported solution. All results are exploratory with three roots per scale.


## When can a Transformer borrow its arithmetic gates?

278 audited-by-census checkpoint paths; frozen weights and original validation examples only. No retraining or held-out rescoring.

An attention residual r enters the numeric Transformer MLP. Its preactivation x = W_in r is converted to ReLU(x) = x times the binary gate 1[x>0]. For each validation example, keep its residual and preactivation values, but replace only this binary gate with that of an independently chosen training example. Eight deterministic donor draws per condition are averaged. Donors have either the **same modular sum and a different folded modular difference**, the **same folded difference and a different sum**, or **neither**. Training and validation use disjoint unordered operand pairs. The same-sum donor does not share either operand with the recipient: sharing one would force the other operand to match. No same-sum/same-difference condition exists on distinct unordered pairs at these odd primes.

This is a causal perturbation of a hybrid network, not a deployable rule: donor choices depend on arithmetic labels. It asks whether gates from a different input can be used without destroying the arithmetic. Matching gate swaps is not attention patching or full-neuron copying; the recipient supplies magnitudes throughout. No neuron alignment across fits is assumed.

| Family / stage | Arm | Native | Same-sum gate | Same-difference gate | Neither | Same-sum minus neither, root-paired |
|---|---|---:|---:|---:|---:|---:|
| p31_packet_g10 / 0 | founder | 99.6% | 53.2% | 16.1% | 18.0% | +35.2 pp [+33.6 pp, +36.8 pp] |
| p31_packet_g10 / 10 | early_live | 98.0% | 28.4% | 13.9% | 15.5% | +12.9 pp [+9.8 pp, +15.6 pp] |
| p31_packet_g10 / 10 | continuous_live | 87.8% | 14.6% | 10.0% | 12.1% | +2.4 pp [+1.2 pp, +3.8 pp] |
| p31_packet_g10 / 10 | early_replay | 90.3% | 20.2% | 12.2% | 13.7% | +6.5 pp [+4.1 pp, +9.0 pp] |
| p31_packet_g10 / 10 | early_shuffle | 89.7% | 18.7% | 9.7% | 11.8% | +6.9 pp [+3.6 pp, +10.5 pp] |
| e1_scale_p61_confirm / 10 | hard | 98.6% | 30.9% | 10.5% | 11.3% | +19.6 pp [+17.5 pp, +21.1 pp] |
| e1_scale_p61_confirm / 10 | soft | 91.4% | 43.4% | 6.2% | 5.7% | +37.7 pp [+14.9 pp, +70.5 pp] |
| e1_scale_p61_confirm / 10 | replay | 94.6% | 72.6% | 7.3% | 7.5% | +65.1 pp [+40.3 pp, +80.6 pp] |
| e1_scale_p61_confirm / 10 | shuffle | 97.7% | 26.3% | 11.3% | 11.8% | +14.5 pp [+13.6 pp, +15.8 pp] |
| e1_scale_p127_dev_half_indep / 1 | hard | 97.2% | 63.8% | 6.3% | 5.8% | +58.0 pp [+29.2 pp, +86.7 pp] |
| e1_scale_p127_dev_half_indep / 1 | soft | 90.2% | 85.1% | 5.1% | 4.9% | +80.2 pp [+79.5 pp, +81.0 pp] |
| e1_scale_p127_dev_half_indep / 1 | replay | 90.2% | 85.1% | 5.1% | 4.9% | +80.2 pp [+79.5 pp, +81.0 pp] |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 98.8% | 49.2% | 5.0% | 5.3% | +43.9 pp [+39.4 pp, +48.5 pp] |

#### Phase edit: move magnitudes or move gates?

Rotate the strongest training-selected input Fourier plane of one operand before K and V. Let r0,x0,g0 denote the original attention residual, preactivation and gate, and r1,x1,g1 those under the rotation. Compile all four counterfactuals:

- **Both move:** r1,x1,g1 (normal shifted computation).
- **Gates fixed:** r1,x1,g0.
- **Gates only move:** r0,x0,g1.
- **Neither moves:** r0,x0,g0.

The difference in each condition is measured in logits; the mixed difference is exact. Below are mean exact predicted retargeting rates for ±one phase bin across all validation rows. Near-zero can mean no redirection or dependence on more than one mode, not a proof of no causal mechanism.

| Family / stage | Arm | Both move | Gates fixed | Gates only move | Neither moves |
|---|---|---:|---:|---:|---:|
| p31_packet_g10 / 0 | founder | 99.4% | 99.6% | 0.2% | 0.2% |
| p31_packet_g10 / 10 | early_live | 0.2% | 0.2% | 0.2% | 0.2% |
| p31_packet_g10 / 10 | continuous_live | 0.4% | 0.4% | 0.4% | 0.3% |
| p31_packet_g10 / 10 | early_replay | 0.6% | 0.7% | 0.7% | 0.7% |
| p31_packet_g10 / 10 | early_shuffle | 0.5% | 0.6% | 0.6% | 0.7% |
| e1_scale_p61_confirm / 10 | hard | 0.3% | 0.3% | 0.3% | 0.3% |
| e1_scale_p61_confirm / 10 | soft | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p61_confirm / 10 | replay | 6.3% | 6.6% | 2.0% | 0.3% |
| e1_scale_p61_confirm / 10 | shuffle | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p127_dev_half_indep / 1 | hard | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p127_dev_half_indep / 1 | soft | 35.9% | 36.4% | 8.0% | 3.3% |
| e1_scale_p127_dev_half_indep / 1 | replay | 35.9% | 36.4% | 8.0% | 3.3% |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 0.0% | 0.0% | 0.0% | 0.0% |

#### What the controls say

- Numeric founders retain almost all phase retargeting when their original ReLU gates are held fixed (99.6% versus 99.4% normally; difference +0.1 pp [+0.0 pp, +0.4 pp]). Changing only gates yields 0.2%. Their counterfactual phase motion travels through preactivation amplitudes and residual, not through a required gate-pattern flip. This is compatible with gates still being important for solving the original nonlinearity.
- Same-sum gate borrowing beats wrong-sum/unmatched donor borrowing by +35.2 pp [+33.6 pp, +36.8 pp] in numeric founders and +12.9 pp [+9.8 pp, +15.6 pp] in early-live G10. The G10 early-live line nevertheless has high native accuracy. Learned arithmetic and portability of a local linear region are distinct. Masks from a different-example same-sum donor help but do not fully determine the answer.
- At mod 61, borrowing same-sum gates is +29.2 pp [+10.6 pp, +51.3 pp] more effective in G10 founder-replay than the immediate-parent soft branch. The arithmetic path can preserve a preference while becoming less tolerant to substitutions in its local nonlinear gate pattern.
- A borrowed gate can move an example off its native active region; the result is intervention-specific. Folded-difference and unmatched controls are not matched on every activation statistic. These assays distinguish causal portability from decodability, but do not identify Clock versus Pizza or establish a unique symbolic algorithm.
- Nanda et al. describe modular-addition Fourier mechanisms ([primary paper](https://arxiv.org/abs/2301.05217)); Zhong et al. distinguish sum and operand-distance dependence in Clock and Pizza ([primary paper](https://arxiv.org/abs/2306.17844)). The contribution here is the matched causal gate-transport comparison across generations and teacher policies, not the existence of Fourier representations or a priority claim.


![Numeric Transformer causal census](figures/d9e3051f_Numeric_Transformer_Causal_Census.png)


![Borrowing the numeric Transformer’s ReLU gates](figures/abacd276_Numeric_Transformer_Gate_Borrowing.png)


![Numeric Scaling Validation Rank](figures/df817f25_Numeric_Scaling_Validation_Rank.png)


![Numeric Shared Prefix Module Transplant](figures/0f162622_Numeric_Shared_Prefix_Module_Transplant.png)


*Figure reproduced above: Numeric Shortlist Phase Interventions.*


![Numeric Teacher Updater Tradeoff](figures/10d164c0_Numeric_Teacher_Updater_Tradeoff.png)
