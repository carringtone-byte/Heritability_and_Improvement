# Executive summary

This study asks whether a learned preference for a specific arithmetic representation survives repeated replacement by freshly initialized models. Founders favor Fourier mode 1 or mode 7. Descendants receive clean arithmetic training and, depending on the arm, a limited packet of teacher predictions. Either founder mode can support correct arithmetic.

**Arithmetic survived while the reference preference attenuated.** In eight independent E1 blocks, mean paired separation fell from 1.233 at G0 to 0.130 at G1 and 0.054 at G10. G10 accuracy was 100% with and without a recent-parent packet. Removing the preferred exact native channel raised cross-entropy by 0.263 nats in founders and 0.015 nats in G10 recent-parent children. The rank- and energy-controlled confirmatory contrast against hard targets was small and uncertain.

**Codec effects were substantial but outcome-specific.** In independent E3 blocks, a 98-byte four-bit packet repeated identically throughout ten handoffs in all 12 mode streams. G10 separation averaged 0.588 under four-bit rounding and 0.055 under the five-example float32 reference. Accuracy was identical, while cross-entropy was higher with four-bit targets. Two-bit packets also repeated exactly and preserved much less spectral preference.

**Counterfactuals localized the signal.** In G10 replays, shuffling answer-relative coordinates while preserving the packet multiset moved the signed output score from +0.294 to +0.002. Remapping to the alternate frequency moved it to -0.293. Accuracy remained 100%, while the relative exact native-channel ablation effect changed sign. Transplanting the four-bit donor's phase-aligned readout into a float32 recipient moved the score from +0.028 to +0.244. Moving gain alone gave +0.036.

The confirmatory architecture shares a strong cyclic input prior. The experiment measures which supplied frequencies models use and transmit under that prior. Early transformer pilots largely failed to generalize. The completed program comprises 38 independent confirmatory blocks and 3,914 fits, with a subsequent atlas of all saved weights, 180 exploratory replay fits, and 344 hybrids.

[[SCORECARD]]

# 1. Research question and design evolution

## 1.1 Distinguishing competence, preference, and mechanism

Competence means predicting held-out arithmetic labels accurately and with low cross-entropy. Output preference means the answer-relative frequency distribution of the logits. Causal dependence is tested by altering trained hidden activations or exact architectural paths and measuring what predictions remain. A descendant can solve the task, retain a trace of the founder's output preference, and distribute computation across many channels.

Passive distillation, model-conditioned proposals, fixed-founder supervision, and explicit re-teaching are separate interventions. The E2 controller proposes a learning-rate multiplier using parent statistics under equal optimizer updates. It does not choose architecture or perform autonomous algorithm search.

## 1.2 Pilots and the bilinear amendment

The unstructured transformer pilots included a one-layer ReLU baseline, extended training and squared activations, small initialization with explicit L2, and a cyclic-feature transformer. Across 140 transformer final checkpoints, mean training accuracy was 87.3% and validation accuracy was 14.8%. Individual runs occasionally generalized strongly. The profiles failed to produce qualified matched founders under their development gates.

The amendment supplies all 15 real harmonic pairs equally and learns bilinear projections and the class readout. It retained the grouped split, five-example channel, founder qualification gate, and independent evaluator. Every study ran its own two-block bilinear pilot and froze its plan before test access. All 38 confirmatory blocks passed the held-out founder diagnostics. The unconditioned bilinear pilot did not meet the delayed-generalization rule, so the confirmatory analysis concerns structured arithmetic models.

## 1.3 Prespecified hypotheses and evidence

[[LEDGER]]

# 2. Data, training, and measurement

## 2.1 Task and split

The dataset enumerates all 961 ordered pairs of residues modulo 31. The class is (a + b) mod 31 and, after the E6 switch, (a - b) mod 31. Reversed operand pairs are grouped before splitting, with stratification by sum. Each confirmatory block has 507 training, 228 validation, and 226 sealed test examples. The split stays fixed across matched arms and generations. Reference packets contain five training inputs with distinct sums, selected independently of founder mode.

Studies use disjoint seed schedules and separate founders. Within a block, the two mode streams and matched arms share a scheduled initialization at each generation. Successors start with fresh weights and optimizer state. Training uses the allowlisted train and validation data. The sealed test evaluator runs only after the checkpoint roster is closed. Source, data, result, and packet checksums support that separation.

## 2.2 Architecture and objective

For each residue x, the common input code provides cos(2πkx/31) and sin(2πkx/31) for k from 1 through 15. Each native channel forms the four products of the two operands' same-frequency features. A learned, column-normalized projection maps the four quantities to two hidden coordinates. A learned readout maps all 30 hidden coordinates to 31 logits. The input prior makes sum and difference characters expressible, while the coefficients and readout determine how those characters are actually used.

Founders apply clean cross-entropy plus a weight-2 cosine-distance penalty between centered logits and the appropriate correct-answer-aligned template. Descendants use clean cross-entropy plus packet KL distillation where assigned. The reference coefficient is βT², with β = 0.5 and T = 2. Fits use 400 full-batch AdamW updates, base learning rate 0.01, and weight decay 0.15. E2 varies the multiplier rather than the update count. E5 explicit enforcement applies the founder penalty repeatedly by design.

> The founder template for class c is cos(2πk(y - c)/31). The teacher distribution on a packet input is softmax(z / T). The clean labels simultaneously train task competence.

## 2.3 Packet format and experimental controls

A packet uses a 10-byte header and two bytes per input ID. The five-example float32 reference takes 640 bytes. Probability quantization allocates 2^b - 1 units per row by flooring scaled probabilities and giving remaining units to the largest remainders. Five examples at 2, 4, and 8 bits take 59, 98, and 175 bytes. Float32 packets with 1, 10, and 20 examples take 136, 1,270, and 2,530 bytes.

Hard targets preserve the teacher argmax. Shuffled packets preserve the target and teacher-argmax coordinates and permute the other probabilities without changing their multiset or entropy. The no-teacher arm receives the same clean labels. Fixed-founder arms use the original teacher at each generation. Recent-parent arms use the immediately preceding model in the stream.

[[ARMS]]

## 2.4 Endpoints and inference

Centered logits are expressed in coordinates offset from the correct class. A unitary discrete Fourier transform gives fractional logit power in conjugate frequency pairs. The mode-1 score is fractional power at mode 1 minus power at mode 7. The mode-7 stream reverses the sign. Confirmatory paired separation adds the two signed scores within a block. A later plot reporting the mean per-stream contrast uses half that scale.

The original evaluator fits rank-two Fourier-associated activation directions on training examples with operand nuisances, then removes those projections in held-out activations. Alternate-frequency and rank-/energy-matched random projections are separate controls. The follow-up exact native-channel ablation removes a known architectural component and constitutes a distinct intervention.

The independent replication unit is the seed block. Tables report descriptive percentile block-bootstrap intervals and exact paired sign flips under a symmetry assumption, with Holm correction within each study. With eight blocks the minimum two-sided p is 0.0078125, which cannot clear the first 0.05/30 threshold for the E1 family. Six-block analyses face coarser resolution. The practical levels were 0.10 for spectral separation and 0.02 nats for causal effect, with a two-percentage-point E5 accuracy noninferiority margin. Half-life is the first observed crossing below half of within-block founder separation. Runs without a crossing are right-censored at G10.

# 3. Confirmatory studies

## 3.1 E1. What survives ten handoffs?

E1 compares recent-parent soft transfer (R), hard targets (H), shuffled targets (S), and no teacher (N). G10 is primary and G1 secondary. Each of eight blocks crossed below half of founder separation at the first observed descendant. At G10 the spectral advantage over either hard or shuffled targets was below the 0.10 practical level and the selective ablation contrast against hard targets was near zero. Arithmetic accuracy stayed perfect.

[[E1_MAIN]]
[[FIG:e1_dynamics]]

## 3.2 E2. Can the parent choose a better training policy?

The controller chooses a 0.75×, 1×, or 1.25× learning-rate multiplier from final validation loss, using 0.02 and 0.05 nats as cutoffs. A parent-blind proposal serves as an equal-update comparison. Fixed-founder and adaptive fixed-founder arms test persistent external supervision. The adaptive branch proposed the original rate on 108 of 120 handoffs. Its G10 test-loss advantage over the parent-blind policy was unresolved. Fixed-founder supervision retained more spectral separation.

[[E2_MAIN]]
[[FIG:e2_tradeoff]]

## 3.3 E3. What do packet size and precision change?

The study changes example count or precision against a five-example float32 reference. Twenty examples raised separation at G1 by +0.281 and changed it at G10 by -0.031. Four-bit rounding had the strongest sustained signature among measured precision arms. It raised G10 loss at equal accuracy. The study-wide adjusted tests were inconclusive. Section 4 investigates the stable four-bit bytes with matched interventions.

[[E3_MAIN]]
[[FIG:e3_capacity]]

## 3.4 E4. Does the signature follow the incoming packet?

Reciprocal G5 swaps exchange the two streams' teacher packets within block. Outcomes keep the original founder's sign. The large negative output effect indicates movement toward the donor; selective ablation differences were much smaller. The full table also reports joint removal effects relative to the sum of single-frequency effects.

[[E4_MAIN]]
[[FIG:e4_controls]]

## 3.5 E5. Can blind calibration preserve the preference?

The adaptive temperature is 1 + 3 × (1 - mean teacher entropy / log 31), using the initial softmax at the reference temperature. Controls include the reference, fixed temperature 4, no teacher, and explicit enforcement. The adaptive arm met the frozen accuracy criterion and missed the frozen retention criterion. Explicit enforcement raised G10 separation substantially by repeatedly supplying the preferred-mode objective.

[[E5_MAIN]]

## 3.6 E6. Does the preference transfer to subtraction?

At G5 the soft bridge queries the frozen addition parent with (a, -b) for the child's subtraction input (a, b). This preserves the intended frequency while changing the phase convention. Hard, shuffled, and absent bridges serve as controls. All subtraction arms reached 100% held-out accuracy at that switch. The soft bridge preserved a positive output bias relative to the hard bridge at G10, while the selective ablation contrast was small and uncertain.

[[E6_MAIN]]
[[FIG:subtraction]]

# 4. Exploratory mechanistic analysis

## 4.1 Full-grid coverage and exact reconstruction

The atlas covers 4,642 weights files (4,222 finals and 420 landmarks), including 4,442 bilinear and 200 transformer checkpoints. Every file was verified against the closed manifest and evaluated on all 961 inputs. Full-grid algebra statistics are descriptive. Intervention performance uses original validation or sealed test examples as appropriate.

The bilinear decomposition reconstructs logits as the sum of 15 native paths and a bias, with maximum observed error around 3.8 × 10⁻⁶. Sum and difference coordinates are bijective on the grid because two is invertible modulo 31. Conditioning on them recovers exact correct-operation and opposite-operation branches, with maximum residual around 6.8 × 10⁻⁷. Each bilinear record contains all single and pair removals, channel-only scores, cumulative removals, and native-to-output energy matrices. Transformer reports instead include fitted directional removals, preservations, and energy-matched random controls at attention, pre-activation, MLP, and residual output.

[[FIG:route_atlas]]
[[FIG:legacy_atlas]]

## 4.2 Distributed arithmetic and response to swapping

In E1 G10 recent-parent children, shifting all task-correct native components by one shifted the answer on 100% of held-out inputs. Shifting the founder channel alone shifted the answer on 0%. The correct-operation branches accounted for approximately 99.3% of measured branch energy. The stricter three-dimensional Fourier diagonal accounted for 83.7% of centered logit energy, since correct-operation input channels can still mix output frequencies.

Keeping only the founder channel left accuracy at 29.9% in founders, 14.3% at G1, and 11.9% at G10. Across 105 two-channel ablations, mean excess damage at G10 was +0.00937 nats. A positive interaction can reflect both complementary evidence and loss curvature. The ranked cumulative-ablation order is descriptive because it was chosen from held-out scores.

The E4 swap follow-up changed the mean per-stream score by -0.0943, half the paired scale used in the frozen analysis. Exact removal of the original founder channel changed loss damage by roughly -0.0003 nats under the swap. The native-path intervention and the original fitted-subspace analysis ask complementary questions.

[[FIG:arithmetic]]
[[FIG:swaps]]

## 4.3 Why four-bit packets recur

Four-bit G10 children re-created their incoming bytes when queried on the same IDs. Their continuous predictions still diverged from the decoded packet by 0.0269 nats of mean KL. At noise RMS 0.01, 0.03, 0.10, and 0.30 in tempered logits, the estimated unchanged-byte rates were 100%, 100%, 68.8%, and 0%. Eight random directions per checkpoint and radius provide a local robustness probe. Two-bit recurrence was also exact and carried weaker founder-specific geometry.

The 180 fresh one-step refits repeat forks at G1, G5, and G10 across both modes and six blocks. Split, initialization, and update count stay fixed. Exact replay reproduces the original fit's held-out loss. Entropy-matched dense targets preserve teacher rank ordering. Shuffling preserves the probability multiset and answer anchors. Modular reindexing switches the targeted frequency while preserving that multiset and correct-answer weight. Unrounded targets use the same immediate teacher at reference temperature.

At G10, the mean signed score was +0.294 for exact replay, +0.268 for entropy-matched dense, +0.002 for entropy-matched shuffle, and -0.293 after remapping. Preferred-minus-alternate exact-channel damage changed from +0.018 to -0.017 nats after remapping. Accuracy stayed at 100%. Differences in entropy alone therefore cannot account for the observed movement in preference.

[[REPLAY_TABLE]]
[[FIG:recurrence]]
[[FIG:replays]]

## 4.4 Where the preference is stored

The 344 bidirectional hybrids factor the learned task-aligned two-by-two kernels into a positive-semidefinite gain and orthogonal phase frame. Composing that frame with the class readout aligns donor and recipient in input-phase coordinates. Each graft preserves the recipient's opposite-operation branch and readout bias. Readout amplitude is a per-frequency Frobenius norm, while direction is the normalized matrix of output-class weights. An ungrafted model reconstructed original held-out loss to about 4.5 × 10⁻⁸ nats.

Transplanting a four-bit donor's gain into a float32 recipient changed its G10 signed score from +0.028 to +0.036. Donor readout amplitude alone gave +0.041, direction alone +0.237, and both readout components +0.244. The reverse transplant reduced the four-bit recipient's original +0.294 to +0.127 with the float32 readout. Grafts depend on recipient and donor. E5 explicit re-teaching had a larger amplitude contribution. Near-singular frame sensitivity remains a limitation.

[[GRAFT_TABLE]]
[[FIG:grafts]]

## 4.5 Algebra switching and identity recovery

At the E6 switch, soft, hard, and no-bridge models assigned roughly 99.3%, 89.9%, and 99.9% of native branch energy to subtraction respectively. All solved the held-out task. Soft transmission retained more founder-aligned output power even though there was little difference in arithmetic competence.

The separate identity decoder holds out a complete seed block and classifies the founder from packet probabilities or child logits. Within-block label flips give the comparator. E1 recent-parent child spectra yielded 100% exploratory balanced accuracy at G1 and 81.2% at G10. Cross-validation folds overlap and the number of blocks is small. Decodable founder identity is statistical evidence about the representation, with causal dependence measured separately.

# 5. Interpretation and limitations

The ordinary float32 channel transmitted an early output preference that attenuated rapidly. Exact causal dependence on the founder channel weakened faster than task competence. Four-bit rounding made encoded probabilities recur and retained more geometry, at a measurable confidence cost. Matched recoding and readout grafts explain where that preference can enter and how it can be changed in this architecture.

Inference is limited by small independent block counts, fixed cyclic operand features, accuracy ceilings, probe choice, off-manifold perturbations, and possible near-singular phase frames. Histories and generations within a lineage do not provide extra replication. Cross-study plots use distinct blocks and are descriptive. Post hoc interventions establish causal responses within fitted arithmetic networks and do not change the original multiplicity-adjusted results.

A direct replication could preregister the four-bit and graft contrasts in new independent blocks. Task modulus and architecture sweeps could test whether the patterns persist when the cyclic basis must be learned. The early transformer failures make that comparison particularly important. The present evidence concerns an assigned Fourier preference in arithmetic, with general AI value alignment outside its measured scope.

# 6. Audit, reproducibility, and references

## 6.1 Execution record

[[AUDIT]]

The frozen source revision is 065fb5e6d6745b871e7e6d5cdf7f0ac9001faa0c. Each study has a public confirmation-plan manifest containing the selected arms, seed roster, protocol budget, frozen code hashes, and dataset checksums. Separate closure and evaluator records verify the saved roster before opening held-out data. Large weights and sealed splits stay local to the original workspace. The study tables and checkpoint-atlas shards preserve measurements and verification references.

The measured Windows setup used Python 3.10, PyTorch 2.6.0+cu124, NumPy 2.2.6, and an NVIDIA RTX 2060. REPRODUCE.md describes the pilot, freeze, train, and evaluate sequence. verify_runs.py audits the frozen fits. The mechanistic package supplies the atlas, replay, graft, and plot commands. Rebuild this PDF from the project directory with py -3.10 -m reporting.full_report.

## 6.2 References

- Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, and Jacob Steinhardt. Progress Measures for Grokking via Mechanistic Interpretability. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217).
- Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling the Knowledge in a Neural Network. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531).
- Doshi et al. To Grok or Not to Grok: Disentangling Generalization and Memorization on Corrupted Algorithmic Datasets. [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/105fdc31cc9eb927cc5a0110f4031287-Abstract-Conference.html).
- Cloud et al. Language models transmit behavioural traits through hidden signals in data. [Nature DOI 10.1038/s41586-026-10319-8](https://doi.org/10.1038/s41586-026-10319-8).
- Simon Kirby, Hannah Cornish, and Kenny Smith. Cumulative cultural evolution in the laboratory: An experimental approach to the origins of structure in human language. [PNAS DOI 10.1073/pnas.0707835105](https://doi.org/10.1073/pnas.0707835105).

# Appendix A. Complete frozen contrast tables

These tables transcribe every stored confirmatory contrast from the six paired summaries. Positive spectral differences favor the first arm using the original founder sign. Negative loss differences favor the first arm. The planned fit denominators and paired-block sample sizes are separate.

[[ALL_CONTRASTS]]

# Appendix B. Development and founder qualification

Historical development cohorts and bilinear pilots remain separate from confirmation. Tables identify profile, block, and founder mode. The unconditioned founder supplies the arithmetic baseline. The final two columns measure loss specificity relative to alternate-mode and calibrated-random controls.

[[PILOTS]]

# Appendix C. Supplementary figure views

These original figures document alternate views of checkpoint dependence, algebra transfer, codec recurrence, and replay. Together with the preceding figures they provide the complete 14-figure record.

[[FIG:legacy_channel]]
[[FIG:legacy_codec]]
