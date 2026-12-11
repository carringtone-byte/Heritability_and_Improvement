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

