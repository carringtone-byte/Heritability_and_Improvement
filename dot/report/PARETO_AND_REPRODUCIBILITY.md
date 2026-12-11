## 11. Empirical Pareto frontier: accuracy versus preservation

### 11.1 Definition and uncertainty
The two objectives are higher held-out top-1 arithmetic accuracy and higher signed causal reliance on the inherited Fourier mode. A tested dose is dominated if another tested dose is no worse on either mean and strictly better on at least one. The frontier therefore describes this finite set of policies under the 100-update recipe and ten-handoff horizon. Connecting its points is a visual aid, not an interpolated curve, and does not imply that intermediate outcomes or doses are achievable.

Uncertainty is computed from the raw terminal rows. Each of 20,000 bootstrap resamples draws five seed blocks with replacement within each of the three fixed splits. Both founder modes, both fresh starts and all seven doses remain together in each sampled block. Splits are weighted equally. Intervals are marginal percentile intervals; differences to 0% are formed within the same replicate before taking quantiles. Each bootstrap replicate also gives a frontier and whether each dose meets the locked balance rule: no more than 2 percentage points of arithmetic loss and at least +0.10 nats of causal gain versus 0%. Frequencies measure sensitivity to resampling these particular seed blocks, not posterior probabilities, simultaneous confidence, or generalization to unseen splits.

### 11.2 Results and decision
{{PARETO_TABLE}}

The measured means put every nonzero dose on the frontier and put 0% off it. However, the 5% arithmetic advantage over 0% is just 0.025 pp and its interval crosses zero; the unanchored policy returns to the front in 46.8% of resamples. Mechanistic improvement at 5% is clear; strict improvement on both objectives is not. At 5%, the marginal causal interval slightly crosses the +0.10-nat threshold. At 10%, both marginal intervals fall on the passing side of the chosen thresholds. The bootstrap gate tallies describe this difference in robustness, conditional on the design.

Moving from 5% to 10% trades -0.784 pp of arithmetic [−1.447, −0.168] for +0.0586 nats [0.0459, 0.0718], in a direct paired contrast. The next measured step, 10% to 30%, buys about another +0.098 nats for -3.99 pp. At 30% every terminal descendant clears both individual mode checks, but the group fails the preset arithmetic-loss rule. The individual two-check gate and the group-level balance rule are different endpoints. No tested higher dose dominates 5% or 10%; it answers a different preference about what to preserve.

**Practical choice.** Use 5% when minimizing arithmetic loss matters most; use 10% when the +0.10-nat preservation criterion is important and the modest arithmetic cost is acceptable. Do not state that 5% is an estimated mathematical optimum. A new paired sweep around 3–15% would test the shape near these points, ideally on additional independent splits and with the primary endpoint locked first.

### 11.3 Sensitivity across the three observed splits
The following leave-one-split-out point estimates reuse the existing data and are only a descriptive sensitivity check. They are not held-out confirmation. The contrast pools the two remaining splits with equal weight.

{{SENSITIVITY_TABLE}}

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

