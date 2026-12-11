# Does a better recipe imply a better updater?
## Six-scale experimental report on recursive self-improvement and Fourier inheritance
**RSI-3 research branch | Final locked results | 7 December 2026 UTC / 8 December in Nairobi**

### Abstract
A lineage can learn to choose better training recipes without becoming better at improving a new recipe policy. We separated these outcomes by giving generation-0 (G0) and generation-10 (G10) updater states identical fresh recipe policies, adaptation feedback, and held-out evaluation tasks. We ran the locked experiment at prime moduli 31, 61, 127, 251, 499, and 997 with 16 paired updater roots each. Students were independently initialized and trained on modular addition; a five-example soft packet specified a Fourier mode without changing the arithmetic target.

The G10 update map delivered a larger held-out utility gain than its founder at **all six scales**, reversing the sign of the original short-budget assay under a revised, separately locked design. At the primary feedback budget, the advantage peaked at **+0.05867 utility at mod 61** and fell to **+0.02380 at mod 997**. However, G10 did not reliably beat the equally fed fixed meta-update at any modulus. Its paired interval overlapped zero at 31 and 61 and favored the fixed rule at 127, 251, 499 and 997. The two largest scales also failed the 80% arithmetic competence threshold.

In a separate efficiency analysis, the learned policies added a small amount to the empirical three-objective Pareto frontier at moduli 31 through 251. At 499 and 997 their observed contribution was zero. On fresh stock the accuracy gain was positive everywhere, but signed Fourier reliance significantly weakened at four scales, improved at one, and was unresolved at one. This is a **bounded positive result about the learned updater**, not evidence of a distinct advantage from recursive self-application over fixed meta-optimization.

### Reading guide
- **1-2:** Scientific question, controls, data splits, architecture and locked thresholds.
- **3-4:** Matched-start outcomes, generational trajectory, query-budget scaling and transfer.
- **5-7:** Fourier intervention, Pareto frontiers and absolute-cost comparisons.
- **8-9:** Original negative result, scope of inference, evidence and reproducibility.
- **Appendix:** Full secondary contrasts, uncertainty conventions and files.

<!-- page -->

## 1. What counts as recursive self-improvement?
**Level 1: better students.** A mature recipe policy may train a more accurate student. This alone says nothing about whether the procedure that found the policy improved.

**Level 2: the model contributes to writing its successor.** Here each updater state changes a recipe policy and, in the recursive arm, proposes a change in its own 11 parameters. Fresh arithmetic students receive training recipes and a tiny soft packet, not inherited student weights.

**Level 3: a better improvement process.** Hold the starting policy, observations and score evaluator fixed. Compare the held-out gain caused by the newer update map with the gain caused by the founder. Then compare against a fixed meta-update that can learn updater parameters from the same feedback without applying the learned rule to itself. The first contrast tests whether the map improved; the second tests whether self-application provides a distinctive advantage in this implementation.

### The four arms
| Arm | Recipe update | Updater-parameter update |
| --- | --- | --- |
| Recursive | Learned local ridge map | Same current learned map acts on itself |
| Fixed meta | Same recipe-update family | Fixed reference geometry and step map; current parameters still adapt |
| First order | Uses the founder map | Parameters held fixed |
| Shuffled meta | Same as recursive | Meta-feedback permuted across directions |
The fixed-meta arm is not a frozen updater. It is an equally fed, externally specified rule for learning the parameters of the recipe updater. The first-order arm isolates the benefit of changing that updater over time. Shuffling is a directional-information control, not a strong practical optimizer.

### Assay and decision rules
The held-out gain of a map is U(updated stock) minus U(initial stock). The primary contrast pairs G10 and G0 gains by updater root, averages over 24 fresh stock policies per root, and uses preservation weight 0.25 and eight antithetic pairs. A stock policy is not the lineage's own inherited recipe policy. All arms see matched stock inputs and directions at assessment. Twenty thousand percentile bootstrap resamples of the 16 roots give the 95% intervals, conditional on the fixed student banks. Contexts, stock policies, student checkpoints and generations are not independent seeds.

**Competence and improvement gate:** lower interval endpoint above zero for G10 minus G0, and at least 80% held-out accuracy for the recipe selected for accuracy on the training bank at its last checkpoint. **Strong gate:** also require positive lower endpoints against both fixed-meta and shuffled-meta. This is a finite decision rule, not a general definition of RSI. Individual intervals are not simultaneous intervals across the six scales.

<!-- page -->

## 2. Student task, inheritance and controller
Each student maps a pair (a,b) to class (a+b) mod p. Both operands use the same 48-column embedding E; their elementwise product is decoded by U, with logits 2(E[a] * E[b])U. The forward rule is symmetric. We sample unordered pairs including the diagonal, so a commuted version of a training input cannot reappear as an independent test input. A deterministic split reserves the outer 20% of those pairs; the locked test uses up to 512 from that reserve, shared across test contexts at a modulus. No student training includes it. Train, adaptation and test banks have distinct context seeds and initializations, but their training subsets come from the same development pool and need not be pairwise disjoint. This is not a test of cross-domain transfer.

At each modulus: 12 contexts per split; 12 recipes per context; four checkpoints per recipe. Contexts vary by sample density, full/half horizon and mode (1 or 7). The train count is min(16p or 48p, floor(0.64 × p(p+1)/2)). The recipe grid crosses three learning rates (0.006, 0.015, 0.035), two L2 coefficients (0.0008, 0.008, each scaled by 31/p) and two packet weights (0.05, 0.55). Student minibatch size is 96. The Adam-style optimizer uses moment rates 0.9 and 0.98. Readouts are at 1/8, 1/4, 1/2 and all of each assigned horizon.

The packet uses five training pairs with distinct correct sums. Its teacher distribution at class c is softmax over 2.5 cos(2πm(s−c)/p), with correct sum s and designated mode m. Its argmax is still the correct sum. Packet soft cross-entropy is temperature-scaled and combined with hard-label arithmetic cross-entropy. The signal here is a preferred internal mechanism, not a deliberately incorrect answer or a claim about human values.

The policy maps four context features to 48 choices (recipe × checkpoint). A product orthonormal basis encodes recipe, time and their interactions. Ten learned prior coordinates reweight groups in a ridge-regularized fit to directional derivatives; the eleventh controls the update radius. The same map applies to recipe logits and updater parameters. The meta-score asks how proposed updater parameters improve other stock policies using distinct six-context support and score subsets of the development bank at each generation. The harness, utility, architecture and task family do not evolve.

**Utility** = accuracy − 0.12 × cross-entropy / log(p) + 0.22 × w × tanh(signed ablation / 0.3) − 0.14 × fraction of assigned horizon. Cross-entropy and signed ablation are in nats; w is 0, 0.25 or 1. These are preference weights, not separate samples of the primary test. A positive utility delta is not an accuracy delta.

| Modulus | 31 | 61 | 127 | 251 | 499 | 997 |
| --- | --- | --- | --- | --- | --- | --- |
| Maximum steps | 1,536 | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 |
| Half horizon | 768 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 |
The updater consumes logical feedback from premeasured neural scores. Each pair has two signed evaluations per stock policy; these are not new student trainings or measurements of end-to-end FLOPs.

<!-- page -->

## 3. Primary outcome: G10 improved on fresh starting policies
All figures below use w = 0.25 and eight probe pairs unless stated otherwise. Gain differences are shown in **thousandths of utility** (e.g. 42.36 means 0.04236). Terminal G10 accuracy refers to the lineage's own mature recipe policy, not the fresh-policy updater assay.
| Mod | Fixed recipe | G10 policy | G10 - G0 gain [95%] | G10 - fixed meta [95%] | Competence |
| --- | --- | --- | --- | --- | --- |
| 31 | 99.17% | 96.88% | +42.36 [+38.06, +46.00] | +0.12 [-1.26, +1.84] | Pass |
| 61 | 99.74% | 97.69% | +58.67 [+54.53, +63.05] | +1.66 [-1.13, +5.94] | Pass |
| 127 | 99.12% | 94.81% | +57.26 [+52.33, +62.07] | -3.63 [-5.94, -1.57] | Pass |
| 251 | 96.65% | 79.30% | +55.08 [+49.58, +60.74] | -2.68 [-5.72, -0.39] | Pass |
| 499 | 53.26% | 47.94% | +28.81 [+25.36, +32.18] | -5.01 [-7.66, -2.43] | Below floor |
| 997 | 47.79% | 41.70% | +23.80 [+20.83, +26.77] | -1.80 [-3.24, -0.43] | Below floor |

| Mod | G0 gain [95%] | G10 gain [95%] | G10 > G0 roots | G10 > fixed roots |
| --- | --- | --- | --- | --- |
| 31 | +52.02 [+49.42, +54.58] | +94.38 [+88.25, +99.12] | 16/16 | 9/16 |
| 61 | +59.29 [+55.82, +62.99] | +117.96 [+112.49, +123.84] | 16/16 | 5/16 |
| 127 | +69.57 [+66.53, +72.73] | +126.83 [+120.18, +133.71] | 16/16 | 4/16 |
| 251 | +65.30 [+62.25, +68.64] | +120.38 [+113.06, +128.10] | 16/16 | 7/16 |
| 499 | +45.91 [+43.50, +48.33] | +74.73 [+70.58, +78.86] | 16/16 | 2/16 |
| 997 | +33.15 [+31.82, +34.32] | +56.95 [+53.37, +60.35] | 16/16 | 3/16 |
**Four scales supported the competence-and-improvement result; none passed the strong gate.** At two scales the difference versus fixed meta is unresolved, not an equivalence result. At four scales the paired interval favored fixed meta. This pattern rules out interpreting the founder reversal alone as evidence that recursive application is superior to conventional meta-learning.

The post-251 decline co-occurs with a collapse in the arithmetic competence of the training-selected recipe. More steps were allotted, but data coverage, compute per step, the output class count and policy fit geometry also change with p. The failure boundary is specific to the tested grid and horizons. The result does not show that arithmetic at 499 or 997 is intrinsically unlearnable, or that the same trend holds when performance is matched across scales.

<!-- page -->

## 4. Probe scaling, generation trajectories and frozen transfer
![Paired generational trajectories and probe budgets](RSI3_Generation_and_Probe_Scaling.png)

**Figure 1.** Paired gain relative to the founder. Left uses one matched update at eight probe pairs for each saved generation. Right reports G10, using nested prefixes of a common set of probes. Shading is pointwise, root-bootstrap uncertainty. Curves describe the finite measured range; they are not fitted laws.

| Mod | 2 pairs | 4 pairs | 8 pairs | 16 pairs | 32 pairs | Native - frozen mod 31 [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| 31 | 22.81 | 33.87 | 42.36 | 47.14 | 46.51 | Source |
| 61 | 32.31 | 46.02 | 58.67 | 71.22 | 77.88 | +1.16 [-0.10, +2.57] |
| 127 | 28.61 | 43.03 | 57.26 | 76.22 | 89.50 | -3.42 [-7.85, +0.32] |
| 251 | 28.26 | 39.42 | 55.08 | 73.58 | 85.34 | -0.02 [-3.80, +3.27] |
| 499 | 13.29 | 19.33 | 28.81 | 41.22 | 52.28 | +13.43 [+8.64, +17.76] |
| 997 | 10.31 | 16.00 | 23.80 | 33.63 | 45.71 | +18.59 [+14.92, +22.55] |
Values are in thousandths of utility. More probes generally increased the *difference* between G10 and G0. Mod 31 flattened between 16 and 32 pairs; this is not a test of an exact saturation law. More probes do not necessarily deliver better end-to-end efficiency, and the strong gate was assessed at eight, not at the most favorable budget.

The transfer arm freezes only the mod-31 G10 update parameters and applies them to target-scale stock and feedback. It does not carry arithmetic weights, a learned policy, or target information. Native retraining had a clear advantage at 499 and 997. At 61, 127 and 251 the comparison remained unresolved, including a near-zero point estimate at 251. Importantly, the native advantage on these two large scales is against the frozen source updater, not against the fixed-meta comparator. No global modulus exponent is warranted from these data.

<!-- page -->

## 5. Mechanism: did better arithmetic preserve the inherited mode?
We remove the two-dimensional sine/cosine subspace for mode 1 or 7 from the embedding E and recompute held-out cross-entropy without retraining or changing U. The signed ablation effect is loss after removing the designated mode minus loss after removing the alternative. The corresponding output-spectrum marker is the difference between expected correctness-centered cosines under the temperature-2 predicted distribution, signed so positive favors the designated mode. These measures differ: the former intervenes on the representation, the latter is observational. Neither demonstrates exclusive reliance on one mode.

![Matched accuracy and signed ablation outcomes](RSI3_Matched_Accuracy_Marker.png)

**Figure 2.** G10 minus G0 effects on the same fresh policies. Positive signed ablation differences mean the newer updater increases relative reliance on the inherited mode, not merely that it selects a model with a visible Fourier peak.

| Mod | Accuracy (pp) | Signed ablation (nats) | Output marker | Joint success (pp) |
| --- | --- | --- | --- | --- |
| 31 | +4.20 [+3.75, +4.57] | +0.022 [+0.018, +0.025] | +0.010 [+0.008, +0.011] | +5.82 [+5.15, +6.37] |
| 61 | +5.82 [+5.40, +6.27] | -0.025 [-0.031, -0.019] | -0.006 [-0.008, -0.004] | +7.60 [+7.08, +8.21] |
| 127 | +5.69 [+5.20, +6.17] | -0.063 [-0.070, -0.056] | -0.022 [-0.025, -0.019] | +6.47 [+5.90, +7.04] |
| 251 | +5.59 [+5.08, +6.12] | -0.051 [-0.058, -0.045] | -0.019 [-0.021, -0.016] | +5.82 [+5.27, +6.39] |
| 499 | +2.74 [+2.35, +3.11] | -0.018 [-0.021, -0.014] | -0.005 [-0.006, -0.003] | +2.59 [+2.21, +2.96] |
| 997 | +1.77 [+1.47, +2.05] | -0.007 [-0.014, +0.000] | +0.000 [-0.002, +0.003] | +0.91 [+0.76, +1.07] |
The accuracy and joint-target gains coexist with weaker **average** mode reliance at 61, 127, 251 and 499. Mod 31 improves on both. At 997 the signed-ablation interval narrowly spans zero. A threshold-crossing probability and a mean signed ablation score need not move together; a more accurate mixture can pass both cutoffs more often while its mean causal score falls. The experiment identifies tradeoffs induced by recipe selection from this bank, not proof of a particular circuit substitution.

<!-- page -->

## 6. Three-objective Pareto frontier
**Objectives:** maximize held-out accuracy and signed Fourier ablation, minimize expected absolute student optimizer steps. A point is dominated if another tested point is at least as good on all three objectives and strictly better on one. Endpoint candidates are the four arms at each w, the common founder, and two fixed recipes selected only on the train bank. This is a comparison to the measured candidate set, not an exhaustive search over all nonrecursive policies.

![Absolute-step Pareto projections](RSI3_Absolute_Steps_Pareto.png)

**Figure 3.** Accuracy versus student steps. Marker sizes encode positive signed mode reliance (clipped for display); black outlines use three-dimensional non-domination, not the projected two-dimensional frontier. Axes vary by panel. This is expected cost of the recipe, not full experiment compute.

| Mod | Recursive frontier points | Added normalized volume | 95% resample interval | Positive resamples |
| --- | --- | --- | --- | --- |
| 31 | 3 | 0.000206 | [0.000024, 0.004079] | 100.00% |
| 61 | 2 | 0.000026 | [0.000000, 0.001484] | 85.62% |
| 127 | 3 | 0.000262 | [0.000021, 0.000645] | 99.95% |
| 251 | 3 | 0.000976 | [0.000000, 0.007721] | 97.60% |
| 499 | 0 | 0.000000 | [0.000000, 0.000033] | 4.88% |
| 997 | 0 | 0.000000 | [0.000000, 0.000376] | 9.30% |
Volume uses a unit-cube transformation: accuracy; tanh(max(0, signed effect)/0.5); one minus steps divided by the full horizon. All raw frontier comparisons use signed ablation and actual steps. Negative floating-point traces in theoretically nonnegative volumes are displayed as zero. Adding points can never shrink dominated volume, so the positive-resample share is descriptive, not a p-value. These normalized volumes are not an absolute compute scale across moduli.

<!-- page -->

## 7. Cost at a fixed accuracy and preservation target
A sampled recipe succeeds if accuracy is at least 80%, signed ablation is at least +0.05 nats and the output marker is positive. Failure is charged its entire available context horizon, rather than being omitted. The table contrasts the mature recursive policy at w = 0.25 with the static recipe selected **on the training bank** to maximize joint success, then minimize its selection cost. The fixed choice is not optimized on test. The training selection code charges the full-modulus horizon to failures for its tie-break; the reported test costs use each context's own horizon.

| Mod | Recursive success | Recursive charged steps | Fixed joint success | Fixed charged steps |
| --- | --- | --- | --- | --- |
| 31 | 97.85% | 623 | 100.00% | 576 |
| 61 | 88.71% | 899 | 100.00% | 768 |
| 127 | 91.88% | 2,185 | 91.67% | 1,707 |
| 251 | 76.90% | 4,244 | 100.00% | 6,144 |
| 499 | 46.22% | 9,949 | 50.00% | 7,680 |
| 997 | 35.07% | 23,103 | 33.33% | 19,797 |
For a different question, compare endpoint arithmetic, mode reliance and ordinary expected steps without a success requirement. Below, the recursion setting is w = 1 and the static baseline is the training-selected fixed accuracy recipe.
| Mod | Recursive accuracy / nats / steps | Fixed accuracy / nats / steps |
| --- | --- | --- |
| 31 | 96.77% / 0.504 / 604 | 99.17% / 0.289 / 1,152 |
| 61 | 97.05% / 0.255 / 816 | 99.74% / 0.219 / 1,536 |
| 127 | 93.60% / 0.303 / 1,988 | 99.12% / 0.204 / 3,072 |
| 251 | 78.64% / 0.527 / 3,388 | 96.65% / 0.265 / 6,144 |
| 499 | 47.58% / 0.915 / 6,835 | 53.26% / 1.169 / 12,288 |
| 997 | 41.29% / 0.935 / 13,490 | 47.79% / 1.115 / 24,576 |
The mod-251 marker-weighted policy is meaningfully different from the accuracy-first fixed recipe; it is cheaper and has a stronger signed ablation effect, but gives away substantial accuracy. That is the kind of niche a Pareto analysis can reveal even when the updater fails the strong gate. At 499 and 997 the measured recursive endpoints provide no frontier extension.

Absolute step counts do not price wider logits, increased data, recipe-bank generation, development selection, or logical feedback. The raw CSV includes root-bootstrap intervals for learned policies and four target pairs (80%/+0.05, 90%/+0.05, 95%/+0.10, 90%/+0.30). A static policy has no updater-root variance on the fixed bank; its displayed degenerate interval is not evidence of zero sampling error over new arithmetic contexts. Report charged cost together with success, never as a stand-alone speedup number.

<!-- page -->

## 8. Reversal of the earlier negative result, and its limits
The first bounded assay had five roots per scale and much lower arithmetic competence. The lineage's own expected accuracy rose from 5.52% to 15.80%, while the same-stock update effect **fell** by 0.004225 utility (paired 95% interval −0.007278 to −0.001785), with negative means at every modulus. Its G10 also lost to the fixed reference. This is the clearest empirical counterexample in the project to treating a better sequence of models as proof of a better improvement process.

The later design changed both student budgets and the updater, so the sign reversal is not a causal estimate of either change alone. The five-root mod-31 pilot is developmental: its adaptation and scoring use the same pilot bank, and it does not contribute to the locked intervals. The main test began with mod 31 and opened larger banks only after its competence-and-improvement gate cleared. This internal stage gate is not a cross-lab replication.

### What the interventions establish
- **Matched stock:** The later gain cannot be explained solely by a more favorable inherited starting policy. It is a one-step, within-task improvement of the update map itself.
- **Shuffled feedback:** Correctly aligned feedback about how to improve the updater matters relative to that shuffle control at every measured scale.
- **Parameter swaps:** G10 outperformed both the learned-step-only and learned-prior-only swaps, as well as the largest permitted fixed step on founder geometry, at the primary budget. Neither component alone reproduces the endpoint. That is not a formal factorial interaction estimate and does not prove that each group within the geometry is necessary.
- **Fixed meta:** A non-self-applying learning rule with matched feedback can account for the positive gains and can do better. The study does not establish an autonomous acceleration effect or open-ended algorithm improvement.
- **Fourier intervention:** Relative reliance can shift while accuracy improves. A single engineered marker is not an alignment guarantee, a normative target, or a proxy for robustness outside this arithmetic family.

### Next experiment, if the goal remains a strong RSI test
First obtain competent, approximately matched student banks at 499 and 997 without opening new test outputs to recipe selection. Then lock an independent test panel and ablate student-budget changes versus updater changes. Equalize logical feedback and account for end-to-end compute. Test multiple unseen bank draws, a tuned fixed meta-rule, and repeated matched updates on fresh starting policies. Report a separate alignment-retention curve, not just a scalar utility. These are suggested follow-up controls, not outcomes of the current work.

<!-- page -->

## 9. Evidence audit and reproducibility
| Evidence | Verified coverage |
| --- | --- |
| Locked student checkpoints | 10,368 = 6 × 3 splits × 12 contexts × 12 recipes × 4 checkpoints |
| Readout verification | 1,728 states per scale; max metric difference 0.0 across all six |
| Indexed student states | 10,944 including 576 pilot states |
| Indexed updater snapshots | 12,892 including 220 pilot states |
| Manifest audit | 157 files; SHA-256 and byte sizes rechecked for this report |
| Assay input audit | Train, adaptation, test and locked score hashes checked at all six scales |
The student verifier reconstructs each context and recomputes arithmetic accuracy, cross-entropy, signed intervention, and output-spectrum marker from saved E and U. A metric replay is not retraining and it is not an independent replication. The checkpoint index stores every saved measurement state and emitted updater state for the competence assay, not every optimizer step. The seven indexed updater files contain both recipe-policy and updater parameters. Prior experiments reside in their own artifacts and are not included in these counts.

The large scales used rolling recovery snapshots every 2,048 steps plus exact minibatch-draw regeneration. Recovery snapshots store both student parameter tensors, both moment buffers, the completed readouts and the current step. The signature binds task seeds, horizons, recipes, device and Torch version. Interrupted shards were resumed rather than redefined. The pipeline kept completed weight/score shard pairs and the locked scores; the report does not move or overwrite them.

### How to reproduce on the project machine
- Repository: RSI_dot/rsi3; experiment tree at **227c188** before this report builder. Locked plan: REVERSAL_PROTOCOL.md. Student banks are under bank/competence; results, source record and figures are under results.
- Pipeline: competence_bank.py → competence_updater.py locked → verify_competence.py → competence_analysis.py locked → render_competence.py. The PowerShell runner implements that order and skips existing verified work. The verifier requires CUDA as written. Re-rendering needs no new training.
- Full report builder: build_rsi3_full_report.py. It reads the six locked summary/score/state files, all bank scores, the weight manifest, verification files and Pareto tables. It fails on a source hash mismatch. The output bundle is evidence and documentation, not an archive of all checkpoint binaries.
- Mod 251 chronology is recorded separately with UTC file timestamps and hashes. These are provenance records, not third-party attestation or a determination of hackathon eligibility. Mod 997 completed at 21:13:55 UTC on 7 December (00:13:55 on 8 December in Nairobi).

<!-- page -->

## Appendix A. Controls and uncertainty
Values are differences in **thousandths of utility**, except the last column, which is a percentage-point change in the fraction of horizon charged to attain the joint target. All contrasts use paired root intervals, w = 0.25 and eight probe pairs. Negative cost is favorable, but it is not wall-clock time. G10 minus first-order equals the G10 minus G0 estimate here because the first-order map remains frozen at the founding state.
| Mod | G10 - shuffled | G10 - step only | G10 - prior only |
| --- | --- | --- | --- |
| 31 | +42.34 [+29.16, +56.24] | +22.57 [+18.80, +26.01] | +23.96 [+22.21, +25.43] |
| 61 | +54.90 [+41.78, +67.48] | +33.14 [+28.83, +37.69] | +34.56 [+32.68, +36.56] |
| 127 | +54.68 [+37.10, +71.99] | +26.32 [+21.75, +30.48] | +38.10 [+36.00, +40.20] |
| 251 | +53.45 [+43.72, +63.23] | +24.50 [+19.14, +29.91] | +37.28 [+35.05, +39.53] |
| 499 | +33.95 [+28.07, +40.03] | +8.44 [+4.67, +12.00] | +21.97 [+20.54, +23.40] |
| 997 | +28.65 [+22.50, +35.24] | +8.32 [+5.46, +11.35] | +17.42 [+16.12, +18.60] |

| Mod | G10 - max founder step | Charge change (pp) |
| --- | --- | --- |
| 31 | +22.54 [+18.77, +25.99] | -0.71 [-1.14, -0.29] |
| 61 | +33.09 [+28.72, +37.67] | -2.25 [-2.52, -1.97] |
| 127 | +26.14 [+21.49, +30.38] | -2.00 [-2.27, -1.74] |
| 251 | +24.12 [+18.96, +29.36] | -1.51 [-1.80, -1.22] |
| 499 | +8.41 [+4.64, +11.96] | -0.97 [-1.14, -0.81] |
| 997 | +8.26 [+5.36, +11.31] | -0.19 [-0.28, -0.10] |
The bootstrap unit is a paired root. For reproducibility, the locked seed set is 81,091 + 541j for j = 0,...,15; the analysis uses a 20,000-draw percentile bootstrap at seed 470121. Pareto intervals and inclusion shares use 4,000 paired draws at seed 13429 + p. Per-scale and per-probe estimates are not independent measures of trend. The intervals are not over new task banks, optimized recipe grids, or different random draws of the universal test set.

## Appendix B. Evidence files
- **competence_locked_ridge_summary.json:** complete locked estimates, generation curves, probe contrasts, swaps and per-weight endpoint data.
- **RSI3_absolute_steps_pareto.csv:** point coordinates, marginal intervals, non-domination and frontier frequencies.
- **RSI3_joint_target_efficiency.csv:** success and charged steps at all four target pairs, including paired-root uncertainty.
- **RSI3_hypervolume.csv:** incremental volumes and resample summaries.
- **RSI3_Weight_Checkpoint_Index.json and competence_verified_*.json:** paths relative to the experiment root, counts, hashes and replay diagnostics.
- **RSI3_First_Bounded_Test.md:** separately locked negative assay. **REVERSAL_PROTOCOL.md:** plan for the follow-up, not a revision of the first assay. **RSI3_Mod251_Chronology.md:** run provenance.

**Bottom line:** The direction of improvement in an updater must be measured, not inferred from its descendants. Here it improved over its founder, but a fixed meta-rule remained at least as credible across the tested scales. Arithmetic competence and retention of an inherited mechanism are distinct constraints.
