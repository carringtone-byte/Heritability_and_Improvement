# Transformer inheritance scaling: development decision record

The mod-31 locked run remains unchanged. The larger-modulus run changes the training sampler (512 pairs sampled with replacement per update, paired by initialization across all arms), but retains the readout-only architecture, five same-input packets, temperature 2, Fourier modes 1 and 7, and packet weight 0.05. No hidden fixed harmonic features or weight transfer. Re-run a p31 matched-sampler bridge before interpreting a cross-modulus slope; distinguish comparison to the original p31 from a controlled scaling comparison.

## p61 mode-blind calibration (development only)

Three fresh weight/split roots, 1512/189/190 grouped unordered pairs. All three reached 189/189 on validation at 3000 updates. A later checkpoint of root 621137 reached only 73/189 at 15000, then recovered by 18000. Longer training at fixed LR is not automatically safer. No test metrics were scored. Select 3000 as the first endpoint meeting mean 95%, individual 90%, followed by an independent lead-in for the intervention. This selection does not assert competence at all horizons.

## p61 intervention lead-in (development only)

Separate roots 629117/679123 and 629141/679157. Run both founders and all seven G1 arms at that configuration. Carry forward unchanged only if both founder gates pass, all four live G1 arithmetic scores pass 90%, and the mean paired G1 spectral and causal live-minus-shuffle contrasts are positive. If not, diagnose which arm/mode or endpoint failed. Do not choose from holdout scores, drop bad roots or label weak arithmetic as loss of heredity. If testing a modified schedule, log it as a new development config with disjoint roots and gates; separate from the fixed-dose scaling comparison.

## Measurement

With y=(a+b) mod p, compute L[d] as the mean of logit[(y+d) mod p] over examples. A real FFT of L divided by p gives the exact phase-aligned power (times four after squaring the magnitude); frequencies 1 through (p-1)/2 normalize the spectral contrast. Embedding ablation and head assays remain on the original model, streamed in chunks; 3 is a specificity control. A separate CPU test compared dense and FFT paths on mode-1 projected, mode-7 projected and unprojected p31 networks, with chunk sizes 1, 23, 512. Report data fraction, distinct examples, examples seen, model size, output size and wall time, not just optimizer steps.

Freeze independent confirmatory roots, three or more paired blocks, before fitting. Report all roots and both mode-specific contrasts, even when the joint arithmetic gate fails. Keep raw weight checkpoints, packet provenance and evaluation audit. Censor larger moduli on a documented compute ceiling rather than assert a six-point law from failures or change the task silently.


### Lead-in outcome and second development setting

The 3,000-update constant-LR setting failed the frozen arithmetic and founder gates on both founder pairs, despite positive paired G1 spectral (+0.186, +0.168) and causal (+3.41, +9.27 nats) contrasts. Founder pairs were 91.53%/100% and 100%/85.19%; live G1 minimum was 75.66%, hard minimum 78.84%. This is not a locked replication and there is no evidence here about G10 at p61.

The second setting uses 6,000 updates at unchanged peak LR, constant for the first third and then cosine decay to 5% of peak. Two disjoint development roots are fixed before loading the new scores. Preserve the same criteria plus an explicit >=90% hard-control floor in both roots (plain task competence); no held-out tests. Interpret the setting as a longer-and-decayed recipe jointly, not a causal test of decay alone. All arms and both modes remain in the experiment. Never mix the failed fixed-budget data and the new setting into a single scaling-law fit.


### Mandatory hard-arm correction

The hard arm of the original locked mod-31 runner accidentally assigned its own previous output after G1, rather than the one-hot vector. All 50 original packet records were checked: 5 one-hot G1 and 45 exact predecessor soft packets at G2–G10. The correctly described comparisons between live, shuffle, and founder replay did not depend on this arm. G1 p61 pilots also did not depend on the bug. The scaling trainer now explicitly gives hard no predecessor target at every generation, and an independent packet auditor checks all arms. The original mod-31 files are preserved and must not be treated as a true hard comparison after G1.


## Frozen mod-61 confirmatory experiment

The independently audited 6k/decay pilot passed the predeclared development gate. Its second k7 child nevertheless had the wrong individual ablation sign, so the confirmation must separately report per-mode signs, not treat the paired gate as universal retention. Lock uses three disjoint weight/split roots, 216 fitted checkpoints, 6,000 updates per fit and the same seven arms. No test score enters training or the decision to retain roots. All fits must complete and every packet must reconstruct from the documented control before the separate test scorer can run.

Primary endpoints at G10: same paired live-minus-shuffle spectral and embedding-loss contrasts as mod31; require every block positive and mean >=0.10 on each, all live models >=90% and both founders per block >=90%, within five percentage points, signs aligned. Report every model if the gate fails. Secondary: mode-resolved live-versus-shuffle and live-versus-replay, hard competence, control-mode and head ablations. Three paired blocks are exploratory for uncertainty; show raw contrasts and resample at block level, with no generalization claim based on a small bootstrap interval. Do not describe comparison to the original p31 as a clean p-only scaling result.


## Mod-127 arithmetic-only readiness gate

Before running the intervention at p127, run calibrate_transformer_p127.py on three new predetermined development roots, using the same 6000 steps, batch of 512 sampled with replacement, width 96, and cosine-tail recipe as p61. Score validation only at 1500, 3000 and 6000 steps, retaining every checkpoint. The 6000-step endpoint must average at least 95% and each root must reach 90%; an earlier passing snapshot is descriptive, not a substitute. Streaming validation accumulates exact correctness counts and double-precision loss sums. No founder mode or packet is assigned, so passing arithmetic is necessary but cannot settle inheritance. If it passes, freeze disjoint intervention lead-in roots; if it fails, label arithmetic failure and record any longer recipe separately. No original runner or p61 configuration is modified.

### Mod-127 intervention lead-in (development only)

The sealed arithmetic run passed: 813/813, 788/813, 791/813 at the 6000-step endpoint. Freeze two separate development pairs (739133/789137 and 739153/789163) before training above baseline; preserve optimizer, packet and architecture settings from p61. Both founders within each root must pass the same accuracy, balance and signed-mode checks as p61. Require all four live and both hard G1 validation scores to reach 90%; require positive pooled paired spectral and causal contrasts against shuffle. Show each mode and block even when pooled signs pass. Audit 18 checkpoints before deciding. No held-out metrics or seed filtering. Failure triggers diagnosis, not a change to this lock.

### Mod-127 lead-in outcome and longer-horizon follow-up

Both pairs of founders scored 100%, and hard/shuffle G1 controls were at least 96.92% on validation, but three of four live models missed the 90% floor: 89.42%, 86.59%, 90.90%, 59.66%. Positive paired spectral and embedding-ablation results in both blocks rule out simple marker collapse at this readout; they do not prove that the marker caused arithmetic failures. At G1 replay is exactly the same packet as live and not independent replication. The same-initialization hard and shuffled controls make a global arithmetic-capacity explanation implausible for these blocks. Do not launch 6k G10 confirmation.

Freeze a single budget follow-up at 12000 updates and two new development pairs, all other recipe choices fixed (same fractional cosine schedule, so decay starts later in absolute updates). It tests whether this prescribed longer recipe clears the same gate; disjoint roots mean it does not identify an isolated duration effect. Keep all 18 weights per pilot. Compare the 3000/6000/12000 checkpoints' saved validation metrics (weight files at endpoint) to assess undertraining versus persistent interference. If 12k fails, use a separately documented lower-packet-weight or curriculum trial rather than an unbounded increase; no held-out data, no retroactive gate changes.

### Mod-127 12k outcome and targeted founder diagnostic

All four live G1 models passed (92.62%, 92.74%, 93.23%, 91.51%), hard both 100%, and paired contrasts positive. But root 749161 mode-7 founder remained near chance (11/813), with training objective 9.90, mean absolute phase error 21.96 of 127 bins and best constant shift 17/813, despite almost all mean aligned spectral power in mode 7. Its successful peers have objective below .0012 and mean phase error <0.11 bins. This is optimization collapse, not merely a global phase offset. The joint development gate failed; both pairs and all 18 weights retained and audited. No held-out scoring.

Before spending compute on another lineage pilot, freeze a four-model founder-only matched intervention: same two roots, same 12k schedule and model, change only AdamW weight decay 1.0 -> 0.1. This tests whether weaker decay rescues the founder trajectory; it does not prove that decay caused the original collapse. Both roots must pass the existing founder gates. If rescued, confirm a founder-only lower-decay rule in independent roots, with child training unchanged except for receiving new founder packets. If not rescued, investigate equivariant residue relabeling as a separately named founder design, not retroactive seed selection.

### Mod-127 lower founder decay rescue

All four founder-only endpoint scores were 813/813 with the expected spectral and embedding-loss signs after decay 1.0 -> 0.1; rehashed all four weights. The matched failed founder improved from 11/813 to 813/813. This is a measured intervention on two existing development blocks, not confirmation of population robustness. Lock a final separate lead-in on two independent pairs, with founder decay 0.1, child decay 1.0, 12k updates and all other settings/gates unchanged. Use G1 validation only, all 18 weights and packet audit. If all gates pass, plan separately locked G10 confirmation; if not, preserve and report remaining bottleneck before any further changes.

### Mod-127 child failure and matched packet dose diagnostic

The independent split-decay lead-in reproduced 100% accuracy in all four founders. The joint G1 gate still failed (live minimum 61.62%, one of four below 90%; hard minimum 99.75%). Both paired Fourier contrasts were positive. Thus founder rescue is reproducible on these new development blocks but is insufficient for child accuracy.

Freeze one matched child-only dose comparison: reduce packet coefficient .05 to .025 with the exact same audited founders, roots, packet inputs, permutation seeds, initialization, optimizer, and 12k schedule. Refit both live streams, both shuffle streams and hard across both roots (10 fits). At G1 replay equals live; do not count a duplicate as evidence. Score validation only. Measure whether 90% arithmetic is regained while preserving both positive paired Fourier contrasts (also report each stream sign and all control scores). This is a same-root causal dose diagnostic, not an independent validation population. If the joint tradeoff persists, document p127 under this budget and advance independent arithmetic-only readiness at p251 rather than silently relax gates.

### Locked mod-251 arithmetic readiness (not launched)

In the next open slot if the mod-127 half-dose remains below gate, use three independent roots (825131/875141, 825173/875183, 825191/875207). Keep width 96, 6000 steps, batch 512 with replacement, same 80% ordered-by-canonical-pair training split, cosine-tail AdamW recipe unchanged from the mode-blind p127 baseline. Save 1500, 3000 and 6000 step weights and optimizer states. Validation only; 6000 endpoint mean >=95% and minimum >=90%. Arithmetic readiness is distinct from inheritance, and does not hide a p127 lineage failure.

### Mod-127 matched dose outcome and independent check

All 10 children rehashed and teacher packets independently rebuilt; reproduced validation top-1 on CPU. All four live accuracies improved by +2.71, +4.80, +0.98 and +31.73 percentage points, to 94.83%, 95.45%, 92.87%, and 93.36%. Each spectral and ablation contrast was positive versus its own matched shuffle. Both hard controls cleared 98%. This is a passed two-block developmental dose comparison, not independent replication or G10 evidence. The founder source and data were fixed. Freeze two disjoint development seeds, same half-dose recipe with founder decay .1 and child decay 1.0, same joint gate and exact audit. Run only once, with no held-out scoring. If it clears the gate, freeze a distinct three-block 10-generation test; if it does not, retain and report the failure and move to p251 arithmetic readiness.

### Mod-127 independent half-dose outcome and transition to mod 251

The frozen .025 packet recipe did not clear the G1 gate on disjoint roots (769187/819193, 769211/819223). All four founders scored 100% with expected signs. The live k=1 child missed the 90% validation floor in both blocks (88.93%, 89.42%), while k=7 passed in both (90.77%, 91.51%). Hard controls were 94.46% and 100%; shuffle controls ranged from 97.79% to 99.51%. Paired live-v-shuffle spectral effects were +.3534 and +.4411; corresponding embedding-ablation effects were +8.607 and +9.317 nats. At G1 replay is identical to live. Exact roster, hashes and packet provenance audited for all 18 weights; there was no final test scoring. The matched dose rescue therefore did not establish robustness, and the direction of the failing mode differs from the worst case in the previous split-decay pilot. Do not promote this recipe to G10 or treat p127 as a successful point for lineage scaling. The frozen three-seed p251 arithmetic-only calibration launched next, independently of the mode experiment.

### Mod-251 arithmetic readiness at 6k, and a matched 12k check

The 6k budget missed the arithmetic-only validation gate: 1821/3163, 3163/3163 and 1657/3163, mean 70.0%; preserve all nine snapshots. The two low roots were still improving at the endpoint, so a longer horizon is worth one controlled comparison. Before launch, lock the same three model/split pairs, width 96, 512 sample batch and validation gate. Start all three roots from scratch in a distinct output directory and stretch the same fractional cosine schedule to 12k (this changes update count and the absolute schedule, not update count in isolation). Preserve weights at 3k/6k/12k. If the longer recipe passes, validate it on fresh roots or use an independent intervention lead-in; otherwise record the arithmetic endpoint as below gate, do not run lineages or score the final test, and evaluate scaling under a separately named baseline.

### Mod-251 at 12k and matched-budget p499 baseline

The longer-horizon endpoint scores were 1916/3163, 3162/3163 and 1920/3163 (60.58%, 99.97%, 60.70%; mean 73.75%). Gains on the weak roots were 3.00 and 8.31 percentage points, well short of the 90% gate. Keep all 18 weights from both budgets; hashed every snapshot and checked six endpoint hashes against the original run records. Mark p251 below gate for this recipe family, not a failed 10-generation lineage measurement. Preserve headroom to test the arithmetic baseline at p499 with the original matched 6k recipe and three independent locked roots (835313/885317, 835327/885331, 835337/885341). This measures fixed-budget performance, not a fit of compute-to-grokking from failed endpoints. Keep the same validation gate and snapshot budget; no final test and no lineage launch unless arithmetic readiness is met.

### Mod-499 at 6k; p997 fixed-budget endpoint

The committed executable (902d080) fixed seed pairs 849931/875141, 849973/875183, 849991/875207 before launch, not the seed pairs mistakenly written in the preceding prose. The discrepancy came from a broad string replacement in generating the script; retain and label the actual three-root development baseline, not formal confirmation. Split RNG seeds repeat those of p251, but each modulus has a different pair universe; do not treat the sweep as six independent estimates of seed variability. Executed mod-499 endpoints were 218/12475, 291/12475 and 419/12475 (1.75%, 2.33%, 3.36%). Hash all nine saved weights and verify all three endpoints against the original records. 6k arithmetic gate fails; no lineage run. Complete the fixed-dose upper endpoint at p997, with three explicitly verified root/split pairs (845401/895409, 845417/895421, 845423/895441), identical training settings, validation only, and no promotions if the same gate fails. These observations define a measured fixed-budget performance curve with failed readiness gates, not a power law for training to competence.

### Fixed-budget upper endpoint and next stage

At p997 all three 6k models remained at chance: 36/49750, 36/49750, 29/49750, against uniform expectation 49.9 correct. Validation CE 6.905–6.907 is near log(997). All nine snapshots hashed, endpoints checked against original records, no test evaluation. End this fixed-budget recipe at p997 with a failed arithmetic gate; there is no large-modulus inheritance result. Record and summarize the fixed-budget comparison separately from E1 inheritance. Advance to E2's previously planned p31 short-budget development calibration on a disjoint root, without changing or reinterpreting E1 gates.

### Prespecified bridge for the fixed-budget arithmetic curve

Use validation-only p31 and p61 arithmetic runs with no founder or packets, 6000 steps, identical width, regularization, cosine tail, 80% split and 512 draws with replacement at every update (at p31 the number of draws exceeds the number of training pairs; disable the legacy full-batch fallback explicitly). Lock the six root/split pairs in calibrate_transformer_bridge.py before fitting; run in the next slot after E2 budget calibration. The result can compare accuracy at equal updates and number of sample draws, not equal FLOPs (output dimension and validation counts change). Keep the prior p31/p61 inheritance and all historical runs unchanged and out of the arithmetic curve. Use individual points and seed dispersion, not a power-law claim.
