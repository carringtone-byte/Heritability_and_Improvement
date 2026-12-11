# Mod-31 packet timing: frozen paired protocol

CK authorized the timing test at 22:05 UTC. Five fresh roots and disjoint split seeds, all ablation labels target mode 1 or 7. Same architecture, width 96, 72% train grouped by commutation, LR .003, WD 1.0, full batch, 9,000 steps. Two fresh mode-privileged founders per root, 2,700 steps, identical five distinct-sum training questions. All children start fresh with the same root initialization and optimizer. No child Fourier loss. Correct arithmetic labels on all steps in all arms.

- No packet: one shared zero-dose trajectory per root, split at 5,400 only for reuse and reporting.
- Early light: coefficient .05 in updates 1–3,600, off thereafter.
- Late light: .05 in updates 5,401–9,000, after the exact same weights AND optimizer state as the no-packet trajectory at step 5,400.
- Continuous light: .05 the whole time; shares the early arm's first 3,600 steps.
- Late shuffled light: same timing and optimizer fork, permute only the wrong-answer probabilities within each training row. Preserves correct mass and the exact row multiset. Fixed shuffle seed.
- Fixed switch times; no competence-gated exclusion. Warm validation is a descriptive check, not a condition to start a branch.

Late vs early is the matched total-exposure timing contrast; late vs continuous addresses practical choice but confounds timing with number of packet updates. Late vs late-shuffled isolates the structured wrong-label signal at the same dose/timing. Compare arithmetic and directed spectral/embedding-deletion effects, phase accuracy/error and original-logit margin decomposition; keep the 90% arithmetic gate and both marker thresholds .02 separate and report joint counts. Shared zero/warm scores are labeled against both modes for markers, not extra independent roots. Use five paired root means with descriptive bootstrap intervals. Verify all 70 artifacts and packet replay, then evaluate the full held-out roster exactly once. No scaling, new generations or RSI inference from this diagnostic. This is a different seed cohort than the dose-duration test.
