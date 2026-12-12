# Reproduction validation

Verified on Windows with CPython 3.10.11, PyTorch 2.6.0+cu124 and matching versions of all 33 pinned non-Torch dependencies. Historical checkpoint scoring and the smoke fixtures ran on CPU. GitHub Actions runs the pinned CPU suite on Windows and Ubuntu.

## Scientific replay from original weights

The source archives were verified before copying. No original file or stored held-out score was modified. Replay computed new predictions and interventions in isolated run directories; it did not just reformat the original tables.

| Experiment | Audited checkpoints | Recomputed records | Comparison |
|---|---:|---:|---|
| Mod-31 sentence decoder G0ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“G10 | 410 | 820 (two wording groups) | Numerically exact match across 12 metrics |
| Mod-31 numeric Transformer G0ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“G10 | 790 | 410 held-out endpoints | Numerically exact match across 12 metrics |
| Mod-31 decoder phase intervention | 60 | 120 repair rows and 40 persistence rows (validation) | 0 differences; G12 wrong-rule accuracy 97.5% |

Separately, the archive verifier matched 1,355 checkpoint hashes across the sentence, numeric, dose-duration and packet-timing runs. A matching manifest with missing weights was rejected. Neither test certifies a new training replicate.

## Fresh full-budget development run

The shorter sentence pilot was retrained from random initialization on the RTX 2060: one disjoint development root, both modes, G0 through G2, 3,300 steps each (six audited checkpoints, approximately two minutes of active fitting). Both G2 models reached 98.6% accuracy on the untrained wording in validation. Lexical phase interventions redirected 98.6% and 100% of answers as predicted, and both passed the strong validation certificate. No held-out score was created. This is a retraining check, not a new G10 result.

## CPU portability of the Dot smoke tests

Ubuntu produced roundoff differences between otherwise matched float32 batch lanes: up to 2.38e-7 in logits and 5.96e-8 in parameters after six Adam steps. The live smoke tests still require bitwise-identical initialization, then compare computed logits within 1e-6 and trained parameters within 2e-7 (absolute). The separate comparison against PyTorch Adam is unchanged. The imported test files are preserved byte-for-byte under [evidence/dot/original_smoke](evidence/dot/original_smoke) and remain in the source hash ledger. No training code or research result changed.

## Clean checkout checks

- Detached from the originals using a self-contained Git bundle; all 1,035 imported files matched their recorded SHA-256.
- Regenerated the three headline comparisons without loading Python site packages.
- Codex independent: 22 passed; Codex harmonic: 25 passed. One inherited CUDA graph/eager regression excluded per track in the portable suite. Dot numeric: 6 passed; Dot Transformer: 7 passed.
- The clean-clone experiment runner trained and audited 18 sentence and 46 numeric fixture checkpoint paths, then produced 18 and 26 fixture scores respectively. Both runners rejected scoring before audit and rejected a second score.
- Two runs of the G10 figure and source CSV were byte-identical in the same environment.
- No full G0ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“G10 retraining or paper-scale sweep was performed for this repository pass.
