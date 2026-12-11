# Numeric Transformer intervention evidence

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

