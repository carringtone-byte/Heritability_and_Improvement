# Snapshot validation

Verified on Windows with Python 3.10 and PyTorch 2.6.0+cu124. The decoder smoke used CPU.

- Source ledger: 1,035 byte-level SHA-256 matches.
- Archived table reproduction: sentence transport G10 95.30%, 8/10 strong; numeric early-live G10 98.71%, 0/10 joint; shifted G12 97.5% wrong rule, 2.3% native true, 95.7% phase-corrected true.
- Codex independent: 22 passed; one CUDA graph/eager regression excluded by the portable command.
- Codex harmonic Transformer: 25 passed; one CUDA graph/eager regression excluded by the same command.
- Dot numeric: 6 passed. Dot Transformer: 7 passed.
- Decoder: 18 temporary checkpoints trained, audited and scored.
- No full historical retraining, raw-weight replay, or publication was done.
