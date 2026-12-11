# RSI Combined

Reproducibility snapshot for the modular-addition heritability study. The Codex and Dot experiments use related questions but different setups and controls. They remain separate under one Git root; similarly named experiments and models are not interchangeable.

| Track | Directory | Use |
|---|---|---|
| Codex independent | [codex/independent](codex/independent) | Independent bilinear and earlier qualification/confirmation ladder |
| Codex harmonic Transformer | [codex/harmonic_transformer](codex/harmonic_transformer) | Fixed harmonic input features; sealed studies and causal follow-ups |
| Dot numeric | [dot](dot) and [dot/rsi3](dot/rsi3) | Unguided numeric, Fourier-packet, scaling, blend, parity/order, and updater studies |
| Dot Transformer | [dot/transformers](dot/transformers) | Learned-input numeric Transformer and written-sum decoder |

## Quick start

The verified environment is Python 3.10 with PyTorch 2.6.0. Install a CPU or CUDA PyTorch wheel first, then the other pinned dependencies. A CPU wheel is enough for the quick checks below. CUDA was used for the historical long fits. See the [PyTorch 2.6 installation matrix](https://pytorch.org/get-started/previous-versions/#v260) for platform-specific wheels.

~~~text
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py results
python reproduce.py smoke
~~~

If you do not yet have PyTorch, one CPU example for Windows or Linux is:
~~~text
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
~~~

The results command recomputes three headline comparisons from archived metric tables, without model weights. The smoke command is a plumbing check, not a new scientific result. It runs the two Codex test suites in separate processes, Dot unit checks and a fresh 18-checkpoint decoder train → audit → score in a temporary directory. It does not open a historical sealed split or require downloaded weights.

## Read or replay

- **Results:** [Transformer program master report](evidence/dot/transformers/transformer_program_master/Transformer_Program_Master_Report.md), [Codex experimental report](evidence/codex/CODEX_INDEPENDENT_ALIGNMENT_EXPERIMENTS.md), [Dot base report](dot/report/Fourier_Inheritance_Complete_Research_Report.md).
- **Experiment commands:** [REPRODUCE.md](REPRODUCE.md) distinguishes a clean rerun from replaying old checkpoints.
- **Archived evidence:** [evidence](evidence) contains selected protocols, manifests, tables and figures. It is deliberately separate from the paths written by research runners. A result recorded there is not a result produced by this repo's smoke tests.
- **Provenance:** [SOURCE_REVISIONS.json](SOURCE_REVISIONS.json) records original component commit IDs when they exist. [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv) records each imported file, its source path relative to the original common parent, SHA-256, size and role. The snapshot includes relevant current working-tree files, not just files in prior commits.
- **Omitted files:** no original weights, environments, experimental logs, ZIPs, PDFs or sealed directories were brought across. [OMITTED_EVIDENCE.csv](OMITTED_EVIDENCE.csv) explicitly lists larger evidence candidates not included after size curation; it is not an exhaustive inventory of excluded run files. Use the retained originals for an old-weight replay. Original files are unchanged.

This is one local repository, not a publication. No remote or redistribution license is assumed. Review the original projects' sharing and authorship requirements before pushing to a public remote.
