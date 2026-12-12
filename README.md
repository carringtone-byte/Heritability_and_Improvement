# RSI Combined

This is a reproducibility snapshot for the modular addition heritability study conducted as a part of a hackathon "Alignment which survives self improvement" organised by the AI Alignment Foundation (https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) . Experiments are conducted using two research streams in Codex and Dots. These Codex and Dot experiments use related questions but different setups and controls. They thus remain separate under one Git root thus similarly named experiments and models are not strictly interchangeable.

## Experiment atlas

The experiment atlas is a summary of 85 experiments carried out over these two independent lines of work, the dot Agent ("Jancsi") and GPT-6.2 Sol (medium reasoning), asking whether a fresh model can inherit *how* its predecessor solves modular addition, in addition to the answer it gives. It traces the early pilots, multigeneration and scaling experiments, and tests that intervene on the models' internal computations. Hover or tap a node to see the positive and negative results beside it; select the node to open its source reports.

[![Experiment atlas preview: two research branches from a shared question](docs/assets/overview.svg)](docs/index.html)

**Open the interactive atlas:** open [docs/index.html](docs/index.html) in a browser from your local clone. The GitHub README here shows a static preview. To host the interactive version, see the [GitHub Pages setup](docs/README.md#make-it-the-github-pages-landing-page).

## Research tracks

| Track | Directory | Use |
|---|---|---|
| Codex independent | [codex/independent](codex/independent) | Independent bilinear and earlier qualification/confirmation ladder |
| Codex harmonic Transformer | [codex/harmonic_transformer](codex/harmonic_transformer) | Fixed harmonic input features; sealed studies and causal follow-ups |
| Dot numeric | [dot](dot) and [dot/rsi3](dot/rsi3) | Unguided numeric, Fourier-packet, scaling, blend, parity/order, and updater studies |
| Dot Transformer | [dot/transformers](dot/transformers) | Learned-input numeric Transformer and written-sum decoder |

## Quick start

**To rerun model training and causal tests, start with [the experiment runbook](REPRODUCE.md#train-and-evaluate-the-experiments).** From a fresh Git clone, verify the source snapshot and rebuild three headline results with Python alone:

```sh
python reproduce.py verify
python reproduce.py results
```

For the full quick check, use CPython 3.10 x86-64 (Windows or Linux). Set up a clean CPU environment:

```sh
python -m venv .venv
# Activate: .venv\Scripts\Activate.ps1 (PowerShell) or source .venv/bin/activate (Linux)
python -m pip install -r requirements-cpu.txt
python -m pip check
python reproduce.py all
python reproduce.py figures
```


[REPRODUCE.md](REPRODUCE.md) gives you the replay commands and distinguishes new training from historical checkpoint verification. [VALIDATION.md](VALIDATION.md) records what actually ran. A Windows/Linux [GitHub Actions workflow](.github/workflows/reproducibility.yml) is included for when the repository is hosted.

## Read or replay

- **Results:** [Transformer program master report](evidence/dot/transformers/transformer_program_master/Transformer_Program_Master_Report.md), [Codex experimental report](evidence/codex/CODEX_INDEPENDENT_ALIGNMENT_EXPERIMENTS.md), [Dot base report](dot/report/Fourier_Inheritance_Complete_Research_Report.md).
- **Experiment commands:** [REPRODUCE.md](REPRODUCE.md) distinguishes a clean rerun from replaying old checkpoints.
- **Archived evidence:** [evidence](evidence) contains selected protocols, manifests, tables and figures. It is deliberately separate from the paths written by research runners. 
- **Provenance:** [SOURCE_REVISIONS.json](SOURCE_REVISIONS.json) records original component commit IDs when they exist. [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv) records each imported file, its source path relative to the original common parent, SHA-256, size and role. The snapshot includes relevant current working-tree files, not just files in prior commits.
- **Omitted files from this commit:** no original weights, environments, experimental logs, ZIPs, PDFs or sealed directories were brought across. [OMITTED_EVIDENCE.csv](OMITTED_EVIDENCE.csv) is a list of larger evidence candidates not included after size curation. Use the retained originals for an old-weight replay. Original files are unchanged. Please contact carringtone using carringtone@haki.africa for original model weights.

