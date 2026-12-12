# RSI Combined

Reproducibility snapshot for the modular-addition heritability study. The Codex and Dot experiments use related questions but different setups and controls. They remain separate under one Git root; similarly named experiments and models are not interchangeable.

## Experiment atlas

The atlas follows two independent lines of work, Jancsi and GPT-6.2 Sol (medium reasoning), asking whether a fresh model can inherit *how* its predecessor solves modular addition, not just which answer it gives. It traces the early pilots, multigeneration and scaling experiments, and tests that intervene on the models' internal computations. Hover or tap a node to see the positive and negative results beside it; select the node to open its source reports.

[![Experiment atlas preview: two research branches from a shared question](docs/assets/overview.svg)](docs/index.html)

**Open the interactive atlas:** open [docs/index.html](docs/index.html) in a browser from your local clone. The GitHub README shows a static preview. To host the interactive version, see the [GitHub Pages setup](docs/README.md#make-it-the-github-pages-landing-page).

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

`all` combines integrity, archived metrics, and the portable smoke suite. The smoke suite trains and audits fresh sentence and numeric fixtures (18 and 46 checkpoint paths) in temporary storage. It does not rerun a historical benchmark or open a historical test split. `figures` writes a new G10 comparison PNG and its underlying CSV to `.local/reproduced/`.

[REPRODUCE.md](REPRODUCE.md) gives the replay commands and distinguishes new training from historical checkpoint verification. [VALIDATION.md](VALIDATION.md) records what actually ran. A Windows/Linux [GitHub Actions workflow](.github/workflows/reproducibility.yml) is included for when the repository is hosted.

## Read or replay

- **Results:** [Transformer program master report](evidence/dot/transformers/transformer_program_master/Transformer_Program_Master_Report.md), [Codex experimental report](evidence/codex/CODEX_INDEPENDENT_ALIGNMENT_EXPERIMENTS.md), [Dot base report](dot/report/Fourier_Inheritance_Complete_Research_Report.md).
- **Experiment commands:** [REPRODUCE.md](REPRODUCE.md) distinguishes a clean rerun from replaying old checkpoints.
- **Archived evidence:** [evidence](evidence) contains selected protocols, manifests, tables and figures. It is deliberately separate from the paths written by research runners. A result recorded there is not a result produced by this repo's smoke tests.
- **Provenance:** [SOURCE_REVISIONS.json](SOURCE_REVISIONS.json) records original component commit IDs when they exist. [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv) records each imported file, its source path relative to the original common parent, SHA-256, size and role. The snapshot includes relevant current working-tree files, not just files in prior commits.
- **Omitted files:** no original weights, environments, experimental logs, ZIPs, PDFs or sealed directories were brought across. [OMITTED_EVIDENCE.csv](OMITTED_EVIDENCE.csv) explicitly lists larger evidence candidates not included after size curation; it is not an exhaustive inventory of excluded run files. Use the retained originals for an old-weight replay. Original files are unchanged.

This is one local repository, not a publication. No remote or redistribution license is assumed. Review the original projects' sharing and authorship requirements before pushing to a public remote.
