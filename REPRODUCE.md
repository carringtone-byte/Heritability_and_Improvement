# Reproduction guide

## Choose the level of reproduction

1. **Integrity only:** run python reproduce.py verify from the Git root. This checks the captured byte-level provenance; Git is configured not to normalize line endings in scientific files.
2. **Tabular reproduction:** run python reproduce.py results to recompute the two G10 endpoint comparisons and the G12 phase-repair table from archived metrics alone.
3. **Executable smoke:** run python reproduce.py smoke. This generates tiny, new fixtures and checks the pipeline. It does not rerun a scientific benchmark.
4. **Historical rerun or checkpoint replay:** use a separate working copy per experiment. Regenerate sealed files with the original frozen source and seed plans when doing a clean rerun. For exact replay of older weights, use the corresponding original archive or a verified copy. Do not synthesize or silently substitute missing weights.

5. **Fresh comparison figure:** run `python reproduce.py figures` in the CPU environment. The output uses original per-lineage tables, no trained weights. The CSV includes all four arms of each experiment, sample sizes, exact point estimates and 95% percentile intervals. Bootstrap draws resample the five independent roots, keeping the two modes within each root together (all 5^5 ordered resamples). These are descriptive intervals for each arm, not intervals for a difference between studies. The numeric joint and sentence strong certificates are defined separately and should not be treated as interchangeable.

## Train and evaluate the experiments

These commands are for new measurements, not rebuilding figures from existing tables. A Git checkout suffices: modular data and split orbits are generated from the frozen seeds. No private dataset or original weight archive is needed for a full retrain. Use the CUDA environment for realistic runtimes, and keep `.local/runs` outside version control.

```sh
# Full sentence G0-G10: all 5 roots, 2 modes, 4 arms and 3,300 steps per fit.
python reproduce_experiment.py sentence train --device cuda --out .local/runs/sentence
python reproduce_experiment.py sentence audit --out .local/runs/sentence
python reproduce_experiment.py sentence score --out .local/runs/sentence

# Full numeric packet G0-G10: the frozen 5 roots, modes, four arms and timing.
python reproduce_experiment.py numeric train --device cuda --out .local/runs/numeric
python reproduce_experiment.py numeric audit --out .local/runs/numeric
python reproduce_experiment.py numeric score --out .local/runs/numeric

# Validation-only phase counterfactuals from the audited new sentence run.
python reproduce_phase.py train --source .local/runs/sentence --out .local/runs/phase
```

The sentence run saves 410 checkpoints; the numeric run saves 790 paths including shared-prefix fits. Score can run only after audit, and cannot overwrite held-out scores. A training interruption can resume only with the same run directory and matching source, runtime and protocol. Outputs record source commit, code digest and Python/PyTorch/device details, plus an audit ledger, raw held-out records and a per-metric comparison against the original results. The numeric run also regenerates paired summaries. New training is expected to vary with hardware and libraries. The phase command trains the matched G10 branches and their G11/G12 descendants, then repeats the causal interventions on validation data. It can fail inherited checks if the new parent models do not preserve the target mode; do not silently substitute another parent.

For a shorter scientific-budget check (not the full scientific claim):

```sh
python reproduce_experiment.py sentence pilot --device cuda --out .local/runs/sentence-dev
```

This fits six fresh models on the original disjoint development root at 3,300 steps each, follows both modes through G2, and audits the checkpoint ancestry. Metrics come from validation in each checkpoint's history; the command does not open held-out data. Use `python reproduce.py smoke` for much cheaper CPU plumbing tests rather than as evidence for a scientific claim.

### Recompute evaluations from the actual archived models

These commands do **new inference**, not just reading tables. They verify source checkpoint hashes, write only to a separate output, and compare the actual per-lineage causal metrics and control outcomes. They require the external source weights. Scratch storage is approximately 100 MB for sentence, 1.2 GB for numeric, and tens of MB for phase. Do not use an output under the archive directory.

```sh
python reproduce_experiment.py sentence replay --archive "/path/to/p31_sentence_decoder_v4" --out .local/replay/sentence
python reproduce_experiment.py numeric replay --archive "/path/to/p31_packet_g10" --out .local/replay/numeric
python reproduce_phase.py replay --source "/path/to/transformer_full_interp/decoder" --out .local/replay/phase
```

The first two replay the frozen native audits and rerun the scorer on a fresh copy; categorical gates and count-based proportions must agree, continuous Fourier/phase metrics may differ by up to 0.0003. The sentence replay uses CPU; only scratch device metadata is adapted, not model bytes. The phase replay reads only validation and recomputes both wrong-rule persistence (40 rows) and the native, inverse and reverse repair controls (120 rows). A mismatch is reported as a nonzero exit, not overwritten or averaged away.

The rest of the research program is indexed by track in [README.md](README.md). The original Codex commands for pilot â†’ qualification â†’ freeze â†’ confirmatory train â†’ sealed score are linked below; the new top-level runners do not claim to rerun those or the full scaling ladder. Preserve checkpoints and source hashes on separate storage if distributing the historical replays.

### Claim-to-evidence map

| Claim | Inputs under `evidence/dot/transformers/` | What the command checks |
|---|---|---|
| Sentence transport at G10: 95.30% and 8/10 strong | `p31_sentence_decoder_v4/per_lineage.csv` | Held-out operand pairs under unseen wording; five roots with two modes |
| Numeric early live at G10: 98.71% and 0/10 joint | `p31_packet_g10/per_lineage.csv` | Held-out numeric pairs; five roots with two modes |
| Shifted G12: 97.5% wrong rule; true accuracy 2.3% native, 95.7% inverse rotation, 0% reverse control | `transformer_full_interp/decoder/phase_lineage/results.json` and `transformer_full_interp/decoder/decoder_phase_repair.csv` | Validation-only phase intervention, not the original held-out test |

`results` rebuilds these numbers and checks the published rounding. Run this command on a Git clone, not inside either source repository. `verify` uses the Git index to check what is tracked.

### Verify weights from a separate archive

Pass the original run folder (the one containing `manifest.json` and root directories):

```sh
python reproduce.py checkpoints --run p31_sentence_decoder_v4 --archive "/path/to/p31_sentence_decoder_v4"
```

| Supported run ID | Checkpoint count |
|---|---:|
| `p31_sentence_decoder_v4` | 410 |
| `p31_packet_g10` | 790 |
| `p31_dose_duration` | 85 |
| `p31_packet_timing` | 70 |

This checks the manifest and every listed file against the archived SHA-256 values without loading pickle or PyTorch files. It fails on missing or changed files. The weights are not bundled or downloaded. Other historical studies may need their original archived directories and commits.

### Platform notes

The portable path uses `requirements-cpu.txt` and `constraints-cpu.txt`. For a historical CUDA fit, use a separate environment and install the [platform-appropriate PyTorch 2.6.0 wheel](https://pytorch.org/get-started/previous-versions/#v260) before `python -m pip install -r requirements.txt`. Compare reported metrics and uncertainty rather than expecting byte-identical retraining across devices. Use a short checkout path on Windows. Do not run the experiment scripts with `python -O`: their audit and single-score guards use assertions.

## Codex tracks

Run commands from the appropriate track directory, not the combined repository root; both tracks define modules named src and evaluation. Their [independent instructions](codex/independent/REPRODUCE.md) and [harmonic Transformer instructions](codex/harmonic_transformer/REPRODUCE.md) describe qualification, separate evaluation, and closure. Archived manifests and outputs were moved to evidence/codex to avoid colliding with new single-write paths. They refer to historical source commits and checksums; do not inject historical manifests into a new training run. A precise historical rerun may need the original commit(s) from the preserved repositories. The inherited CUDA graph/eager regression tolerance case is not included in the portable smoke and is documented in the harmonic track.

## Dot tracks

Use the original cwd convention for Python scripts so relative import and evidence paths resolve. The bilinear and updater work are documented in [Dot protocols](dot/PROTOCOL.md) and [rsi3](dot/rsi3/README.md). The [Transformer ladder](dot/transformers/TRANSFORMER_REPLICATION_PLAN.md), [packet timing](dot/transformers/TRANSFORMER_P31_PACKET_TIMING_PROTOCOL.md), [G10 packet](dot/transformers/TRANSFORMER_P31_PACKET_G10_PROTOCOL.md) and [sentence decoder](dot/transformers/TRANSFORMER_P31_SENTENCE_PROTOCOL.md) define the experiments. Historical PowerShell files are preserved as provenance and may contain machine-specific Python paths or old session assumptions. Use the selected environment's Python directly for a new replay; some legacy report or analysis scripts expect full run directories, not the selected evidence here.

### Results and model checkpoints

Check evidence/dot and evidence/codex for retained tables, plots and provenance. The omissions ledger catalogs some larger intermediate files; these and uncatalogued raw checkpoints remain in the source trees. Before an exact replay check the original experiment's per-file SHA-256; do not treat new weights as the old model even if accuracy is close. Original guides sometimes refer to their archived result folders or desktop paths. Those links are historical pointers, not dependencies downloaded by this repo.
