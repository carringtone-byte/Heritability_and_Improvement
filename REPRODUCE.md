# Reproduction guide

## Choose the level of reproduction

1. **Integrity only:** run python reproduce.py verify from the Git root. This checks the captured byte-level provenance; Git is configured not to normalize line endings in scientific files.
2. **Tabular reproduction:** run python reproduce.py results to recompute the two G10 endpoint comparisons and the G12 phase-repair table from archived metrics alone.
3. **Executable smoke:** run python reproduce.py smoke. This generates tiny, new fixtures and checks the pipeline. It does not rerun a scientific benchmark.
4. **Historical rerun or checkpoint replay:** use a separate working copy per experiment. Regenerate sealed files with the original frozen source and seed plans when doing a clean rerun. For exact replay of older weights, use the corresponding original archive or a verified copy. Do not synthesize or silently substitute missing weights.

5. **Fresh comparison figure:** run `python reproduce.py figures` in the CPU environment. The output uses original per-lineage tables, no trained weights. The CSV includes all four arms of each experiment, sample sizes, exact point estimates and 95% percentile intervals. Bootstrap draws resample the five independent roots, keeping the two modes within each root together (all 5^5 ordered resamples). These are descriptive intervals for each arm, not intervals for a difference between studies. The numeric joint and sentence strong certificates are defined separately and should not be treated as interchangeable.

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

### Sentence decoder

From dot/transformers in a fresh CUDA-capable working copy, the full experiment is:

~~~text
python transformer_p31_sentence_decoder.py train
python transformer_p31_sentence_decoder.py audit
python transformer_p31_sentence_decoder.py score
python report_transformer_p31_sentence_decoder.py
~~~

This runs the frozen mod-31 G0–G10 experiment, not a large-modulus sweep. Audit must pass before the one-time score; the old score file must not be overwritten. The first three commands accept --smoke for the CPU fixture; reproduce.py handles that fixture safely in temporary storage.

### Results and model checkpoints

Check evidence/dot and evidence/codex for retained tables, plots and provenance. The omissions ledger catalogs some larger intermediate files; these and uncatalogued raw checkpoints remain in the source trees. Before an exact replay check the original experiment's per-file SHA-256; do not treat new weights as the old model even if accuracy is close. Original guides sometimes refer to their archived result folders or desktop paths. Those links are historical pointers, not dependencies downloaded by this repo.
