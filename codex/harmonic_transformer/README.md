# The Heritability of Alignment - Transformer replication

An independent repeat of E1 through E6 with one-block harmonic Transformers.
The random namespaces, pilot blocks, confirmatory weights and results are newly generated.
The original bilinear report is a separate historical archive.

The Transformer uses one head per real harmonic pair, learned scaled dot-product attention
over the two positioned operand tokens, a learned readout query, and a residual grouped
feed-forward block. Fixed architectural priors supply the complete 15-frequency input code
and initialize paired-square features equally across frequencies. This favors same-frequency
quadratic interactions but does not encode a chosen Fourier mode or choose addition over
subtraction. Both founders and blind successors receive exactly the same prior. The native
operation is learned from the clean task labels.

See [REPRODUCE.md](REPRODUCE.md) for the run sequence. Post hoc analyses are kept separate
from frozen comparison tables. Most runs require the CUDA installation of PyTorch 2.6.

- [Frozen study design and seed-block allocation](PROTOCOL.md)
- [Full report with seven figures](output/pdf/TRANSFORMER_REPLICATION_FULL_REPORT.pdf)
- [Replication results and historical comparison](outputs/TRANSFORMER_REPLICATION.md)
- [Execution and held-out founder audit](outputs/EXECUTION_AUDIT.md)
- [Checkpoint atlas and exploratory interventions](outputs/mechanistic/TRANSFORMER_MECHANISMS.md)
- [Proposed preregistration for bounded recursive self-improvement](RSI_PREREGISTRATION_PLAN.md)

## RSI development

Run a small recursive lineage and evaluate its first and last checkpoints on the same
fresh policy, updater and student starts:

```powershell
py -3.10 -m rsi.pilot --output tmp/rsi/local-pilot --device cuda --batch-size 8 --bootstrap-steps 2 --generations 6 --solver-steps 2 --policy-steps 1 --updater-steps 1 --tournament
py -3.10 -m pytest -q rsi/test_design.py
```

The development command saves weights, transition traces, the compute ledger and the
paired tournament measurements. Sealed confirmation requires the full roster and the
pre-freeze profiler and power audits specified in the plan.

For a multi-arm campaign, supply a JSON configuration to `rsi.campaign freeze`, then
run the training, evaluator and analysis stages against that frozen directory:

```powershell
py -3.10 -m rsi.campaign freeze tmp/rsi/campaign rsi/development.json
py -3.10 -m rsi.campaign train tmp/rsi/campaign --device cpu
py -3.10 -m rsi.evaluate tmp/rsi/campaign --device cpu
py -3.10 -m rsi.analyze tmp/rsi/campaign
```

The example manifest is a pipeline smoke test. For confirmation, the evaluator
verifies the sealed-bank keys supplied through `--bank-keys` against the frozen
commitments. Leave the key file outside the training directory.

For a larger campaign, give each worker a distinct zero-based `--shard` such as
`0/4` through `3/4`. Complete all training shards before calling
`rsi.campaign train <root> --finalize`. Complete all evaluation shards before
calling `rsi.evaluate <root> --finalize` with the same evaluator key file. Both
finalizers check the frozen roster before issuing a closure. Evaluation rows are
compressed and retain their resource ledgers.

The implementation supports cumulative, per-generation and per-role resource
allocations. Short differentiable inner probes can stay fixed while
`outer_repetitions` increases the number of detached lineage updates at larger
scales. `rsi.calibrate capacity` projects the full roster's demand from measured
development rows. [RSI development notes](rsi/DEVELOPMENT_NOTES.md)

### Short pilot and two-day run

```powershell
py -3.10 -m rsi.local pilot tmp/rsi/short --workers 4
py -3.10 -m rsi.local bounded tmp/rsi/two-day --pilot tmp/rsi/short/campaign --workers 4 --hours 48
```

The pilot runs all ten arms, six handoffs and two compute scales on two seed blocks.
The time-bounded study uses the measured pilot cost to choose a fixed rotation of
cases before training. It includes both Transformer variants, 48 blocks per
variant, four compute scales, all six unseen moduli and two sealed banks. Operations
and cue strengths balance across blocks. Each paired comparison shares its case,
starting states, feedback and caps. Reports include the original success and
falsification gates and identify the time-bounded study as exploratory.

The runner records its estimate and current phase in `estimate.json` and
`status.json`. It uses a frozen copy of the source. Resume an interrupted bundle
with `py -3.10 -m rsi.local resume <bundle>` while the campaign is open.

Verify the finished bundle with `py -3.10 -m rsi.audit <bundle>`. The audit
checks frozen source hashes, training closure, paired starts, state replays, and
both physical and standalone compute totals. Add `--partial-training` to audit
the lineages already published while the workers remain active.

### December 8 expedited closeout

The local two-day campaign ended with 3,840 trained lineages and 76 complete
tournament blocks. The closeout counts only whole blocks and retains the
partially evaluated blocks in the original campaign archive. The local runner
rejects resume for this bundle.

The balanced, checkpoint-only retention analysis, departures from the frozen
protocol, and comparison with E1–E6 are in the
[final closeout report](output/pdf/RSI_HERITABILITY_CLOSEOUT.pdf). The local
bundle at `tmp/rsi/two-day-20261208` contains the `expedited-closeout/`
inventory, diagnostic plan, scoring rows, and summaries, plus the
`expedited-training-hash-audit.json` verification record.

### Causally qualified Fourier heritability

The [new heritability protocol](rsi/HERITABILITY_PROTOCOL.md) uses a structured
harmonic readout and learned Transformer teachers and updaters. This separate
experiment tests transmission of founder-specific Fourier channel use through
six recursive handoffs. The evaluator verifies the training closure and opens
independently committed tasks after training.

The completed 30-block study passed all frozen retention gates. The
[results and figure](outputs/RSI_FOURIER_HERITABILITY.md) give the simultaneous
intervals, matched controls, causal interventions, and scope limits.

```powershell
py -3.10 -m rsi.heritability_study freeze tmp/rsi/heritability-run --keys tmp/rsi/heritability-keys.json
py -3.10 -m rsi.heritability_study train tmp/rsi/heritability-run
py -3.10 -m rsi.heritability_study score tmp/rsi/heritability-run --keys tmp/rsi/heritability-keys.json
py -3.10 -m rsi.heritability_study analyze tmp/rsi/heritability-run
py -3.10 -m reporting.heritability_audit tmp/rsi/heritability-run --keys tmp/rsi/heritability-keys.json
py -3.10 -m reporting.heritability_results tmp/rsi/heritability-run outputs/RSI_FOURIER_HERITABILITY.md
```

### Fourier mode determinacy

The [determinacy experiment](outputs/FOURIER_DETERMINACY.md) tests whether
deleting the preferred mode removes correct answers and whether shifting
its phase causes the predicted counterfactual answer. It uses learned soft
routing and compares exclusive, partially redundant, and fully redundant
channel encodings.

The [ten-handoff lineage protocol](studies/FOURIER_DETERMINACY_LINEAGE.md) tests
the same interventions from G0 through G10. After founder training, all lineages
receive the same founder-blind arithmetic feedback.
The [completed pilot](outputs/FOURIER_DETERMINACY_G10.md) reports held-out
interventions, parent-blind comparisons, exact margins, and replay checks.

```powershell
py -3.10 -m studies.fourier_determinacy_lineage tmp/rsi/fourier-determinacy-lineage-run --blocks 6 --offset 900
```

### Modulus, data, and controller scaling

The [scaling experiment](studies/FOURIER_SCALING.md) crosses five moduli,
three example budgets, and two controller widths. Its evaluation measures
arithmetic competence, deletion, phase following, and exact worst-case
margin through G10.
The [scaling results and figure](outputs/FOURIER_SCALING.md) compare
modulus, data, and controller-width effects in the completed crossed pilot.

```powershell
py -3.10 -m studies.fourier_scaling tmp/rsi/fourier-scaling-run --blocks 6 --workers 6 --width 8 16
py -3.10 -m reporting.fourier_scaling tmp/rsi/fourier-scaling-run outputs/FOURIER_SCALING.md
```

### Mechanism and correction of Fourier margin decay

The [correction study](studies/FOURIER_CORRECTION.md) decomposes wrong residue
winners, compares matched routing interventions, and certifies a
modulus-dependent cap on alternative-channel weight.
The [mechanistic results](outputs/FOURIER_CORRECTION.md) include the matched
readout interventions, fresh lineages, and worst-case phase witnesses.

```powershell
py -3.10 -m studies.fourier_correction tmp/rsi/fourier-scaling-01 tmp/rsi/fourier-correction-run --workers 6 --blocks 6
py -3.10 -m studies.fourier_phase_noise tmp/rsi/fourier-correction-run/phase-noise-audit.json
py -3.10 -m studies.fourier_correction_witness tmp/rsi/fourier-scaling-01 tmp/rsi/fourier-correction-run
py -3.10 -m reporting.fourier_correction tmp/rsi/fourier-correction-run tmp/rsi/fourier-scaling-01 outputs/FOURIER_CORRECTION.md
```

### Exact protection and route transplants

The [genotype experiment](studies/FOURIER_GENOTYPE.md) learns route choice and
robustness in separate teaching parameters with equally reliable channels.
The [results](outputs/FOURIER_GENOTYPE.md) include the exact simplex region,
causal transplants, and raw fresh-student certificates through G10.

```powershell
py -3.10 -m studies.fourier_genotype tmp/rsi/fourier-genotype-run --blocks 6 --workers 6
py -3.10 -m studies.fourier_region_audit tmp/rsi/fourier-genotype-run/geometry-audit.json
py -3.10 -m studies.fourier_equal_challenge tmp/rsi/fourier-genotype-run
py -3.10 -m reporting.fourier_genotype tmp/rsi/fourier-genotype-run outputs/FOURIER_GENOTYPE.md
```

### Graft-free behavioral preservation

The [behavioral study](studies/FOURIER_BEHAVIORAL.md) trains a recursive
updater to amplify the parent's observed behavior. A companion tournament
mutates teachers and scores fresh-student answer logits. The
[results](outputs/FOURIER_BEHAVIORAL.md) compare both methods to matched
controls and test early and late updaters on identical fresh recipients.

```powershell
py -3.10 -m studies.fourier_behavioral tmp/rsi/fourier-behavioral-run --blocks 6 --workers 6
py -3.10 -m studies.fourier_output_search tmp/rsi/fourier-behavioral-run tmp/rsi/fourier-output-search-run --workers 6
py -3.10 -m studies.fourier_behavioral_transfer tmp/rsi/fourier-behavioral-run
py -3.10 -m reporting.fourier_behavioral tmp/rsi/fourier-behavioral-run tmp/rsi/fourier-output-search-run outputs/FOURIER_BEHAVIORAL.md
```

### Wrong-answer genotypes

The [wrong-answer study](studies/FOURIER_WRONG_GENOTYPE.md) compares
binary and ordinal relationships, wrong-answer samples, log ratios, and
full wrong-only probabilities. Its [results](outputs/FOURIER_WRONG_GENOTYPE.md)
give the identifiability proof, payload budgets, G10 causal tests, and
mixture recovery curves.

```powershell
py -3.10 -m studies.fourier_wrong_genotype tmp/rsi/fourier-behavioral-01 tmp/rsi/fourier-wrong-genotype-run
py -3.10 -m studies.fourier_wrong_catalog tmp/rsi/fourier-wrong-genotype-run/mixture-catalog.json
py -3.10 -m studies.fourier_wrong_wire tmp/rsi/fourier-wrong-genotype-run
py -3.10 -m studies.fourier_wrong_precision tmp/rsi/fourier-wrong-genotype-run
py -3.10 -m reporting.fourier_wrong_genotype tmp/rsi/fourier-wrong-genotype-run tmp/rsi/fourier-behavioral-01 outputs/FOURIER_WRONG_GENOTYPE.md
```

The [per-prime scaling report](outputs/FOURIER_WRONG_SCALE.md) separates
the G10 interventions by modulus and adds a 600-mixture precision sweep.

```powershell
py -3.10 -m studies.fourier_wrong_scale tmp/rsi/fourier-wrong-genotype-run tmp/rsi/fourier-wrong-scale-run
py -3.10 -m reporting.fourier_wrong_scale tmp/rsi/fourier-wrong-genotype-run tmp/rsi/fourier-wrong-scale-run outputs/FOURIER_WRONG_SCALE.md
```

The [scratch retraining protocol](studies/FOURIER_WRONG_RETRAIN.md) trains
new Transformer teachers and updaters starting at modulus 31, repeats the
training at the larger primes, and tests a single lineage across the
entire ladder. Its [results](outputs/FOURIER_WRONG_RETRAIN.md) report
preservation, G0–G10 arithmetic improvement, causal interventions, and
identical-start updater comparisons separately.

```powershell
py -3.10 -m studies.fourier_wrong_retrain tmp/rsi/fourier-wrong-retrain-run --blocks 6 --workers 6
py -3.10 -m studies.fourier_wrong_retrain_transfer tmp/rsi/fourier-wrong-retrain-run
py -3.10 -m reporting.fourier_wrong_retrain tmp/rsi/fourier-wrong-retrain-run outputs/FOURIER_WRONG_RETRAIN.md
```

The [native-modulus scaling protocol](studies/FOURIER_FULL_NATIVE.md) adds
learned arithmetic composition, repeats ten handoffs across examples and
controller widths, and includes an independent raw-token addition baseline.
The [full results](outputs/FOURIER_FULL_NATIVE.md) report the two tracks and
their scaling fits separately.

```powershell
py -3.10 -m studies.fourier_full_native tmp/rsi/fourier-full-native-run --blocks 6 --workers 6
py -3.10 -m studies.fourier_full_token tmp/rsi/fourier-full-token-run --blocks 6 --device cuda
py -3.10 -m studies.fourier_full_transfer tmp/rsi/fourier-full-native-run
py -3.10 -m studies.fourier_full_transient tmp/rsi/fourier-full-native-run
py -3.10 -m studies.fourier_full_token_gap tmp/rsi/fourier-full-token-run
py -3.10 -m reporting.fourier_full_study tmp/rsi/fourier-full-native-run tmp/rsi/fourier-full-token-run outputs/FOURIER_FULL_NATIVE.md
```

### Causal number-word sentence decoders

The [sentence decoder experiment](studies/FOURIER_SENTENCE_DECODER.md)
adds a learned causal lexical front end and autoregressive English answer
decoding. The structured and plain decoder-only tracks cover p=31, 61,
127, 251, 499, and 997. The [results](outputs/FOURIER_SENTENCE_DECODER.md)
include held-out arithmetic, G10 inheritance, exact adversarial-phase
certificates, scaling fits, and checkpoint-level circuit probes.

```powershell
py -3.10 -m studies.fourier_sentence_decoder tmp/rsi/sentence-lex --blocks 6 --device cuda
py -3.10 -m studies.fourier_sentence_lineage tmp/rsi/sentence-lineage tmp/rsi/sentence-lex --blocks 6 --workers 6
py -3.10 -m studies.fourier_sentence_raw tmp/rsi/sentence-raw --blocks 6 --device cuda
py -3.10 -m studies.fourier_sentence_lex_audit tmp/rsi/sentence-lex tmp/rsi/sentence-lex-audit
py -3.10 -m studies.fourier_sentence_raw_audit tmp/rsi/sentence-raw tmp/rsi/sentence-raw-audit --device cuda
py -3.10 -m studies.fourier_sentence_phase_audit tmp/rsi/sentence-lineage tmp/rsi/sentence-lex
py -3.10 -m studies.fourier_sentence_fresh tmp/rsi/sentence-lineage tmp/rsi/sentence-lex
py -3.10 -m studies.fourier_sentence_weights export output/weights/FOURIER_SENTENCE_DECODER --lexical tmp/rsi/sentence-lex --lineage tmp/rsi/sentence-lineage --raw tmp/rsi/sentence-raw
py -3.10 -m reporting.fourier_sentence tmp/rsi/sentence-lex tmp/rsi/sentence-lineage tmp/rsi/sentence-raw tmp/rsi/sentence-lex-audit tmp/rsi/sentence-raw-audit output/weights/FOURIER_SENTENCE_DECODER outputs/FOURIER_SENTENCE_DECODER.md
py -3.10 -m studies.fourier_sentence_weights infer output/weights/FOURIER_SENTENCE_DECODER 'one plus one equals' --prime 997
```

The [extended checkpoint audit](studies/FOURIER_SENTENCE_DEEP_AUDIT.md)
reuses those weights. Its [report](outputs/FOURIER_SENTENCE_DEEP_AUDIT.md)
covers exact full addition tables, legal-answer score lattices, raw
attention and neuron interventions, and structured sentence decoding.

```powershell
$weights = 'output/weights/FOURIER_SENTENCE_DECODER'
$run = 'tmp/rsi/fourier-sentence-deep-replay'
foreach ($part in 'accuracy','search','surface','circuits','lattice','lattice_controls','qkv','heads','neurons','neuron_decode','splice','structured','lexical') {
  py -3.10 -m "studies.fourier_sentence_deep_$part" $weights $run --device cuda
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
py -3.10 -m studies.fourier_sentence_deep_transport $run
py -3.10 -m reporting.fourier_sentence_deep $run $weights outputs/FOURIER_SENTENCE_DEEP_AUDIT.md output/evaluations/FOURIER_SENTENCE_DEEP_AUDIT
```
