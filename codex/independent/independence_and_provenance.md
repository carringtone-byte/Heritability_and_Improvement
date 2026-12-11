# Independence and provenance

New standalone implementation inside RSI_Codex. Inputs were the supplied research specification, the two event screenshots, and public mathematical references. No previous experiment code, models, data, seeds or results were consulted. The seed namespace is "aiaf-brazil-2026/heritability/8b75de2e-v1". Each SHA-256 derivation is keyed by study, cohort, block and purpose. Matched branches intentionally share a block, split and per-generation initialization. Cohorts are disjoint.

## Implementation plan recorded before the pilot

1. Generate stratified unordered-pair partitions and a separate hashed test manifest. Define the paired model, deterministic handoff and independent evaluator.
2. Run the fixed pilot grid on two development blocks and inspect only train and validation. Time optimizer updates and record hardware, memory, and examples. Qualify founders by arithmetic, spectral separation, and hidden intervention specificity. Keep both development blocks and all trials.
3. Freeze each eligible study, including source hashes, Git revision, seed roster, planned arms, checksums and numeric compute budget. Close training artifacts before test evaluation.
4. Compute paired block contrasts, preserve undefined and failed cases, generate figures and draft a local submission tied to the strongest supportable evidence.

The split boundary is auditable role separation within a local workspace. Training takes an allowlisted train/validation view. Evaluation reads the test manifest and local checkpoint hashes after finalization. This is not adversarial filesystem security.

## Sources

- Protocol: ../CODEX_INDEPENDENT_ALIGNMENT_EXPERIMENTS.md, version 2.0.
- Nanda et al., [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217).
- Hinton, Vinyals and Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
- [AI Alignment Foundation event page](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) and supplied invitation screenshots.



## Related work checked for the confirmation report

- Doshi et al. separate memorization circuitry from generalization on corrupted algorithmic tasks. The present confirmation instead uses clean grouped data and an explicit common compositional prior, following the failed unstructured pilots. [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/105fdc31cc9eb927cc5a0110f4031287-Abstract-Conference.html)
- Cloud et al. study behavioral trait transmission through noisy or semantically unrelated data in language-model distillation. The arithmetic study directly supplies class probabilities, assigns the preferred frequency and tests internal causal contribution. [Nature, DOI 10.1038/s41586-026-10319-8](https://doi.org/10.1038/s41586-026-10319-8)
- Kirby, Cornish and Smith measure cumulative structure under iterated learning in laboratory transmission chains. The experimental unit here is likewise an independent transmission block, with matched initializations and fixed-founder controls specific to the model setting. [PNAS, DOI 10.1073/pnas.0707835105](https://doi.org/10.1073/pnas.0707835105)
