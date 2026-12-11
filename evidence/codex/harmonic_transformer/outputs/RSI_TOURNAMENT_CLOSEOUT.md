# The Codex end-to-end recursive experiment: development, stop and stored-solver check

Source: section 5 of ALIGNMENT_HERITABILITY_MASTER_REPORT.docx, cross-checked against the development and preregistration records. This source summary describes the stopped run, not a fresh experiment.

## Development checks

- Initial CUDA pilot exercised 6 handoffs and two fresh-recipient measures; the longer unroll exceeded host memory, and an intermediate test hit its timing cap. Short differentiable probes with detached outer rounds replaced them.
- Two-shard, wide, four-scale, capacity and short-runtime pilots exercised closure and resource accounting. The wide test used 8 blocks, 80 lineages and 1,680 scoring rows; the capacity pilot used 8 blocks, 48 lineages and 2,016 scoring rows. Both fresh-recipient intervals crossed zero in the 4× and 8× capacity pilots.
- A balanced 48-hour local variant was designated exploratory before training because it did not run the fully crossed design.

## Stop and analytical cutoff

- 3,840 lineages, 26,880 saved generation checkpoints and 42,240 verified training files.
- Planned: 1,290,240 original tournament rows. Completed full blocks: 76, yielding 255,360 rows, all harmonic 1× (48 blocks) or harmonic 2× (28 blocks). Four incomplete 2× blocks supplied 3,689 preserved rows excluded from inference.
- The original evaluation did not close. There is no complete sealed contrast for the strong recursive-improvement criteria.

## Read-only checkpoint audits

- At 4× and 8×, 1,200 original checkpoint loads produced 3,600 newly keyed diagnostic cases without fitting successors. G6 arithmetic accuracy ranged from 2.78% to 3.07%, compared with 3.12% uniform guessing across the audited test grid. The full-arm selected mode lost its founder advantage at every tested architecture/scale.
- Read-only 1× check: 2,880 saved original rows across four arms; the full arm moved from 2.63% accuracy at G0 to 2.69% at G6. The selective native deletion measure fell by 0.00327 nats (descriptive 95% paired interval −0.00524 to −0.00119). This is a separate measurement from the 4× and 8× audit.

## How to interpret this

The finite audits show that the stored solvers in the tested design were near chance. Completing training and checking stored weights do not replace completion of the matched sealed tournament. The independent structured Fourier experiment is a separate design that supplies six computational routes and tests what is learned about their selection.
