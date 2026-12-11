# Fourier determinacy through ten recursive handoffs

The six-block run trained two founders per block and executed ten handoffs
in each of four arms. It saved 528 generation checkpoints and scored
28,512 held-out block-by-task rows across six unseen moduli, three
arithmetic operations, and three reliability regimes.

The teacher and updater are learned Transformers. Beginning at G1, the
paired lineages receive identical, founder-blind arithmetic feedback.
The updater adapts both the teacher and a successor updater, and the
teacher trains a fresh uniform student. The paired frozen-policy,
frozen-updater, and parent-blind arms isolate what happens when parts of
that inheritance are removed or held fixed. [Protocol](../studies/FOURIER_DETERMINACY_LINEAGE.md)

## Partially redundant held-out tasks

In this regime the preferred mode always receives the true operand phase.
Each alternative receives it with 25% probability. The intervention
changes only the selected channel.

| Arm and generation | Clean accuracy | Accuracy after preferred deletion | Follows preferred phase shift | Keeps original answer after alternative shift |
|---|---:|---:|---:|---:|
| Full, G0 | 95.34% | 13.48% | 92.23% | 93.86% |
| Full, G5 | 95.69% | 13.57% | 92.63% | 94.41% |
| Full, G10 | 96.28% | 13.57% | 93.45% | 95.40% |
| Frozen policy, G10 | 96.55% | 13.60% | 93.67% | 95.65% |
| Frozen updater, G10 | 96.28% | 13.57% | 93.45% | 95.40% |
| Parent blind, G10 | 24.92% | 14.97% | 6.88% | 14.29% |

At G10, preferred deletion cost 82.70 percentage points in the full arm.
The drop exceeded the parent-blind drop by 72.75 points, with a simultaneous
95% block-bootstrap interval of 65.70–79.80 points. Positive exact margins
covered 61 of 72 full-arm founder–modulus pairs at G0 and 62 of 72 at G10.
The G10 parent-blind arm had zero positive margins. The pilot supports
persistent dependence in most trained instances, with some founders and
fields still vulnerable to other phases. Frozen-updater performance was
nearly identical, so the study gives no evidence that updater adaptation
improved retention.

## Verification and archives

The verifier replayed 480 handoffs and checked 528 standardized teaching
traces. Full-arm policies changed in all 120 handoffs. Full-arm updaters
changed in 94 of 120. Each unchanged update remains in the trace. An
independent rerun reproduced the adapted components and fresh students
for 24 sampled handoffs.

The evaluated bundle is `tmp/rsi/fourier-determinacy-lineage-02/`. It
includes all checkpoints, the training closure, compute ledgers, raw
interventions, and G0–G10 summaries. The first development bundle,
`tmp/rsi/fourier-determinacy-lineage-01/`, retains its archived source and
the training checkpoints for the earlier implementation whose scoring
stopped before completion.
