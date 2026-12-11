# Frozen Transformer replication

The six-study portfolio, data stratification, task definitions, arm rules and inferential
endpoints are reused as an experimental protocol. Fresh seed names are derived under
`aiaf-brazil-2026/heritability-transformer/ba61f394-v1`. No trained historical weights,
data partitions, or confirmatory seeds are used in fits. The historical curve is a
descriptive comparison evaluated after the independent runs.

The candidate model is a real one-block Transformer with learned dot-product attention
and a residual grouped feed-forward layer. The common orbit supplies fifteen uniformly
scaled harmonic pairs and the feed-forward initialization supplies both signs of
quadratic interactions, equally for each group. This is a narrower architectural
question than replication in an unrestricted Transformer. During training the model
receives operand tokens and clean labels plus the assigned packet or founder objective.
Controls use the same prior and update budgets.

Each of the six independent validation pilots has two blocks, three frozen profiles,
and 28 fits including the G1 R/H/N assignments. The candidate criterion is unchanged
from the original experiment: at least 90% held-out validation accuracy in all three
founders, at most a 0.05 mode-specific founder accuracy gap, at least 0.20 signed
spectral selectivity, and at least 0.02 nats target-specific loss over both alternate and
calibrated random ablations. The freeze selects the fewest updates among eligible
profiles. Confirmation plans record the exact source, configuration and split hashes.

## Study endpoints and budget

| Study | Primary endpoint | Blocks | Fits |
|---|---|---:|---:|
| E1 | G10 recent-parent versus hard, shuffled and no teacher; G1 secondary | 8 | 584 |
| E2 | G10 equal-update adaptive versus fixed and parent-blind, including founder anchors | 6 | 678 |
| E3 | G1 and G10 packet example-count and precision contrasts | 6 | 1,158 |
| E4 | Reciprocal G5 swap versus unswapped, with original founder sign | 6 | 450 |
| E5 | G10 adaptive temperature, fixed temperature, and explicit enforcement | 6 | 558 |
| E6 | G10 soft subtraction bridge versus hard, shuffled or no bridge | 6 | 486 |

The confirmation schedules contain 38 blocks and 418 distinct initialization seeds. The
pilots use 12 additional blocks and 24 additional initialization seeds. Each block has its
own split and handoff seeds. Arms and founder-mode streams within each block share the
same split and the same initialization seed at a given generation. This pairing controls
for initialization and data variation when comparing arms. The block is the independent
replicate for all reported intervals and tests.

The primary spectral statistic is the sum of the two founder-signed spectra per block.
Other endpoint differences average the mode streams per block. Spectral and causal practical
levels are 0.10 and 0.02 nats respectively, with a 0.02 accuracy noninferiority margin for E5.
Six or eight independent blocks constrain exact p-value resolution. Bootstrap intervals
and all study-wise Holm-corrected sign flips are reported without pooling populations.

The per-study freeze template mentions the generic G10 lineage endpoint. E4's locked
analysis and swaps evaluate at G5 and E3 reports both preregistered generations.

The separate checkpoint atlas, attention controls, codec replays and phase-frame hybrids
are protocol-adjacent exploratory analyses. They operate on closed runs and do not affect
qualification, the shape of any confirmation roster, or the frozen contrast family.
