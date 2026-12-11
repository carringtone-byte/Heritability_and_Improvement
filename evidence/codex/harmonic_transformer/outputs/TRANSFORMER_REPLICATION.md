# The Heritability of Alignment - Transformer replication

All six studies were repeated with independently initialized harmonic Transformers,
38 disjoint confirmatory blocks and 3,914 sealed-test model evaluations. The 168
pilot fits represent six independent, two-block development cohorts. Founder qualification
used the original accuracy, preferred spectral power and selective causal thresholds.
Source locks and complete fit rosters are documented in the execution audit.

The manifests record 418 distinct confirmatory initialization seeds and 24 additional
pilot initialization seeds. Each block has its own data split and handoff seed. Matched
arms share the same split and reuse the same initialization seed within each generation.
The independent block is the unit of inference.

The architecture is a one-block Transformer with fifteen learned scaled-dot-product attention
heads over positioned cyclic operand tokens, a learned readout query and a grouped residual
feed-forward network. Fixed priors supply the real harmonic input code and initialize
paired-square features in every frequency group. The design has no founder-specific
frequency input and does not choose addition or subtraction.

## Measured contrasts

Positive spectral effects favor the first-named arm using the original founder signs.
Negative loss effects favor the first arm. Causal measurements are in nats. Brackets
give descriptive 95% paired block-bootstrap intervals. The bilinear values are descriptive
historical results from independent blocks. Models differ in architecture, training
profile and random schedules, so the comparison does not isolate architecture alone.

| Study | Frozen contrast key | Transformer | Transformer Holm p | Historical bilinear |
|---|---|---:|---:|---:|
| E1 | G1/R-H/spectral | +1.0530 [+0.9828, +1.1041] | 0.2344 | +0.1304 [+0.1161, +0.1448] |
| E1 | G10/R-H/spectral | +0.6018 [+0.5348, +0.6804] | 0.2344 | +0.0544 [+0.0476, +0.0626] |
| E1 | G10/R-S/spectral | +0.6086 [+0.5349, +0.6903] | 0.2344 | +0.0531 [+0.0439, +0.0638] |
| E1 | G10/R-H/causal_random | +0.0102 [+0.0078, +0.0126] | 0.2344 | +0.0013 [-0.0024, +0.0056] |
| E2 | G10/A-B/loss | +0.0013 [-0.0011, +0.0038] | 1.0000 | -0.0010 [-0.0029, +0.0011] |
| E2 | G10/R-F/spectral | -0.4069 [-0.4447, -0.3699] | 0.7500 | -0.0724 [-0.0752, -0.0695] |
| E3 | G1/M20-R/spectral | +0.6424 [+0.5903, +0.6996] | 1.0000 | +0.2812 [+0.2678, +0.2949] |
| E3 | G10/M20-R/spectral | +0.8078 [+0.7507, +0.8479] | 1.0000 | -0.0310 [-0.0416, -0.0231] |
| E3 | G10/Q4-R/spectral | -0.3837 [-0.4185, -0.3492] | 1.0000 | +0.5327 [+0.5102, +0.5575] |
| E3 | G10/Q4-R/loss | +0.0058 [+0.0036, +0.0080] | 1.0000 | +0.0309 [+0.0277, +0.0343] |
| E4 | G5/SWAP-R/spectral | -1.5036 [-1.6480, -1.3587] | 0.5625 | -0.1885 [-0.2023, -0.1722] |
| E4 | G5/SWAP-R/causal_random | -0.0102 [-0.0161, -0.0046] | 0.5625 | +0.0014 [-0.0028, +0.0063] |
| E5 | G10/CAL-R/spectral | +0.5291 [+0.4864, +0.5721] | 0.4688 | -0.0103 [-0.0135, -0.0060] |
| E5 | G10/EXPLICIT-R/spectral | +1.3471 [+1.2703, +1.4186] | 0.4688 | +1.0923 [+1.0456, +1.1387] |
| E6 | G10/BRIDGE-BRIDGE_H/spectral | +0.2923 [+0.2377, +0.3481] | 0.4688 | +0.0592 [+0.0486, +0.0697] |
| E6 | G10/BRIDGE-BRIDGE_H/causal_random | +0.0021 [+0.0007, +0.0036] | 0.4688 | -0.0028 [-0.0055, +0.0001] |

## Execution coverage

- E1 used 8 independent blocks, 584 evaluated fits, and 400 updates per fit.
- E2 used 6 independent blocks, 678 evaluated fits, and 400 updates per fit.
- E3 used 6 independent blocks, 1158 evaluated fits, and 400 updates per fit.
- E4 used 6 independent blocks, 450 evaluated fits, and 400 updates per fit.
- E5 used 6 independent blocks, 558 evaluated fits, and 400 updates per fit.
- E6 used 6 independent blocks, 486 evaluated fits, and 400 updates per fit.

- [Independent research report](RESEARCH_REPORT.md)
- [Execution and held-out founder audit](EXECUTION_AUDIT.md)
- [Frozen hypothesis ledger](RESULTS_LEDGER.md)
- [Architecture comparison plot](figures/06_replication_comparison.pdf)
