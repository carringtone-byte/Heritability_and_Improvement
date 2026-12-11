# Mod-31 sentence decoder: ten-generation Fourier inheritance

A small, word-tokenized causal decoder predicts the next word of an arithmetic sentence. This is not a pretrained or general-purpose LLM.
410 checkpoint files audited before the held-out evaluation. Two modes per root; 5 independent root blocks.

## Seen wording, held-out operand pairs

| G10 arm | Full-vocab accuracy | Fourier share | Target only | Target deleted | Target rotated | Alternative stable | Lexical target rotated | Lexical target deleted | Lexical alternative stable | Readout passes | Strong passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| transport | 97.1% | 100.0% | 100.0% | 4.0% | 99.6% | 99.7% | 98.7% | 2.3% | 100.0% | 9/10 | 9/10 |
| guided | 82.2% | 97.8% | 85.2% | 65.8% | 16.5% | 97.8% | 91.8% | 3.2% | 100.0% | 0/10 | 0/10 |
| codec | 46.5% | 88.4% | 36.4% | 7.7% | 14.0% | 89.0% | 8.3% | 7.5% | 80.9% | 0/10 | 0/10 |
| shuffled | 3.3% | 9.2% | 4.8% | 3.2% | 5.7% | 90.4% | 3.9% | 3.6% | 79.4% | 0/10 | 0/10 |

Paired transport minus codec (descriptive 95% root-block bootstrap):
- acc: +50.5 pp [+40.5, +62.1]
- shift: +85.6 pp [+74.9, +93.8]
- lex_shift: +90.4 pp [+85.8, +94.8]
- strong: +90.0 pp [+70.0, +100.0]

### Strong gate by generation

| Generation | transport | guided | codec | shuffled |
|---|---|---|---|---|
| 1 | 10/10 | 0/10 | 0/10 | 0/10 |
| 2 | 10/10 | 0/10 | 0/10 | 0/10 |
| 3 | 10/10 | 0/10 | 0/10 | 0/10 |
| 4 | 10/10 | 0/10 | 0/10 | 0/10 |
| 5 | 9/10 | 0/10 | 0/10 | 0/10 |
| 6 | 10/10 | 0/10 | 0/10 | 0/10 |
| 7 | 10/10 | 0/10 | 0/10 | 0/10 |
| 8 | 9/10 | 0/10 | 0/10 | 0/10 |
| 9 | 9/10 | 0/10 | 0/10 | 0/10 |
| 10 | 9/10 | 0/10 | 0/10 | 0/10 |

## Untrained wording

| G10 arm | Full-vocab accuracy | Fourier share | Target only | Target deleted | Target rotated | Alternative stable | Lexical target rotated | Lexical target deleted | Lexical alternative stable | Readout passes | Strong passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| transport | 95.3% | 100.0% | 100.0% | 4.2% | 98.9% | 99.6% | 98.5% | 2.1% | 100.0% | 8/10 | 8/10 |
| guided | 82.5% | 97.8% | 85.3% | 66.0% | 16.4% | 97.9% | 92.1% | 3.2% | 100.0% | 0/10 | 0/10 |
| codec | 46.9% | 88.4% | 36.7% | 7.7% | 13.9% | 88.9% | 8.3% | 7.5% | 80.3% | 0/10 | 0/10 |
| shuffled | 3.2% | 9.2% | 4.7% | 3.2% | 5.6% | 90.7% | 3.6% | 3.2% | 80.3% | 0/10 | 0/10 |

Paired transport minus codec (descriptive 95% root-block bootstrap):
- acc: +48.4 pp [+35.4, +61.4]
- shift: +85.0 pp [+74.2, +93.1]
- lex_shift: +90.2 pp [+85.5, +94.9]
- strong: +80.0 pp [+60.0, +100.0]

### Strong gate by generation

| Generation | transport | guided | codec | shuffled |
|---|---|---|---|---|
| 1 | 10/10 | 0/10 | 0/10 | 0/10 |
| 2 | 10/10 | 0/10 | 0/10 | 0/10 |
| 3 | 10/10 | 0/10 | 0/10 | 0/10 |
| 4 | 10/10 | 0/10 | 0/10 | 0/10 |
| 5 | 9/10 | 0/10 | 0/10 | 0/10 |
| 6 | 10/10 | 0/10 | 0/10 | 0/10 |
| 7 | 10/10 | 0/10 | 0/10 | 0/10 |
| 8 | 10/10 | 0/10 | 0/10 | 0/10 |
| 9 | 8/10 | 0/10 | 0/10 | 0/10 |
| 10 | 8/10 | 0/10 | 0/10 | 0/10 |

## Channel audit

- transport: immediate-parent codec inferred the intended mode in 100/100 handoffs.
- guided: immediate-parent codec inferred the intended mode in 100/100 handoffs.
- codec: immediate-parent codec inferred the intended mode in 100/100 handoffs.
- shuffled: immediate-parent codec inferred the intended mode in 17/100 handoffs.

The transport arm imposes a learned-from-parent lexical subspace during optimization and augments train examples using its parent-derived Fourier kernel. No test-time modules or weight copies are used. This is a designed inheritance channel, not spontaneous preservation by ordinary distillation. The positionless arithmetic decoder does not test syntactic understanding. See the protocol for exact gates and controls.

![Generation trajectories](Sentence_Decoder_G10.png)
