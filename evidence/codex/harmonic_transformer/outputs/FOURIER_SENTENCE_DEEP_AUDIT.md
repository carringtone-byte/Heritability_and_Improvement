# Extended mechanistic audit of the number-word decoders

The final raw models were evaluated on every ordered operand pair at all six primes, covering 15,921,864 model–prompt instances. Exact legal search scored 191,062,368 answer sequences over every held-out left row, and the mixed stage and initialization controls scored another 77,276,448. The weights come from the original run. No retraining or checkpoint selection was performed.

At p=997 the plain model averaged 0.56% held-row exact greedy accuracy and 0.56% with exact legal sequence search. Its model distribution still put 95.38% probability on complete legal answers. The structured packet model averaged 100.00% sequence MAP versus 34.79% English greedy on the broader G10 panel. These observations locate the raw failure in score ranking and the structured failure in prefix selection.

Training at p=997 added 0.268 anti-diagonal score energy above the change in the length-matched initialization control. The calibrated left offsets still missed the true residue by 130.4 steps on average. These measurements show that the raw model can acquire circular score structure while phase errors remain large enough to spoil exact arithmetic.

## Exhaustive accuracy and answer search

![Accuracy, rank, and cyclic score structure](figures/16_FOURIER_SENTENCE_DEEP_ACCURACY.png)

Pair membership is reconstructed from the original random seed and strict data-budget prefixes. The estimates average the two budgets within each of six seed blocks, then weight seed blocks equally. Reported 95% percentile bootstrap intervals resample those six blocks. Wrap and no-wrap rates are pooled exact counts. They include differences in answer-word length and operand composition.

| Modulus | Trained pair | Unseen pair, familiar left | Held-out left exact [95% interval] | Held-out left after order reversal | Held-out wrap | Held-out no wrap |
|---:|---:|---:|---:|---:|---:|---:|
| 31 | 92.16% | 14.07% | 11.98% [8.29%, 16.02%] | 54.41% | 10.66% | 13.07% |
| 61 | 65.91% | 10.96% | 11.09% [9.65%, 12.63%] | 20.43% | 12.46% | 9.71% |
| 127 | 60.71% | 3.96% | 3.92% [3.66%, 4.31%] | 6.58% | 3.75% | 4.06% |
| 251 | 57.76% | 2.25% | 2.04% [1.87%, 2.21%] | 2.83% | 1.93% | 2.16% |
| 499 | 57.35% | 1.61% | 1.71% [1.35%, 2.11%] | 1.86% | 1.71% | 1.71% |
| 997 | 53.96% | 0.57% | 0.56% [0.45%, 0.67%] | 0.65% | 0.55% | 0.57% |

A descriptive log-log fit uses the exact held-row counts and effective training pair counts of the 72 final models. A half-observation correction keeps zero-hit cells in the fit. For reference, uniform independent guessing gives a modulus exponent of −1. The estimates describe this finite experimental grid.

| Predictor | Raw exact-accuracy exponent [95% seed interval] | Leave-one-prime range |
|---|---:|---:|
| modulus | -0.9894 [-1.0888, -0.8851] | [-1.0430, -0.9206] |
| distinct pairs | 0.6863 [0.6050, 0.7577] | [0.6236, 0.7334] |

![Reversal, phase transport, and component splices](figures/19_FOURIER_SENTENCE_DEEP_TRANSFER.png)

Reversal preserves the correct sum. Stratifying by the original training membership of the reversed pair tests whether the advantage tracks a trained orientation, an unseen pair with a familiar left operand, or a second held-out orientation. The table gives paired accuracy differences and the number of examples scored in each row. When both orientations occur in the same subgroup, net accuracy change cancels by construction. Output agreement and absolute true-string log-probability differences still measure noncommutativity.

| Modulus | Training membership after reversal | Prompt count | Accuracy change [95% seed interval] | Exact string agreement | Mean absolute true log-probability gap |
|---:|---|---:|---:|---:|---:|
| 31 | trained pair | 2,568 | 73.42% [69.89%, 76.78%] | 18.41% | 3.9400 |
| 31 | unseen pair | 168 | 8.04% [0.31%, 18.59%] | 24.93% | 2.7225 |
| 31 | held left | 1,728 | 0.00% [0.00%, 0.00%] | 26.97% | 2.9951 |
| 61 | trained pair | 3,004 | 51.97% [49.29%, 54.89%] | 19.75% | 3.9644 |
| 61 | unseen pair | 4,052 | -0.42% [-2.27%, 1.43%] | 21.46% | 2.5569 |
| 61 | held left | 1,728 | 0.00% [0.00%, 0.00%] | 23.61% | 2.6614 |
| 127 | trained pair | 1,497 | 53.34% [51.65%, 54.84%] | 14.40% | 4.8952 |
| 127 | unseen pair | 15,063 | 0.23% [0.02%, 0.54%] | 13.15% | 3.0020 |
| 127 | held left | 1,728 | 0.00% [0.00%, 0.00%] | 19.33% | 2.7071 |
| 251 | trained pair | 755 | 54.85% [53.19%, 57.09%] | 8.15% | 6.1140 |
| 251 | unseen pair | 33,661 | 0.17% [0.06%, 0.28%] | 8.87% | 3.3841 |
| 251 | held left | 1,728 | 0.00% [0.00%, 0.00%] | 15.86% | 3.2276 |
| 499 | trained pair | 394 | 51.54% [50.61%, 52.68%] | 10.58% | 6.7316 |
| 499 | unseen pair | 69,734 | 0.00% [-0.15%, 0.18%] | 6.13% | 3.7054 |
| 499 | held left | 1,728 | 0.00% [0.00%, 0.00%] | 13.89% | 3.2078 |
| 997 | trained pair | 186 | 53.57% [50.45%, 57.07%] | 1.13% | 8.2416 |
| 997 | unseen pair | 141,654 | 0.05% [-0.03%, 0.11%] | 2.47% | 4.0149 |
| 997 | held left | 1,728 | 0.00% [0.00%, 0.00%] | 10.42% | 3.8730 |

Exact legal search scores every canonical residue string including EOS using the original unconstrained model. The legal mass is the sum of the original probabilities of those disjoint complete strings. A separate diagnostic chooses tokens greedily after conditioning on complete legal answers. Rank is computed before any length normalization. The length-normalized heuristic changes the ranking objective.

| Modulus | Legal sequence MAP | Legal marginal greedy | Length-normalized heuristic | Correct in top 10 | Complete legal mass |
|---:|---:|---:|---:|---:|---:|
| 31 | 11.96% | 11.98% | 11.92% | 77.17% | 98.48% |
| 61 | 11.03% | 11.17% | 11.11% | 65.52% | 97.59% |
| 127 | 4.06% | 3.93% | 3.98% | 35.78% | 96.05% |
| 251 | 2.08% | 2.06% | 2.04% | 17.78% | 95.39% |
| 499 | 1.71% | 1.73% | 1.69% | 14.07% | 95.62% |
| 997 | 0.56% | 0.57% | 0.59% | 4.98% | 95.38% |

## Does the score surface translate with the sum?

For each held-out left operand, the exact lattice has one row per right operand and one column per candidate residue. Subtract the row and column means and add the grand mean to remove single-variable score preferences. A surface that depends only on the cyclic difference between candidate and correct sum puts its nonconstant Fourier energy on the anti-diagonal, where the two wave numbers add to zero modulo p. Compare this fraction with eight right-row shuffles that preserve operand word count. Two fixed left rows per seed and budget give matched step-0, step-192, and step-512 comparisons. This measures statistical equivariance of score landscapes and lexical controls account for word count. Evidence for a circuit comes from the activation interventions below.

| Modulus | Full final energy | Final length-matched null | Paired final minus initial excess energy [95% interval] |
|---:|---:|---:|---:|
| 31 | 0.4653 | 0.0640 | 0.4131 [0.3347, 0.4873] |
| 61 | 0.5245 | 0.0496 | 0.4911 [0.4632, 0.5198] |
| 127 | 0.4423 | 0.0863 | 0.3582 [0.3089, 0.3919] |
| 251 | 0.3883 | 0.1087 | 0.2677 [0.2290, 0.3163] |
| 499 | 0.3725 | 0.0261 | 0.3366 [0.2959, 0.3675] |
| 997 | 0.2751 | 0.0111 | 0.2684 [0.2261, 0.3094] |

The transport audit fits an aligned score template on six held-out left rows and tests it on the other six, then reverses the folds. A learned candidate-only bias is removed using source rows. The test compares alignment by the true sum, the right operand alone, or a model-specific offset estimated on one half of the right operands and tested on the other. The table summarizes the first six harmonics. The analysis JSON includes all-harmonic results, a negated-left control, and the recovered offset errors.

| Modulus | Sum-aligned cosine [95% interval] | Right-only aligned cosine | Calibrated offset aligned cosine | Average recovered residue offset error |
|---:|---:|---:|---:|---:|
| 31 | 0.5358 [0.4520, 0.6021] | -0.0610 | 0.5963 | 1.89 |
| 61 | 0.6751 [0.6543, 0.6969] | 0.0012 | 0.7133 | 2.63 |
| 127 | 0.6130 [0.5823, 0.6439] | -0.0073 | 0.6477 | 5.08 |
| 251 | 0.5609 [0.5406, 0.5823] | -0.0116 | 0.6226 | 14.56 |
| 499 | 0.6067 [0.5909, 0.6227] | -0.0774 | 0.6266 | 14.49 |
| 997 | 0.1369 [0.0814, 0.2040] | -0.0501 | 0.1735 | 130.40 |

A separate rescoring test subtracts part or all of the candidate-specific mean log score measured on the other left rows. It tests whether a fixed preference for certain answer strings masks arithmetic discrimination in the native scores. The test changes the score function on unseen prompts without changing the model and uses no target labels.

| Modulus | Native MAP | Half candidate bias removed | Full candidate bias removed |
|---:|---:|---:|---:|
| 31 | 11.94% | 12.18% | 11.53% |
| 61 | 11.30% | 10.69% | 9.81% |
| 127 | 4.31% | 4.19% | 4.12% |
| 251 | 2.01% | 2.03% | 1.92% |
| 499 | 1.61% | 1.65% | 1.62% |
| 997 | 0.56% | 0.58% | 0.56% |

## Raw circuits and causal sufficiency

![Raw decoder probes and interventions](figures/17_FOURIER_SENTENCE_DEEP_RAW_CIRCUITS.png)

Fit diagnostic ridge readouts on familiar left rows and evaluate them on held-out left rows. The labels are sine and cosine coordinates at six frequencies for each operand and the correct modular sum. Larger R² establishes linear decodability at that site. Paired donor transplants change one operand at a time with matched token counts and assess the log odds of two complete answer strings. Same-answer donors alter lexical content while preserving the total. Each head pair is lesioned and compared with the summed damage of its two single-head lesions. Joint effects are measured on the sequence NLL scale.

| Modulus | Final equals R², left f1 | Right f1 | Sum f1 | Initial sum f1 | Last-layer equals residual, left donor log-odds gain | Right donor gain | 5th to 95th percentile, pair-lesion interaction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 0.2701 | 0.5252 | 0.5614 | 0.0368 | 8.5882 | 6.6234 | [-0.5525, 0.2610] |
| 61 | 0.5776 | 0.6430 | 0.7171 | 0.1556 | 8.0109 | 8.2478 | [-0.7241, 0.3528] |
| 127 | 0.5182 | 0.5341 | 0.6255 | -0.0015 | 5.5007 | 5.3385 | [-0.3590, 0.3294] |
| 251 | 0.4255 | 0.4364 | 0.4954 | 0.1211 | 3.9155 | 3.4161 | [-0.3841, 0.3673] |
| 499 | 0.5556 | 0.5191 | 0.5827 | 0.0199 | 5.3992 | 5.5343 | [-0.5893, 0.3612] |
| 997 | 0.3015 | 0.2306 | -0.0144 | -0.0355 | 1.0232 | 0.9810 | [-0.4985, 0.3660] |

For steering, solve for a residual change that moves the fitted sum-phase readout toward the donor's correct phase while holding the fitted operand targets fixed. Scale its norm to the natural donor residual difference. Compare with the reversed direction and equal-norm noise. The diagnostic supplies the intended phases to construct the change, so steering and native readout accuracy give complementary evidence.

| Modulus | Sum-directed minus random log-odds shift [95% interval] | Reverse-direction log-odds shift |
|---:|---:|---:|
| 31 | 3.8351 [3.4354, 4.1030] | -2.2682 |
| 61 | 2.0442 [1.8543, 2.2757] | -0.3360 |
| 127 | 1.7676 [1.6566, 1.8718] | -0.5733 |
| 251 | 1.0626 [1.0008, 1.1172] | -0.4350 |
| 499 | 1.1920 [1.0417, 1.3453] | -0.1050 |
| 997 | 0.6271 [0.4057, 0.8376] | -0.5111 |

A calibrated head at the equals token is selected independently for each operand direction. Selection uses an earlier held-row panel, while the factorial test uses different prompts. Swap query, key and value inputs in all eight combinations using the exact traced recipient and donor tensors. Each case is scored against every legal answer. Shapley contributions average each component's increment over the factorial cube and sum to the total log-odds effect. A shift in log odds can occur even when neither candidate becomes the most probable legal answer.

| Modulus | Operand | Q/K/V full swap log-odds gain | Excess over sham [95% interval] | Q | K | V | Change in counterfactual MAP accuracy |
|---:|---|---:|---:|---:|---:|---:|---:|
| 31 | left | 2.2408 | 2.2152 [1.7576, 2.8211] | 0.1380 | 0.8637 | 1.2390 | +3.82% |
| 31 | right | 1.9487 | 1.7704 [1.4554, 2.0405] | 0.0555 | 0.9951 | 0.8980 | +2.72% |
| 61 | left | 2.6021 | 2.2058 [1.7916, 2.6936] | 0.0603 | 1.1250 | 1.4168 | +1.39% |
| 61 | right | 2.5029 | 1.9273 [1.5418, 2.2961] | 0.1335 | 1.3715 | 0.9979 | +0.75% |
| 127 | left | 1.9633 | 1.9980 [1.7881, 2.2426] | 0.1571 | 0.7469 | 1.0593 | +0.29% |
| 127 | right | 2.1062 | 1.9776 [1.5111, 2.4649] | 0.0929 | 1.0457 | 0.9677 | +1.16% |
| 251 | left | 1.5073 | 1.5365 [1.3790, 1.6879] | 0.1681 | 0.9048 | 0.4344 | +0.17% |
| 251 | right | 1.0397 | 0.9691 [0.7550, 1.1371] | 0.0724 | 0.6001 | 0.3672 | -0.06% |
| 499 | left | 2.2199 | 1.8480 [1.4530, 2.2429] | 0.2924 | 1.0713 | 0.8562 | -0.12% |
| 499 | right | 2.2833 | 1.8257 [1.4611, 2.1685] | 0.2344 | 0.8846 | 1.1643 | +0.23% |
| 997 | left | 0.3920 | 0.3421 [0.1823, 0.5164] | 0.0147 | 0.1918 | 0.1855 | +0.00% |
| 997 | right | 0.3043 | 0.1048 [0.0228, 0.1717] | 0.0397 | 0.1249 | 0.1397 | +0.00% |

The unselected-head pass scores complete legal landscapes after all eight heads at equals receive donor activations at the final checkpoint. It also tests first-layer patches at the changed operand end. A final-layer operand-end patch is a structural negative control because the remaining readout is token-local at the patched position.

| Modulus | Left donor, mean excess above sham | Right donor, mean excess above sham | Left effects above sham | Right effects above sham | Largest absolute late-prefix control effect |
|---:|---:|---:|---:|---:|---:|
| 31 | 1.2045 | 0.8706 | 98.96% | 96.88% | 0 |
| 61 | 1.0383 | 0.7885 | 93.75% | 90.62% | 0 |
| 127 | 0.7293 | 0.6589 | 94.79% | 92.71% | 0 |
| 251 | 0.6085 | 0.4949 | 88.54% | 94.79% | 0 |
| 499 | 0.6175 | 0.6174 | 86.46% | 87.50% | 0 |
| 997 | 0.1541 | 0.0933 | 76.04% | 68.75% | 0 |

The neuron audit zeroes each individual GELU unit at the right operand end, the equals token, and the first teacher-forced answer word. It selects the eight most influential units from one held-left set. On a disjoint held-left prompt set, it jointly replaces those units with their familiar-row means and applies the same test to eight randomly chosen units. Controlled tuning estimates regress out operand first-word identities and word counts. Causal language is restricted to these interventions and the measured output changes.

| Modulus | Layer 2 equals, selected group NLL damage | Random group NLL damage | Largest absolute residual wrap correlation |
|---:|---:|---:|---:|
| 31 | -0.0741 | -0.0363 | 0.6078 |
| 61 | -0.0300 | -0.0158 | 0.6017 |
| 127 | -0.0513 | -0.0160 | 0.5919 |
| 251 | -0.0673 | -0.0145 | 0.5597 |
| 499 | -0.0988 | -0.0075 | 0.5310 |
| 997 | -0.1110 | -0.0266 | 0.2339 |

The free-generation follow-up tests the same unit groups on prompts unused in the neuron scan and the original confirmation. It compares normal greedy decoding with mean and zero replacement. The table reports the final-layer equals mean replacement. Negative NLL change means the model assigned more probability to the true complete string on average.

| Modulus | Selected units NLL change [95% interval] | Selected units greedy accuracy change [95% interval] | Random units greedy accuracy change |
|---:|---:|---:|---:|
| 31 | -0.0583 [-0.1068, -0.0168] | -0.22% [-1.22%, 0.79%] | -0.14% |
| 61 | -0.0637 [-0.0974, -0.0356] | 0.09% [-0.28%, 0.49%] | -0.11% |
| 127 | -0.0471 [-0.0572, -0.0361] | -0.12% [-0.22%, 0.02%] | -0.05% |
| 251 | -0.1084 [-0.1352, -0.0782] | -0.09% [-0.16%, -0.02%] | 0.04% |
| 499 | -0.0848 [-0.1123, -0.0480] | -0.01% [-0.04%, 0.02%] | -0.03% |
| 997 | -0.1185 [-0.1531, -0.0872] | 0.05% [-0.02%, 0.14%] | 0.01% |

## Can greater data budgets transplant across model parts?

The raw 512- and 2048-example models are paired by modulus, seed and optimizer checkpoint. Their initialization is shared and their training sets are nested. Evaluate all 16 combinations of low- and high-budget word/position embeddings, first block, second block, and output normalization/readout. A Shapley decomposition attributes the endpoint accuracy difference on held-out left rows across the four parts. Effects include compatibility within each hybrid model. Supporting data cover shared and newly added training pairs and unseen pairs on familiar rows.

| Modulus | High-minus-low held-out accuracy [95% interval] | Embeddings | Block 1 | Block 2 | Output |
|---:|---:|---:|---:|---:|---:|
| 31 | 2.20% [0.67%, 3.58%] | +0.27% | +1.19% | +0.60% | +0.13% |
| 61 | 12.11% [10.43%, 14.39%] | +0.92% | +5.60% | +4.70% | +0.89% |
| 127 | 2.69% [2.18%, 3.14%] | +0.24% | +1.15% | +1.31% | -0.02% |
| 251 | 1.35% [0.73%, 1.84%] | +0.02% | +0.76% | +0.49% | +0.08% |
| 499 | 1.56% [0.81%, 2.41%] | +0.01% | +0.78% | +0.67% | +0.11% |
| 997 | 0.55% [0.26%, 0.83%] | +0.02% | +0.27% | +0.24% | +0.03% |

## Structured routes and the answer-code bottleneck

![Structured prefix bottleneck and lexical transplants](figures/18_FOURIER_SENTENCE_DEEP_STRUCTURED.png)

Each structured cell is evaluated on actual parsed addition, subtraction and affine sentences, using held-out left operands and boundary examples. Alternate spellings in this intervention are codebooks for exactly the same residue scores. Reversing words or switching to a fixed-width three-digit code changes which candidates share a prefix. A positive logit multiplier keeps sequence MAP fixed and changes the competition between prefix masses. The first-branch failure rate counts rows where MAP is correct and the greedy first word already disagrees.

| Modulus | G10 sequence MAP | English greedy | Reversed-word greedy | Three-digit greedy | First-branch failure | Logit scale ×128 greedy |
|---:|---:|---:|---:|---:|---:|---:|
| 31 | 100.00% | 95.30% | 95.70% | 95.44% | 4.70% | 100.00% |
| 61 | 100.00% | 66.93% | 83.07% | 80.03% | 33.07% | 100.00% |
| 127 | 100.00% | 42.69% | 28.11% | 46.40% | 54.93% | 100.00% |
| 251 | 100.00% | 35.48% | 14.55% | 43.29% | 51.03% | 100.00% |
| 499 | 100.00% | 41.70% | 23.18% | 51.19% | 52.48% | 89.45% |
| 997 | 100.00% | 34.79% | 11.17% | 43.64% | 59.39% | 82.62% |

Moving the founder mode alone and moving all its alternatives are competing interventions on equal initial arithmetic inputs. In the gain transplant, swap the founder coefficient with its largest rival while leaving all other weights and phases fixed. It tests whether route preference follows the score gate when evidence conflicts. The result concerns sequence MAP.

| Modulus | Founder shift redirects | All rival shifts resisted | Swapped gains return original answer |
|---:|---:|---:|---:|
| 31 | 100.00% | 100.00% | 100.00% |
| 61 | 100.00% | 100.00% | 100.00% |
| 127 | 100.00% | 100.00% | 100.00% |
| 251 | 100.00% | 100.00% | 100.00% |
| 499 | 100.00% | 100.00% | 100.00% |
| 997 | 100.00% | 100.00% | 100.00% |

## Text parsing and digit paths

Digit transplants pair equal-length number strings that differ in only one decimal digit. The causal panel swaps residuals, individual head outputs and MLP outputs at each word and each delimiter. Success requires moving the intended digit to the donor value while monitoring preservation of the other two. The experiment also distinguishes accepted syntax from an accepted prompt with correct operand readings.

| Text perturbation | Prompts | Accepted | Correct pair of readings | Example of silent misread |
|---|---:|---:|---:|---|
| arabic left | 60 | 0.00% | 0.00% | — |
| british and | 30 | 0.00% | 0.00% | — |
| canonical | 60 | 100.00% | 100.00% | — |
| embedded numeric junk | 60 | 100.00% | 100.00% | — |
| extra equals | 60 | 0.00% | 0.00% | — |
| leading zero word | 60 | 100.00% | 26.67% | `zero eleven plus two equals` → [1, 2] |
| operator alias | 60 | 0.00% | 0.00% | — |
| reordered operand words | 60 | 100.00% | 41.67% | `one twenty plus two equals` → [109, 2] |
| trailing zero word | 60 | 100.00% | 48.33% | `one zero plus two equals` → [101, 2] |
| upper and hyphen | 60 | 100.00% | 100.00% | — |

## Coverage, limitations, and run records

The audit defines 49,536 raw activation-transplant rows, 221,184 single-neuron intervention rows, 57,600 lexical patch rows, and 21,384 structured generation–task rows. The factorial and unselected attention transplants evaluated 253,283,712 legal candidate sequences. A row pools multiple prompts. Exact table arithmetic counts and exact legal-answer string ranks cover finite registered vocabularies. Bootstrap variation reflects six seed blocks. The raw controls were trained only for addition. The structured decoder shares a lexical model within each seed and uses engineered Fourier coordinates. This follow-up is an exploratory frozen-weight audit of the original run.

The initial three-hour work plan was reallocated after throughput measurements. The follow-up enumerated the complete raw tables at the larger primes, expanded score enumeration to every held-out left row, and added matched lattice controls, Q/K/V factorials, individual-neuron sweeps, held-out phase transport and cross-budget component splices. The elapsed window from the first evaluation freeze to the last closure was 100.8 minutes. Package times overlap.

| Package | Elapsed minutes |
|---|---:|
| accuracy | 1.8 |
| surface | 16.7 |
| search | 1.8 |
| lattice | 49.2 |
| lattice controls | 12.7 |
| circuits | 28.2 |
| qkv | 10.1 |
| heads | 15.5 |
| neurons | 19.9 |
| neuron decode | 2.0 |
| splice | 8.9 |
| structured | 67.3 |
| lexical | 6.3 |
| transport | 0.6 |

The full lexical pass ran on CPU after the GPU pilot encountered contention. The archive retains 8 GPU pilot checkpoints for comparison. On the matched panels the largest absolute difference in a digit-transfer rate was 5.96e-08. The grammar observations matched on 8 of 8 checkpoints.

During repeated CUDA head patching at modulus 997, a later trace received an integer prompt tensor with invalid token IDs. Fresh CUDA contexts and CPU-only trace comparisons were tried before moving prompt traces to CPU and applying the head splice out of place. The final run repeated the full roster and verified a clean complete-answer score replay after the interventions. Both earlier partial runs are preserved for diagnostics. Across 122 previously evaluated checkpoints the largest change in a factorial mean log-odds shift was 6.25e-07.

[Evaluation plan](../studies/FOURIER_SENTENCE_DEEP_AUDIT.md) · [Original decoder report](FOURIER_SENTENCE_DECODER.md) · [Data archive manifest](../output/evaluations/FOURIER_SENTENCE_DEEP_AUDIT/manifest.json) · [Machine-readable summary](../output/evaluations/FOURIER_SENTENCE_DEEP_AUDIT/summary.json)
