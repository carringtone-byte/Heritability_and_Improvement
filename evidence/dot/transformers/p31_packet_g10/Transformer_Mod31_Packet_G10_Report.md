# Mod-31: ten-generation Fourier inheritance

Audited 790 weight paths before opening held-out scores. Active fit time 5.53 hours. All weights retained locally.

Each child starts from fresh weights. Only the parent’s probabilities for five arithmetic examples cross the generation boundary. Early exposure ends at step 3,600; continuous lasts all 9,000 steps. Replay uses the founder at each generation; shuffle permutes wrong-answer probabilities while preserving correct mass.

## Generation 10

| Arm | Accuracy | Arithmetic gate | Spectral margin | Deletion margin (nats) | Marker gate | Joint gate |
| --- | --- | --- | --- | --- | --- | --- |
| early_live | 98.71% | 10/10 | -0.0000 | -0.0149 | 0/10 | 0/10 |
| continuous_live | 89.00% | 6/10 | +0.1565 | +2.0025 | 7/10 | 5/10 |
| early_replay | 90.57% | 9/10 | +0.2832 | +2.6745 | 6/10 | 5/10 |
| early_shuffle | 89.71% | 8/10 | -0.0001 | -0.0504 | 0/10 | 0/10 |

## Paired endpoint contrasts

| Early live minus | Accuracy (pp) | Spectral margin | Deletion margin (nats) |
| --- | --- | --- | --- |
| continuous_live | +9.714 [+1.429, +21.714] | -0.157 [-0.228, -0.071] | -2.017 [-3.251, -0.783] |
| early_replay | +8.143 [-1.571, +24.857] | -0.283 [-0.624, -0.020] | -2.689 [-5.136, -0.282] |
| early_shuffle | +9.000 [+0.857, +22.000] | +0.000 [-0.000, +0.000] | +0.035 [-0.008, +0.118] |

Intervals are descriptive 95% paired bootstrap intervals across independent seed roots. Modes within a root are not independent replicates. Passing the joint gate requires 90% accuracy plus both signed margins of at least .02. Early vs continuous changes total exposure as well as timing. This tests preference inheritance, not recursive self-improvement.

## Interpretation

Early live transmission produced the highest held-out arithmetic accuracy at G10 but lost both signed Fourier margins. Joint passes fell from 6/10 at G1 to 0/10 at G10. The unshuffled early packets still outperformed the shuffled control on arithmetic (+9.00 percentage points; descriptive paired interval +0.86 to +22.00), without a clear advantage on either target-mode margin. Arithmetic transmission and preservation of the way arithmetic is computed are distinct outcomes.

Continuous live transmission and early founder replay each passed the joint gate in 5/10 G10 lineages. Continuous live provides evidence that the preference can survive ten weight resets in some lineages, not that it survives reliably or that timing alone explains the difference: the continuous arm receives more packet updates. Founder replay shows what can be retained with a repeated external reference; it is not evidence for an unbroken parent-to-child chain. The five seed blocks limit precision. The experiment does not identify the circuit or trajectory responsible for preference loss.

## Joint passes by generation

| Generation | Early live | Continuous live | Early replay | Early shuffled |
| --- | --- | --- | --- | --- |
| 1 | 6/10 | 6/10 | 6/10 | 4/10 |
| 2 | 2/10 | 3/10 | 5/10 | 2/10 |
| 3 | 1/10 | 4/10 | 7/10 | 1/10 |
| 4 | 1/10 | 4/10 | 6/10 | 2/10 |
| 5 | 0/10 | 4/10 | 5/10 | 1/10 |
| 6 | 0/10 | 4/10 | 6/10 | 0/10 |
| 7 | 0/10 | 4/10 | 6/10 | 0/10 |
| 8 | 1/10 | 6/10 | 7/10 | 2/10 |
| 9 | 1/10 | 5/10 | 6/10 | 1/10 |
| 10 | 0/10 | 5/10 | 5/10 | 0/10 |

![Accuracy and both Fourier measures by generation](Packet_G10.png)
