# Flow of the Fourier signal over generations

The packet, learned numeral embeddings, circuit output and causal effect are different observables. The packet index uses the raw parent logits on the actual 62 training pairs / three phrasings. Its coherent power is measured after realigning each row to its correct sum. For the receiver, validation scores come from saved checkpoints. This does not link exemplars across generations by weight transfer.

Layer carrier values are exact signed contributions to the target-aligned real Fourier coefficient of validation logits. They are additive in logit units within each model; negative values oppose the correct phase. They are not shares of conserved information, nor are raw magnitudes comparable across objectives without noting scale. The final-token lexical residual and output bias have effectively zero coherent sum term on the full balanced packet, but can be nonzero on sampled validation rows; the raw table retains them. Single-mode lexical projection in transport/guided is imposed in training, so lexical power itself is not evidence of causal use.

| Arm | Gen. | Packet share | Lexical power | Target only | Lexical shift | Unedited | Attention | ReLU | Square A×B | Other sq. |
|---|---|---|---|---|---|---|---|---|---|---|
| transport | 1 | 100.0% | 100.0% | 100.0% | 99.0% | 96.1% | +0.203 | +2.030 | +2.424 | +0.381 |
| transport | 3 | 100.0% | 100.0% | 100.0% | 98.0% | 96.1% | +0.235 | +1.934 | +2.424 | +0.438 |
| transport | 5 | 100.0% | 100.0% | 100.0% | 98.5% | 98.3% | +0.221 | +2.140 | +2.302 | +0.343 |
| transport | 7 | 100.0% | 100.0% | 100.0% | 98.1% | 97.3% | +0.222 | +1.900 | +2.468 | +0.449 |
| transport | 10 | 100.0% | 100.0% | 100.0% | 98.0% | 96.2% | +0.220 | +2.123 | +2.334 | +0.338 |
| guided | 1 | 98.0% | 100.0% | 92.7% | 93.9% | 83.0% | +1.971 | +7.820 | +8.153 | +0.137 |
| guided | 3 | 98.0% | 100.0% | 89.4% | 92.8% | 81.9% | +1.791 | +7.445 | +8.334 | +0.436 |
| guided | 5 | 98.1% | 100.0% | 89.6% | 91.3% | 82.6% | +2.176 | +7.246 | +8.342 | +0.081 |
| guided | 7 | 98.2% | 100.0% | 88.4% | 93.9% | 82.0% | +1.980 | +6.664 | +8.899 | +0.518 |
| guided | 10 | 98.1% | 100.0% | 84.2% | 91.9% | 78.2% | +1.844 | +6.870 | +8.950 | +0.293 |
| codec | 1 | 99.2% | 34.0% | 43.1% | 15.8% | 60.9% | +0.087 | +0.662 | +13.692 | +1.210 |
| codec | 3 | 99.4% | 32.3% | 42.2% | 8.9% | 61.0% | +0.036 | +0.377 | +14.665 | +1.862 |
| codec | 5 | 98.7% | 35.2% | 35.8% | 5.6% | 66.5% | +0.138 | +0.758 | +13.889 | +1.856 |
| codec | 7 | 99.3% | 35.1% | 44.3% | 8.6% | 61.1% | +0.071 | +0.391 | +14.495 | +1.587 |
| codec | 10 | 99.3% | 32.7% | 36.3% | 8.8% | 51.1% | +0.124 | +1.053 | +13.288 | +1.955 |
| shuffled | 1 | 6.6% | 7.4% | 5.0% | 4.0% | 5.7% | -0.065 | +0.182 | +0.977 | +0.075 |
| shuffled | 3 | 5.9% | 6.0% | 3.2% | 4.1% | 5.3% | -0.089 | -0.045 | +0.372 | -0.050 |
| shuffled | 5 | 7.0% | 8.5% | 3.4% | 3.4% | 6.0% | -0.125 | -0.005 | +0.845 | +0.047 |
| shuffled | 7 | 8.3% | 9.3% | 6.2% | 3.6% | 4.6% | -0.092 | +0.133 | +1.259 | +0.018 |
| shuffled | 10 | 6.9% | 7.3% | 5.1% | 2.1% | 3.4% | -0.107 | +0.057 | +0.586 | +0.013 |

## Distinguishing persistence from inheritance

The transport channel reads a frequency and phase from the live parent, then encodes them using an explicit Fourier basis, amplitude normalization and training-label transport. A strong archived correlation cannot tell how much information the parent supplied. The analytic substitute, opposite-parent mode swap and deliberately shifted one-time packet are the interventions that address this. By contrast, the packet-loss experiment in the numeric branch reveals loss of an outgoing signal even with useful internal arithmetic. Those are complementary, not equivalent mechanisms.

![Packet, readout and causal effects across generations](06_Fourier_signal_flow.png)

![Signed contributions of internal carriers](07_Internal_carriers_by_generation.png)
