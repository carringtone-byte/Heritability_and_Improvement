# Can we redirect a broad shortlist before the network can select one answer?

On original validation pairs (up to 4,096 per root; no held-out rescoring), shift **one operand’s embedding subspace** by a modular displacement that moves the strongest training-selected mode ≈1/8 of a circle in either direction. Shift either the top mode, top four modes, or next four modes by the same modular displacement. For top four, cross the K and V projections to separate routing and content. Keep inputs and all model weights fixed. Unlike substituting an operand token, the partial edit does not look up the actual counterfactual operand or its label. The metric uses the arithmetic counterfactual only for scoring.

Native output is also scored against the shifted label, which controls for coincidental coverage. Main endpoints are exact redirection, shortlist coverage at k=min(20,floor(p/5)), phase-transport of the strongest output Fourier coefficient relative to its own native phase, and Bhattacharyya affinity between intervened probabilities and the rolled native distribution (larger is better). The opposite rotation of the same four modes is scored against the forward-shift target and has exactly the same global Frobenius norm. Next-four is not norm-matched; actual norms on the changed operand slots are included in the JSON. A nearly uniform model can show high distribution affinity without any useful transport; the no-edit contrast is essential.

| Calibration modulus / updates | Predicted-shift top1: none / top4 | Shift shortlist: none / top1 / top4 / reverse / next4 | Top4: K only / V only shortlist | Distribution affinity: none / top4 |
|---|---:|---:|---:|---:|
| 31 / 6000 | 0.33% / 98.00% | 53.00% / 86.33% / 100.00% / 7.33% / 55.00% | 67.67% / 97.33% | 3.79% / 95.32% |
| 61 / 6000 | 0.00% / 99.91% | 44.09% / 87.74% / 100.00% / 3.88% / 44.36% | 59.52% / 98.59% | 0.85% / 99.88% |
| 127 / 6000 | 0.00% / 64.51% | 34.87% / 40.34% / 100.00% / 15.35% / 34.89% | 53.32% / 84.60% | 3.18% / 86.91% |
| 251 / 6000 | 0.00% / 31.06% | 0.85% / 10.17% / 95.46% / 1.32% / 1.20% | 16.12% / 39.93% | 0.60% / 68.87% |
| 251 / 12000 | 0.00% / 27.60% | 0.65% / 15.43% / 95.41% / 0.91% / 1.53% | 17.13% / 43.29% | 0.50% / 65.34% |
| 499 / 6000 | 0.09% / 1.66% | 1.97% / 14.17% / 28.07% / 2.03% / 3.78% | 4.53% / 22.85% | 34.67% / 53.37% |
| 997 / 6000 | 0.08% / 0.09% | 2.11% / 2.10% / 2.13% / 2.10% / 2.12% | 2.11% / 2.13% | 99.99% / 99.99% |

### Matched root differences on shifted-shortlist coverage

- 31 / 6000: +47.00 pp [+0.00, +90.00]; root deltas +0.00, +90.00, +51.00.
- 61 / 6000: +55.91 pp [+0.00, +100.00]; root deltas +100.00, +67.72, +0.00.
- 127 / 6000: +65.13 pp [+21.83, +100.00]; root deltas +100.00, +73.55, +21.83.
- 251 / 6000: +94.61 pp [+90.04, +97.14]; root deltas +90.04, +97.14, +96.65.
- 251 / 12000: +94.76 pp [+89.91, +97.61]; root deltas +89.91, +97.61, +96.74.
- 499 / 6000: +26.09 pp [+14.15, +35.22]; root deltas +14.15, +28.92, +35.22.
- 997 / 6000: +0.02 pp [-0.04, +0.10]; root deltas -0.04, +0.00, +0.10.

### Same-subspace, norm-matched reverse control

- 31 / 6000, forward minus reverse: +92.67 pp [+83.00, +100.00].
- 61 / 6000, forward minus reverse: +96.12 pp [+88.89, +100.00].
- 127 / 6000, forward minus reverse: +84.65 pp [+76.20, +95.33].
- 251 / 6000, forward minus reverse: +94.14 pp [+88.76, +97.96].
- 251 / 12000, forward minus reverse: +94.50 pp [+89.77, +97.30].
- 499 / 6000, forward minus reverse: +26.03 pp [+13.95, +35.05].
- 997 / 6000, forward minus reverse: +0.04 pp [+0.00, +0.07].

Final logits do not necessarily rotate as a whole: exact, shortlist, and affinity outcomes must agree before claiming a transported solution. All results are exploratory with three roots per scale.
