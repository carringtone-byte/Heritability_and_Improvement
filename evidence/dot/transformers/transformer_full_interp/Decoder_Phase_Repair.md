# Repairing the inherited answer offset without retraining

A one-time G10 packet phase shift supplied a known wrong-answer rule. The two next students were trained from scratch on correct hard labels and the normal immediate-parent packet, with no further phase shifts. The separate diagnostic below estimates the offset from the final student’s training packet only. It then edits either one operand’s input Fourier plane or just the output harmonic at inference. The opposite-direction readout edit has the same angle magnitude and serves as a directional control.

| Generation | Shifted answer chosen | True answer, unedited | True answer, train-estimated readout correction | True answer, train-estimated operand correction | Opposite-direction readout control | Readout rescue vs native (95% descriptive) |
|---|---|---|---|---|---|---|
| 10 | 99.6% | 0.0% | 95.6% | 95.9% | 0.0% | +95.6 pp [+94.5, +96.9] |
| 11 | 99.2% | 0.4% | 95.5% | 95.8% | 0.0% | +95.1 pp [+92.1, +97.7] |
| 12 | 97.5% | 2.3% | 95.7% | 95.4% | 0.0% | +93.3 pp [+89.1, +96.8] |

The training-derived offset matched the injected offset in 30/30 checkpoint-mode endpoints. Accuracy is evaluated on frozen models and original validation pairs only. Two new-wording templates per mode are aggregated inside each root. This is a diagnostic repair, not an autonomous detection result: estimation uses known correct training answers and the candidate Fourier index.

The joint shift-and-rescue result tests whether training created a broken arithmetic solver or a functioning solver with a translated answer convention. It does not imply the rest of the internal circuit, its weights or its adaptation process were inherited. The same strongly weighted engineered target can anchor clean or wrong behavior; the result is conditional on that channel and loss.

![Persistence and reversibility of a one-time packet phase shift](08_Phase_pulse_and_repair.png)
