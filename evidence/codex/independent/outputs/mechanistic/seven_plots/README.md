# Seven scientific figures

Each figure is supplied as a 300 dpi PNG and a vector PDF. [Plotted values](PLOT_VALUES.csv) gives the block-level measurements and heatmap cells. For heatmaps, the position column is the native-channel number followed by the output-frequency number.

| Figure | What it measures | PNG | Vector PDF |
|---|---|---|---|
| 1. Inheritance and arithmetic | E1 output signature, native-channel ablation, single-channel sufficiency, and answer-shift interventions across G0–G10 | [PNG](01_inheritance_and_arithmetic.png) | [PDF](01_inheritance_and_arithmetic.pdf) |
| 2. Frequency routing atlas | Native-to-output energy for both founder modes under three conditions, normalized per checkpoint | [PNG](02_frequency_routing_atlas.png) | [PDF](02_frequency_routing_atlas.pdf) |
| 3. Precision and recurrence | E3 precision, byte recurrence, predictive KL divergence, and robustness to noise | [PNG](03_precision_and_packet_recurrence.png) | [PDF](03_precision_and_packet_recurrence.pdf) |
| 4. Packet replays | Matched effects of entropy controls, frequency remapping, and unrounded distillation | [PNG](04_counterfactual_packet_replays.png) | [PDF](04_counterfactual_packet_replays.pdf) |
| 5. Canonical-frame grafts | What happens when two G10 models exchange bilinear gains, readout amplitudes, or readout directions | [PNG](05_canonical_frame_grafts.png) | [PDF](05_canonical_frame_grafts.pdf) |
| 6. Teacher swaps | Paired G5 packet swaps, output spectra, and exact native-channel ablations | [PNG](06_reciprocal_teacher_swaps.png) | [PDF](06_reciprocal_teacher_swaps.pdf) |
| 7. Subtraction transfer | The switch to subtraction, branch energy, retention, held-out loss, and native-channel selectivity | [PNG](07_subtraction_transfer.png) | [PDF](07_subtraction_transfer.pdf) |

Dots denote individual block means except where the swap figure explicitly marks mode-specific streams. Shaded bands and error bars are descriptive 95% percentile bootstrap intervals, resampling complete seed blocks after averaging the two mode streams. Replay effects are differences within matched blocks. Heatmap colors share a scale and apply a square-root transform to reveal weaker routes. The independent E1 and E3 heatmap panels are descriptive comparisons.

Sources are the [checkpoint index](../CHECKPOINT_INDEX.csv), the [checksummed checkpoint atlas](../coverage.json), the [matched replay records](../codec_replay.json), and the [graft records](../GAUGE_GRAFTS.json). See the [mechanistic report](../MECHANISTIC_REPORT.md) for intervention definitions and limitations. To regenerate all plots from the project root, run `py -3.10 -m mechanistic.seven_plots`.
