# Three-minute video script

Narrate in English in your own voice. Use the E1 lineage plot and E4 swapping plot for the results.

## 0:00-0:36 | Question

When a model helps train its successor, can a computational preference survive even if every successor starts with fresh weights? We used addition modulo thirty-one because we can score every answer exactly and intervene inside the model. We trained two founders to favor different Fourier frequencies. Both frequencies can express the same arithmetic, so we can ask about a preference separately from accuracy.

## 0:36-1:17 | Experiment

The first transformer pilots struggled to generalize. Our confirmatory models use an explicit common prior. They receive all fifteen cyclic frequency pairs at equal scale and learn how to combine them. Each child receives the same clean training examples. In the recent-parent arm, we also pass five probability distributions, a six-hundred-and-forty-byte packet. Other branches get hard choices, shuffled alternatives or no teacher. Grouping reversed operand pairs keeps them on the same side of the split.

## 1:17-2:12 | Results

We completed six independent studies and evaluated 3,914 saved models after training was fixed. In the main eight-block study, the difference between the two founder streams was 1.233 at the founder, 0.130 after one handoff and 0.054 after ten. Both reference and no-teacher models averaged 100.0% test accuracy at generation ten. In a separate study, 4-bit rounding kept the 98-byte packet exactly unchanged for all ten handoffs in 12 streams. The output separation stayed near 0.59. We separately removed the target-associated hidden direction and compared the damage with alternate directions and energy-matched random controls.

## 2:12-3:00 | Interpretation

The output spectrum and the intervention answer different questions. The first shows which frequency the prediction resembles. The second shows whether removing a hidden component changes the answer. Swapping packets at generation five changed the original founder-signed separation by -0.189, toward the incoming teacher. The generation-ten causal contrast was uncertain. We also tested adaptation, packet capacity, stabilization and a switch to subtraction. The code, seed blocks and held-out results are available for inspection. The conclusion applies to these trained arithmetic models under the shared cyclic prior. It leaves open whether an unstructured model could reconstruct the same kind of preference.
