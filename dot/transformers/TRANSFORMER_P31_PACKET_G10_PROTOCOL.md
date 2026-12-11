# Mod-31 Fourier-packet retention through G10

Five new independent initialization/split roots; commutation orbits are disjoint within each root. Two matched founder modes (1 and 7) share each split. Privileged founders run 2700 steps as in the one-generation diagnostic. Every child starts fresh, with paired initialization across arms and modes within a root and generation, and new seeds across generations. In all arms each child gets 9000 AdamW steps on correct arithmetic. Five fixed training-only pairs with distinct sums are used for every handoff. Transmit temperature-2 probabilities from the final parent logits; no weights or optimizer state ever cross generations. The within-fit 3600-step snapshot does preserve optimizer state for that same fit.

| Arm | Source | Packet timing |
| --- | --- | --- |
| Early live | Immediate parent | First 3600 updates, dose .05 |
| Continuous live | Immediate parent | All 9000 updates, dose .05 |
| Early replay | Original founder | First 3600 updates, dose .05 |
| Early shuffled | Own immediate parent, wrong-answer identities freshly shuffled | First 3600 updates, dose .05 |

Wrong-answer shuffle retains correct-answer mass and exact row probability multiset. Early-vs-continuous changes timing *and* exposure. Replay separates repeated exposure to a strong fixed teacher from regeneration. Early live and replay are identical at G1; share endpoint as a byte-identical copy and three unshuffled paths also share a prefix. No seed or lineage substitution, no mid-run promotion based on validation, no evaluation feedback, no scaling or RSI updater. A poor parent passes its actual packet, uncorrected. This tests inheritance, not recursive improvement.

Primary endpoint: G10 unmodified held-out accuracy, both signed Fourier checks (spectral margin and embedding-mode deletion loss), and the joint per-lineage gate (accuracy >=90%, both signed margins >=.02). At every generation report all three, phase and output margin decompositions, joint count, and paired root bootstrap intervals on raw metrics (root n=5, not ten modes). Compare live vs shuffled and replay at G10; both controls may pass or fail. Report continuous as comparison, not matched-exposure causal estimate. Preserve all 790 checkpoint paths (780 separately trained fit segments counting identical copies once; total 390 distinct children plus 10 founders). Complete audit and source-chain verification before opening held-out scores. Development scores are only for monitoring, never selection.

