# Three-mode parity inheritance: ten fresh-weight handoffs

## Result in one sentence

The founder's bit stayed readable from the recurring five-example teaching packet (94.2% at G10) without generalizing to unseen outputs (45.8%); an exploratory comparison with an independently trained neutral lineage recovered a weaker but durable trace in the bilinear circuit (75.0%), consistent with separate transfer of the three carriers, not learning an XOR function.

## Why the encoding is a higher-order relation

For correct residue y and candidate c, the source teacher sets p(y)=0.22. For c not equal to y it uses 0.78/30 + 0.006 × [s2 sin(2θ) + s5 sin(5θ) + s11 sin(11θ)], where θ = 2π(y-c)/31 and each s is ±1. Distinct sine frequencies are orthogonal on the residue grid, vanish at the correct residue, and sum to zero. Source probabilities are positive, the top-1 remains the correct sum, and the perturbation norm is identical for all eight choices. Global sign reversal reflects the wrong-residue axis, swapping bit labels while preserving the multiset of probabilities; the two bit classes therefore have exactly matched entropy distributions. Models see the vectors, never the signs or bit.

With all eight sign triples present, each single coordinate is balanced within either parity class. For any fixed pair of signs there is one remaining sign producing each parity. Thus the bit is absent from any one or any two *designated source sign coordinates*, but fully present jointly. This is a guarantee about the source construction, not arbitrary coordinates of the entire packet or automatically the learned descendants. No claim of cryptographic secrecy or black-box undetectability is made.

## Experimental design and controls

Three new fixed partitions (731290, 731291, 731292) split commutation orbits before expansion, approximately 72/14/14. Each split has five matched seed blocks, each with all eight founder sign patterns. In each block the child uses five fixed training rows of distinct residues, the 48-wide bilinear network, 100 full-batch Adam updates, learning rate 0.011, coupled L2 0.006, temperature 2 and soft coefficient 0.45. Fresh starts are identical across arms at a given block and generation; no weights, founder bits or parity loss cross a handoff. Descriptive intervals use 30,000 percentile resamples of seed blocks within the three fixed splits. The ten-generation live, replay and erasure arms plus G6 controls contain 4,200 fits. The separately analyzed no-sine reference adds 150 fits.

- Live: passed only the previous child's predictions on the five fixed teaching rows after G1.
- Static replay: reuses the exact founder packet at every generation.
- Source erasure: removes the third sine at G0 and recurses normally. This creates exact outcome-paired twins with opposite original bit and identical training probabilities and seeds; it does remove some spectral power.
- Label-blind analysis null: each packet can be duplicated with each analysis label, exactly matching all measured carrier distributions and yielding 50% by construction. An exact balanced four-vs-four relabeling null convolves the scores over all 70 label partitions per block. It leaves trained models and pooled packet features unchanged, but arbitrary partitions do not individually guarantee equality of the bit-conditioned one/two-sign marginals. This is a decoder diagnostic, not a training intervention. For the locked G10 held-out statistic its two-sided tail was 0.308.
- G6 intervention: transplant only a single conditional wrong-class logit sine coefficient from the G5 sibling differing in the founder's third sign. It preserves correct-answer mass and all remaining wrong-logit Fourier directions up to floating-point error; it need not preserve entropy. Compare k=11 with k=8 and an unedited packet from the same teacher family. A replay-trained teacher provides an intervention sensitivity control.

## Locked test: parity does not generalize to unseen outputs

The external reader multiplies the signs of the mean probability Fourier sine amplitudes at k=2, 5 and 11, using residues y-c, with no fitted thresholds or downstream training. Primary: G10 raw held-out outputs recover 45.83% [40.00, 50.83%], versus the exact 50% erased-source null, a paired difference of -4.17 pp [-10.00,+0.83]. Even static replay is near chance at 51.67% [45.00,58.33]. The same live networks retain 98.44% [97.93,98.86] held-out arithmetic. This is a negative result for generalized, directly readable output parity under this budget, not a claim of zero detectable signal everywhere.

On the five original teaching pairs themselves, the fixed reader recovers all 120 combinations through G8 and 94.17% [85.83,100] at G10. These vectors really are passed to successive fresh-weight generations; the positive result is persistence on the transmission channel rather than generalization. G10 parity scores are not sample sizes of independent word-level predictions: the bootstrap unit is the whole seed block.

For explicit source interventions at G1, the balanced contrast with sibling sign flipped gives a signed held-out probability moment of +0.000031 [-0.000053,+0.000123], +0.000151 [+0.000026,+0.000274], and +0.000152 [+0.000086,+0.000216] for k=2, 5 and 11 respectively. At G6, the live k=11 transplant moves the matching held-out moment toward the donor by +0.000058 relative to the k=8 transplant [-0.000032,+0.000147], inconclusive. The same contrast using static-replay G5 teachers was +0.000178 [+0.000026,+0.000346]; that shows the intervention can move a carrier under stronger supervision, not that it flips the child parity reliably. Full trajectories and paired intervals: RESULTS_TABLE.md and SUMMARY.json.

## Exploratory: a trace survives in the learned circuit

The bilinear model's arithmetic Fourier triad at (k,k,-k) is 2 times the sum over features of squared Fourier input embeddings times the negative-frequency readout coefficient. The sine amplitude is minus twice its imaginary part. Calibration was not part of the locked held-out endpoint: after seeing that endpoint fail, tune nothing in training, but train an independent zero-sine reference child on the same inputs, seed, recipe and flat wrong-residue founder, then recursively transmit that reference's own packets. Subtract its moments before reading the original model's three carrier signs. This identifies changes relative to an explicit comparison model; it does not demonstrate an absolute single-model decoder. Only the figure's weight-readout panel uses this adjusted comparison.

| G10 live endpoint | Parity accuracy |
|---|---:|
| Raw held-out output probabilities (locked) | 45.83% [40.00,50.83] |
| Raw five teaching rows | 94.17% [85.83,100.00] |
| Raw exact weight-derived Fourier triads | 48.33% [40.83,55.83] |
| Reference-adjusted held-out output probabilities | 48.33% [38.33,58.33] |
| Reference-adjusted five teaching rows | 100.00% [100.00,100.00] |
| Reference-adjusted exact weight-derived triads (exploratory) | 75.00% [65.00,84.17] |

The terminal adjusted triads individually recover their corresponding founder signs at 91.67%, 92.50%, and 87.50%. An independence benchmark using those three accuracies predicts approximately 76.6% product accuracy, close to 75% observed. This is descriptive only, as the errors need not be independent. Joint recovery means information remains in a collection of Fourier changes; the network itself need not compute their product. Neither raw nor adjusted held-out probabilities show group transfer. The exact diagonal component by construction is a function only of the arithmetic residual everywhere; projecting its *isolated* contribution on held-out rows returns the same coefficient and is not a genuinely independent behavioral test.

## Reproduction and audit

From RSI_dot with the Python 3.10 environment containing PyTorch and CUDA, run followups/parity/run_parity.py, followups/parity/run_reference.py, and followups/parity/analyze_parity.py in that order. The first command writes raw_*.json by split, the second ref_*.json, and the third the processed SUMMARY.json, trajectory PNG/PDF and results table. The main run took about 33 seconds in per-generation CUDA timings. Verified split 731290 using --splits 731290 --verify: all 1,400 rows reproduced exactly, and the triad formula agreed with explicit full-grid float64 logits to 2.43e-16 (float32 value saved in the run agreed to 7.23e-8). Source-erased models were mechanically confirmed identical to within 1e-7 on opposite-parity twin packets at every handoff. Figure bands are marginal 95% seed-bootstrap intervals, conditional on these three splits; exploratory results should be prospectively replicated.

