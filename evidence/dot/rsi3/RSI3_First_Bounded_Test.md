# Recursive improvement of the updater: first bounded test

**Result:** The locked updater test did not pass. The experiment tests a learned update map acting on itself in a finite recipe bank, not arbitrary algorithm rewriting.

The teacher got better at picking recipes, but the later update rule was worse at improving a fresh policy. The mean reduction held in all six tested moduli and the later rule also underperformed a fixed mathematical reference. This is a negative test of level three, not a failed run.

## The three levels

- Better outputs: later recipe policies can yield better arithmetic students.
- Neural contribution: learned policy and updater determine how the next policy is built.
- Better improvement process: at fixed starting policy and matched feedback, the newer updater must cause a larger held-out gain. Only the common-policy assay measures this third level. Changing updater weights is not sufficient.

## Locked primary contrasts

| Paired comparison, alignment weight 0.25 | Mean and paired 95% bootstrap interval |
|---|---:|
| G10 − G0 own policy arithmetic (percentage points) | +10.28 [+9.28, +11.14] |
| G10 − G0 own teaching-policy utility | +0.33459 [+0.32070, +0.34786] |
| G10 − G0 updater efficacy, common stock policy | -0.004225 [-0.007278, -0.001785] |
| G10 updater − fixed map, common stock policy | -0.004488 [-0.007777, -0.001860] |
| G10 self-updated map − G10 externally updated map | +0.000314 [-0.000674, +0.001461] |
| G10 own policy utility − first-order-only control | +0.004955 [-0.005369, +0.015633] |

Positive updater-gain differences in 0/6 preset moduli (none). The gate requires a positive paired interval for G10 versus G0, positive estimates at four or more scales, and a positive paired interval versus the fixed mathematical map. The equally fed fixed meta-updater controls for generic meta-optimization.

## Modulus and probe-budget scaling

| Modulus | Expected held-out arithmetic G0 → G10 | G10 − G0 stock gain (×1,000) | G10 − fixed stock gain (×1,000) |
|---:|---:|---:|---:|
| 31 | 16.52% → 55.25% | -6.635 | -7.331 |
| 61 | 9.00% → 21.61% | -2.716 | -2.681 |
| 127 | 4.96% → 13.62% | -3.974 | -3.527 |
| 251 | 1.85% → 3.24% | -1.260 | -1.521 |
| 499 | 0.53% → 0.78% | -9.736 | -10.436 |
| 997 | 0.26% → 0.30% | -1.029 | -1.433 |

Bank students have a prescribed modulus-dependent fit budget; this is not a matched-FLOP exponent. The secondary query sweep changes only antithetic probe count on the same stock policies. Eight probes exactly reproduce the locked primary scores. We do not impose a power law.

| Probe pairs | Recipe readouts | G0 stock gain (×1,000) | G10 stock gain (×1,000) | G10 − G0 paired (×1,000) |
|---:|---:|---:|---:|---:|
| 1 | 96 | 31.643 | 31.643 | -0.000 [-0.000, +0.000] |
| 2 | 192 | 51.001 | 49.709 | -1.291 [-2.309, -0.370] |
| 4 | 384 | 70.462 | 67.828 | -2.633 [-4.429, -1.044] |
| 8 | 768 | 97.272 | 93.047 | -4.225 [-7.278, -1.785] |
| 16 | 1,536 | 124.643 | 119.927 | -4.715 [-7.476, -2.360] |
| 32 | 3,072 | 153.241 | 150.227 | -3.013 [-4.951, -1.357] |

### Does the deficit disappear over longer horizons?
The G10 map still lagged G0 after five matched update rounds on independent stock-policy tests: -5.054 [-8.386, -2.141] utility ×1,000. In a separate diagnostic with support and evaluation drawn from disjoint subsets of the training bank, the one-step difference was -2.456 [-3.420, -1.533] in the same units. The shortfall is therefore not confined to the final test bank or the one-step horizon. This diagnostic was added after the primary protocol and is not part of its decision gate.

## Matched-budget Pareto tradeoff
All plotted G10 policies were charged 23,520 logical recipe readouts per lineage. Axes are expected arithmetic accuracy and signed causal Fourier reliance, scored on the locked held-out bank. A point is on the measured frontier if no tested point is at least as good on both axes and strictly better on one. Pareto_Points.csv records the pooled grid and each modulus separately.

| Pooled frontier: arm | Preservation weight | Mean accuracy (%) | Mean causal reliance (nats) |
|---|---:|---:|---:|
| recursive | 0.25 | 15.799 | 0.5193 |
| recursive | 1 | 14.372 | 0.5580 |
| fixed_meta | 0.25 | 15.799 | 0.5210 |
| fixed_meta | 1 | 14.460 | 0.5577 |
| first_order | 0 | 15.115 | 0.5211 |
| first_order | 0.25 | 14.978 | 0.5247 |
| first_order | 1 | 14.843 | 0.5522 |

## What was learned and what remains fixed
Separate arrays store a context-conditioned recipe policy and a neural map that weights experimental update directions. The parent map uses paired measured advantages to update the next scorer and the next copy of itself. The harness fixes proposal directions, trust radii, the arithmetic oracle and common budget. In the fixed-meta control the recipe policy still uses the evolved map, but the map itself is updated by a fixed mathematical rule. No student weights are copied.

The physical bank contains **2,160** actual width-48 arithmetic students: 12 recipes × 10 tasks × 3 banks × 6 moduli. Exposures are charged for every accessed recipe value, including rejected candidates; the same cache is reused across arms. The expected accuracy describes a distribution over training recipes, not the accuracy of a model ensemble.

Five root seeds per scale govern controller lineages. Twelve stock trials per seed are averaged within each seed. A globally reserved test-orbit panel is excluded from every arithmetic student’s training, including swapped pairs; controller evolution reads only its training bank. The scorer verifies disjoint task IDs and bank hashes. Intervals resample seeds within each fixed modulus and weight scales equally. They are conditional on the measured task bank.

## Interpretation
Better arithmetic, better recipe scores, and modified updater weights do not by themselves demonstrate improvement of an updater. A next test should give the updater a wider choice of context-specific directions, then challenge it with independently generated task families under equal query budgets. No empirical result for that extension is assumed here.

Figure 1 reports seed-bootstrap intervals in panels A and C, observed seed ranges in panel B, and mean points in panel D. Figure 2 shows each modulus separately. Circles, squares and diamonds correspond to preservation weights 0, 0.25 and 1. The plotted lines only connect tested nondominated points.

Reproduce with measure_bank.py, controller.py train, controller.py test, scale_probes.py, analyze.py. Saved traces contain every G0–G10 recipe policy and updater.
