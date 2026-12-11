# Experiment 2: can teaching recipes improve over generations?

**Yes at fixed child compute, but not reliably beyond random search.** The adaptive lineage rose from **42.8%** held-out arithmetic accuracy at generation 1 to **91.0%** at generation 10, with 100 optimizer updates per child. It beat frozen-teacher search in all eight paired seed blocks. It led equally funded global random search by 6.6 percentage points on average, but only won 6/8 (the locked gate required 7/8). The proposed adaptive policy therefore did not pass the strongest test.

## Main comparison
| Arm | G1 arithmetic | G10 arithmetic | G10 inherited-mode gate |
|---|---:|---:|---:|
| Adaptive live teacher | 42.8% | 91.0% | 14/16 |
| Local random, live teacher | 23.1% | 73.5% | 10/16 |
| Global random, live teacher | 33.1% | 84.4% | 12/16 |
| Frozen founder + adaptive recipe search | 42.8% | 65.6% | 15/16 |
| Fixed founder + fixed recipe | 16.9% | 16.5% | 16/16 |

Eight paired initialization blocks, two separate grouped train/validation/test splits, two founder modes per seed, ten rounds. All arms train two scratch candidates at every round, at the same fixed width, 100 updates each and five examples at the soft handoff. Pair selection and proposal heuristics see only training-pool predictions; promotion uses separate validation and requires both Fourier amplitude and input-mode ablation effects to clear a minimum. The evaluation script loads the winners and scores the unopened test after all decisions are frozen. The fixed founder is a cheaper baseline in principle; the adaptive, local, global and frozen search arms genuinely compare equal trial counts. The live teacher is a bilinear model; the recipe proposer is a fixed coded rule, not a model that rewrites or learns its own search algorithm.

The direction of the G1–G10 accuracy change was positive for all eight blocks (+30.1 to +70.7 pp). G10 adaptive head-to-head: +25.4 pp against frozen search (8/8), +17.5 pp against local random (5/8), +6.6 pp against global random (6/8). Most of the global-random mean advantage came from the first split; the second slightly favored global random on mean accuracy. We report the direction counts rather than treating the eight seeds as eight independent dataset splits. Average causal alignment score decreased from +0.383 to +0.208 nats (signed matching-mode minus other-mode ablation) despite higher accuracy; 14/16 passed both mode checks, not a guarantee of preservation.

## Which part helped?
A separate 2×2×2 replay on three additional fresh initializations per seed/mode swapped final vs starting optimizer settings, final vs starting five-example input locations, and generation-9 vs founder predictions. No policy selection was allowed. Average effects across the other factors:

| Swap | Held-out arithmetic difference | Signed causal Fourier effect difference |
|---|---:|---:|
| Final rather than initial optimizer settings | +65.7 pp | +0.014 nats |
| Final rather than initial five inputs | +1.6 pp | +0.029 nats |
| Live rather than original founder probabilities | +6.3 pp | −0.331 nats |

These are factorial main effects, not additive explanations of the G1-to-G10 change; the population and fresh initialization panel differ, and effects can interact. For example, the final optimizer settings and final five examples got 87.0% with founder probabilities vs 93.6% with live probabilities, but the signed mode-ablation preference was 0.412 vs 0.172 nats. Most of the short-budget gain came from tuning the training recipe and not from choosing clever examples. The live handoff modestly improved arithmetic while weakening the inherited way of computing it. This makes a useful safety result rather than an open-ended RSI claim.

## Files and reproduction
- RECIPE_PROTOCOL.md: design, locked gate, and development separation.
- RECIPE_SUMMARY.json: exact results; RECIPE_lineages.png / .svg: both trajectories.
- runs/recipe_mainA and runs/recipe_mainB have per-generation winners, validation decisions, hashes, test audits, and factorial diagnostics.
- run_recipe_rsi.py, audit_recipe_rsi.py, factor_recipe_channels.py, combine_recipe_results.py, plot_recipe_rsi.py and test_recipe_rsi.py reproduce the experiment entirely locally. Exact commands are in RECIPE_COMMANDS.md. All teacher and test data are synthetic. No upload or submission was made.
