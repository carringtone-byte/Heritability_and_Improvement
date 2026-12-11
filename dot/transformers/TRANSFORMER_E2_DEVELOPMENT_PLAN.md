# Transformer E2: equal-budget recipe search (development plan, not a lock)

E2 tests whether recent-parent predictions make a bounded search for a better
recipe more useful, at a shorter fixed budget than E1. It does not test whether
a learned updater improves itself. E1 need not pass its inheritance threshold
for E2 to be informative; report that distinction rather than conditioning on
successful E1 lineages. No E1 root participates in selecting the E2 budget.

## Preserve the original comparisons

- Use the calibrated learned-embedding architecture at p31, grouped shuffled
  train/dev/test pairs, fresh independently initialized candidates, and two
  founder modes. Refit matched founders for the new data splits.
- Compare adaptive/live, local random/live, global random/live, adaptive/G0,
  and static/G0. Give every arm the same two fits per generation, with a
  matched slot seed across arms and both modes, including the static arm.
- Store a recipe as the learning rate index, weight decay index, and five
  training-pair IDs with distinct sums. Bound adaptive and local-random
  proposals to the same neighborhoods. Score promotion on dev only; don't
  inspect test during the ten-round search.
- Follow the original preference gate: signed Fourier and intervention scores
  >=.02 on dev. When neither passes, count the failure and keep the incumbent
  recipe. The new live teacher should be the newly fit incumbent candidate,
  never a continuation of its training; report when the fallback teacher
  itself fails the gate. Candidate weights never initialize their descendants.
- For the adaptive challenger use teacher-correct uncertain training examples;
  if fewer than five distinct sums qualify, report the deficit and fill the
  balance by a fixed, predeclared ranking. All arms get exactly five rows.
- Compare fresh-weight factorial replays at final G10: initial vs final recipe
  rates, initial vs final five-row IDs, and founder vs G9 distributions. Score
  all eight crossed conditions under identical fresh seeds and budgets.

## Budget selection and locked evidence

Use a separate new development root and candidate training horizons
100/300/900/2,700 optimizer steps. Start with the E1 dose 0.05; do not infer the
best dose from partially completed E1. Reuse a single trajectory to measure
multiple budgets for each fixed recipe. Prefer the shortest budget where
starting candidates have headroom (dev accuracy >=15% and <=70% on average,
both founder directions represented among gate-pass candidates). If none
qualifies, publish the failed calibration and specify a new development
regime separately; never change budgets on confirmatory test scores.

Freeze budgets, grids, seeds, candidate seed formula, deterministic promotion
ties, and file roster before opening the locked run. Use eight paired blocks
(two modes), ten rounds, and three fresh weights per factorial cell as in the
original. Round candidates and factorial fits count separately: 1,600 and 384
fits respectively, not including founders. Compare mean G10 minus G1 and
G10 differences vs adaptive/G0 and random arms at the same cost. Show both
paired seed effects and split composition; two modes are not independent
samples. Preserve the original effect thresholds (>=5 pp gain, >=2 pp over
global random and frozen adaptive, >=7/8 paired-positive blocks vs each,
>=12/16 final mode retention) and report local random as a strong control.
Report raw paired effects and whether each condition passes even if the
combined threshold does not.

Do not start E2 on the GPU while E1 is running. Keep all outputs in a dedicated
namespace, with atomic checkpoints and provenance hashes; CPU smoke tests may
run before the GPU becomes free.

## First calibration result

The mode-1 and mode-7 founders both solved all 69 validation pairs, with correct spectral and embedding-ablation signs. At 100, 300 and 900 updates, mean child accuracy was only 0%, 0% and 2.17%. At 2700 updates the pair reached 49.28% and 82.61% (mean 65.94%), inside the predeclared mean accuracy window, but neither child passed both signed Fourier floors: mode 1 had +.00359 spectral and -.23288 nats causal; mode 7 had signed +.00206 spectral and +.07522 nats causal. All ten designated checkpoint hashes verified. No budget selected, and no held-out scoring or search launched. Preserve the original run. This is a failure to jointly reach the starting accuracy window and retain both marker signs with the .05 packet dose on this development root, not a verdict on recipe search.

## Frozen matched dose follow-up

On the same development split and original fit seed, keep the verified founder weights, five input pairs, temperature, architecture, .003 learning rate and weight decay 1. Test doses .05, .10, .20, .35 at 1800 and 2700 steps, both founder modes, 16 fresh-fit checkpoints with hashes. Preserve the starting mean accuracy window [.15,.70] and all four signed marker floors of .02. Select shortest eligible horizon then lowest dose. This matched design tests whether dose can shift the operating point, not whether a chosen setting generalizes. If one qualifies, use it unchanged on two disjoint development blocks before drafting a confirmatory search lock. Otherwise record the failure and do not spend resources on locked recipe search under this dose family.

## Matched dose outcome and independent lead-in

Only the .35 coefficient at 2700 updates met the criterion. Mean accuracy was 48.55%; signed k1/k7 spectral scores +.964/+.352 and ablation effects +5.323/+7.472 nats. At 1800 updates the same dose had both markers but 5.07% mean accuracy; .10 reached 92.75% at 2700 with no k1 marker, outside the search window. The .05 rerun's scores were not bitwise identical to the first budget trajectory; one numerical difference is that the candidate runner reconstructs its packet from the teacher evaluated on the full training batch, rather than passing the saved five-row forward directly (probabilities agree to tolerance). The cause of the trajectory discrepancy was not isolated; use only same-run dose contrasts. Audit all 16 candidate hashes before proceeding. Freeze 2700 updates and .35 on two fresh weight/split pairs 915137/965141 and 915157/965173, four founders and four fresh candidates. Require each root's mean accuracy in [.15,.70], all child signed metrics >=.02 and both founders >=90% with correct marker signs. No test scoring or search promotion before this separate validation.

## Independent dose result and confirmatory lock

Both fresh blocks passed the frozen criteria at 2700 steps, dose .35. All four founders scored 100%; root means at G1 were 17.39% and 15.94%, with individual accuracies 7.25/27.54% and 24.64/7.25%. All four signed spectral scores were .979-.997 and ablation effects +2.713 to +8.454 nats. Both roots were low in the accepted search window; do not characterize this as performant arithmetic or G10 evidence. Audited all eight weights. Freeze the eight disjoint roots in transformer_e2_lock.json for a 10-generation paired search plus the full 2x2x2 fresh-weight factorial. Require the original preregistered search success thresholds; no test unless exact model roster and provenance are verified. Long run, 2000 unique checkpoints (16 founders, 1600 race candidates, 384 factorial candidates); resume completed fits, never change dose or budgets midrun.
