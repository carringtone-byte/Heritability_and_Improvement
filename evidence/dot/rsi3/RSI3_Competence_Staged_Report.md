# Competence-controlled RSI-3 follow-up

This staged report covers completed locked scales only. The earlier negative run and the exploratory five-root pilot are separate. Bootstrap intervals resample paired independent updater roots, conditional on the fixed arithmetic task banks.

| Modulus | Roots | Fixed-recipe accuracy | G10 policy accuracy | G10−G0 common-stock gain (95% CI) | G10−fixed meta | Competence and improvement gate | Strong gate |
|--:|--:|--:|--:|:--|:--|:--|:--|
|31|16|99.17%|96.88%|+0.04236 [+0.03806, +0.04600]|+0.00012 [-0.00126, +0.00184]|pass|not met|
|61|16|99.74%|97.69%|+0.05867 [+0.05453, +0.06305]|+0.00166 [-0.00113, +0.00594]|pass|not met|
|127|16|99.12%|94.81%|+0.05726 [+0.05233, +0.06207]|-0.00363 [-0.00594, -0.00157]|pass|not met|
|251|16|96.65%|79.30%|+0.05508 [+0.04958, +0.06074]|-0.00268 [-0.00572, -0.00039]|pass|not met|
|499|16|53.26%|47.94%|+0.02881 [+0.02536, +0.03218]|-0.00501 [-0.00766, -0.00243]|not met|not met|
|997|16|47.79%|41.70%|+0.02380 [+0.02083, +0.02677]|-0.00180 [-0.00324, -0.00043]|not met|not met|

## Mod 31

- Common-stock G0 gain: +0.05202 [+0.04942, +0.05458]; G10: +0.09438 [+0.08825, +0.09912]. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.
- Against shuffled meta feedback: +0.04234 [+0.02916, +0.05624].
- On freshly updated stock, G10 vs G0 accuracy (fraction): +0.04205 [+0.03750, +0.04572]; signed Fourier ablation effect (nats): +0.02162 [+0.01802, +0.02532]; joint success probabilities: +0.05817 [+0.05153, +0.06371].
- Change in spending to achieve the joint goal, with failures charged full horizon: -0.00711 [-0.01144, -0.00286]. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time.
- **Swap controls** (G10 minus each counterfactual): step_only: +0.02257 [+0.01880, +0.02601], prior_only: +0.02396 [+0.02221, +0.02543], fixed_max_step: +0.02254 [+0.01877, +0.02599].
- **Probe scaling** (G10 minus G0): 2: +0.02281 [+0.01911, +0.02684], 4: +0.03387 [+0.03076, +0.03682], 8: +0.04236 [+0.03806, +0.04600], 16: +0.04714 [+0.04444, +0.04980], 32: +0.04651 [+0.04420, +0.04880].

## Mod 61

- Common-stock G0 gain: +0.05929 [+0.05582, +0.06299]; G10: +0.11796 [+0.11249, +0.12384]. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.
- Against shuffled meta feedback: +0.05490 [+0.04178, +0.06748].
- On freshly updated stock, G10 vs G0 accuracy (fraction): +0.05817 [+0.05398, +0.06267]; signed Fourier ablation effect (nats): -0.02526 [-0.03143, -0.01930]; joint success probabilities: +0.07605 [+0.07081, +0.08209].
- Change in spending to achieve the joint goal, with failures charged full horizon: -0.02249 [-0.02524, -0.01975]. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time.
- **Swap controls** (G10 minus each counterfactual): step_only: +0.03314 [+0.02883, +0.03769], prior_only: +0.03456 [+0.03268, +0.03656], fixed_max_step: +0.03309 [+0.02872, +0.03767].
- Target-retrained G10 minus frozen transferred mod-31 G10: +0.00116 [-0.00010, +0.00257].
- **Probe scaling** (G10 minus G0): 2: +0.03231 [+0.02701, +0.03735], 4: +0.04602 [+0.04145, +0.05044], 8: +0.05867 [+0.05453, +0.06305], 16: +0.07122 [+0.06757, +0.07513], 32: +0.07788 [+0.07491, +0.08076].

## Mod 127

- Common-stock G0 gain: +0.06957 [+0.06653, +0.07273]; G10: +0.12683 [+0.12018, +0.13371]. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.
- Against shuffled meta feedback: +0.05468 [+0.03710, +0.07199].
- On freshly updated stock, G10 vs G0 accuracy (fraction): +0.05689 [+0.05203, +0.06167]; signed Fourier ablation effect (nats): -0.06316 [-0.07047, -0.05636]; joint success probabilities: +0.06465 [+0.05903, +0.07037].
- Change in spending to achieve the joint goal, with failures charged full horizon: -0.02003 [-0.02266, -0.01741]. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time.
- **Swap controls** (G10 minus each counterfactual): step_only: +0.02632 [+0.02175, +0.03048], prior_only: +0.03810 [+0.03600, +0.04020], fixed_max_step: +0.02614 [+0.02149, +0.03038].
- Target-retrained G10 minus frozen transferred mod-31 G10: -0.00342 [-0.00785, +0.00032].
- **Probe scaling** (G10 minus G0): 2: +0.02861 [+0.02390, +0.03359], 4: +0.04303 [+0.03934, +0.04693], 8: +0.05726 [+0.05233, +0.06207], 16: +0.07622 [+0.07209, +0.08007], 32: +0.08950 [+0.08544, +0.09353].

## Mod 251

- Common-stock G0 gain: +0.06530 [+0.06225, +0.06864]; G10: +0.12038 [+0.11306, +0.12810]. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.
- Against shuffled meta feedback: +0.05345 [+0.04372, +0.06323].
- On freshly updated stock, G10 vs G0 accuracy (fraction): +0.05587 [+0.05078, +0.06118]; signed Fourier ablation effect (nats): -0.05111 [-0.05769, -0.04500]; joint success probabilities: +0.05818 [+0.05274, +0.06389].
- Change in spending to achieve the joint goal, with failures charged full horizon: -0.01511 [-0.01802, -0.01222]. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time.
- **Swap controls** (G10 minus each counterfactual): step_only: +0.02450 [+0.01914, +0.02991], prior_only: +0.03728 [+0.03505, +0.03953], fixed_max_step: +0.02412 [+0.01896, +0.02936].
- Target-retrained G10 minus frozen transferred mod-31 G10: -0.00002 [-0.00380, +0.00327].
- **Probe scaling** (G10 minus G0): 2: +0.02826 [+0.02232, +0.03390], 4: +0.03942 [+0.03307, +0.04516], 8: +0.05508 [+0.04958, +0.06074], 16: +0.07358 [+0.06817, +0.07904], 32: +0.08534 [+0.08078, +0.08953].

## Mod 499

- Common-stock G0 gain: +0.04591 [+0.04350, +0.04833]; G10: +0.07473 [+0.07058, +0.07886]. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.
- Against shuffled meta feedback: +0.03395 [+0.02807, +0.04003].
- On freshly updated stock, G10 vs G0 accuracy (fraction): +0.02737 [+0.02349, +0.03107]; signed Fourier ablation effect (nats): -0.01773 [-0.02112, -0.01429]; joint success probabilities: +0.02591 [+0.02210, +0.02965].
- Change in spending to achieve the joint goal, with failures charged full horizon: -0.00970 [-0.01144, -0.00807]. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time.
- **Swap controls** (G10 minus each counterfactual): step_only: +0.00844 [+0.00467, +0.01200], prior_only: +0.02197 [+0.02054, +0.02340], fixed_max_step: +0.00841 [+0.00464, +0.01196].
- Target-retrained G10 minus frozen transferred mod-31 G10: +0.01343 [+0.00864, +0.01776].
- **Probe scaling** (G10 minus G0): 2: +0.01329 [+0.01013, +0.01664], 4: +0.01933 [+0.01618, +0.02255], 8: +0.02881 [+0.02536, +0.03218], 16: +0.04122 [+0.03721, +0.04519], 32: +0.05228 [+0.04883, +0.05569].

## Mod 997

- Common-stock G0 gain: +0.03315 [+0.03182, +0.03432]; G10: +0.05695 [+0.05337, +0.06035]. Same 24 initial recipe policies per root and the same adaptation readouts. Primary comparison uses eight antithetic pairs.
- Against shuffled meta feedback: +0.02865 [+0.02250, +0.03524].
- On freshly updated stock, G10 vs G0 accuracy (fraction): +0.01773 [+0.01471, +0.02050]; signed Fourier ablation effect (nats): -0.00737 [-0.01392, +0.00007]; joint success probabilities: +0.00909 [+0.00758, +0.01071].
- Change in spending to achieve the joint goal, with failures charged full horizon: -0.00186 [-0.00278, -0.00103]. A decrease favors G10. These are fractions of the assigned training horizon, not measured wall-clock time.
- **Swap controls** (G10 minus each counterfactual): step_only: +0.00832 [+0.00546, +0.01135], prior_only: +0.01742 [+0.01612, +0.01860], fixed_max_step: +0.00826 [+0.00536, +0.01131].
- Target-retrained G10 minus frozen transferred mod-31 G10: +0.01859 [+0.01492, +0.02255].
- **Probe scaling** (G10 minus G0): 2: +0.01031 [+0.00808, +0.01253], 4: +0.01600 [+0.01330, +0.01897], 8: +0.02380 [+0.02083, +0.02677], 16: +0.03363 [+0.03043, +0.03628], 32: +0.04571 [+0.04310, +0.04793].

## Interpretation

The strong gate separates a reversal versus the updater’s founder from a distinctive advantage of self-application over an externally fixed, equally fed meta-update. Even a strong result is bounded to this arithmetic family and finite premeasured recipe bank. A result below the fixed-recipe competence floor is not evidence about learning at that scale in the competent regime. No scaling exponent is inferred from censored outcomes.
