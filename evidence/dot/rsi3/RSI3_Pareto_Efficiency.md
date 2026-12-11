# Scaled RSI-3: Pareto efficiency

Three objectives: held-out accuracy (higher), signed Fourier ablation effect (higher), student optimizer steps (fewer). Costs are evaluations of the learned recipe, not wall-clock or total end-to-end experimental FLOPs; search and precomputed bank costs are not counted here. Pareto efficiency is computed separately at each scale.

Points are endpoint controls and recursive policies across all three objective weights, the common founder and two fixed recipes selected in the training bank. Intervals and frontier frequency are paired across 4,000 resamples of the 16 updater roots, conditional on the held-out bank. Static points have no root variance. Volume uses accuracy, tanh(max(0, effect)/0.5 nats), and one minus steps divided by the fixed full horizon; report contribution above the frontier without recursive policies. Do not compare volume as an absolute compute metric across moduli.

| Modulus | Non-dominated points | Added hypervolume from recursive policies | Across-root bootstrap share with added volume |
|--:|:--|--:|--:|
|31|recursive (0), recursive (0.25), recursive (1), fixed_meta (0), fixed_meta (0.25), fixed_meta (1), first_order (0), first_order (0.25), first_order (1), shuffled_meta (1), fixed_recipe_accuracy, fixed_recipe_joint|0.00021|100.0%|
|61|recursive (0), recursive (1), fixed_meta (0), fixed_meta (1), first_order (1), shuffled_meta (1), founder (0.25), fixed_recipe_accuracy, fixed_recipe_joint|0.00003|85.6%|
|127|recursive (0), recursive (0.25), recursive (1), fixed_meta (0), fixed_meta (0.25), fixed_meta (1), first_order (0), first_order (0.25), first_order (1), shuffled_meta (0), shuffled_meta (0.25), shuffled_meta (1), founder (0.25), fixed_recipe_accuracy, fixed_recipe_joint|0.00026|100.0%|
|251|recursive (0), recursive (0.25), recursive (1), fixed_meta (1), first_order (0), first_order (0.25), first_order (1), shuffled_meta (0), shuffled_meta (0.25), shuffled_meta (1), founder (0.25), fixed_recipe_accuracy, fixed_recipe_joint|0.00098|97.6%|
|499|fixed_recipe_accuracy, fixed_recipe_joint|-0.00000|4.9%|
|997|shuffled_meta (0), shuffled_meta (0.25), shuffled_meta (1), founder (0.25), fixed_recipe_accuracy, fixed_recipe_joint|0.00000|9.3%|

Joint-target CSV reports both success and charged steps; failures are charged the entire horizon allowed for their context. Failure is not dropped from the denominator. Lower charged steps are only interpretable alongside success.
