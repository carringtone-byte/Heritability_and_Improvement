# Reproduce Experiment 2
From RSI_dot, using the already installed Python 3.10/PyTorch environment:
```
python -B test_recipe_rsi.py
python -B run_recipe_rsi.py --split 192307 --seeds 11 12 13 14 --gens 10 --out runs/recipe_mainA
python -B run_recipe_rsi.py --split 247733 --seeds 21 22 23 24 --gens 10 --out runs/recipe_mainB
python -B audit_recipe_rsi.py runs/recipe_mainA
python -B audit_recipe_rsi.py runs/recipe_mainB
python -B factor_recipe_channels.py runs/recipe_mainA
python -B factor_recipe_channels.py runs/recipe_mainB
python -B combine_recipe_results.py .
python -B plot_recipe_rsi.py .
```
Run a second reproduction in separate output folders if you want to retain the originals. Training commands resume existing contiguous completed generations without re-training those stages. The evaluator requires every checkpoint before test scoring. Distinct program files and result folders preserve Experiment 1.
