# RSI_dot: Fourier compass inheritance

This is a small, local AI Alignment Hackathon experiment. We ask whether a model trained from fresh weights can inherit a way of doing arithmetic, not just the answers, from five probability distributions produced by its parent.

- `PROTOCOL.md` is the experimental design, endpoints and recorded development amendment.
- `DEVELOPMENT.md` explains why the small transformer runs were not eligible and why the calibrated result is for a bilinear network, not an unrestricted transformer.
- `run_rsi_v4.py` is the final trainer. Earlier trainers and outputs are separate and intact. Main run uses mode projections **only in generation zero**. Children neither see the intended mode nor receive weights.
- `score_rsi.py`, `audit_mechanism.py` and `plot_rsi.py` are independent result readers. `runs/main31` contains the fixed split, every checkpoint, actual incoming five-example probabilities and step logs. Each generation has atomic JSON and downloadable PyTorch snapshot. `HANDOFF.md` gives the exact training command.
- Run `python -B test_rsi.py` for unit tests. From this directory rebuild the main deliverables with:
  ```
  python score_rsi.py runs/main31 --publish
  python -B audit_mechanism.py runs/main31
  python plot_rsi.py runs/main31
  ```
  No network access, account credentials, or downloaded data are needed. Tested with Python 3.10, PyTorch 2.6.0+cu124, NumPy and Matplotlib. Training used a local NVIDIA RTX 2060; CPU post-audit is supported.

See `RESULTS.md` for the results and limitations once present. No external submission has been made.
Experiment 2 (bounded recipe evolution): see RECIPE_RESULTS.md and RECIPE_lineages.png. First experiment files are unchanged except this index.
