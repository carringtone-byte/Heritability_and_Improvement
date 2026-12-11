# RSI-3, a bounded test of improvement to the improvement process

This is a separate local Git repository and branch, not a change to the earlier Fourier-inheritance experiments. The test is a paired causal swap of an inherited neural updater, at an identical independent starting policy, trial budget and held-out arithmetic task family. See PROTOCOL.md for the gate and controls.

## Reproduce

Use Python with NumPy and Matplotlib; recipe-bank generation and weight recovery also use CUDA-enabled PyTorch. From this folder:

1. python -B measure_bank.py
2. python -B controller.py train
3. python -B controller.py test
4. python -B scale_probes.py
5. python -B multistep_diagnostic.py
6. python -B analyze.py
7. python -B render.py results/RSI3_Results.pdf results/RSI3_Pareto_By_Modulus.pdf

The arithmetic neural student is frozen in student.py. Controller training never reads final evaluation bank statistics. Files in bank and results are ignored by Git so that raw outcomes are not accidentally committed to an external repository. The local directories include the three banks, finite model metrics, all saved policy/updater weights and the locked results. To archive student weights for a generated bank without rewriting its metrics, run python -B measure_bank.py --reconstruct. Final student E and U tensors are stored in bank/weights by scale, test/fit family and task. These are final weights of all measured bank students, not per-step optimizer states.

