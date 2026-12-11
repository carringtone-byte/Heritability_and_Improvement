# Reproduce locally

The measured Windows configuration uses Python 3.10, PyTorch 2.6.0+cu124, NumPy 2.2.6 and an NVIDIA RTX 2060. In the original workspace the CUDA-enabled Python 3.10 installation was already available. The separate Python 3.11 environments are optional. The CPU wheel attempt timed out, and the measured runs use the existing CUDA runtime.

From this project root in PowerShell:

```powershell
py -3.10 -m pytest -q
py -3.10 -m src.run pilot E1 --device cuda
py -3.10 -m evaluation.run E1 pilot --device cpu
py -3.10 -m evaluation.freeze E1 --qualify-only
py -3.10 -m src.run pilot_recovery E1 --device cuda
py -3.10 -m evaluation.run E1 pilot_recovery --device cpu
py -3.10 -m evaluation.freeze E1 --cohort pilot_recovery --qualify-only
py -3.10 -m src.run pilot_regularized E1 --device cuda
py -3.10 -m evaluation.run E1 pilot_regularized --device cpu
py -3.10 -m evaluation.freeze E1 --cohort pilot_regularized --qualify-only
py -3.10 -m src.run pilot_cyclic E1 --device cuda
py -3.10 -m evaluation.run E1 pilot_cyclic --device cpu
py -3.10 -m evaluation.freeze E1 --cohort pilot_cyclic --qualify-only
py -3.10 -m src.run pilot E2 --device cuda
py -3.10 -m evaluation.run E2 pilot --device cpu
py -3.10 -m evaluation.freeze E2 --qualify-only
py -3.10 -m analysis.report
```

Use a new clone without the original large run artifacts to replay plans. This creates new local artifacts. On a fresh Python environment, install the pinned dependencies from requirements.txt and use a supported CUDA or CPU PyTorch wheel for the device. The PyTorch previous-versions page gives the platform-specific install command for PyTorch 2.6.0. Use the same interpreter for every step.

To compute plots and reports on the present workspace, run only the last command once study evaluations are complete. Completed evaluations are checksum-locked and intentionally reject a second evaluation at the same path. Interrupted fits can be resumed using the same command and unchanged plan. The retry gets a distinct attempt directory while successful fit artifacts are reused.

## Bilinear pilots and confirmation

Use a clean checkout of the final archive if you want to replay the full confirmation and packaging workflow.
Its frozen sources are the same as revision `065fb5e6d6745b871e7e6d5cdf7f0ac9001faa0c`.
The archival checkout includes evaluation outputs, which are single-write and must be kept distinct from a fresh
replay. Run the commands in a separate checkout of the frozen revision for new measurements, then use the
final archive's `verify_runs.py` and `finalize.py` at that checkout root to package the replay.

```powershell
foreach ($study in @("E1", "E2", "E3", "E4", "E5", "E6")) {
    py -3.10 -m src.run pilot_bilinear $study --device cuda
    py -3.10 -m evaluation.run $study pilot_bilinear --device cpu
    $blocks = if ($study -eq "E1") { 8 } else { 6 }
    py -3.10 -m evaluation.freeze $study --cohort pilot_bilinear --blocks $blocks
    py -3.10 -m src.run train $study --device cuda
    py -3.10 -m evaluation.run $study confirmation --device cpu
}
py -3.10 verify_runs.py
py -3.10 finalize.py
```

The confirmation commands require a successful local qualification and frozen plan. The sealed-test evaluator checks the frozen source hashes, fit closure, and dataset and checkpoint checksums. The frontend report command reads only the finished result tables. Large weights and sealed files are kept locally outside ordinary Git history. Verification on the original
workspace checks those local artifacts as well as the versioned evaluations. Fresh clones can inspect the
archived metrics and plots and recreate checkpoint and sealed-data artifacts by rerunning the plans. For the original historical pilots, use the revision named in each pilot plan.

- [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)
