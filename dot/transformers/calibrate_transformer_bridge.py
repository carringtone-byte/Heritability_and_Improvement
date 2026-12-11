"""Complete the validation-only fixed-budget curve with matched p31 and p61 baselines."""
from pathlib import Path

import torch
from calibrate_transformer_p127 import run_root, savejson

ROOTS = {
    31: ((835313, 885317), (835327, 885331), (835337, 885341)),
    61: ((846301, 896303), (846307, 896311), (846313, 896317)),
}

if __name__ == "__main__":
    torch.set_num_threads(2)
    for p, roots in ROOTS.items():
        out = Path(f"transformer_runs/scaling_p{p}_matched_6k")
        rows = [run_root(out / str(seed), p, 96, 6000, "cuda", seed, split_seed,
                         force_replacement=True)
                for seed, split_seed in roots]
        acc = [row["history"][-1]["validation"]["accuracy"] for row in rows]
        result = dict(roots=rows, endpoint_accuracy=acc,
                      gate_pass=min(acc) >= .9 and sum(acc) / len(acc) >= .95)
        savejson(out / "summary.json", result)
        print("Fixed-budget bridge", p, acc, "gate_pass:", result["gate_pass"], flush=True)
