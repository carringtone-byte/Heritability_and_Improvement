"""Fixed-dose arithmetic-only readiness at mod 499, with resumable checkpoints."""
from pathlib import Path

import torch
from calibrate_transformer_p127 import run_root, savejson

ROOTS=((849931,875141),(849973,875183),(849991,875207))

if __name__=="__main__":
    torch.set_num_threads(2)
    out=Path("transformer_runs/scaling_p499_dev_6k")
    rows=[run_root(out/str(seed),499,96,6000,"cuda",seed,split_seed)
          for seed,split_seed in ROOTS]
    acc=[row["history"][-1]["validation"]["accuracy"] for row in rows]
    result=dict(roots=rows,endpoint_accuracy=acc,gate_pass=min(acc)>=.9 and sum(acc)/len(acc)>=.95)
    savejson(out/"summary.json",result)
    print("Development only:",acc,"gate_pass:", result["gate_pass"],flush=True)

