"""Validation-only phase and loss diagnostics for the two mod-127 pilots."""
import json
from pathlib import Path
from collections import Counter
import math
import torch
from transformer_e1_scale import ArithmeticTransformer, label, split, savejson

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rows=[]
    for stage in ("e1_scale_p127_dev","e1_scale_p127_dev_12k"):
        d=Path("transformer_runs")/stage
        q=json.loads((d/"manifest.json").read_bytes())
        p=q["p"]; bins=torch.arange(p)
        for root,ds in q["roots"]:
            tr,va,_=split(p,ds,q["fraction"])
            for k in (1,7):
                z=torch.load(d/str(root)/f"founder_{k}.pt",weights_only=True,map_location="cpu")
                m=ArithmeticTransformer(p,q["d"],4,q["activation"]).eval()
                m.load_state_dict(z["model"])
                row=dict(stage=stage,root=root,mode=k,
                         checkpoints=[(v["step"],v["loss"],v["validation"]["accuracy"]) for v in z["history"]])
                for key,x in (("train",tr),("validation",va)):
                    y=label(x,p)
                    out=torch.cat([m(b).double() for b in x.split(512)])
                    rel=out.gather(1,(y[:,None]+bins)%p)
                    phase=torch.angle(torch.fft.rfft(rel)[:,k])*p/(2*math.pi)
                    f=2*torch.fft.rfft(rel)[:,k]/p
                    top=(k*(out.argmax(dim=1)-y))%p
                    counts=Counter(top.tolist())
                    row[key]=dict(n=len(x),phase_mean_abs_bins=float(phase.abs().mean()),
                                  fundamental_amplitude=float(f.abs().mean()),
                                  relative_rotated_answer_counts=counts.most_common(8),
                                  best_constant_shift_accuracy=counts.most_common(1)[0][1]/len(x))
                rows.append(row)
    savejson(Path("transformer_runs/e1_scale_p127_dev_12k/founder_phase_diagnostic.json"),rows)
    for row in rows:print(row["stage"],row["root"],row["mode"],row["checkpoints"],row["validation"])

if __name__=="__main__":
    main()
